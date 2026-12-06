"""Viewport preview of the compiled MDL rendered by HLMV: posed by the Blender rig, flexed by the controller sliders.

pylib.studiomdl.OffscreenViewer renders the compiled model offscreen; this module feeds it the view, pose,
controller values, light and material edits from the scene (main thread, depsgraph and frame handlers) and
composites its color and depth into every 3D view.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import bpy
import gpu
from mathutils import Matrix
import numpy as np
from gpu_extras.batch import batch_for_shader
from bpy.app.handlers import persistent

from ...source1.model_export.compiler import builtin_studiomdl
from ...source1.model_export.geometry_rig import resolve_geometry_rig


def compiled_pose(bind, parents, rest, pose):
    """Compiled bone-to-model matrices for a Blender pose.

    bind: (B, 4, 4) compiled bind pose; parents: parent index per bone (-1 for roots, parents first).
    rest, pose: per compiled bone, the Blender armature-world (4, 4) rest and posed matrices in Source units, or
    None for bones without a Blender counterpart; those follow their parent.
    """
    result = np.empty_like(bind)
    for index, parent in enumerate(parents):
        if rest[index] is not None:
            # Exported bind matrices are the Blender rest matrices in model space; apply the local delta
            result[index] = bind[index] @ np.linalg.inv(rest[index]) @ pose[index]
        elif parent >= 0:
            result[index] = result[parent] @ np.linalg.inv(bind[parent]) @ bind[index]
        else:
            result[index] = bind[index]
    return result


def controller_values(controllers, properties, shape_values):
    """Values in compiled controller order: a slider property of that name, else a shape key of that name,
    else neutral; clamped to the controller range."""
    values = np.empty(len(controllers), dtype=np.float32)
    for index, (name, low, high) in enumerate(controllers):
        value = None
        for data in properties:
            if name in data:
                value = data[name]
                break
        if value is None:
            value = shape_values.get(name, 0.0)
        values[index] = min(max(float(value), low), high)
    return values


def _rigid(matrix, scale):
    """A Blender matrix without its scale, translated in Source units."""
    result = np.array(matrix.to_quaternion().to_matrix().to_4x4(), dtype=np.float64)
    result[:3, 3] = np.array(matrix.translation) * scale
    return result


def _scaled(matrix, scale):
    """A Blender matrix with its rotation and scale, translated in Source units: posed bone scale reaches HLMV."""
    result = np.array(matrix, dtype=np.float64)
    result[:3, 3] *= scale
    return result


def _viewer(plan):
    """An HLMV offscreen viewer showing the plan's compiled model."""
    # SFM's own shaders next to the mod folder of an SFM game root (game/<mod> -> game/platform)
    shaders = Path(plan.game_root).parent / 'platform' / 'shaders' / 'fxc'
    studiomdl = builtin_studiomdl()
    if not hasattr(studiomdl, 'OffscreenViewer'):
        raise RuntimeError("This SourceIO build's studiomdl has no HLMV renderer")
    if not (shaders / 'vertexlit_and_unlit_generic_vs30.vcs').is_file():
        raise RuntimeError(f'The preview renders with HLMV, which needs the SFM shaders in {shaders}')
    viewer = studiomdl.OffscreenViewer(shader_dir=str(shaders))
    viewer.load_model(str(plan.model_file))
    return viewer


class _Preview:
    def __init__(self, tree: str, node: str, plan, session):
        self.tree, self.node = tree, node
        self.session = session
        self.scale = plan.model.scale
        rigs = {resolve_geometry_rig(geometry.source, geometry.rig) for geometry, _ in plan.geometry}
        rigs.discard(None)
        self.rig = rigs.pop().name if len(rigs) == 1 else None
        self.meshes = tuple(dict.fromkeys(
            obj.name for geometry, _ in plan.geometry
            for obj in (geometry.source.all_objects if isinstance(geometry.source, bpy.types.Collection)
                        else (geometry.source,))
            if obj.type == 'MESH'))
        compiled = {target: source for source, target in plan.model.bone_names}
        self.blender_bones = [compiled.get(name, name) for name in session.bone_names]
        self.parents = list(session.bone_parents)
        self.bind = np.zeros((len(self.parents), 4, 4))
        self.bind[:, :3, :] = session.bind_pose
        self.bind[:, 3, 3] = 1
        self.viewer = _viewer(plan)
        self.frames = {}
        self.revision = 0
        self.graph_vmts = {}  # material index -> VMT text from the export graph sent to HLMV
        self.graph_jiggles = {}  # bone index -> jiggle fields from the export graph sent to HLMV
        self.state = None
        self.jiggle = False
        self.matrix = np.diag((1 / self.scale,) * 3 + (1,))
        self.rig_world = None

    def _pose(self, depsgraph):
        rig = bpy.data.objects.get(self.rig) if self.rig else None
        if rig is None or rig.type != 'ARMATURE' or not self.session.skinned:
            return None, np.eye(4)
        evaluated = rig.evaluated_get(depsgraph)
        world = evaluated.matrix_world
        # Model space stays where the rig first was: moving the rig object moves the bones in model space, so
        # HLMV's jiggle bones react to it like in SFM
        if self.rig_world is None:
            self.rig_world = world.copy()
        rest, pose = [], []
        for name in self.blender_bones:
            bone = rig.data.bones.get(name)
            pose_bone = evaluated.pose.bones.get(name)
            if bone is None or pose_bone is None:
                rest.append(None)
                pose.append(None)
                continue
            rest.append(_rigid(self.rig_world @ bone.matrix_local, self.scale))
            pose.append(_scaled(world @ pose_bone.matrix, self.scale))
        mapped = next((index for index, matrix in enumerate(rest) if matrix is not None), None)
        if mapped is None:
            return None, np.eye(4)
        # Model space to the rig's first (scaled) world placement
        to_world = rest[mapped] @ np.linalg.inv(self.bind[mapped])
        return compiled_pose(self.bind, self.parents, rest, pose), to_world

    def _controllers(self, depsgraph):
        controllers = self.session.controllers
        if not controllers:
            return None
        properties, shapes = [], {}
        rig = bpy.data.objects.get(self.rig) if self.rig else None
        if rig is not None:
            properties.append(rig.data)
        for name in self.meshes:
            obj = bpy.data.objects.get(name)
            if obj is None or obj.type != 'MESH':
                continue
            properties.append(obj.data)
            keys = obj.data.shape_keys
            if keys is not None:
                for block in keys.evaluated_get(depsgraph).key_blocks:
                    shapes.setdefault(block.name, block.value)
        return controller_values(controllers, properties, shapes)

    def update(self, depsgraph) -> bool:
        """Send the pose and controllers to HLMV when they changed; True when the drawing changed."""
        pose, to_world = self._pose(depsgraph)
        controllers = self._controllers(depsgraph)
        state = (None if pose is None else pose.tobytes(), None if controllers is None else controllers.tobytes())
        if state == self.state:
            return False
        self.state = state
        self.matrix = np.diag((1 / self.scale,) * 3 + (1,)) @ to_world
        if pose is not None:
            self.viewer.set_pose(np.ascontiguousarray(pose[:, :3, :], dtype=np.float32), jiggle=self.jiggle)
        if controllers is not None:
            self.viewer.set_flex(controllers)
        return True


_previews: dict[tuple[str, str], _Preview] = {}
_draw_handle = None


def _draw():
    region = bpy.context.region_data
    if region is None or not _previews:
        return
    try:
        for preview in _previews.values():
            _draw_hlmv(preview, region)
            _draw_bones(preview)
    finally:
        gpu.state.blend_set('NONE')
        gpu.state.face_culling_set('NONE')
        gpu.state.depth_mask_set(False)
        gpu.state.depth_test_set('NONE')


def _draw_bones(preview):
    """Head to tail lines of the visible bones over the preview while its armature is in pose mode: the preview
    covers Blender's own bone drawing."""
    rig = bpy.data.objects.get(preview.rig) if preview.rig else None
    space = bpy.context.space_data
    if (rig is None or rig.mode != 'POSE' or not space.overlay.show_overlays or not space.overlay.show_bones
            or not rig.visible_get()):
        return
    theme = bpy.context.preferences.themes[0].view_3d
    groups = {}
    active = rig.data.bones.active
    for pose_bone in rig.pose.bones:
        bone = pose_bone.bone
        if pose_bone.hide or bone.hide or (bone.collections and not any(item.is_visible for item in bone.collections)):
            continue
        color = (tuple(theme.bone_pose_active) if bone == active else tuple(theme.bone_pose) if pose_bone.select
                 else (0.8, 0.8, 0.8))
        groups.setdefault(color, []).extend((rig.matrix_world @ pose_bone.head, rig.matrix_world @ pose_bone.tail))
    shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    gpu.state.depth_test_set('NONE')
    gpu.state.depth_mask_set(False)
    gpu.state.face_culling_set('NONE')
    gpu.state.blend_set('ALPHA')
    shader.bind()
    shader.uniform_float('viewportSize', (bpy.context.region.width, bpy.context.region.height))
    # A dark outline keeps the lines readable over light and dark textures alike
    for color, points in groups.items():
        batch = batch_for_shader(shader, 'LINES', {'pos': points})
        shader.uniform_float('lineWidth', 4.0)
        shader.uniform_float('color', (0.0, 0.0, 0.0, 1.0))
        batch.draw(shader)
        shader.uniform_float('lineWidth', 2.0)
        shader.uniform_float('color', (*color, 1.0))
        batch.draw(shader)


HLMV_LIGHTS = 4


def hlmv_lights(matrix, scale):
    """HLMV's lights from the scene: the visible point and sun lights brightest at the model origin, at most
    HLMV_LIGHTS, as ((kind, model space position or direction of travel, linear color, quadratic attenuation), ...)
    plus the linear world ambient."""
    world = bpy.context.scene.world
    ambient = tuple(world.color) if world is not None else (0.0, 0.0, 0.0)
    origin = matrix[:3, 3]
    inverse = np.linalg.inv(matrix)
    found = []
    for obj in bpy.context.view_layer.objects:
        if obj.type != 'LIGHT' or obj.data.type not in ('POINT', 'SUN') or not obj.visible_get():
            continue
        if obj.data.type == 'SUN':
            # Blender's diffuse radiance of an E W/m² sun is E / pi per albedo; Source's has no 1 / pi
            color = np.array(obj.data.color) * obj.data.energy / np.pi
            light = ('directional', tuple(inverse[:3, :3] @ -np.array(obj.matrix_world.col[2][:3])), tuple(color), 0.0)
            brightness = color.sum()
        else:
            # Blender's diffuse lighting of a P watt point light is P / (4 pi^2 d^2) per albedo, d in Blender units;
            # HLMV divides by 1 + q d^2 in model units, d * scale: q = 1 / scale^2 matches it beyond a few units
            color = np.array(obj.data.color) * obj.data.energy / (4 * np.pi ** 2)
            position = np.array(obj.matrix_world.translation)
            light = ('point', tuple((inverse @ (*position, 1))[:3]), tuple(color), 1 / scale ** 2)
            brightness = color.sum() / max(np.sum((position - origin) ** 2), 1e-8)
        found.append((brightness, light))
    found.sort(key=lambda item: -item[0])
    return tuple(light for _, light in found[:HLMV_LIGHTS]), ambient


def hlmv_frame(preview, width, height, view, projection, lights):
    """HLMV's (rgba, depth) frame of the preview for an OpenGL view and projection in model units."""
    viewer = preview.viewer
    viewer.resize(width, height)
    viewer.set_view_projection(view, projection)
    viewer.set_lights(*lights)
    return viewer.render(depth=True)


_composite = None


def _composite_shader():
    global _composite
    if _composite is None:
        interface = gpu.types.GPUStageInterfaceInfo('sourceio_hlmv_composite')
        interface.smooth('VEC2', 'uvInterp')
        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, 'VEC2', 'pos')
        info.vertex_out(interface)
        info.sampler(0, 'FLOAT_2D', 'color')
        info.sampler(1, 'FLOAT_2D', 'depth')
        info.depth_write('ANY')
        info.fragment_out(0, 'VEC4', 'fragColor')
        info.vertex_source('void main() { uvInterp = pos * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }')
        # HLMV's window depth matches Blender's for the same matrices and size: the scene occludes it and back
        info.fragment_source('void main() {'
                             ' float d = texture(depth, uvInterp).r;'
                             ' if (d >= 1.0) discard;'
                             ' gl_FragDepth = d;'
                             ' fragColor = vec4(texture(color, uvInterp).rgb, 1.0); }')
        shader = gpu.shader.create_from_info(info)
        _composite = (shader, batch_for_shader(shader, 'TRI_STRIP', {'pos': ((-1, -1), (1, -1), (-1, 1), (1, 1))}))
    return _composite


def _draw_hlmv(preview, region_3d):
    """Composite HLMV's frame of this view, rendered again when the view, the model or the light changed."""
    region = bpy.context.region
    width, height = region.width, region.height
    view = np.array(region_3d.view_matrix @ Matrix(preview.matrix.tolist()), dtype=np.float32)
    projection = np.array(region_3d.window_matrix, dtype=np.float32)
    light = hlmv_lights(preview.matrix, preview.scale)
    key = (width, height, view.tobytes(), projection.tobytes(), light, preview.state, preview.revision)
    cached = preview.frames.get(region.as_pointer())
    if cached is None or cached[0] != key:
        # shortcut: synchronous render and float upload (~15 ms at 1080p) per view change; use request_frame and
        # draw the previous frame if orbiting gets sluggish
        rgba, depth = hlmv_frame(preview, width, height, view, projection, light)
        color = gpu.types.GPUTexture((width, height), format='SRGB8_A8', data=gpu.types.Buffer(
            'FLOAT', rgba.size, rgba.astype(np.float32).ravel() / 255))
        depth_texture = gpu.types.GPUTexture((width, height), format='R32F', data=gpu.types.Buffer(
            'FLOAT', depth.size, np.ascontiguousarray(depth, np.float32).ravel()))
        for texture in (color, depth_texture):
            texture.filter_mode(False)
        cached = preview.frames[region.as_pointer()] = (key, color, depth_texture)
    shader, batch = _composite_shader()
    gpu.state.blend_set('NONE')
    gpu.state.face_culling_set('NONE')
    gpu.state.depth_test_set('LESS_EQUAL')
    gpu.state.depth_mask_set(True)
    shader.bind()
    shader.uniform_sampler('color', cached[1])
    shader.uniform_sampler('depth', cached[2])
    batch.draw(shader)


# HLMV material editor: the 3D view sidebar edits the VMT parameters of the first preview's materials live
_syncing = False
_material_state = {}
_material_error = ''
_material_items = []


def _hlmv_preview():
    return next(iter(_previews.values()), None)


def _material_enum(self, context):
    global _material_items
    preview = _hlmv_preview()
    # Blender needs the item strings kept alive
    _material_items = ([(str(index), state['name'], state['vmt'] or '')
                        for index, state in enumerate(preview.viewer.materials())] if preview else [])
    return _material_items or [('-1', 'No HLMV preview', '')]


def _show_state(wm, state):
    """Mirror a material slot into the sidebar's parameter rows: its bound Material's top level parameters."""
    global _syncing
    _material_state.clear()
    _material_state.update(state)
    _syncing = True
    try:
        wm.sourceio_hlmv_params.clear()
        for key, value in sorted(state['material'].items()):
            if isinstance(value, dict):
                continue  # nested blocks (Proxies, >=DX90) round-trip but aren't edited here
            item = wm.sourceio_hlmv_params.add()
            item.key = key
            item.value = value.name if hasattr(value, 'kind') else _vmt_value(value)
    finally:
        _syncing = False


def _vmt_value(value) -> str:
    if isinstance(value, (list, tuple)):
        return '[' + ' '.join(f'{item:g}' for item in value) + ']'
    return str(value)


def _material_index(wm):
    try:
        return int(wm.sourceio_hlmv_material)
    except (TypeError, ValueError):
        return -1


def _sync_material(wm):
    preview = _hlmv_preview()
    index = _material_index(wm)
    if preview is None or index < 0:
        _material_state.clear()
        return
    materials = preview.viewer.materials()
    if index >= len(materials):
        wm.sourceio_hlmv_material = '0'
        return
    _show_state(wm, materials[index])


def _jiggle_fields(recipe) -> dict:
    """HLMV's JiggleParams fields (camelCase, angles in radians) studiomdl would compile a jiggle recipe to."""
    from ...source1.model_export.procedural_bones import jiggle_rule_values
    return {re.sub(r'_(\w)', lambda match: match.group(1).upper(), key): float(value) if key != 'flags' else value
            for key, value in jiggle_rule_values(recipe).items()}


def sync_graph(preview, output) -> bool:
    """Give the HLMV preview the export graph's VMT texts (matched by VMT filename) and jiggle bone settings
    (matched by bone) without recompiling; True when something changed. Graph errors go to the output node."""
    from .build_graph import GraphBuildError, graph_jiggles, graph_vmts
    error = ''
    try:
        texts, jiggles = graph_vmts(output), graph_jiggles(output)
    except GraphBuildError as exc:
        texts, jiggles, error = {}, (), f'Graph sync: {exc}'
    changed = False
    for index, state in enumerate(preview.viewer.materials()):
        text = texts.get(state['name'].replace('\\', '/').rsplit('/', 1)[-1].casefold())
        if text is not None and text != preview.graph_vmts.get(index):
            preview.viewer.set_material(index, builtin_studiomdl().Material.from_vmt(
                text, name=state['name'], path=state['vmt'] or None))
            preview.graph_vmts[index] = text
            changed = True
    if changed:
        _sync_material(bpy.context.window_manager)
    compiled = preview.viewer.jiggles()
    for recipe in jiggles:
        bone = preview.blender_bones.index(recipe.bone) if recipe.bone in preview.blender_bones else -1
        fields = _jiggle_fields(recipe)
        if bone not in compiled or fields == preview.graph_jiggles.get(bone):
            continue  # a jiggle bone added in the graph needs a compile
        try:
            preview.viewer.set_jiggle(bone, fields)
        except (ValueError, IndexError, RuntimeError) as exc:
            error = error or f'Graph sync: jiggle bone {recipe.bone!r}: {exc}'
            continue
        preview.graph_jiggles[bone] = fields
        changed = True
        if bone == _jiggle_bone(bpy.context.window_manager):
            _sync_jiggle(bpy.context.window_manager)
    # Writing the node tags its tree, which runs this handler again: write only changes
    if error != output.compiled_preview_error and (error or output.compiled_preview_error.startswith('Graph sync')):
        output.compiled_preview_error = error
    if changed:
        preview.revision += 1
    return changed


_GRAPH_POLL = 0.3  # seconds


def poll_graph():
    """Timer: keep the previews in step with their export graphs (custom node trees aren't in the depsgraph, so
    their property edits send no update)."""
    changed = False
    for key, preview in list(_previews.items()):
        output = _output(key)
        if output is not None:
            changed |= sync_graph(preview, output)
    if changed:
        _redraw()
    return _GRAPH_POLL if _hlmv_preview() is not None else None


def edit_material(wm, params):
    """Change parameters of the selected HLMV material in place (None removes one); the next frame shows them."""
    global _material_error
    preview = _hlmv_preview()
    index = _material_index(wm)
    if preview is None or index < 0:
        return
    try:
        preview.viewer.material(index).update(params)
        _material_error = ''
    except (ValueError, TypeError) as exc:
        _material_error = str(exc)
    _sync_material(wm)
    preview.revision += 1
    _redraw()


def reset_material(wm):
    """Give the selected material back its VMT file; the export graph's version returns on the next sync."""
    preview = _hlmv_preview()
    index = _material_index(wm)
    if preview is None or index < 0:
        return
    preview.viewer.set_material(index, None)
    preview.graph_vmts.pop(index, None)
    _sync_material(wm)
    preview.revision += 1
    _redraw()


def _param_changed(item, context):
    if not _syncing:
        edit_material(context.window_manager, {item.key: item.value})


class SourceIOHLMVParam(bpy.types.PropertyGroup):
    key: bpy.props.StringProperty()
    value: bpy.props.StringProperty(update=_param_changed)


class SOURCEIO_OT_hlmv_material_edit(bpy.types.Operator):
    """Add, remove or reset VMT parameters of the selected HLMV material"""
    bl_idname = 'sourceio.hlmv_material_edit'
    bl_label = 'Edit HLMV material'
    bl_options = {'INTERNAL'}
    action: bpy.props.EnumProperty(items=(('ADD', 'Add', ''), ('REMOVE', 'Remove', ''), ('RESET', 'Reset', '')))
    key: bpy.props.StringProperty()

    def execute(self, context):
        wm = context.window_manager
        if self.action == 'ADD':
            key = wm.sourceio_hlmv_new_key.strip()
            if not key:
                self.report({'WARNING'}, 'Enter a parameter name')
                return {'CANCELLED'}
            edit_material(wm, {key: wm.sourceio_hlmv_new_value})
        elif self.action == 'REMOVE':
            edit_material(wm, {self.key: None})
        else:
            reset_material(wm)
        return {'FINISHED'}


class SOURCEIO_OT_hlmv_material_save(bpy.types.Operator):
    """Write the selected HLMV material into its VMT file"""
    bl_idname = 'sourceio.hlmv_material_save'
    bl_label = 'Save VMT'
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event, message=f'Overwrite {_material_state.get("vmt")}?')

    def execute(self, context):
        preview = _hlmv_preview()
        index = _material_index(context.window_manager)
        if preview is None or index < 0:
            return {'CANCELLED'}
        material = preview.viewer.material(index)
        if material.path is None:
            self.report({'ERROR'}, f'{material.name} has no VMT file')
            return {'CANCELLED'}
        try:
            material.save()
        except (OSError, RuntimeError, ValueError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f'Saved {material.path}')
        return {'FINISHED'}


class SOURCEIO_PT_hlmv_materials(bpy.types.Panel):
    bl_label = 'HLMV materials'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'SourceIO'

    @classmethod
    def poll(cls, context):
        return _hlmv_preview() is not None

    def draw(self, context):
        wm = context.window_manager
        layout = self.layout
        layout.prop(wm, 'sourceio_hlmv_material', text='')
        state = _material_state
        if not state:
            return
        layout.label(text=f'{state.get("shader", "")}: {state.get("vmt", "")}')
        for error in (_material_error, state.get('error')):
            if error:
                layout.label(text=error, icon='ERROR')
        if state.get('ignored'):
            layout.label(text='Ignored: ' + ', '.join(state['ignored']), icon='INFO')
        for item in wm.sourceio_hlmv_params:
            row = layout.row(align=True)
            row.label(text=item.key)
            row.prop(item, 'value', text='')
            remove = row.operator(SOURCEIO_OT_hlmv_material_edit.bl_idname, text='', icon='X')
            remove.action, remove.key = 'REMOVE', item.key
        row = layout.row(align=True)
        row.prop(wm, 'sourceio_hlmv_new_key', text='')
        row.prop(wm, 'sourceio_hlmv_new_value', text='')
        row.operator(SOURCEIO_OT_hlmv_material_edit.bl_idname, text='', icon='ADD').action = 'ADD'
        row = layout.row(align=True)
        row.operator(SOURCEIO_OT_hlmv_material_edit.bl_idname, text='Reset', icon='LOOP_BACK').action = 'RESET'
        row.operator(SOURCEIO_OT_hlmv_material_save.bl_idname, icon='FILE_TICK')


# Jiggle bones: HLMV simulates them on top of the Blender pose, stepped in real time by one timer
_JIGGLE_STEP = 1 / 60  # seconds between steps
_JIGGLE_MAX_STEP = 0.1  # longest simulated step, so a stall doesn't fling the bones
_jiggle_clock = None


def set_jiggle(preview, enabled: bool):
    """Turn jiggle simulation of a preview on or off."""
    preview.jiggle = enabled
    preview.state = None  # resend the pose with the jiggle flag
    preview.update(bpy.context.evaluated_depsgraph_get())
    preview.revision += 1
    if enabled and not bpy.app.timers.is_registered(step_jiggle):
        bpy.app.timers.register(step_jiggle, persistent=True)
    _redraw()


def jiggle_toggled(output, context):
    preview = _previews.get((output.id_data.name, output.name))
    if preview is not None:
        set_jiggle(preview, output.compiled_preview_jiggle)


def step_jiggle():
    """Timer: advance the jiggling previews by the real time since the last step and redraw them."""
    global _jiggle_clock
    now = time.monotonic()
    step = 0.0 if _jiggle_clock is None else min(now - _jiggle_clock, _JIGGLE_MAX_STEP)
    jiggling = [preview for preview in _previews.values() if preview.jiggle]
    for preview in jiggling:
        preview.viewer.advance(step)
        preview.revision += 1
    if not jiggling:
        _jiggle_clock = None
        return None
    _jiggle_clock = now
    _redraw()
    return _JIGGLE_STEP


# Editor of the loaded jiggle rules: JiggleParams fields, angles in radians, flags as a bitmask
_JIGGLE_FLAGS = (('FLEXIBLE', 'Flexible', 1), ('RIGID', 'Rigid', 2), ('YAW', 'Yaw limit', 4),
                 ('PITCH', 'Pitch limit', 8), ('ANGLE', 'Angle limit', 16), ('LENGTH', 'Length limit', 32),
                 ('BASE', 'Base spring', 64))
_jiggle_items = []


def _jiggle_enum(self, context):
    global _jiggle_items
    preview = _hlmv_preview()
    _jiggle_items = ([(str(bone), preview.session.bone_names[bone], '') for bone in sorted(preview.viewer.jiggles())]
                     if preview else [])
    return _jiggle_items or [('-1', 'No jiggle bones', '')]


_jiggle_error = ''


def _jiggle_bone(wm) -> int:
    try:
        return int(wm.sourceio_hlmv_jiggle_bone)
    except (TypeError, ValueError):
        return -1


def _sync_jiggle(wm):
    """Mirror the selected jiggle bone's rule into the sidebar."""
    global _syncing
    preview = _hlmv_preview()
    params = preview.viewer.jiggles().get(_jiggle_bone(wm)) if preview else None
    _syncing = True
    try:
        wm.sourceio_hlmv_jiggle_params.clear()
        if params is None:
            return
        wm.sourceio_hlmv_jiggle_flags = {name for name, _, bit in _JIGGLE_FLAGS if params['flags'] & bit}
        for key, value in params.items():
            if key != 'flags':
                item = wm.sourceio_hlmv_jiggle_params.add()
                item.key, item.value = key, value
    finally:
        _syncing = False


def _edit_jiggle(wm, params):
    """Patch fields of the selected jiggle bone's rule (None restores the loaded rule); a rejected edit puts the
    previous values back in the sidebar and shows why."""
    global _jiggle_error
    preview = _hlmv_preview()
    bone = _jiggle_bone(wm)
    if _syncing or preview is None or bone < 0:
        return
    try:
        preview.viewer.set_jiggle(bone, params)
        _jiggle_error = ''
    except (ValueError, IndexError, RuntimeError) as exc:
        _jiggle_error = str(exc)
        _sync_jiggle(wm)
        return
    if params is None:
        _sync_jiggle(wm)
    preview.revision += 1
    _redraw()


def _jiggle_flags_changed(wm):
    """Send the flag toggles; Flexible and Rigid exclude each other, so the one just turned on wins."""
    global _syncing
    if _syncing:
        return
    flags = set(wm.sourceio_hlmv_jiggle_flags)
    if {'FLEXIBLE', 'RIGID'} <= flags:
        preview = _hlmv_preview()
        previous = preview.viewer.jiggles()[_jiggle_bone(wm)]['flags'] if preview else 0
        flags.discard('RIGID' if previous & 2 else 'FLEXIBLE')
        _syncing = True
        try:
            wm.sourceio_hlmv_jiggle_flags = flags
        finally:
            _syncing = False
    _edit_jiggle(wm, {'flags': sum(bit for name, _, bit in _JIGGLE_FLAGS if name in flags)})


def _jiggle_value_changed(item, context):
    _edit_jiggle(context.window_manager, {item.key: item.value})


class SourceIOHLMVJiggleParam(bpy.types.PropertyGroup):
    # Annotations are strings under postponed evaluation: a lambda here wouldn't see the module's names
    key: bpy.props.StringProperty()
    value: bpy.props.FloatProperty(update=_jiggle_value_changed)


class SOURCEIO_OT_hlmv_jiggle_reset(bpy.types.Operator):
    """Restore the selected jiggle bone's rule from the compiled model"""
    bl_idname = 'sourceio.hlmv_jiggle_reset'
    bl_label = 'Reset'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        _edit_jiggle(context.window_manager, None)
        return {'FINISHED'}


class SOURCEIO_PT_hlmv_jiggle(bpy.types.Panel):
    bl_label = 'HLMV jiggle bones'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'SourceIO'

    @classmethod
    def poll(cls, context):
        return _hlmv_preview() is not None

    def draw(self, context):
        wm = context.window_manager
        layout = self.layout
        output = _output(next(iter(_previews)))
        if output is not None:
            layout.prop(output, 'compiled_preview_jiggle')
        layout.prop(wm, 'sourceio_hlmv_jiggle_bone', text='')
        if not wm.sourceio_hlmv_jiggle_params:
            return
        layout.prop(wm, 'sourceio_hlmv_jiggle_flags')
        if _jiggle_error:
            layout.label(text=_jiggle_error, icon='ERROR')
        for item in wm.sourceio_hlmv_jiggle_params:
            layout.prop(item, 'value', text=item.key)
        layout.operator(SOURCEIO_OT_hlmv_jiggle_reset.bl_idname, icon='LOOP_BACK')
        layout.label(text='Edits last until the model reloads', icon='INFO')


_CLASSES = (SourceIOHLMVParam, SOURCEIO_OT_hlmv_material_edit, SOURCEIO_OT_hlmv_material_save,
            SOURCEIO_PT_hlmv_materials, SourceIOHLMVJiggleParam, SOURCEIO_OT_hlmv_jiggle_reset,
            SOURCEIO_PT_hlmv_jiggle)


def _redraw():
    for window in getattr(bpy.context.window_manager, 'windows', ()):
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _output(key):
    tree = bpy.data.node_groups.get(key[0])
    node = tree.nodes.get(key[1]) if tree is not None else None
    return node if getattr(node, 'show_compiled_preview', False) else None


def _set_draw_handler():
    global _draw_handle
    if _previews and _draw_handle is None:
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_VIEW')
    elif not _previews and _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, 'WINDOW')
        _draw_handle = None


_HIDDEN = 'sourceio_compiled_preview_hidden'


def _show_source(obj):
    del obj[_HIDDEN]
    try:
        obj.hide_set(False)
    except RuntimeError:  # not in the current view layer
        pass


def _drop(key):
    """Forget a preview and show the Blender meshes it hid."""
    preview = _previews.pop(key, None)
    if preview is None:
        return
    for name in preview.meshes:
        obj = bpy.data.objects.get(name)
        if obj is not None and obj.get(_HIDDEN) is not None and not any(
                name in other.meshes for other in _previews.values()):
            _show_source(obj)


def show_compiled_preview(output, plan) -> None:
    """(Re)load the compiled model of plan for the output node; errors go to the node."""
    key = (output.id_data.name, output.name)
    _drop(key)
    try:
        studiomdl = builtin_studiomdl()
        if not hasattr(studiomdl, 'CompiledPreview'):
            raise RuntimeError("This SourceIO build's studiomdl has no compiled preview")
        if not plan.model_file.is_file():
            raise RuntimeError(f'Compile the model first: {plan.model_file} does not exist')
        preview = _Preview(*key, plan, studiomdl.CompiledPreview(str(plan.model_file)))
        preview.update(bpy.context.evaluated_depsgraph_get())
    except Exception as exc:
        output.compiled_preview_error = str(exc)
        _set_draw_handler()
        _redraw()
        return
    output.compiled_preview_error = ''
    _previews[key] = preview
    sync_graph(preview, output)
    _sync_material(bpy.context.window_manager)
    if not bpy.app.timers.is_registered(poll_graph):
        bpy.app.timers.register(poll_graph, first_interval=_GRAPH_POLL, persistent=True)
    if output.compiled_preview_jiggle:
        set_jiggle(preview, True)
    _sync_jiggle(bpy.context.window_manager)
    # The compiled mesh sits exactly where the Blender meshes are: drawing both z-fights
    for name in preview.meshes:
        obj = bpy.data.objects.get(name)
        if obj is not None and obj.visible_get():
            obj[_HIDDEN] = True
            obj.hide_set(True)
    _set_draw_handler()
    _redraw()


def hide_compiled_preview(output) -> None:
    _drop((output.id_data.name, output.name))
    output.compiled_preview_error = ''
    _set_draw_handler()
    _redraw()


def preview_toggled(output, context) -> None:
    if not output.show_compiled_preview:
        hide_compiled_preview(output)
        return
    from .build_graph import GraphBuildError, plan_model
    try:
        plan = plan_model(output, encode_textures=False)
    except (GraphBuildError, OSError, RuntimeError, ValueError) as exc:
        output.compiled_preview_error = str(exc)
        return
    show_compiled_preview(output, plan)


@persistent
def _update(scene, depsgraph=None):
    if not _previews:
        return
    depsgraph = depsgraph or bpy.context.evaluated_depsgraph_get()
    changed = False
    for key, preview in list(_previews.items()):
        output = _output(key)
        if output is None:
            _drop(key)
            changed = True
            continue
        try:
            changed |= preview.update(depsgraph)
        except Exception as exc:
            _drop(key)
            output.compiled_preview_error = str(exc)
            changed = True
    # Lighting the SFM shader reads from the scene: the view must redraw though no pose changed
    changed |= any(isinstance(update.id, (bpy.types.Light, bpy.types.World))
                   or (isinstance(update.id, bpy.types.Object) and update.id.type == 'LIGHT')
                   for update in depsgraph.updates)
    if changed:
        _set_draw_handler()
        _redraw()


@persistent
def _clear(*_):
    for key in list(_previews):
        _drop(key)
    _set_draw_handler()


@persistent
def _restore_hidden(*_):
    # A file saved while previewing keeps the meshes hidden; no preview survives loading
    for obj in bpy.data.objects:
        if obj.get(_HIDDEN) is not None:
            _show_source(obj)


_HANDLERS = ((bpy.app.handlers.depsgraph_update_post, _update), (bpy.app.handlers.frame_change_post, _update),
             (bpy.app.handlers.load_pre, _clear), (bpy.app.handlers.load_post, _restore_hidden))


def register_compiled_preview():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    wm = bpy.types.WindowManager
    wm.sourceio_hlmv_material = bpy.props.EnumProperty(
        name='Material', items=_material_enum, update=lambda self, context: _sync_material(self))
    wm.sourceio_hlmv_params = bpy.props.CollectionProperty(type=SourceIOHLMVParam)
    wm.sourceio_hlmv_new_key = bpy.props.StringProperty(name='Parameter', description='New VMT parameter, e.g. $phong')
    wm.sourceio_hlmv_new_value = bpy.props.StringProperty(name='Value')
    wm.sourceio_hlmv_jiggle_bone = bpy.props.EnumProperty(
        name='Jiggle bone', items=_jiggle_enum, update=lambda self, context: _sync_jiggle(self))
    wm.sourceio_hlmv_jiggle_params = bpy.props.CollectionProperty(type=SourceIOHLMVJiggleParam)
    wm.sourceio_hlmv_jiggle_flags = bpy.props.EnumProperty(
        name='Flags', items=[(name, label, '', bit) for name, label, bit in _JIGGLE_FLAGS], options={'ENUM_FLAG'},
        update=lambda self, context: _jiggle_flags_changed(self))
    for handlers, function in _HANDLERS:
        if function not in handlers:
            handlers.append(function)


def unregister_compiled_preview():
    for handlers, function in _HANDLERS:
        if function in handlers:
            handlers.remove(function)
    _clear()
    wm = bpy.types.WindowManager
    for name in ('sourceio_hlmv_material', 'sourceio_hlmv_params', 'sourceio_hlmv_new_key', 'sourceio_hlmv_new_value',
                 'sourceio_hlmv_jiggle_bone', 'sourceio_hlmv_jiggle_params', 'sourceio_hlmv_jiggle_flags'):
        delattr(wm, name)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
