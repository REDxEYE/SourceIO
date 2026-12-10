"""Viewport preview of the compiled MDL rendered by HLMV: posed by the Blender rig, flexed by the controller sliders.

pylib.studiomdl.OffscreenViewer renders the compiled model offscreen; this module feeds it the view, pose,
controller values, light and material edits from the scene (main thread, depsgraph and frame handlers) and
composites its color and depth into every 3D view.
"""
from __future__ import annotations

import re
import time
from math import cos, radians
from pathlib import Path

import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

from ...source1.model_export.compiler import builtin_studiomdl
from ...source1.model_export.geometry_rig import resolve_geometry_rig
from ...source1.model_export.procedural_bones import jiggle_rule_values
from .nodes.base_node import tag_redraw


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


def _shader_dir(plan) -> Path:
    """SFM's own shaders next to the mod folder of an SFM game root (game/<mod> -> game/platform)."""
    shaders = Path(plan.game_root).parent / 'platform' / 'shaders' / 'fxc'
    if not (shaders / 'vertexlit_and_unlit_generic_vs30.vcs').is_file():
        raise RuntimeError(f'The preview renders with SFM\'s shaders, which it needs in {shaders}')
    return shaders


def _viewer(plan, session, gpu_drawn):
    """The renderer of the plan's compiled model: HLMV offscreen, or (experimental) Blender's GPU."""
    studiomdl = builtin_studiomdl()
    shaders = _shader_dir(plan)
    if gpu_drawn:
        if not hasattr(studiomdl, 'load_material_shader'):
            raise RuntimeError("This SourceIO build's studiomdl has no Blender GPU material shaders")
        from .gpu_preview import GpuViewer
        return GpuViewer(session, plan.game_root, shaders)
    if not hasattr(studiomdl, 'OffscreenViewer'):
        raise RuntimeError("This SourceIO build's studiomdl has no HLMV renderer")
    viewer = studiomdl.OffscreenViewer(shader_dir=str(shaders))
    viewer.load_model(str(plan.model_file))
    return viewer


class _Preview:
    def __init__(self, tree: str, node: str, plan, session, gpu_drawn=False):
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
        self.gpu_drawn = gpu_drawn
        self.viewer = _viewer(plan, session, gpu_drawn)
        self.frames = {}
        self.revision = 0
        self.graph_vmts = {}  # material index -> (VMT text, VMT node signature) from the export graph sent to HLMV
        self.textures = {}  # texture name -> ((signature, srgb), Texture) made in memory (live_textures)
        self.baseline = {}  # texture name -> signature the compiled VTF matches (live_textures.texture_baseline)
        self.graph_jiggles = {}  # bone index -> jiggle fields from the export graph sent to HLMV
        self.graph_eyes = {}  # compiled eyeball index -> set_eyeball arguments sent from the export graph
        self.graph_deflection = None  # max eye deflection cosine from the export graph
        self.up_axis = plan.up_axis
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
            if preview.gpu_drawn:
                _draw_gpu(preview, region)
            else:
                _draw_hlmv(preview, region)
            _draw_bones(preview)
    finally:
        gpu.state.blend_set('NONE')
        gpu.state.face_culling_set('NONE')
        gpu.state.depth_mask_set(False)
        gpu.state.depth_test_set('NONE')


def _bone_hidden(pose_bone):
    bone = pose_bone.bone
    return pose_bone.hide or bone.hide or bool(
        bone.collections and not any(item.is_visible for item in bone.collections))


def _bone_color(pose_bone, active, theme):
    if pose_bone.bone == active:
        return tuple(theme.bone_pose_active)
    return tuple(theme.bone_pose) if pose_bone.select else (0.8, 0.8, 0.8)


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
        if _bone_hidden(pose_bone):
            continue
        groups.setdefault(_bone_color(pose_bone, active, theme), []).extend(
            (rig.matrix_world @ pose_bone.head, rig.matrix_world @ pose_bone.tail))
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
            direction = inverse[:3, :3] @ -np.array(obj.matrix_world.col[2][:3])  # model scale stretches it
            light = ('directional', tuple(direction / np.linalg.norm(direction)), tuple(color), 0.0)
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


def _draw_gpu(preview, region_3d):
    """Draw the compiled model with Blender's GPU and SFM's shaders, depth-tested against the scene."""
    lights, ambient = hlmv_lights(preview.matrix, preview.scale)
    preview.viewer.draw(region_3d, preview.matrix, lights, ambient)


def hlmv_preview():
    """The first preview, which the sidebar edits."""
    return next(iter(_previews.values()), None)


def hlmv_output():
    """The output node of the first preview."""
    return preview_output(next(iter(_previews)))


def _jiggle_fields(recipe) -> dict:
    """HLMV's JiggleParams fields (camelCase, angles in radians) studiomdl would compile a jiggle recipe to."""
    return {re.sub(r'_(\w)', lambda match: match.group(1).upper(), key): float(value) if key != 'flags' else value
            for key, value in jiggle_rule_values(recipe).items()}


def _sync_materials(preview, vmts):
    """Update the HLMV materials (matched by VMT filename) whose graph VMT changed, with the textures the compiled
    files don't match made in memory. Returns whether one changed and the first error."""
    from SourceIO.blender_bindings.source1.export_graph.live_textures import live_textures, material_changes, node_signature
    from SourceIO.blender_bindings.source1.export_graph.resolver import GraphBuildError, link_index
    from . import compiled_preview_ui
    error, changed, links = '', False, None
    for index, state in enumerate(preview.viewer.materials()):
        stem = state['name'].replace('\\', '/').rsplit('/', 1)[-1].casefold()
        if stem not in vmts:
            continue
        node, text = vmts[stem]
        links = links if links is not None else link_index(node.id_data)
        sent = (text, node_signature(node, links))  # the node's signature covers its textures' nodes
        if sent == preview.graph_vmts.get(index):
            continue
        studiomdl = builtin_studiomdl()
        material = preview.viewer.material(index)
        try:
            wanted = studiomdl.Material.from_vmt(text, name=state['name'], path=state['vmt'] or None)
            material.update(material_changes(
                material, wanted, live_textures(node, wanted, studiomdl, preview.textures, preview.baseline)))
        except (GraphBuildError, ValueError, TypeError, RuntimeError) as exc:
            error = error or f'Graph sync: material {stem}: {exc}'
            continue
        preview.graph_vmts[index] = sent
        changed = True
    if changed:
        compiled_preview_ui.sync_material(bpy.context.window_manager)
    return changed, error


def _sync_jiggles(preview, jiggles):
    """Send the graph's jiggle bone rules (matched by bone) that differ to HLMV. Returns whether one changed and the
    first error."""
    from . import compiled_preview_ui
    wm = bpy.context.window_manager
    error, changed = '', False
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
        if bone == compiled_preview_ui.jiggle_bone(wm):
            compiled_preview_ui.sync_jiggle(wm)
    return changed, error


def _sync_eyes(preview, eyeballs, deflection):
    """Send the graph's eyeballs (in $model order, as studiomdl stores them) and max eye deflection that differ to the
    viewer. Returns whether one changed and the first error."""
    from SourceIO.blender_bindings.source1.model_export.prop_qc import eyeball_origin
    error, changed, scale = '', False, preview.scale
    compiled = len(preview.session.eyes())
    if len(eyeballs) != compiled:
        error = f'Graph sync: {len(eyeballs)} eyeballs in the graph, {compiled} compiled: recompile'
    for index, recipe in enumerate(eyeballs[:compiled]):
        if recipe.bone not in preview.blender_bones:
            error = error or f'Graph sync: eyeball {recipe.name!r}: bone {recipe.bone!r} needs a recompile'
            continue
        args = (index, preview.blender_bones.index(recipe.bone), eyeball_origin(recipe.position, scale, preview.up_axis),
                recipe.diameter * scale, recipe.z_angle, recipe.iris_width * scale)
        if args == preview.graph_eyes.get(index):
            continue
        try:
            preview.viewer.set_eyeball(*args)
        except (ValueError, IndexError, RuntimeError) as exc:
            error = error or f'Graph sync: eyeball {recipe.name!r}: {exc}'
            continue
        preview.graph_eyes[index] = args
        changed = True
    if deflection != preview.graph_deflection:
        preview.viewer.set_max_eye_deflection(deflection)
        preview.graph_deflection = deflection
        changed = True
    return changed, error


def sync_graph(preview, output) -> bool:
    """Bring the HLMV preview's materials (matched by VMT filename) in step with the export graph's VMTs, changing
    only the parameters that differ, with the textures the compiled files don't match made in memory; its jiggle
    bones (matched by bone); and its eyeballs (in $model order) and max eye deflection. No recompile; True when
    something changed. Graph errors go to the output node."""
    from SourceIO.blender_bindings.source1.export_graph.plan import graph_eyeballs, graph_jiggles, graph_vmt_nodes
    from SourceIO.blender_bindings.source1.export_graph.resolver import GraphBuildError
    error, eyeballs = '', ()
    try:
        vmts, jiggles, eyeballs = graph_vmt_nodes(output), graph_jiggles(output), graph_eyeballs(output)
    except GraphBuildError as exc:
        vmts, jiggles, error = {}, (), f'Graph sync: {exc}'
    materials_changed, material_error = _sync_materials(preview, vmts)
    jiggles_changed, jiggle_error = _sync_jiggles(preview, jiggles)
    # studiomdl stores $maxeyedeflection's cosine, 0 without one (the engine's 30 degrees)
    deflection = cos(radians(output.max_eye_deflection)) if output.use_max_eye_deflection else 0.0
    eyes_changed, eye_error = _sync_eyes(preview, eyeballs, deflection) if eyeballs else (False, '')
    error = error or material_error or jiggle_error or eye_error
    changed = materials_changed or jiggles_changed or eyes_changed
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
        output = preview_output(key)
        if output is not None:
            changed |= sync_graph(preview, output)
    if changed:
        redraw_views()
    return _GRAPH_POLL if hlmv_preview() is not None else None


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
    redraw_views()


def jiggle_toggled(output, context):
    preview = _previews.get((output.id_data.name, output.name))
    if preview is not None:
        set_jiggle(preview, output.compiled_preview_jiggle)


def set_eye_look(preview, enabled: bool):
    """Aim the preview's eyes at the view camera, or (off) as the model sets them."""
    preview.viewer.set_eye_look(enabled)
    preview.revision += 1
    redraw_views()


def eye_look_toggled(output, context):
    preview = _previews.get((output.id_data.name, output.name))
    if preview is not None:
        set_eye_look(preview, output.compiled_preview_eye_look)


def set_ambient_occlusion(preview, enabled: bool):
    """SFM's screen-space ambient occlusion on the preview, with its default radius, strength and bias."""
    preview.viewer.set_ambient_occlusion(enabled)
    preview.revision += 1
    redraw_views()


def ambient_occlusion_toggled(output, context):
    preview = _previews.get((output.id_data.name, output.name))
    if preview is not None:
        set_ambient_occlusion(preview, output.compiled_preview_ambient_occlusion)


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
    redraw_views()
    return _JIGGLE_STEP


def redraw_views():
    tag_redraw('VIEW_3D')


def preview_output(key):
    """The output node of a preview key, while its preview is on."""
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
    if preview.gpu_drawn:
        preview.viewer.free()
    if preview.gpu_drawn and not any(other.gpu_drawn for other in _previews.values()):
        from .gpu_preview import release
        release()  # GPU objects left to interpreter exit outlive Blender's GPU context


def _load_preview(plan, key, gpu_drawn=False):
    """The loaded and posed preview of the plan's compiled model."""
    studiomdl = builtin_studiomdl()
    if not hasattr(studiomdl, 'CompiledPreview'):
        raise RuntimeError("This SourceIO build's studiomdl has no compiled preview")
    if not plan.model_file.is_file():
        raise RuntimeError(f'Compile the model first: {plan.model_file} does not exist')
    preview = _Preview(*key, plan, studiomdl.CompiledPreview(str(plan.model_file)), gpu_drawn)
    preview.update(bpy.context.evaluated_depsgraph_get())
    return preview


def show_compiled_preview(output, plan) -> None:
    """(Re)load the compiled model of plan for the output node with its chosen renderer; errors go to the node."""
    from SourceIO.blender_bindings.source1.export_graph.live_textures import texture_baseline
    from . import compiled_preview_ui
    key = (output.id_data.name, output.name)
    _drop(key)
    try:
        preview = _load_preview(plan, key, output.compiled_preview_mode == 'GPU')
    except Exception as exc:
        output.compiled_preview_error = str(exc)
        _set_draw_handler()
        redraw_views()
        return
    output.compiled_preview_error = ''
    _previews[key] = preview
    preview.baseline = texture_baseline(output)
    sync_graph(preview, output)
    wm = bpy.context.window_manager
    compiled_preview_ui.sync_material(wm)
    if not bpy.app.timers.is_registered(poll_graph):
        bpy.app.timers.register(poll_graph, first_interval=_GRAPH_POLL, persistent=True)
    if output.compiled_preview_jiggle:
        set_jiggle(preview, True)
    if output.compiled_preview_eye_look:
        set_eye_look(preview, True)
    if output.compiled_preview_ambient_occlusion:
        set_ambient_occlusion(preview, True)
    compiled_preview_ui.sync_jiggle(wm)
    # The compiled mesh sits exactly where the Blender meshes are: drawing both z-fights
    for name in preview.meshes:
        obj = bpy.data.objects.get(name)
        if obj is not None and obj.visible_get():
            obj[_HIDDEN] = True
            obj.hide_set(True)
    _set_draw_handler()
    redraw_views()


def hide_compiled_preview(output) -> None:
    _drop((output.id_data.name, output.name))
    output.compiled_preview_error = ''
    _set_draw_handler()
    redraw_views()


def preview_toggled(output, context) -> None:
    if not output.show_compiled_preview:
        hide_compiled_preview(output)
        return
    from SourceIO.blender_bindings.source1.export_graph.plan import plan_model
    from SourceIO.blender_bindings.source1.export_graph.resolver import GraphBuildError
    try:
        plan = plan_model(output, encode_textures=False)
    except (GraphBuildError, OSError, RuntimeError, ValueError) as exc:
        output.compiled_preview_error = str(exc)
        return
    show_compiled_preview(output, plan)


def _light_changed(update):
    return (isinstance(update.id, (bpy.types.Light, bpy.types.World))
            or (isinstance(update.id, bpy.types.Object) and update.id.type == 'LIGHT'))


@persistent
def _update(scene, depsgraph=None):
    if not _previews:
        return
    depsgraph = depsgraph or bpy.context.evaluated_depsgraph_get()
    changed = False
    for key, preview in list(_previews.items()):
        output = preview_output(key)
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
    changed |= any(_light_changed(update) for update in depsgraph.updates)
    if changed:
        _set_draw_handler()
        redraw_views()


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
    for handlers, function in _HANDLERS:
        if function not in handlers:
            handlers.append(function)


def unregister_compiled_preview():
    for handlers, function in _HANDLERS:
        if function in handlers:
            handlers.remove(function)
    _clear()
