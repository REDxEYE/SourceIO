"""Sidebar of the compiled viewport preview: the HLMV material and jiggle bone editors."""
import bpy

from . import compiled_preview
from .compiled_preview import hlmv_preview, redraw_views

# Set while the sidebar is being filled from the preview, so the property updates it triggers don't edit it back
_syncing = False
_material_state = {}
_material_error = ''
_material_items = []
# Editor of the loaded jiggle rules: JiggleParams fields, angles in radians, flags as a bitmask
_JIGGLE_FLAGS = (('FLEXIBLE', 'Flexible', 1), ('RIGID', 'Rigid', 2), ('YAW', 'Yaw limit', 4),
                 ('PITCH', 'Pitch limit', 8), ('ANGLE', 'Angle limit', 16), ('LENGTH', 'Length limit', 32),
                 ('BASE', 'Base spring', 64))
_jiggle_items = []
_jiggle_error = ''


def material_enum(self, context):
    global _material_items
    preview = hlmv_preview()
    # Blender needs the item strings kept alive
    _material_items = ([(str(index), state['name'], state['vmt'] or '')
                        for index, state in enumerate(preview.viewer.materials())] if preview else [])
    return _material_items or [('-1', 'No HLMV preview', '')]


def _vmt_value(value) -> str:
    if isinstance(value, (list, tuple)):
        return '[' + ' '.join(f'{item:g}' for item in value) + ']'
    return str(value)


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


def _material_index(wm):
    try:
        return int(wm.sourceio_hlmv_material)
    except (TypeError, ValueError):
        return -1


def sync_material(wm):
    preview = hlmv_preview()
    index = _material_index(wm)
    if preview is None or index < 0:
        _material_state.clear()
        return
    materials = preview.viewer.materials()
    if index >= len(materials):
        wm.sourceio_hlmv_material = '0'
        return
    _show_state(wm, materials[index])


def edit_material(wm, params):
    """Change parameters of the selected HLMV material in place (None removes one); the next frame shows them."""
    global _material_error
    preview = hlmv_preview()
    index = _material_index(wm)
    if preview is None or index < 0:
        return
    try:
        preview.viewer.material(index).update(params)
        _material_error = ''
    except (ValueError, TypeError) as exc:
        _material_error = str(exc)
    sync_material(wm)
    preview.revision += 1
    redraw_views()


def reset_material(wm):
    """Give the selected material back its VMT file; the export graph's version returns on the next sync."""
    preview = hlmv_preview()
    index = _material_index(wm)
    if preview is None or index < 0:
        return
    preview.viewer.set_material(index, None)
    preview.graph_vmts.pop(index, None)
    sync_material(wm)
    preview.revision += 1
    redraw_views()


def _param_changed(item, context):
    if not _syncing:
        edit_material(context.window_manager, {item.key: item.value})


class SourceIOHLMVParam(bpy.types.PropertyGroup):
    """One VMT parameter row of the selected HLMV material"""
    key: bpy.props.StringProperty(description='VMT parameter name, e.g. $phong')
    value: bpy.props.StringProperty(
        description='VMT parameter value; applied to the preview material at once, saved only with Save VMT',
        update=_param_changed)


class SOURCEIO_OT_hlmv_material_edit(bpy.types.Operator):
    """Add, remove or reset VMT parameters of the selected HLMV material"""
    bl_idname = 'sourceio.hlmv_material_edit'
    bl_label = 'Edit HLMV material'
    bl_options = {'INTERNAL'}
    action: bpy.props.EnumProperty(
        description='What to do with the VMT parameters of the selected HLMV material',
        items=(('ADD', 'Add', 'Set the typed parameter on the previewed material'),
               ('REMOVE', 'Remove', 'Remove this parameter from the previewed material'),
               ('RESET', 'Reset', 'Restore the material as loaded from its VMT file')))
    key: bpy.props.StringProperty(description='Name of the VMT parameter to remove')

    def _add(self, wm):
        key = wm.sourceio_hlmv_new_key.strip()
        if not key:
            self.report({'WARNING'}, 'Enter a parameter name')
            return {'CANCELLED'}
        edit_material(wm, {key: wm.sourceio_hlmv_new_value})
        return {'FINISHED'}

    def _remove(self, wm):
        edit_material(wm, {self.key: None})
        return {'FINISHED'}

    def _reset(self, wm):
        reset_material(wm)
        return {'FINISHED'}

    def execute(self, context):
        return {'ADD': self._add, 'REMOVE': self._remove, 'RESET': self._reset}[self.action](context.window_manager)


class SOURCEIO_OT_hlmv_material_save(bpy.types.Operator):
    """Write the selected HLMV material into its VMT file"""
    bl_idname = 'sourceio.hlmv_material_save'
    bl_label = 'Save VMT'
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event, message=f'Overwrite {_material_state.get("vmt")}?')

    def execute(self, context):
        preview = hlmv_preview()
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
    bl_description = 'Preview and edit the VMT parameters of the compiled model\'s materials in the HLMV preview'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'SourceIO'

    @classmethod
    def poll(cls, context):
        return hlmv_preview() is not None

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


def jiggle_enum(self, context):
    global _jiggle_items
    preview = hlmv_preview()
    _jiggle_items = ([(str(bone), preview.session.bone_names[bone], '') for bone in sorted(preview.viewer.jiggles())]
                     if preview else [])
    return _jiggle_items or [('-1', 'No jiggle bones', '')]


def jiggle_bone(wm) -> int:
    try:
        return int(wm.sourceio_hlmv_jiggle_bone)
    except (TypeError, ValueError):
        return -1


def sync_jiggle(wm):
    """Mirror the selected jiggle bone's rule into the sidebar."""
    global _syncing
    preview = hlmv_preview()
    params = preview.viewer.jiggles().get(jiggle_bone(wm)) if preview else None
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
    preview = hlmv_preview()
    bone = jiggle_bone(wm)
    if _syncing or preview is None or bone < 0:
        return
    try:
        preview.viewer.set_jiggle(bone, params)
        _jiggle_error = ''
    except (ValueError, IndexError, RuntimeError) as exc:
        _jiggle_error = str(exc)
        sync_jiggle(wm)
        return
    if params is None:
        sync_jiggle(wm)
    preview.revision += 1
    redraw_views()


def _jiggle_flags_changed(wm):
    """Send the flag toggles; Flexible and Rigid exclude each other, so the one just turned on wins."""
    global _syncing
    if _syncing:
        return
    flags = set(wm.sourceio_hlmv_jiggle_flags)
    if {'FLEXIBLE', 'RIGID'} <= flags:
        preview = hlmv_preview()
        previous = preview.viewer.jiggles()[jiggle_bone(wm)]['flags'] if preview else 0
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
    """One field of the selected jiggle bone's rule"""
    key: bpy.props.StringProperty(description='Name of this jiggle bone rule field')
    value: bpy.props.FloatProperty(
        description='Value of this jiggle bone rule field in the HLMV preview; edits last until the model reloads',
        update=_jiggle_value_changed)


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
    bl_description = 'Tune the $jigglebone rules of the compiled model live in the HLMV preview'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'SourceIO'

    @classmethod
    def poll(cls, context):
        return hlmv_preview() is not None

    def draw(self, context):
        wm = context.window_manager
        layout = self.layout
        output = compiled_preview.hlmv_output()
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


classes = (SourceIOHLMVParam, SOURCEIO_OT_hlmv_material_edit, SOURCEIO_OT_hlmv_material_save,
           SOURCEIO_PT_hlmv_materials, SourceIOHLMVJiggleParam, SOURCEIO_OT_hlmv_jiggle_reset,
           SOURCEIO_PT_hlmv_jiggle)

_WM_PROPS = ('sourceio_hlmv_material', 'sourceio_hlmv_params', 'sourceio_hlmv_new_key', 'sourceio_hlmv_new_value',
             'sourceio_hlmv_jiggle_bone', 'sourceio_hlmv_jiggle_params', 'sourceio_hlmv_jiggle_flags')


def register_sidebar_props():
    """The window manager properties of the sidebar; call after registering ``classes``."""
    wm = bpy.types.WindowManager
    wm.sourceio_hlmv_material = bpy.props.EnumProperty(
        name='Material', description='Material of the HLMV preview whose VMT parameters are shown and edited',
        items=material_enum, update=lambda self, context: sync_material(self))
    wm.sourceio_hlmv_params = bpy.props.CollectionProperty(
        type=SourceIOHLMVParam, description='VMT parameters of the selected HLMV material')
    wm.sourceio_hlmv_new_key = bpy.props.StringProperty(name='Parameter', description='New VMT parameter, e.g. $phong')
    wm.sourceio_hlmv_new_value = bpy.props.StringProperty(
        name='Value', description='Value of the new VMT parameter, e.g. 1 or [0.5 0.5 0.5]')
    wm.sourceio_hlmv_jiggle_bone = bpy.props.EnumProperty(
        name='Jiggle bone', description='Jiggle bone of the compiled model whose rule is shown and edited',
        items=jiggle_enum, update=lambda self, context: sync_jiggle(self))
    wm.sourceio_hlmv_jiggle_params = bpy.props.CollectionProperty(
        type=SourceIOHLMVJiggleParam, description='Fields of the selected jiggle bone rule')
    wm.sourceio_hlmv_jiggle_flags = bpy.props.EnumProperty(
        name='Flags',
        description='Behaviour flags of the jiggle bone rule (is_flexible, is_rigid and the has_*_constraint and '
                    'has_base_spring options); Flexible and Rigid exclude each other',
        items=[(name, label, '', bit) for name, label, bit in _JIGGLE_FLAGS], options={'ENUM_FLAG'},
        update=lambda self, context: _jiggle_flags_changed(self))


def unregister_sidebar_props():
    for name in _WM_PROPS:
        delattr(bpy.types.WindowManager, name)
