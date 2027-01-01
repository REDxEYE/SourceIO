"""Operators and panels of the export graph."""
from __future__ import annotations

from pathlib import Path
from struct import error as StructError

import bpy

from SourceIO.blender_bindings.source1.export_graph.compile import (
    compile_plan, hlmv_flex_warning, preview_text, write_compile_log)
from SourceIO.blender_bindings.source1.export_graph.model import bone_table_text, output_rigs
from SourceIO.blender_bindings.source1.export_graph.plan import (
    flex_shape_names, model_cache, plan_model, root, store_direct_issues)
from SourceIO.blender_bindings.source1.export_graph.progress import export_progress
from SourceIO.blender_bindings.source1.export_graph.resolver import GraphBuildError, GraphResolver, upstream_nodes
from SourceIO.blender_bindings.source1.export_graph.write import export_geometry, export_materials, export_plan, sync_vmt
from SourceIO.blender_bindings.source1.model_export.compiler import CompilationError
from SourceIO.blender_bindings.source1.model_export.prop_qc import parse_bone_table
from SourceIO.blender_bindings.ui.export_nodes.nodes.material_nodes import SourceIOVTFOutputNode, VMT_NODE_TYPES
from SourceIO.blender_bindings.ui.export_nodes.nodes.prop_nodes import (
    SourceIOModelEntryNode, SourceIOPropGeometryNode, SourceIOPropModelNode)
from SourceIO.library.source1.model_package import package_model


# Preview Texts of the plan's assets by file type
_PREVIEW_ASSET_KINDS = {'.vmt': 'VMT', '.py': 'SFM rig', '.vrd': 'VRD'}


class _GraphAction(bpy.types.Operator):
    output_node: bpy.props.StringProperty(description='Name of the Source 1 model output node to run on')
    action = ''

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return bool(space and space.type == 'NODE_EDITOR' and space.edit_tree
                    and space.edit_tree.bl_idname
                    == 'sourceio.model_definition')

    def execute(self, context):
        tree = context.space_data.edit_tree
        output = (tree.nodes.get(self.output_node) if self.output_node
                  else context.active_node)
        if not isinstance(output, SourceIOPropModelNode):
            self.report({'ERROR'}, 'Select a Source 1 model output node')
            return {'CANCELLED'}
        upstream = tuple(upstream_nodes(output))
        materials = sum(isinstance(node, VMT_NODE_TYPES) for node in upstream)
        meshes = sum(isinstance(node, SourceIOPropGeometryNode)
                     for node in upstream)
        total = {'MATERIALS': materials, 'MESHES': meshes,
                 'PREVIEW': materials}.get(self.action,
                                           materials + meshes + 1)
        with export_progress(context.window_manager, total):
            return self._run(output)

    def _run(self, output):
        cache = model_cache(output) if self.action not in {'PREVIEW', 'CHECK'} else None
        try:
            result = self._action(output, cache)
            if result == {'FINISHED'} and self.action in {'MATERIALS', 'EXPORT', 'COMPILE'}:
                output.texture_issues = '\n'.join(
                    node.resize_warning for node in upstream_nodes(output)
                    if isinstance(node, SourceIOVTFOutputNode) and node.resize_warning)
                for warning in output.texture_issues.splitlines():
                    self.report({'WARNING'}, warning)
            return result
        finally:
            if cache is not None:
                try:
                    # Also after a failure: files written so far stay
                    # recorded.
                    cache.save()
                except OSError as exc:
                    self.report({'WARNING'},
                                f'Could not save export cache: {exc}')

    def _cache_note(self, cache):
        if cache is None:
            return ''
        return f' ({cache.written} written, {cache.skipped} unchanged)'

    def _action(self, output, cache):
        try:
            getattr(self, f'_do_{self.action.lower()}')(output, cache)
        except (GraphBuildError, CompilationError, OSError,
                RuntimeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}

    def _plan(self, output, cache):
        """The output's plan; the preview only needs texture paths, never the encoded VTF data."""
        plan = plan_model(output, encode_textures=self.action != 'PREVIEW', cache=cache)
        if plan.compiler_backend == 'DIRECT':
            store_direct_issues(output, plan.direct_issues)
        return plan

    def _do_materials(self, output, cache):
        written = export_materials(output, cache)
        self.report({'INFO'}, f'Material files under '
                              f'{output.game_root}: {len(written)}'
                              f'{self._cache_note(cache)}')

    def _do_meshes(self, output, cache):
        plan = plan_model(output, encode_textures=False)
        export_geometry(plan, cache)
        self.report({'INFO'}, f'Mesh files: {len(plan.geometry)}'
                              f'{self._cache_note(cache)}')

    def _do_check(self, output, cache):
        plan = plan_model(output, encode_textures=False)
        store_direct_issues(output, plan.direct_issues)
        errors = sum(issue.severity == 'ERROR' for issue in plan.direct_issues)
        self.report({'WARNING' if errors else 'INFO'},
                    f'Direct export: {errors} errors, {len(plan.direct_issues) - errors} warnings'
                    if plan.direct_issues else 'Direct export supports everything in this model')

    def _do_preview(self, output, cache):
        plan = self._plan(output, cache)
        text = preview_text(f'SourceIO export preview - {output.name}')
        text.clear()
        text.write(plan.manifest())
        for path, data in plan.assets:
            kind = _PREVIEW_ASSET_KINDS.get(path.suffix.lower())
            if kind is None:
                continue
            base = plan.content_root if kind == 'VRD' else plan.game_root
            asset_text = preview_text(
                f'SourceIO {kind} preview - {output.name} - {path.relative_to(base).as_posix()}')
            asset_text.clear()
            asset_text.write(data.decode('utf-8'))
        self.report({'INFO'}, f'Preview written to Blender text {text.name!r}')

    def _do_export(self, output, cache):
        plan = self._plan(output, cache)
        export_plan(plan, cache)
        self.report({'INFO'}, f'Exported {plan.qc_path}'
                              f'{self._cache_note(cache)}')

    def _do_compile(self, output, cache):
        plan = self._plan(output, cache)
        try:
            output_text = compile_plan(plan, cache)
        except CompilationError as exc:
            write_compile_log(plan.model.model_path, getattr(exc, 'log', None) or str(exc))
            raise
        warning = hlmv_flex_warning(plan.model_file)
        log = write_compile_log(plan.model.model_path,
                                f'{output_text}\n{warning}' if warning else output_text)
        self.report({'INFO'}, f'Compiled {plan.model.model_path}; log in Blender text {log.name!r}')
        if warning:
            self.report({'WARNING'}, warning)
        if output.show_compiled_preview:
            from .compiled_preview import show_compiled_preview
            show_compiled_preview(output, plan)
            if output.compiled_preview_error:
                self.report({'WARNING'}, f'Compiled preview: {output.compiled_preview_error}')


class SourceIO_OP_PreviewExportGraph(_GraphAction):
    bl_idname = 'sourceio.preview_export_graph'
    bl_label = 'Preview Source 1 export'
    bl_description = ('Show the files the export would write (QC, VMTs, rig and VRD files) in Blender texts; '
                      'nothing is written to disk')
    action = 'PREVIEW'


class SourceIO_OP_ExportModelGraph(_GraphAction):
    bl_idname = 'sourceio.export_model_graph'
    bl_label = 'Export Source 1 model assets'
    bl_description = 'Write the QC, DMX/SMD meshes, VMTs and VTFs of the model to disk without compiling it'
    action = 'EXPORT'


class SourceIO_OP_ExportModelMaterials(_GraphAction):
    bl_idname = 'sourceio.export_model_materials'
    bl_label = 'Export materials and textures only'
    bl_description = ('Write the linked VMTs and VTFs; meshes, flexes and '
                      'the QC are not exported')
    action = 'MATERIALS'


class SourceIO_OP_ExportModelMeshes(_GraphAction):
    bl_idname = 'sourceio.export_model_meshes'
    bl_label = 'Export meshes only'
    bl_description = ('Write the DMX/SMD meshes with flexes; materials, '
                      'textures and the QC are not exported')
    action = 'MESHES'


class SourceIO_OP_PackageModel(_GraphAction):
    bl_idname = 'sourceio.package_model'
    bl_label = 'Package'
    bl_description = 'Copy the compiled model, sidecars, materials and textures to a folder'

    output_node: bpy.props.StringProperty(
        description='Name of the Source 1 model output node to package', options={'HIDDEN', 'SKIP_SAVE'})
    filter_folder: bpy.props.BoolProperty(
        description='Show only folders in the file browser', default=True, options={'HIDDEN', 'SKIP_SAVE'})
    directory: bpy.props.StringProperty(
        description='Folder the packaged files are copied to', subtype='DIR_PATH', options={'SKIP_SAVE'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        if not self.poll(context):
            return {'CANCELLED'}
        tree = context.space_data.edit_tree
        output = tree.nodes.get(self.output_node) if self.output_node else context.active_node
        if not isinstance(output, SourceIOPropModelNode):
            self.report({'ERROR'}, 'Select a Source 1 model output node')
            return {'CANCELLED'}
        if not self.directory:
            self.report({'ERROR'}, 'Choose a package destination folder')
            return {'CANCELLED'}
        try:
            game_root = root(output.game_root, 'game root')
            destination = Path(bpy.path.abspath(self.directory))
            count, missing = package_model(game_root, output.model_path, destination)
        except (GraphBuildError, OSError, EOFError, ValueError, StructError) as exc:
            self.report({'ERROR'}, f'Could not package model: {exc}')
            return {'CANCELLED'}
        for path in missing:
            self.report({'WARNING'}, f'Missing package dependency: {path}')
        self.report({'INFO'}, f'Packaged {count} files to {destination}')
        return {'FINISHED'}


class SourceIO_OP_CheckDirectExport(_GraphAction):
    bl_idname = 'sourceio.check_direct_export'
    bl_label = 'Check direct export'
    bl_description = ('List what direct export can\'t build in this model; nothing is written and no texture is '
                      'encoded')
    action = 'CHECK'


class SourceIO_OP_GenerateBoneTable(bpy.types.Operator):
    bl_idname = 'sourceio.generate_bone_table'
    bl_label = 'Generate bone table'
    bl_description = ('Fill the rename table with every bone of the rigs '
                      'used by the connected model outputs; existing renames '
                      'are kept')
    rename_node: bpy.props.StringProperty(description='Name of the bone rename table node to fill')

    @classmethod
    def poll(cls, context):
        return _GraphAction.poll(context)

    def execute(self, context):
        tree = context.space_data.edit_tree
        node = tree.nodes.get(self.rename_node) or context.active_node
        if getattr(node, 'bl_idname', '') != 'SourceIOBoneRenameNode':
            self.report({'ERROR'}, 'Select a bone rename table node')
            return {'CANCELLED'}
        outputs = [output for output in tree.nodes
                   if output.inputs.get('Models') and output.inputs.get('Bone names') and node in upstream_nodes(output)]
        if not outputs:
            self.report({'ERROR'}, 'Connect the table to a model output first')
            return {'CANCELLED'}
        rigs = []
        resolver = GraphResolver()
        for output in outputs:
            rigs.extend(rig for rig in output_rigs(output, resolver) if rig not in rigs)
        if not rigs:
            self.report({'ERROR'},
                        'No armature found on the connected geometry')
            return {'CANCELLED'}
        try:
            existing = (dict(parse_bone_table(node.table.as_string()))
                        if node.table else {})
        except ValueError as exc:
            self.report({'ERROR'}, f'Fix the current table first: {exc}')
            return {'CANCELLED'}
        table, listed = bone_table_text(rigs, existing)
        text = node.table or bpy.data.texts.new(f'{node.name} bones')
        text.clear()
        text.write(table)
        node.table = text
        self.report({'INFO'}, f'Wrote {listed} bones to {text.name!r}')
        return {'FINISHED'}


class SourceIO_OP_SyncVMT(bpy.types.Operator):
    bl_idname = 'sourceio.sync_vmt'
    bl_label = 'Sync VMT to disk'
    bl_description = 'Write this VMT file only (textures are not re-encoded)'
    material_node: bpy.props.StringProperty(description='Name of the VMT node to write')

    @classmethod
    def poll(cls, context):
        return _GraphAction.poll(context)

    def execute(self, context):
        node = (context.space_data.edit_tree.nodes.get(self.material_node)
                or context.active_node)
        if not isinstance(node, VMT_NODE_TYPES):
            self.report({'ERROR'}, 'Select a VMT node')
            return {'CANCELLED'}
        try:
            written = sync_vmt(node)
        except (GraphBuildError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'},
                    'Wrote ' + ', '.join(str(path) for path in written))
        return {'FINISHED'}


class SourceIO_OP_CompileModelGraph(_GraphAction):
    bl_idname = 'sourceio.compile_model_graph'
    bl_label = 'Export and compile Source 1 model'
    bl_description = 'Export the model assets, then compile them into a game-ready model'
    action = 'COMPILE'


class SOURCEIO_UL_FlexControllers(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index):
        row = layout.row(align=True)
        row.prop(item, 'name', text='', emboss=False)
        row.prop(item, 'stereo', text='Stereo', toggle=True)


class SourceIO_OP_EditFlexControllers(bpy.types.Operator):
    bl_idname = 'sourceio.edit_flex_controllers'
    bl_label = 'Edit DMX flex controllers'
    bl_description = 'Add or remove DMX flex controllers of this model entry, one per shape key'
    bl_options = {'REGISTER', 'UNDO'}

    action: bpy.props.EnumProperty(
        description='What to do with the DMX flex controllers of the model entry',
        items=(
            ('ADD', 'Add', 'Add a controller for an unused shape key'),
            ('REMOVE', 'Remove', 'Remove the selected controller'),
            ('POPULATE', 'Populate', 'Add controllers for all unassigned shape keys'),
        ))

    @classmethod
    def poll(cls, context):
        return (_GraphAction.poll(context)
                and isinstance(context.active_node, SourceIOModelEntryNode))

    def execute(self, context):
        entry = context.active_node
        if self.action == 'REMOVE':
            if not entry.flex_controllers:
                return {'CANCELLED'}
            last = len(entry.flex_controllers) - 1
            entry.flex_controllers.remove(
                min(entry.flex_controller_index, last))
            entry.flex_controller_index = max(
                0, min(entry.flex_controller_index, last - 1))
            return {'FINISHED'}
        try:
            geometry = GraphResolver()(entry.inputs['Geometry'])
            if geometry is None:
                raise GraphBuildError(
                    'Connect Geometry to the Model Entry first')
            shapes = flex_shape_names(geometry)
            if not shapes:
                raise GraphBuildError('Linked geometry has no shape keys')
        except (GraphBuildError, ValueError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        used_shapes = {raw for control in entry.flex_controllers
                       for raw in (control.raw_name, control.second_raw_name)
                       if raw}
        names = [name for name in shapes if name not in used_shapes]
        if self.action == 'ADD':
            names = names[:1]
        if not names:
            self.report({'INFO'}, 'Every shape key already has a controller')
            return {'CANCELLED'}
        used_names = {control.name for control in entry.flex_controllers}
        for shape_name in names:
            name = shape_name
            suffix = 1
            while name in used_names:
                name = f'{shape_name}.{suffix:03d}'
                suffix += 1
            control = entry.flex_controllers.add()
            control.name = name
            control.raw_name = shape_name
            used_names.add(name)
        entry.flex_controller_text = None
        entry.flex_controller_index = len(entry.flex_controllers) - 1
        return {'FINISHED'}


class NODE_PT_sourceio_export_graph(bpy.types.Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Group'
    bl_label = 'Source 1 Export'
    bl_description = 'Preview, export, compile or package the selected Source 1 model output'

    @classmethod
    def poll(cls, context):
        return _GraphAction.poll(context)

    def draw(self, context):
        layout = self.layout
        output = context.active_node
        if not isinstance(output, SourceIOPropModelNode):
            layout.label(text='Select a model output node')
            return
        layout.label(text=output.model_path
                     or 'Set a game-relative model path')
        for op in (SourceIO_OP_PreviewExportGraph,
                   SourceIO_OP_ExportModelGraph,
                   SourceIO_OP_ExportModelMeshes,
                   SourceIO_OP_ExportModelMaterials,
                   SourceIO_OP_CompileModelGraph,
                   SourceIO_OP_PackageModel):
            layout.operator(op.bl_idname).output_node = output.name
        layout.operator('sourceio.import_vrd', icon='IMPORT').output_node = output.name


class NODE_PT_sourceio_flex_rules(bpy.types.Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Group'
    bl_label = 'DMX Flex Controllers'
    bl_description = 'Edit the DMX flex controllers of the selected model entry'

    @classmethod
    def poll(cls, context):
        return (_GraphAction.poll(context)
                and isinstance(context.active_node, SourceIOModelEntryNode))

    def draw(self, context):
        entry = context.active_node
        layout = self.layout
        if ('Flex Rules' in entry.inputs
                and entry.inputs['Flex Rules'].is_linked):
            layout.label(text='Flex rule group connected', icon='NODETREE')
            layout.label(text='Use Edit group for controllers and expressions')
            return
        row = layout.row()
        row.template_list('SOURCEIO_UL_FlexControllers', '', entry,
                          'flex_controllers', entry, 'flex_controller_index',
                          rows=4)
        buttons = row.column(align=True)
        edit = SourceIO_OP_EditFlexControllers.bl_idname
        buttons.operator(edit, text='', icon='ADD').action = 'ADD'
        buttons.operator(edit, text='', icon='REMOVE').action = 'REMOVE'
        layout.operator(edit,
                        text='Add shape-key controls').action = 'POPULATE'
        if entry.flex_controllers:
            control = entry.flex_controllers[
                min(entry.flex_controller_index,
                    len(entry.flex_controllers) - 1)]
            box = layout.box()
            box.prop(control, 'name')
            box.prop(control, 'raw_name', text='Shape')
            box.prop(control, 'second_raw_name', text='Second')
            row = box.row(align=True)
            row.prop(control, 'stereo')
            row.prop(control, 'eyelid')
            box.prop(control, 'minimum', text='Min')
            box.prop(control, 'maximum', text='Max')
            box.prop(control, 'wrinkle_scale')
            if control.second_raw_name:
                box.prop(control, 'second_wrinkle_scale')
        else:
            layout.separator()
            layout.label(text='Advanced DMX controller Text')
            layout.prop(entry, 'flex_controller_text')
            if entry.flex_controller_text is None:
                layout.label(text='Automatic controls use shape keys')


classes = (SourceIO_OP_PreviewExportGraph, SourceIO_OP_ExportModelGraph,
           SourceIO_OP_ExportModelMeshes, SourceIO_OP_ExportModelMaterials,
           SourceIO_OP_PackageModel, SourceIO_OP_SyncVMT, SourceIO_OP_GenerateBoneTable,
           SourceIO_OP_CompileModelGraph, SourceIO_OP_CheckDirectExport, SOURCEIO_UL_FlexControllers,
           SourceIO_OP_EditFlexControllers, NODE_PT_sourceio_export_graph,
           NODE_PT_sourceio_flex_rules)
