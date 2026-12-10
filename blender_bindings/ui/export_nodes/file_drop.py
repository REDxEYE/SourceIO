"""Create export-graph source nodes from files dropped into the Node Editor."""

from pathlib import Path

import bpy


_IMAGE_EXTENSIONS = frozenset({
    '.bmp', '.dds', '.exr', '.hdr', '.jpeg', '.jpg', '.png', '.tga',
    '.tif', '.tiff', '.vtf', '.webp',
})
_QC_EXTENSIONS = frozenset({'.qc', '.qci'})
_VRD_EXTENSIONS = frozenset({'.vrd'})
_EXTENSIONS = _IMAGE_EXTENSIONS | _QC_EXTENSIONS | _VRD_EXTENSIONS


def _remove_texts(texts):
    for text in texts.values():
        bpy.data.texts.remove(text)


def _select(tree, node):
    node.select = True
    tree.nodes.active = node


class SOURCEIO_OT_DropExportAsset(bpy.types.Operator):
    bl_idname = 'sourceio.drop_export_asset'
    bl_label = 'Add SourceIO File Nodes'
    bl_description = 'Create texture, QC snippet or VRD helper bone nodes from the dropped image, QC, QCI or VRD files'
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(
        description='Dropped file to turn into a node',
        subtype='FILE_PATH', options={'SKIP_SAVE'})
    directory: bpy.props.StringProperty(
        description='Folder of the dropped files',
        subtype='DIR_PATH', options={'SKIP_SAVE', 'HIDDEN'})
    files: bpy.props.CollectionProperty(
        description='Dropped files to turn into nodes',
        type=bpy.types.OperatorFileListElement,
        options={'SKIP_SAVE', 'HIDDEN'})
    location: bpy.props.FloatVectorProperty(
        description='Node editor position where the new nodes are placed',
        size=2, options={'SKIP_SAVE', 'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return (context.area is not None
                and context.area.type == 'NODE_EDITOR'
                and context.area.ui_type == 'sourceio.model_definition'
                and context.space_data.edit_tree is not None)

    def invoke(self, context, event):
        context.space_data.cursor_location_from_region(
            event.mouse_region_x, event.mouse_region_y)
        self.location = context.space_data.cursor_location
        return self.execute(context)

    def _dropped_paths(self):
        if self.files:
            directory = Path(bpy.path.abspath(self.directory))
            paths = [directory / item.name for item in self.files]
        elif self.filepath:
            paths = [Path(bpy.path.abspath(self.filepath))]
        else:
            return []
        return list(dict.fromkeys(paths))

    def _import_vrds(self, tree, output, vrd_paths, location, texts):
        """Add the VRD helper bones; the nodes created, or None after an error (nothing is left behind)."""
        from SourceIO.blender_bindings.source1.export_graph.procedural_graph import import_vrd

        x, y = location
        created = []
        for index, path in enumerate(vrd_paths):
            try:
                created += import_vrd(
                    output, path.read_text(encoding='utf-8', errors='replace'), (x, y - index * 600))
            except (OSError, ValueError, RuntimeError) as exc:
                for node in created:
                    tree.nodes.remove(node)
                _remove_texts(texts)
                self.report({'ERROR'}, f'{path.name}: {exc}')
                return None
        return created

    def execute(self, context):
        paths = self._dropped_paths()
        if not paths:
            self.report({'ERROR'}, 'Drop an image, VTF, QC, QCI, or VRD file')
            return {'CANCELLED'}
        for path in paths:
            if (path.suffix.lower() not in _EXTENSIONS
                    or not path.is_file()):
                self.report({'ERROR'},
                            f'Unsupported or missing SourceIO file: {path}')
                return {'CANCELLED'}

        vrd_paths = [path for path in paths if path.suffix.lower() in _VRD_EXTENSIONS]
        output = None
        if vrd_paths:
            from SourceIO.blender_bindings.source1.export_graph.procedural_graph import vrd_target_output
            output = vrd_target_output(context)
            if output is None:
                self.report({'ERROR'}, 'Select the model output that gets the VRD helper bones')
                return {'CANCELLED'}

        texts = {}
        try:
            for path in paths:
                if path.suffix.lower() in _QC_EXTENSIONS:
                    texts[path] = bpy.data.texts.load(str(path),
                                                      internal=False)
        except (OSError, RuntimeError) as exc:
            _remove_texts(texts)
            self.report({'ERROR'}, f'Could not load QC text: {exc}')
            return {'CANCELLED'}

        tree = context.space_data.edit_tree
        for node in tree.nodes:
            node.select = False
        created = self._import_vrds(tree, output, vrd_paths, self.location, texts)
        if created is None:
            return {'CANCELLED'}
        for node in created:
            _select(tree, node)
        x, y = self.location
        for index, path in enumerate(path for path in paths if path not in vrd_paths):
            if path.suffix.lower() in _QC_EXTENSIONS:
                node = tree.nodes.new('SourceIOPropRawQcNode')
                node.snippet_text = texts[path]
            else:
                node = tree.nodes.new('SourceIOExternalTextureNode')
                node.source_path = str(path)
            node.label = path.name
            node.location = (x + index * 240, y)
            _select(tree, node)
        return {'FINISHED'}


class NODE_FH_SourceIOExportAssets(bpy.types.FileHandler):
    bl_idname = 'NODE_FH_SourceIOExportAssets'
    bl_label = 'SourceIO export graph file drop'
    bl_import_operator = SOURCEIO_OT_DropExportAsset.bl_idname
    bl_file_extensions = ';'.join(sorted(_EXTENSIONS))

    @classmethod
    def poll_drop(cls, context):
        return (context.region is not None
                and context.region.type == 'WINDOW'
                and SOURCEIO_OT_DropExportAsset.poll(context))
