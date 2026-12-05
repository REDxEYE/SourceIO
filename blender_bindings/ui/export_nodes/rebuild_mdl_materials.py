"""Rebuild VMTs from mounted definitions and the Blender images loaded during import."""
from collections import Counter
from pathlib import PurePosixPath

import bpy

from SourceIO.blender_bindings.source1.model_export.material_assets import material_asset_path
from SourceIO.library.source1.vmt import VMT
from SourceIO.library.utils import kv1
from SourceIO.library.utils.tiny_path import TinyPath
from .nodes.material_nodes import VMT_NODE_TYPES

_VMT_TYPES = {node._shader.casefold(): node.bl_idname for node in VMT_NODE_TYPES if not node._editable_shader}


def _asset_path(value, extension):
    try:
        return material_asset_path(value, extension).removeprefix('materials/')
    except ValueError:
        return None


def _text(tree, name, entries):
    text = bpy.data.texts.new(f'{tree.name}: {name}')
    text.write(kv1.dumps(kv1.KV1Block(entries)))
    return text


def _block(data):
    return kv1.KV1Block([kv1.KV1Entry(key, _block(value) if isinstance(value, dict) else str(value))
                         for key, value in data.items()])


def add_materials(tree, output, mdl, warnings, content_manager=None):
    images = {}
    for image in bpy.data.images:
        path = _asset_path(image.get('full_path', ''), '.vtf')
        if path:
            images.setdefault(path.casefold(), image)
    textures, vmts = {}, {}
    paths = getattr(mdl, '_resolved_material_paths', {})
    directories = []
    for directory in mdl.materials_paths:
        value = directory.replace('\\', '/').strip('/')
        if value and _asset_path(f'{value}/placeholder', '.vmt'):
            directories.append(value.removeprefix('materials/'))

    def texture_socket(path, image):
        key = path.casefold()
        if key not in textures:
            source = tree.nodes.new('SourceIOImageSourceNode')
            source.image = image
            socket = source.outputs[0]
            if image.get('normalmap_converted'):
                invert = tree.nodes.new('SourceIOTextureInvertChannelsNode')
                invert.invert_g = True
                tree.links.new(socket, invert.inputs[0])
                socket = invert.outputs[0]
            vtf = tree.nodes.new('SourceIOVTFOutputNode')
            vtf.vtf_name = path
            vtf.img_format = 'RGBA8888'
            vtf.is_normal = bool(image.get('normalmap_converted'))
            tree.links.new(socket, vtf.inputs[0])
            textures[key] = vtf.outputs[0]
        return textures[key]

    for material in mdl.materials:
        mat = material.bpy_material
        if mat is None:
            continue
        resolved = paths.get(material.name)
        raw_path = resolved.as_posix() if resolved is not None else mat.get('full_path') or material.name
        path = _asset_path(raw_path, '.vmt')
        if path is None:
            warnings.append(f'Material {material.name!r}: unsafe VMT path {raw_path!r}')
            continue
        if mat in vmts:
            continue
        shader, entries = 'VertexLitGeneric', None
        if content_manager is not None and resolved is not None:
            buffer = content_manager.find_file(TinyPath('materials') / path)
            if buffer is not None:
                vmt = VMT(buffer, path, content_manager)
                if vmt.shader != 'FAILED_TO_LOAD':
                    shader, entries = vmt.shader, vmt.data.entries
        if entries is None:
            fallback = mat.get('vmt_parameters')
            if fallback:
                entries = _block(fallback.to_dict()).entries
            else:
                warnings.append(f'Material {material.name!r}: no imported VMT parameters')
                entries = ()
        node = tree.nodes.new(_VMT_TYPES.get(shader.casefold(), 'SourceIOGenericVMTNode'))
        if node._editable_shader:
            node.shader_name = shader
        node.mat, node.vmt_path = mat, path
        node.model = False  # the resolved VMT already says which parameters it uses
        node.label = mat.name
        vmts[mat] = node
        directory = path.rpartition('/')[0]
        if directory:
            directories.append(directory)

        labels = {key: label for _, label, key in node._textures}
        counts = Counter(entry.key for entry in entries)
        raw, proxies = [], []
        for entry in entries:
            key, value = entry.key, entry.value
            if key == 'proxies' and isinstance(value, kv1.KV1Block):
                proxies.extend(value.entries)
                continue
            texture_path = _asset_path(value, '.vtf') if key.startswith('$') and isinstance(value, str) else None
            image = images.get(texture_path.casefold()) if texture_path else None
            if image is not None and counts[key] == 1:
                if image.source in {'SEQUENCE', 'MOVIE', 'TILED'} or image.get('ssbump_converted'):
                    warnings.append(f'{path}: kept {key} reference; Blender image is animated, tiled, or converted SSBump')
                elif all(image.size):
                    socket = node.inputs[labels[key]] if key in labels else node.inputs.new('SourceIOTextureVtfSocket', key)
                    tree.links.new(texture_socket(texture_path, image), socket)
                    continue
            raw.append(entry)
        if raw:
            node.raw_parameters = _text(tree, path, raw)
        if proxies:
            node.proxy_parameters = _text(tree, f'{path} Proxies', proxies)

    output.material_dirs = '\n'.join(dict.fromkeys(directories))
    for node in reversed(tuple(vmts.values())):
        tree.links.new(node.outputs['Material'], output.inputs['Materials'])
    if len(mdl.skin_groups) > 1:
        # MDL skin tables include slots that never vary. Keep only columns for which QC actually needs a replacement.
        columns = tuple(zip(*mdl.skin_groups))
        variants = [column for column in columns if any(mat != column[0] for mat in column[1:])]
        rows = [[vmts.get(material.bpy_material) for material in family]
                for family in zip(*(variants or columns[:1]))]
        if any(node is None for row in rows for node in row):
            warnings.append('Skin families reference a missing Blender material')
            return
        for index, nodes in reversed(tuple(enumerate(rows))):
            family_node = tree.nodes.new('SourceIOPropSkinFamilyNode')
            family_node.label = f'Skin {index}' if index else 'Skin 0 (default)'
            if len(set(nodes)) == len(nodes):
                for node in reversed(nodes):
                    tree.links.new(node.outputs['Material'], family_node.inputs['Materials'])
            else:
                # Repeated materials in a row cannot share one multi-input link.
                names = '\n'.join(PurePosixPath(node.vmt_path).stem for node in nodes)
                family_node.material_names_text = bpy.data.texts.new(f'{tree.name} - {family_node.label}')
                family_node.material_names_text.write(names)
            tree.links.new(family_node.outputs[0], output.inputs['Skin families'])
