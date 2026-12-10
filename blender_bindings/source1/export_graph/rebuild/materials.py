"""Rebuild VMTs from mounted definitions and the Blender images loaded during import."""

import re
from collections import Counter
from pathlib import PurePosixPath

import bpy

from SourceIO.blender_bindings.source1.model_export.material_assets import material_asset_path
from SourceIO.blender_bindings.ui.export_nodes.nodes.material_nodes import VMT_NODE_TYPES
from SourceIO.library.source1.vmt import VMT
from SourceIO.blender_bindings.source1.export_graph.resolver import GraphBuildError, GraphResolver
from SourceIO.blender_bindings.source1.export_graph.textures import stub_textures
from SourceIO.library.utils import kv1
from SourceIO.library.utils.tiny_path import TinyPath


_VMT_TYPES = {node.vmt_shader.casefold(): node.bl_idname for node in VMT_NODE_TYPES if not node.shader_editable}
_UNSUPPORTED_IMAGE_SOURCES = {'SEQUENCE', 'MOVIE', 'TILED'}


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


def _loaded_images():
    """Blender images that came from a VTF, by lowercase materials-relative path."""
    images = {}
    for image in bpy.data.images:
        path = _asset_path(image.get('full_path', ''), '.vtf')
        if path:
            images.setdefault(path.casefold(), image)
    return images


def _mdl_directories(mdl):
    directories = []
    for directory in mdl.materials_paths:
        value = directory.replace('\\', '/').strip('/')
        if value and _asset_path(f'{value}/placeholder', '.vmt'):
            directories.append(value.removeprefix('materials/'))
    return directories


class _TextureNodes:
    """Image -> VTF Output chains, one per VTF path."""

    def __init__(self, tree):
        self.tree = tree
        self.outputs = {}

    def socket(self, path, image):
        key = path.casefold()
        if key not in self.outputs:
            tree = self.tree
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
            self.outputs[key] = vtf.outputs[0]
        return self.outputs[key]


def _vmt_path(mdl_paths, material, warnings):
    """(resolved path, VMT path under materials) of an MDL material, or None with a warning when unsafe."""
    resolved = mdl_paths.get(material.name)
    raw_path = resolved.as_posix() if resolved is not None else material.bpy_material.get('full_path') or material.name
    path = _asset_path(raw_path, '.vmt')
    if path is None:
        warnings.append(f'Material {material.name!r}: unsafe VMT path {raw_path!r}')
        return None
    return resolved, path


def _vmt_definition(material, resolved, path, content_manager, warnings):
    """(shader, KV entries) from the mounted VMT, else the parameters stored on the Blender material."""
    if content_manager is not None and resolved is not None:
        buffer = content_manager.find_file(TinyPath('materials') / path)
        if buffer is not None:
            vmt = VMT(buffer, path, content_manager)
            if vmt.shader != 'FAILED_TO_LOAD':
                return vmt.shader, vmt.data.entries
    fallback = material.bpy_material.get('vmt_parameters')
    if fallback:
        return 'VertexLitGeneric', _block(fallback.to_dict()).entries
    warnings.append(f'Material {material.name!r}: no imported VMT parameters')
    return 'VertexLitGeneric', ()


def _new_vmt_node(tree, mat, shader, path):
    node = tree.nodes.new(_VMT_TYPES.get(shader.casefold(), 'SourceIOGenericVMTNode'))
    if node.shader_editable:
        node.shader_name = shader
    node.mat, node.vmt_path = mat, path
    node.model = False  # the resolved VMT already says which parameters it uses
    node.label = mat.name
    return node


# VMT keys of the parameters every VMT node renders itself (material_assets.render_material); the shader-specific
# ones come from each node's vmt_params rows.
_BASE_PARAMETERS = {'$model': 'model', '$translucent': 'translucent', '$alphatest': 'alphatest',
                    '$alphatestreference': 'alphatest_reference', '$nocull': 'nocull', '$selfillum': 'selfillum',
                    '$phong': 'phong', '$phongboost': 'phong_boost', '$phongexponent': 'phong_exponent',
                    '$envmap': 'envmap', '$color2': 'color'}
_NUMBER = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')


def _decode(rna, value: str):
    """A VMT value as node property ``rna`` holds it; ValueError when it doesn't fit."""
    if rna.type == 'STRING':
        return value
    numbers = [float(number) for number in _NUMBER.findall(value)]
    if value.strip().startswith('{'):  # {r g b}: 0-255 colours
        numbers = [number / 255 for number in numbers]
    length = getattr(rna, 'array_length', 0)
    if length:
        numbers *= length if len(numbers) == 1 else 1
        if len(numbers) != length:
            raise ValueError(value)
        return tuple(numbers)
    if len(numbers) != 1:
        raise ValueError(value)
    if rna.type == 'ENUM':  # numbered items, e.g. $detailblendmode
        if numbers[0] != int(numbers[0]) or str(int(numbers[0])) not in rna.enum_items:
            raise ValueError(value)
        return str(int(numbers[0]))
    return numbers[0] != 0 if rna.type == 'BOOLEAN' else int(numbers[0]) if rna.type == 'INT' else numbers[0]


def _emitted_keys(node) -> set[str] | None:
    """Lower-case keys the node's own properties render into its VMT (textures stubbed), None when they can't
    render (a combination the node rejects)."""
    resolver = GraphResolver()
    stub_textures(resolver, node)
    raw, node.raw_parameters = node.raw_parameters, None
    try:
        _, block = kv1.loads(resolver(node.outputs['Material']).vmt_text).top()
    except (ValueError, GraphBuildError):
        return None
    finally:
        node.raw_parameters = raw
    return {entry.key.casefold() for entry in block.entries}


# Properties a node writes only while a checkbox without a VMT key of its own is on
_ENABLED_BY = {'phong_fresnel_ranges': 'phong_fresnel_enabled'}


def _typed_entries(node, entries):
    """Set the node properties the imported parameters map to, so the node shows them; returns the entries left as
    raw KV text: unknown keys, conditional or repeated ones, values a property can't hold exactly, and the ones the
    node wouldn't render from its properties (e.g. $rimlightboost without $rimlight)."""
    keys = dict(_BASE_PARAMETERS)
    keys.update((row.key, row.prop) for row in node.vmt_params if hasattr(row, 'prop'))
    counts = Counter(entry.key.casefold() for entry in entries)
    typed = {}
    for entry in entries:
        prop = keys.get(entry.key.casefold())
        if prop is None or entry.condition or counts[entry.key.casefold()] > 1 or not isinstance(entry.value, str):
            continue
        rna = node.bl_rna.properties[prop]
        try:
            value = _decode(rna, entry.value)
            setattr(node, prop, value)
        except (ValueError, TypeError, OverflowError):
            continue
        held = getattr(node, prop)
        held = tuple(held) if getattr(rna, 'array_length', 0) else held
        if isinstance(value, float) or isinstance(value, tuple) and value and isinstance(value[0], float):
            exact = all(abs(a - b) <= 1e-6 * max(1.0, abs(b)) for a, b in zip(
                held if isinstance(held, tuple) else (held,), value if isinstance(value, tuple) else (value,)))
        else:
            exact = held == value
        if exact:
            typed[entry.key.casefold()] = (entry, prop)
            if prop in _ENABLED_BY:
                setattr(node, _ENABLED_BY[prop], True)
        else:  # clamped by the property's range: keep the VMT's value as written
            rna_default = rna.default_array if getattr(rna, 'array_length', 0) else rna.default
            setattr(node, prop, rna_default)
    emitted = _emitted_keys(node)
    kept = []
    for key, (entry, prop) in typed.items():
        if emitted is None or key not in emitted:
            for name in (prop, _ENABLED_BY.get(prop)):
                if name is not None:
                    rna = node.bl_rna.properties[name]
                    setattr(node, name, rna.default_array if getattr(rna, 'array_length', 0) else rna.default)
            kept.append(entry)
    moved = {id(entry) for entry, _ in typed.values()} - {id(entry) for entry in kept}
    return [entry for entry in entries if id(entry) not in moved]


def _wire_entries(tree, node, entries, path, images, textures, warnings):
    """Link entries that name a loaded image to texture inputs; the rest become raw and proxy KV text."""
    labels = {key: label for _, label, key in node.texture_slots}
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
            if image.source in _UNSUPPORTED_IMAGE_SOURCES or image.get('ssbump_converted'):
                warnings.append(f'{path}: kept {key} reference; Blender image is animated, tiled, or converted SSBump')
            elif all(image.size):
                socket = node.inputs[labels[key]] if key in labels else node.inputs.new('SourceIOTextureVtfSocket', key)
                tree.links.new(textures.socket(texture_path, image), socket)
                continue
        raw.append(entry)
    raw = _typed_entries(node, raw)
    if raw:
        node.raw_parameters = _text(tree, path, raw)
    if proxies:
        node.proxy_parameters = _text(tree, f'{path} Proxies', proxies)


def _add_skin_families(tree, output, mdl, vmts, warnings):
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


def add_materials(tree, output, mdl, warnings, content_manager=None):
    images = _loaded_images()
    textures = _TextureNodes(tree)
    mdl_paths = getattr(mdl, '_resolved_material_paths', {})
    directories = _mdl_directories(mdl)
    vmts = {}
    for material in mdl.materials:
        mat = material.bpy_material
        if mat is None:
            continue
        located = _vmt_path(mdl_paths, material, warnings)
        if located is None or mat in vmts:
            continue
        resolved, path = located
        shader, entries = _vmt_definition(material, resolved, path, content_manager, warnings)
        node = vmts[mat] = _new_vmt_node(tree, mat, shader, path)
        directory = path.rpartition('/')[0]
        if directory:
            directories.append(directory)
        _wire_entries(tree, node, entries, path, images, textures, warnings)

    output.material_dirs = '\n'.join(dict.fromkeys(directories))
    for node in reversed(tuple(vmts.values())):
        tree.links.new(node.outputs['Material'], output.inputs['Materials'])
    if len(mdl.skin_groups) > 1:
        _add_skin_families(tree, output, mdl, vmts, warnings)
