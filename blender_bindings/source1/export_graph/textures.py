"""Texture artifacts of the VTF Output nodes of an export graph."""
from __future__ import annotations

from pathlib import Path, PurePosixPath

import bpy

from SourceIO.blender_bindings.source1.export_graph.export_cache import ExportCache, node_fingerprint
from SourceIO.blender_bindings.source1.export_graph.progress import tick
from SourceIO.blender_bindings.source1.export_graph.resolver import GraphBuildError
from SourceIO.blender_bindings.source1.model_export.material_assets import (
    BinaryArtifact, MaterialRecipe, VTFRecipe, material_asset_path)
from SourceIO.blender_bindings.ui.export_nodes.nodes.material_nodes import (
    VMT_NODE_TYPES, SourceIOExternalTextureNode, SourceIOImageSourceNode, SourceIOVTFOutputNode)


def linked_materials(resolver, nodes) -> tuple[MaterialRecipe, ...]:
    """The distinct recipes of the Material nodes among ``nodes`` (encodes the VTFs they link)."""
    materials = []
    for node in nodes:
        if isinstance(node, VMT_NODE_TYPES):
            materials.append(resolver(node.outputs['Material']))
            tick()
    if any(not isinstance(item, MaterialRecipe) for item in materials):
        raise GraphBuildError('A linked Material node returned an invalid recipe')
    return tuple(dict.fromkeys(materials))


def material_artifacts(materials: tuple[MaterialRecipe, ...], game_root: Path):
    result = {}
    for material in materials:
        sources = [(material.vmt_path, material.vmt_text.encode('utf-8'))]
        sources.extend((texture.path, texture.data)
                       for texture in material.vtf_artifacts)
        for name, data in sources:
            relative = PurePosixPath(name)
            if (not name.startswith('materials/') or relative.is_absolute()
                    or any(part in ('', '.', '..')
                           for part in name.split('/'))):
                raise GraphBuildError(
                    f'Unsafe material asset path: {name!r}')
            destination = game_root.joinpath(*relative.parts)
            old = result.get(destination)
            if old is not None and old != data:
                raise GraphBuildError(
                    f'Conflicting material recipes for {destination}')
            result[destination] = data
    return tuple(result.items())


def _source_image_path(node) -> str:
    """The image file a graph node reads, or ''."""
    if isinstance(node, SourceIOExternalTextureNode):
        return node.source_path
    if isinstance(node, SourceIOImageSourceNode) and node.image is not None:
        return node.image.filepath
    return ''


def protect_source_textures(assets, nodes):
    """Never write a VTF over an image used by this graph."""
    source_files = {Path(bpy.path.abspath(path)).resolve()
                    for path in map(_source_image_path, nodes) if path}
    for destination, _ in assets:
        if (destination.suffix.lower() == '.vtf'
                and destination.resolve() in source_files):
            raise GraphBuildError(f'VTF output would overwrite source '
                                  f'image {destination}; choose a '
                                  'different VTF path')


def _vtf_path(node) -> str:
    try:
        return material_asset_path(node.vtf_name, '.vtf')
    except ValueError as exc:
        raise GraphBuildError(f'{node.name}: {exc}') from exc


def stub_textures(resolver, root_node):
    """Resolve VTF Output nodes to path-only recipes.

    VMTs then render without encoding any texture.
    """
    for node in resolver.upstream(root_node):
        if isinstance(node, SourceIOVTFOutputNode):
            resolver.cache[(node, node.outputs['VTF'])] = VTFRecipe(
                BinaryArtifact(_vtf_path(node), b''))


def cached_textures(resolver, root_node, game_root: Path,
                     cache: ExportCache):
    """Stub VTF Outputs whose fingerprint matches the file on disk.

    Returns (fingerprints of the other outputs, stubbed paths).
    """
    keys, cached = {}, set()
    outputs = []
    counts = {}
    for node in resolver.upstream(root_node):
        if not isinstance(node, SourceIOVTFOutputNode):
            continue
        relative = _vtf_path(node)
        destination = game_root.joinpath(*PurePosixPath(relative).parts)
        outputs.append((node, relative, destination))
        counts[destination] = counts.get(destination, 0) + 1
    for node, relative, destination in outputs:
        if counts[destination] > 1:
            # One cache key cannot represent multiple producers of this file.
            continue
        key = node_fingerprint(node)
        if cache.fresh(destination, key):
            resolver.cache[(node, node.outputs['VTF'])] = VTFRecipe(
                BinaryArtifact(relative, b''))
            cached.add(destination)
        else:
            keys[destination] = key
    return keys, cached
