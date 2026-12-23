"""Textures of the export graph made in memory for an HLMV viewer, so material edits show without a compile.

Only the textures that differ from the compiled files are made: the ones whose export cache fingerprint no longer
matches the VTF on disk (or, without a cache entry, whose VTF is missing or older than the files it's made from),
checked when the preview starts, and the ones whose nodes changed since.
"""
from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from SourceIO.blender_bindings.source1.export_graph.export_cache import node_fingerprint, ramp_marker
from SourceIO.blender_bindings.source1.export_graph.plan import model_cache, root
from SourceIO.blender_bindings.source1.export_graph.resolver import GraphBuildError, GraphResolver, upstream_nodes
from SourceIO.blender_bindings.source1.model_export.material_assets import ClampedTexture, material_asset_path


VTF_OUTPUT = 'SourceIOVTFOutputNode'


#: Texture parameters HLMV samples with sRGB decoding (hlmv/vmt/sfm_generic_material.h,
#: hlmv/mdl/sfm_preview_material.cpp); $detail only in the blend modes that colour.
SRGB_PARAMETERS = frozenset(('$basetexture', '$basetexture2', '$iris', '$ambientoccltexture'))


SRGB_DETAIL_MODES = (2, 3, 4)


def _value(value):
    """A property value as something hashable that changes when what it shows does."""
    if isinstance(value, bpy.types.Image):  # Image.size would load the pixels from disk (~0.2 s for 4K)
        return 'image', value.name, value.source, value.filepath, value.generated_width, value.generated_height, \
            value.is_dirty
    if isinstance(value, bpy.types.Texture) and getattr(value, 'color_ramp', None) is not None:
        return ramp_marker(value)
    if isinstance(value, bpy.types.ID):
        return value.name
    if isinstance(value, (tuple, list)):
        return tuple(_value(item) for item in value)
    if hasattr(value, '__len__') and not isinstance(value, str):
        return tuple(value)
    return value


def node_signature(node, links=None) -> tuple:
    """A node and everything upstream of it: changes when what it makes would. ``links``: a ``resolver.link_index``
    of its tree, so a walk doesn't scan the tree's links per socket."""
    parts = [node.bl_idname]
    for prop in node.bl_rna.properties:
        if prop.is_runtime:  # the node class's own settings, not Blender's (location, name...)
            parts.append((prop.identifier, _value(getattr(node, prop.identifier))))
    for socket in node.inputs:
        if socket.is_linked:
            link = links[socket.as_pointer()][0] if links is not None else socket.links[0]
            parts.append((socket.identifier, link.from_socket.identifier, node_signature(link.from_node, links)))
        elif hasattr(socket, 'default_value'):
            parts.append((socket.identifier, _value(socket.default_value)))
    return tuple(parts)


def vtf_key(node) -> str:
    """A VTF Output node's texture name as VMTs give it: no .vtf, forward slashes."""
    name = node.vtf_name.replace('\\', '/')
    return name[:-4] if name.casefold().endswith('.vtf') else name


def _outdated(vtf, game_root: Path) -> bool:
    """Whether VTF Output vtf's compiled file is missing or older than the files it's made from (an edited image
    counts as newer). Made by nodes alone, there's no file to compare with: outdated, and cheap to make."""
    try:
        compiled = (game_root / 'materials' / (vtf_key(vtf) + '.vtf')).stat().st_mtime
    except OSError:
        return True
    sources = []
    for node in upstream_nodes(vtf):
        image = getattr(node, 'image', None)
        if isinstance(image, bpy.types.Image):
            if image.is_dirty:
                return True
            if image.packed_file is None and image.source == 'FILE':
                sources.append(bpy.path.abspath(image.filepath, library=image.library))
        elif getattr(node, 'source_path', ''):
            sources.append(bpy.path.abspath(node.source_path))
    if not sources:
        return True
    for source in sources:
        try:
            if Path(source).stat().st_mtime > compiled:
                return True
        except OSError:  # a missing source: the compile had it, so the VTF stands
            pass
    return False


def _cache_destination(vtf, cache_root: Path) -> Path | None:
    """The path the export records VTF Output node vtf's file under (textures.cached_textures)."""
    try:
        return cache_root.joinpath(*material_asset_path(vtf.vtf_name, '.vtf').split('/'))
    except ValueError:
        return None


def texture_baseline(output) -> dict[str, tuple | None]:
    """{texture name: signature} of the VTF Output nodes in output's tree as the compiled files have them; None for
    the ones the files don't match. The export cache's fingerprint decides when it has the file; else
    :func:`_outdated`. Look once, when the preview starts."""
    game_root = Path(bpy.path.abspath(output.game_root))
    try:
        cache, cache_root = model_cache(output), root(output.game_root, 'game root')
    except GraphBuildError:
        cache = cache_root = None
    baseline = {}
    for node in output.id_data.nodes:
        if node.bl_idname != VTF_OUTPUT:
            continue
        destination = None if cache is None else _cache_destination(node, cache_root)
        if destination is not None and str(destination) in cache.entries:
            matches = cache.fresh(destination, node_fingerprint(node))
        else:
            matches = not _outdated(node, game_root)
        baseline[vtf_key(node)] = node_signature(node) if matches else None
    return baseline


def _srgb(material, key: str) -> bool:
    """Whether HLMV decodes material's texture key from sRGB, as it does for one on disk (an in-memory pixel
    texture sets it itself)."""
    key = key.casefold()
    if key == '$detail':
        try:
            return int(float(material['$detailblendmode'])) in SRGB_DETAIL_MODES
        except (KeyError, TypeError, ValueError):
            return False
    return key in SRGB_PARAMETERS


def _texture(vtf, name, studiomdl, srgb):
    """The texture VTF Output node vtf makes, in memory: its pixels as the export has them, left uncompressed
    (DXT encoding took 2/3 of a 4K normal map's 7.6 s); a VTF Output that converts to sRGB (Linear space off) is
    encoded as the export does."""
    if not vtf.linear_space and not vtf.is_normal:
        return studiomdl.Texture.from_vtf_bytes(GraphResolver()(vtf.outputs['VTF']).artifact.data, name=name)
    resolver = GraphResolver()
    pixels = resolver(vtf.inputs['Texture'].links[0].from_socket)
    clamp_s, clamp_t = vtf.clamp_s, vtf.clamp_t
    if isinstance(pixels, ClampedTexture):
        clamp_s, clamp_t = clamp_s or pixels.clamp_u, clamp_t or pixels.clamp_v
        pixels = pixels.value
    if hasattr(pixels, 'bake'):  # a generated texture: at its own size, as VTF Output bakes it
        pixels = pixels.bake()
    pixels = np.asarray(resolver.pixels_for(pixels), np.float32)
    if pixels.ndim == 2:
        pixels = np.repeat(pixels[..., None], 3, axis=2)
    if pixels.shape[2] == 3:
        pixels = np.concatenate((pixels, np.ones(pixels.shape[:2] + (1,), np.float32)), axis=2)
    return studiomdl.Texture.from_pixels(np.ascontiguousarray(pixels[::-1]), name=name, srgb=srgb,
                                         normal=vtf.is_normal, clamp_s=clamp_s, clamp_t=clamp_t,
                                         mipmaps=vtf.generate_mipmaps)  # Blender's rows run bottom up


def live_textures(vmt, material, studiomdl, cache: dict, baseline: dict) -> dict:
    """{VMT parameter: Texture} made in memory from VMT node vmt's VTF Output nodes, for the parameters material
    (the VMT parsed) names them in, leaving out the ones that still match baseline (:func:`texture_baseline`):
    the viewer loads those from the compiled files. cache keeps the made ones between calls."""
    named = {value.replace('\\', '/').casefold(): key for key, value in material.items() if isinstance(value, str)}
    result = {}
    for socket in vmt.inputs:
        node = socket.links[0].from_node if socket.is_linked else None
        if node is None or node.bl_idname != VTF_OUTPUT or not node.inputs['Texture'].is_linked:
            continue
        name = vtf_key(node)
        key = named.get(name.casefold())
        signature = node_signature(node)
        if key is None or baseline.get(name) == signature:
            continue
        srgb = _srgb(material, key)
        cached = cache.get(name)
        if cached is None or cached[0] != (signature, srgb):
            cached = cache[name] = ((signature, srgb), _texture(node, name, studiomdl, srgb))
        result[key] = cached[1]
    return result


def material_changes(bound, wanted, textures: dict) -> dict:
    """The parameters to update bound (a viewer's Material) with so it shows wanted (the graph's VMT parsed) with
    textures on top; None removes one."""
    have = dict(bound.items())
    target = dict(wanted.items())
    target.update(textures)
    changes = {key: value for key, value in target.items() if key not in have or have[key] != value}
    changes.update((key, None) for key in have if key not in target)
    return changes
