"""Write the artifacts of a build plan: meshes, materials and the QC."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path, PurePosixPath
from uuid import uuid4

import bpy

from SourceIO.blender_bindings.source1.export_graph.export_cache import ExportCache, geometry_fingerprint
from SourceIO.blender_bindings.source1.export_graph.plan import BuildPlan, advanced_flex_text, root
from SourceIO.blender_bindings.source1.export_graph.progress import tick
from SourceIO.blender_bindings.source1.export_graph.resolver import GraphBuildError, GraphResolver, upstream_nodes
from SourceIO.blender_bindings.source1.export_graph.textures import (
    cached_textures, linked_materials, material_artifacts, protect_source_textures, stub_textures)
from SourceIO.blender_bindings.source1.model_export.dmx_axis import orient_capture
from SourceIO.blender_bindings.source1.model_export.dmx_builder import write_dmx, write_vca_sequences
from SourceIO.blender_bindings.source1.model_export.geometry_capture import capture_geometry, capture_vertex_animations
from SourceIO.blender_bindings.source1.model_export.dmx_merge import merge_collection_capture
from SourceIO.blender_bindings.source1.model_export.dmx_stereo import derive_rule_shapes
from SourceIO.blender_bindings.source1.model_export.dmx_transform import transform_capture
from SourceIO.blender_bindings.source1.model_export.geometry_rig import resolve_geometry_rig
from SourceIO.blender_bindings.source1.model_export.smd_builder import write_smd
from SourceIO.blender_bindings.ui.export_nodes.nodes.prop_nodes import SourceIOPropModelNode


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def merged_entry(entry, mesh_name):
    """Retarget original per-object graph rules to the one merged mesh."""
    if entry is None or entry.flex_rule_set is None:
        return entry
    rules = {}
    for rule in entry.flex_rule_set.rules:
        merged = replace(rule, object_name=mesh_name)
        previous = rules.get(rule.shape_name)
        if previous is not None and previous != merged:
            raise GraphBuildError(f'Auto-merged shape {rule.shape_name!r} '
                                  'has conflicting flex rules')
        rules[rule.shape_name] = merged
    return replace(entry, flex_rule_set=replace(
        entry.flex_rule_set, rules=tuple(rules.values())))


def write_if_changed(path: Path, data: bytes) -> bool:
    try:
        if path.read_bytes() == data:
            return False
    except OSError:
        pass
    atomic_write(path, data)
    return True


def write_assets(assets, cached=frozenset(), keys=(),
                  cache: ExportCache | None = None, keep_vmts=False):
    """Write material assets.

    VMTs are written only when their text changed (never over an existing
    one with ``keep_vmts``), VTFs unless reused from the cache.
    """
    keys = dict(keys)
    for path, data in assets:
        if path in cached:
            continue
        if keep_vmts and path.suffix.lower() == '.vmt' and path.is_file():
            continue
        if path.suffix.lower() == '.vtf' and cache is None:
            atomic_write(path, data)
        elif not write_if_changed(path, data):
            if cache is not None and path in keys:
                # Identical bytes are already on disk.
                cache.record(path, keys[path], written=False)
            continue
        if cache is not None and path in keys:
            cache.record(path, keys[path])


def export_plan(plan: BuildPlan, cache: ExportCache | None = None):
    export_geometry(plan, cache)
    write_assets(plan.assets, plan.cached_assets, plan.texture_keys, cache, plan.keep_vmts)
    write_if_changed(plan.qc_path, plan.qc_text.encode('utf-8'))
    tick()


def _check_flex_texts(entries) -> None:
    for entry in entries.values():
        if (entry.flex_controller_source and bpy.data.texts.get(
                entry.flex_controller_source) is None):
            raise GraphBuildError(f'Flex controller Text '
                                  f'{entry.flex_controller_source!r} was '
                                  'removed during export')


def _geometry_key(plan: BuildPlan, geometry, entry, joints: bool, advanced_text) -> str:
    """Fingerprint of a mesh's inputs and the export settings that shape it."""
    settings = (plan.geometry_format, plan.encoding_version,
                plan.model_version, plan.up_axis, plan.model.scale,
                plan.model.bone_names, plan.model.y_forward_bones, plan.material_names, joints,
                repr(entry), plan.trim_weights, advanced_text, sorted(plan.used_bones))
    try:
        return geometry_fingerprint(
            geometry, resolve_geometry_rig(geometry.source, geometry.rig), settings)
    except (ValueError, TypeError, RuntimeError, ReferenceError) as exc:
        # The scene changed since planning, e.g. a deleted object.
        raise GraphBuildError(
            f'Geometry {geometry.key!r} changed during export: {exc}') from exc


def _write_smd_geometry(plan: BuildPlan, geometry, path: Path, joints: bool) -> None:
    try:
        capture = capture_geometry(
            geometry.source, geometry.rig, material_names=dict(plan.material_names),
            include_shapes=False, keep_bones=plan.used_bones)
        if isinstance(geometry.source, tuple):
            capture = merge_collection_capture(capture, geometry.basename)
        capture = transform_capture(capture, plan.model.scale,
                                    dict(plan.model.bone_names), plan.model.y_forward_bones)
        capture = orient_capture(capture, plan.up_axis)
        write_smd(capture, path, joints=joints)
    except (ValueError, TypeError) as exc:
        raise GraphBuildError(
            f'Native SMD {geometry.key!r}: {exc}') from exc


def _write_dmx_geometry(plan: BuildPlan, geometry, path: Path, entry, advanced_text) -> None:
    source, rig = geometry.source, geometry.rig
    try:
        options = dict(
            material_names=dict(plan.material_names),
            stereo_balance_groups=dict(geometry.stereo_balance_groups), keep_bones=plan.used_bones)
        if geometry.vertex_animations:
            capture = capture_vertex_animations(
                source, geometry.vertex_animations, rig, **options)
        else:
            capture = capture_geometry(source, rig, **options)
        explicit_merge = isinstance(source, tuple)
        if explicit_merge and entry is not None and entry.flex_rule_set is not None:
            capture = derive_rule_shapes(capture, entry.flex_rule_set.rules)
        if geometry.auto_merge:
            capture = merge_collection_capture(capture, geometry.basename if explicit_merge else None)
            entry = merged_entry(entry, capture.source_name)
        if not explicit_merge and entry is not None and entry.flex_rule_set is not None:
            capture = derive_rule_shapes(capture, entry.flex_rule_set.rules)
        capture = transform_capture(capture, plan.model.scale,
                                    dict(plan.model.bone_names), plan.model.y_forward_bones)
        capture = orient_capture(capture, plan.up_axis)
        write_dmx(capture, path, encoding_version=plan.encoding_version,
                  model_version=plan.model_version, entry=entry,
                  advanced_text=advanced_text,
                  trim_weights=plan.trim_weights)
        if any(clip.export_sequence for clip in geometry.vertex_animations):
            write_vca_sequences(capture, path.with_suffix(''),
                                encoding_version=plan.encoding_version,
                                model_version=plan.model_version)
    except (ValueError, TypeError) as exc:
        raise GraphBuildError(
            f'Native DMX {geometry.key!r}: {exc}') from exc


def export_geometry(plan: BuildPlan, cache: ExportCache | None = None):
    """Write the DMX/SMD meshes (with flex data and VCA sequences) only.

    With a ``cache``, meshes whose inputs and settings are unchanged since
    the last export are skipped.
    """
    entries = {entry.geometry.key: entry
               for entry in plan.model.models + plan.model.flex_entries
               if entry.directive == 'MODEL'}
    _check_flex_texts(entries)
    collision = plan.model.collision
    for geometry, path in plan.geometry:
        tick()
        joints = bool(collision and collision.mode == 'JOINTS'
                      and geometry.key == collision.geometry.key)
        entry = entries.get(geometry.key)
        advanced_text = (
            advanced_flex_text(bpy.data.texts[entry.flex_controller_source].as_string(), geometry)
            if entry and entry.flex_controller_source else None)
        key = None
        if cache is not None:
            key = _geometry_key(plan, geometry, entry, joints, advanced_text)
            if cache.fresh(path, key):
                continue
        if plan.geometry_format == 'SMD':
            _write_smd_geometry(plan, geometry, path, joints)
        else:
            _write_dmx_geometry(plan, geometry, path, entry, advanced_text)
        if cache is not None:
            cache.record(path, key)


def export_materials(output: SourceIOPropModelNode,
                     cache: ExportCache | None = None) -> tuple[Path, ...]:
    """Write every linked VMT and VTF of a model output.

    Meshes, flexes and the QC are untouched.
    """
    game_root = root(output.game_root, 'game root')
    resolver = GraphResolver()
    keys, cached = ({}, set()) if cache is None else cached_textures(
        resolver, output, game_root, cache)
    try:
        materials = linked_materials(resolver, upstream_nodes(output))
    except (ValueError, KeyError, TypeError) as exc:
        raise GraphBuildError(str(exc)) from exc
    if not materials:
        raise GraphBuildError(f'{output.name}: no VMT nodes are linked')
    assets = material_artifacts(materials, game_root)
    protect_source_textures(assets, upstream_nodes(output))
    write_assets(assets, frozenset(cached), tuple(keys.items()), cache, output.keep_existing_vmts)
    return tuple(path for path, _ in assets)


def sync_vmt(material_node) -> tuple[Path, ...]:
    """Write only this node's VMT text (no texture encoding).

    It goes to the game root of every model output using the node.
    """
    tree = material_node.id_data
    outputs = [node for node in tree.nodes
               if isinstance(node, SourceIOPropModelNode)
               and material_node in set(upstream_nodes(node))]
    if not outputs:
        raise GraphBuildError(f'{material_node.name}: connect it to a '
                              'Source 1 model output first')
    resolver = GraphResolver()
    stub_textures(resolver, material_node)
    try:
        material = resolver(material_node.outputs['Material'])
    except (ValueError, KeyError, TypeError) as exc:
        raise GraphBuildError(str(exc)) from exc
    written = []
    for game_root in dict.fromkeys(root(output.game_root, 'game root')
                                   for output in outputs):
        path = game_root.joinpath(*PurePosixPath(material.vmt_path).parts)
        atomic_write(path, material.vmt_text.encode('utf-8'))
        written.append(path)
    return tuple(written)
