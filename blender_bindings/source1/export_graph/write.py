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
from SourceIO.blender_bindings.source1.model_export.direct_build import parse_advanced_flex
from SourceIO.blender_bindings.source1.model_export.model_split import (
    MODEL_VERTEX_LIMIT, check_piece_keys, expand_model, linked_shapes, piece_advanced_text, piece_entry, piece_path,
    split_capture, split_report, splittable_keys, whole_entry)
from SourceIO.blender_bindings.source1.model_export.prop_qc import render_qc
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


def export_plan(plan: BuildPlan, cache: ExportCache | None = None) -> tuple[str, ...]:
    """Write the meshes, materials and QC; returns the compile log lines of geometry written in parts."""
    pieces, reports = export_geometry(plan, cache)
    write_assets(plan.assets, plan.cached_assets, plan.texture_keys, cache, plan.keep_vmts)
    write_if_changed(plan.qc_path, written_qc(plan, pieces).encode('utf-8'))
    tick()
    return reports


def written_qc(plan: BuildPlan, pieces) -> str:
    """The plan's QC with each geometry written in parts listed once per part (``plan.qc_text`` lists it once)."""
    try:
        model = expand_model(plan.model, pieces)
    except ValueError as exc:
        raise GraphBuildError(str(exc)) from exc
    if model is plan.model:
        return plan.qc_text
    paths = {key: path.relative_to(plan.qc_path.parent).as_posix() for key, path in piece_paths(plan, pieces).items()}
    return render_qc(model, plan.material_dirs, paths, vertex_animation_fps=plan.vertex_animation_fps,
                     up_axis=plan.up_axis)


def piece_paths(plan: BuildPlan, pieces) -> dict[str, Path]:
    """Geometry key -> written file, parts included (``<basename>_<k>`` next to the first)."""
    paths = {}
    for geometry, path in plan.geometry:
        paths[geometry.key] = path
        for index in range(2, pieces.get(geometry.key, 1) + 1):
            paths[replace(geometry, basename=f'{geometry.basename}_{index}').key] = piece_path(path, index)
    return paths


def _check_flex_texts(entries) -> None:
    for entry in entries.values():
        if (entry.flex_controller_source and bpy.data.texts.get(
                entry.flex_controller_source) is None):
            raise GraphBuildError(f'Flex controller Text '
                                  f'{entry.flex_controller_source!r} was '
                                  'removed during export')


def _geometry_key(plan: BuildPlan, geometry, entry, joints: bool, advanced_text, split: bool) -> str:
    """Fingerprint of a mesh's inputs and the export settings that shape it."""
    settings = (plan.geometry_format, plan.encoding_version,
                plan.model_version, plan.up_axis, plan.model.scale,
                plan.model.bone_names, plan.model.y_forward_bones, plan.material_names, joints,
                repr(entry), plan.trim_weights, advanced_text, sorted(plan.used_bones))
    if split:
        settings += ('split', MODEL_VERTEX_LIMIT)
    try:
        return geometry_fingerprint(
            geometry, resolve_geometry_rig(geometry.source, geometry.rig), settings)
    except (ValueError, TypeError, RuntimeError, ReferenceError) as exc:
        # The scene changed since planning, e.g. a deleted object.
        raise GraphBuildError(
            f'Geometry {geometry.key!r} changed during export: {exc}') from exc


def _eyeball_materials(plan: BuildPlan, geometry) -> frozenset[str]:
    return frozenset(eye.material for entry in plan.model.models if entry.geometry.key == geometry.key
                     for eye in entry.eyeballs)


def _write_smd_geometry(plan: BuildPlan, geometry, path: Path, joints: bool, split: bool) -> tuple[int, str]:
    """Write the SMD (in parts when ``split`` and it's over the vertex limit); returns the part count and the split
    report line ('' when whole)."""
    try:
        capture = capture_geometry(
            geometry.source, geometry.rig, material_names=dict(plan.material_names),
            include_shapes=False, keep_bones=plan.used_bones)
        if isinstance(geometry.source, tuple):
            capture = merge_collection_capture(capture, geometry.basename)
        capture = transform_capture(capture, plan.model.scale,
                                    dict(plan.model.bone_names), plan.model.y_forward_bones)
        capture = orient_capture(capture, plan.up_axis)
        pieces = split_capture(capture, first_materials=_eyeball_materials(plan, geometry)) if split else (capture,)
        check_piece_keys(plan.model, geometry, len(pieces))
        for index, piece in enumerate(pieces, 1):
            write_smd(piece, piece_path(path, index), joints=joints)
        return len(pieces), split_report(geometry.key, capture, pieces) if len(pieces) > 1 else ''
    except (ValueError, TypeError) as exc:
        raise GraphBuildError(
            f'Native SMD {geometry.key!r}: {exc}') from exc


def _write_dmx_geometry(plan: BuildPlan, geometry, path: Path, entry, advanced_text,
                        split: bool) -> tuple[int, str]:
    """Write the DMX (in parts when ``split`` and it's over the vertex limit, each with the flex settings of its own
    shapes); returns the part count and the split report line ('' when whole)."""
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
        pieces = (capture,)
        if split:
            linked = linked_shapes(entry, parse_advanced_flex(advanced_text) if advanced_text is not None else None)
            pieces = split_capture(capture, first_materials=_eyeball_materials(plan, geometry), linked=linked)
        check_piece_keys(plan.model, geometry, len(pieces))
        if len(pieces) > 1:
            owner = next(item for item in plan.model.models if item.geometry.key == geometry.key)
            whole = whole_entry(entry, owner, capture)
        for index, piece in enumerate(pieces, 1):
            write_dmx(piece, piece_path(path, index), encoding_version=plan.encoding_version,
                      model_version=plan.model_version,
                      entry=piece_entry(whole, piece) if len(pieces) > 1 else entry,
                      advanced_text=(piece_advanced_text(advanced_text, piece)
                                     if len(pieces) > 1 and advanced_text is not None else advanced_text),
                      trim_weights=plan.trim_weights)
        if any(clip.export_sequence for clip in geometry.vertex_animations):
            write_vca_sequences(capture, path.with_suffix(''),
                                encoding_version=plan.encoding_version,
                                model_version=plan.model_version)
        return len(pieces), split_report(geometry.key, capture, pieces) if len(pieces) > 1 else ''
    except (ValueError, TypeError) as exc:
        raise GraphBuildError(
            f'Native DMX {geometry.key!r}: {exc}') from exc


def export_geometry(plan: BuildPlan, cache: ExportCache | None = None) -> tuple[dict[str, int], tuple[str, ...]]:
    """Write the DMX/SMD meshes (with flex data and VCA sequences) only; returns the part count of every geometry
    and the compile log lines of those written in parts.

    With a ``cache``, meshes whose inputs and settings are unchanged since
    the last export are skipped (their part count comes from the cache).
    """
    entries = {entry.geometry.key: entry
               for entry in plan.model.models + plan.model.flex_entries
               if entry.directive == 'MODEL'}
    _check_flex_texts(entries)
    collision = plan.model.collision
    splittable = splittable_keys(plan.model)
    counts, reports = {}, []
    for geometry, path in plan.geometry:
        tick()
        joints = bool(collision and collision.mode == 'JOINTS'
                      and geometry.key == collision.geometry.key)
        entry = entries.get(geometry.key)
        split = geometry.key in splittable
        advanced_text = (
            advanced_flex_text(bpy.data.texts[entry.flex_controller_source].as_string(), geometry)
            if entry and entry.flex_controller_source else None)
        key = None
        parts = 1  # the part count the last export recorded for this geometry
        if cache is not None:
            key = _geometry_key(plan, geometry, entry, joints, advanced_text, split)
            parts = cache.entries.get(str(path), {}).get('parts', 1)
            if all(cache.fresh(piece_path(path, index), key) for index in range(1, parts + 1)):
                counts[geometry.key] = parts
                continue
        if plan.geometry_format == 'SMD':
            count, report = _write_smd_geometry(plan, geometry, path, joints, split)
        else:
            count, report = _write_dmx_geometry(plan, geometry, path, entry, advanced_text, split)
        counts[geometry.key] = count
        if report:
            reports.append(report)
        if cache is not None:
            for index in range(1, count + 1):
                cache.record(piece_path(path, index), key)
            if count > 1:
                cache.entries[str(path)]['parts'] = count
            for index in range(count + 1, parts + 1):  # parts of an earlier, larger split
                piece_path(path, index).unlink(missing_ok=True)
                cache.record(piece_path(path, index), None, written=False)
    return counts, tuple(reports)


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
