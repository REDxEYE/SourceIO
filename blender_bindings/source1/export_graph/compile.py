"""Compile a build plan and report on the result."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path, PurePosixPath

import bpy

from SourceIO.blender_bindings.source1.export_graph.export_cache import ExportCache
from SourceIO.blender_bindings.source1.export_graph.plan import BuildPlan, advanced_flex, model_armature, root
from SourceIO.blender_bindings.source1.export_graph.progress import tick
from SourceIO.blender_bindings.source1.export_graph.resolver import GraphBuildError
from SourceIO.blender_bindings.source1.export_graph.write import export_plan, merged_entry, write_assets
from SourceIO.blender_bindings.source1.model_export.compiler import (
    CompilationError, builtin_studiomdl, compile_builtin, compile_direct, compile_model, compile_with_source_tools,
    direct_command, validate_source_tools_compiler)
from SourceIO.blender_bindings.source1.model_export.direct_build import build_model
from SourceIO.blender_bindings.source1.model_export.dmx_axis import orient_capture
from SourceIO.blender_bindings.source1.model_export.geometry_capture import capture_geometry
from SourceIO.blender_bindings.source1.model_export.dmx_merge import merge_collection_capture
from SourceIO.blender_bindings.source1.model_export.dmx_stereo import derive_rule_shapes
from SourceIO.blender_bindings.source1.model_export.dmx_transform import transform_capture
from SourceIO.blender_bindings.source1.model_export.geometry_rig import resolve_geometry_rig
from SourceIO.blender_bindings.source1.model_export.model_split import (
    expand_model, linked_shapes, piece_flex, split_capture, split_report, splittable_keys, whole_entry)
from SourceIO.blender_bindings.source1.model_export.procedural_bones import helper_rows
from SourceIO.blender_bindings.source1.model_export.prop_qc import GeometryRecipe
from SourceIO.blender_bindings.source1.export_graph.procedural_graph import armature_rest_bones
from SourceIO.blender_bindings.utils.bpy_utils import is_blender_5
from SourceIO.library.models.mdl.structs.header import MdlHeaderV44
from SourceIO.library.utils.file_utils import FileBuffer


def compile_log_name(model_path: str) -> str:
    """Blender text holding the last compile log of a model; the leading dot hides it from text lists."""
    return f'.{PurePosixPath(model_path).with_suffix("")}.compile.log'


def write_compile_log(model_path: str, text: str) -> bpy.types.Text:
    """Replace the model's compile log Text (saved in the .blend) with text."""
    log = preview_text(compile_log_name(model_path))
    log.clear()
    log.write(text or '(no compiler output)')
    return log


def preview_text(name: str) -> bpy.types.Text:
    """The preview Text called ``name``.

    Blender 4.5 cuts datablock names to 63 bytes, so there long names would
    not be found again and could collide; the full name is kept on the Text
    and looked up instead.
    """
    if is_blender_5():
        return bpy.data.texts.get(name) or bpy.data.texts.new(name)
    for text in bpy.data.texts:
        if text.get('sourceio_preview') == name:
            return text
    text = bpy.data.texts.new(name)
    text['sourceio_preview'] = name
    return text


def build_direct(plan: BuildPlan):
    """The pylib.studiomdl Model of a plan (direct export) and the compile log lines of geometry built in parts:
    meshes and flexes are captured like the DMX route's, nothing is written."""
    studiomdl = builtin_studiomdl()
    model = plan.model
    advanced, errors = advanced_flex(model)
    if errors:
        raise GraphBuildError('Direct export: ' + '; '.join(f'advanced flex Text {name!r}: {error}'
                                                            for name, error in errors.items()))
    entries = {entry.geometry.key: entry for entry in model.models + model.flex_entries
               if entry.directive == 'MODEL'}
    mesh_keys = {entry.geometry.key for entry in model.models}
    mesh_keys.update(item.key for group in model.bodygroups for item in group.entries
                     if isinstance(item, GeometryRecipe))
    rigs = {}
    captures = {}
    for geometry, _ in plan.geometry:
        tick()
        key = geometry.key
        try:
            rigs[key] = resolve_geometry_rig(geometry.source, geometry.rig)
            capture = capture_geometry(geometry.source, geometry.rig, material_names=dict(plan.material_names),
                                       stereo_balance_groups=dict(geometry.stereo_balance_groups),
                                       include_shapes=key in mesh_keys, keep_bones=plan.used_bones)
            explicit_merge = isinstance(geometry.source, tuple)
            entry = entries.get(key)
            rules = entry.flex_rule_set if key in mesh_keys and entry is not None else None
            if explicit_merge and rules is not None:
                capture = derive_rule_shapes(capture, rules.rules)
            if geometry.auto_merge:
                capture = merge_collection_capture(capture, geometry.basename if explicit_merge else None)
                if entry is not None:
                    entries[key] = entry = merged_entry(entry, capture.source_name)
            if not explicit_merge and rules is not None:
                capture = derive_rule_shapes(capture, entry.flex_rule_set.rules)
            capture = transform_capture(capture, model.scale, dict(model.bone_names), model.y_forward_bones)
            captures[key] = orient_capture(capture, plan.up_axis)
        except (ValueError, TypeError, ReferenceError) as exc:
            raise GraphBuildError(f'Direct export {key!r}: {exc}') from exc
    counts, reports = {}, []
    splittable = splittable_keys(model)
    for geometry, _ in plan.geometry:
        key = geometry.key
        if key not in splittable:
            continue
        capture = captures[key]
        owner = next(item for item in model.models if item.geometry.key == key)
        try:
            pieces = split_capture(capture, first_materials=frozenset(eye.material for eye in owner.eyeballs),
                                   linked=linked_shapes(entries.get(key), advanced.get(key)))
        except ValueError as exc:
            raise GraphBuildError(f'Direct export {key!r}: {exc}') from exc
        if len(pieces) == 1:
            continue
        counts[key] = len(pieces)
        reports.append(split_report(key, capture, pieces))
        restricted = piece_flex(pieces, whole_entry(entries.get(key), owner, capture), advanced.get(key))
        for index, (piece, (entry, parsed)) in enumerate(zip(pieces, restricted), 1):
            piece_key = key if index == 1 else replace(geometry, basename=f'{geometry.basename}_{index}').key
            captures[piece_key] = piece
            entries[piece_key] = entry
            if parsed is not None:
                advanced[piece_key] = parsed
    try:
        model = expand_model(model, counts)
    except ValueError as exc:
        raise GraphBuildError(f'Direct export: {exc}') from exc
    helpers = ()
    if model.procedural_bones:
        armature = model_armature(model, rigs, 'Procedural bones')
        helpers = helper_rows(model.procedural_bones, armature_rest_bones(armature, model.y_forward_bones),
                              dict(model.bone_names), model.scale)
    try:
        return build_model(studiomdl, model, captures, material_dirs=plan.material_dirs, helpers=helpers,
                           advanced=advanced, entries=entries, fit_weight_poses=plan.fit_weight_poses,
                           up_axis=plan.up_axis), tuple(reports)
    except (ValueError, KeyError, studiomdl.StudioMdlError) as exc:
        raise GraphBuildError(f'Direct export: {exc}') from exc


def _backend_compiler(plan: BuildPlan):
    """Validate the plan's compiler backend (before anything is written) and return its compile step, which takes
    the in-memory model of a direct export."""
    backend = plan.compiler_backend
    if backend == 'COMMAND':
        argv = direct_command(plan.qc_path, plan.game_root, plan.compiler_command)
        return lambda model: compile_direct(plan.qc_path, argv)
    if backend == 'BUILTIN':
        builtin_studiomdl()
        return lambda model: compile_builtin(plan.qc_path, plan.game_root, plan.fit_weight_poses)
    if backend == 'DIRECT':
        builtin_studiomdl()
        return lambda model: compile_model(model, plan.game_root)
    engine = root(plan.bst_engine_root, 'BST engine root')
    state = validate_source_tools_compiler(plan.game_root, engine)
    return lambda model: compile_with_source_tools(plan.qc_path, plan.game_root, engine, state)


def _write_compiler_inputs(plan: BuildPlan, cache: ExportCache | None):
    """Write what the compiler reads; a direct export builds its model in memory (returned) instead of the QC
    route's meshes and QC. Also returns the compile log lines of geometry written in parts."""
    if plan.compiler_backend != 'DIRECT':
        return None, export_plan(plan, cache)
    errors = [issue.message for issue in plan.direct_issues if issue.severity == 'ERROR']
    if errors:
        error = CompilationError("Direct export can't build this model:\n" + '\n'.join(
            f'- {message}' for message in errors))
        error.log = str(error)
        raise error
    model, reports = build_direct(plan)
    # Materials, the SFM rig and the VRD are written as for the QC route; meshes and the QC are not
    write_assets(plan.assets, plan.cached_assets, plan.texture_keys, cache, plan.keep_vmts)
    tick()
    return model, reports


def compile_plan(plan: BuildPlan, cache: ExportCache | None = None) -> str:
    compile_model_file = _backend_compiler(plan)
    model, reports = _write_compiler_inputs(plan, cache)
    header = ''.join(f'{line}\n' for line in reports)
    model_file = plan.model_file
    before = model_file.stat().st_mtime_ns if model_file.is_file() else None
    try:
        output = compile_model_file(model)
    except CompilationError as exc:
        if header:
            exc.log = header + (getattr(exc, 'log', None) or str(exc))
        raise
    if not model_file.is_file() or model_file.stat().st_mtime_ns == before:
        detail = f'\n{output}' if output else ''
        raise CompilationError(f'Compiler returned without updating '
                               f'{model_file}{detail}')
    return header + output


# MAXSTUDIOFLEXCTRL in HLMV's build; the compilers and games may allow more
HLMV_FLEX_CONTROLLER_LIMIT = 128


def hlmv_flex_warning(model_file: Path) -> str:
    """A warning when the compiled model has more flex controllers than HLMV handles, else ''."""
    with FileBuffer(model_file) as buffer:
        count = MdlHeaderV44.from_buffer(buffer).flex_controller_count
    if count <= HLMV_FLEX_CONTROLLER_LIMIT:
        return ''
    return (f'{model_file.name} has {count} flex controllers (over {HLMV_FLEX_CONTROLLER_LIMIT}): HLMV will crash '
            'on this model, but the target game may still load it without any problems')
