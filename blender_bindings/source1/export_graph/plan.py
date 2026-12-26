"""Resolve one model output into a build plan and preview its manifest."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
import re

import bpy

from SourceIO.blender_bindings.source1.export_graph.export_cache import ExportCache, cache_path
from SourceIO.blender_bindings.source1.export_graph.flex_rules import geometry_objects
from SourceIO.blender_bindings.source1.export_graph.model import collect_model, recipe_bones
from SourceIO.blender_bindings.source1.export_graph.resolver import GraphBuildError, GraphResolver, many_inputs
from SourceIO.blender_bindings.source1.export_graph.textures import (
    cached_textures, linked_materials, material_artifacts, protect_source_textures, stub_textures)
from SourceIO.blender_bindings.source1.model_export.direct_build import (
    AdvancedFlex, Issue, check_joint_collision, direct_support, parse_advanced_flex)
from SourceIO.blender_bindings.source1.model_export.dmx_builder import validate_versions
from SourceIO.blender_bindings.source1.model_export.geometry_capture import export_shape_keys
from SourceIO.blender_bindings.source1.model_export.geometry_rig import resolve_geometry_rig, validate_geometry_weights
from SourceIO.blender_bindings.source1.model_export.material_assets import MaterialRecipe
from SourceIO.blender_bindings.source1.model_export.procedural_bones import (
    JiggleBoneRecipe, expand_jiggle_chains, render_vrd)
from SourceIO.blender_bindings.source1.model_export.procedural_constraints import render_aims, render_axis_interp
from SourceIO.blender_bindings.source1.model_export.prop_qc import (
    EyeballRecipe, FlexControllerRecipe, GeometryRecipe, ModelEntryRecipe, ModelRecipe, eyes_attachment_aim, render_qc)
from SourceIO.blender_bindings.source1.model_export.sfm_rig import SCRIPT_DIRECTORY, render_sfm_rig, script_name
from SourceIO.blender_bindings.ui.export_nodes.nodes.material_nodes import VMT_NODE_TYPES
from SourceIO.blender_bindings.source1.export_graph.procedural_graph import armature_rest_bones
from SourceIO.blender_bindings.ui.export_nodes.nodes.prop_nodes import SourceIOPropModelNode


@dataclass(frozen=True)
class FlexSource:
    key: str
    label: str
    detail: tuple[str, ...] = ()


@dataclass(frozen=True)
class BuildPlan:
    model: ModelRecipe
    content_root: Path
    game_root: Path
    qc_path: Path
    geometry_format: str
    encoding_version: int
    model_version: int
    up_axis: str
    compiler_backend: str
    compiler_command: str
    bst_engine_root: str
    geometry: tuple[tuple[object, Path], ...]
    assets: tuple[tuple[Path, bytes], ...]
    qc_text: str
    material_names: tuple[tuple[str, str], ...]
    flex_sources: tuple[FlexSource, ...]
    # Incremental export: VTFs reused from disk (their data is empty) and
    # fingerprints of the others.
    cached_assets: frozenset[Path] = frozenset()
    texture_keys: tuple[tuple[Path, str], ...] = ()
    trim_weights: bool = True
    # $cdmaterials paths (the QC route writes them into qc_text)
    material_dirs: tuple[str, ...] = ()
    # What the direct backend can't build (only computed for it)
    direct_issues: tuple[Issue, ...] = ()
    # -fitweights poses for fitting and testing (0: off)
    fit_weight_poses: int = 0
    # Existing VMTs on disk are left as they are (hand-edited ones survive an export)
    keep_vmts: bool = False
    # Blender bones to export even with Deform off (see ``_used_bones``)
    used_bones: frozenset[str] = frozenset()

    @property
    def model_file(self) -> Path:
        return self.game_root / self.model.model_path

    def manifest(self) -> str:
        direct = self.compiler_backend == 'DIRECT'
        lines = self._direct_header() if direct else self._qc_header()
        if self.model.scale != 1.0:
            lines.append(f'Model scale: {self.model.scale:g}')
        lines.extend(self._eye_warnings())
        lines.extend(f'Bone rename: {source} -> {target}'
                     for source, target in self.model.bone_names
                     if source != target)
        if not direct:
            lines.extend(self._geometry_lines())
        lines.extend(f'Asset: {path}' for path, _ in self.assets)
        for item in self.flex_sources:
            lines.append(f'Flex controllers: {item.label} -> {item.key}')
            lines.extend(f'    {line}' for line in item.detail)
        return '\n'.join(lines) + '\n\n' + self.qc_text

    def _direct_header(self) -> list[str]:
        return [f'Compiled model: {self.model_file}',
                'Direct export: built in memory, no QC or mesh files are written '
                f'(the QC below is the QC route equivalent); up axis: {self.up_axis}',
                *(f'{issue.severity.capitalize()}: {issue.message}' for issue in self.direct_issues)]

    def _qc_header(self) -> list[str]:
        return [f'QC: {self.qc_path}', f'Compiled model: {self.model_file}',
                f'Geometry format: {self.geometry_format}']

    def _eye_warnings(self) -> list[str]:
        eyeballs = [eye for entry in self.model.models for eye in entry.eyeballs]
        if not eyeballs:
            return []
        if self.model.eye_position is None:
            return ['Warning: no eye position: unless an Attachment node named eyes sets it, the eyes attachment '
                    'sits between the eyeballs facing forward ("Place eye position" on the model output)']
        if eyes_attachment_aim(eyeballs, self.model.eye_position) is None:
            return ['Warning: the eye position is not in front of the eyes: unless an Attachment node named '
                    'eyes sets it, the eyes attachment there faces forward']
        return []

    def _geometry_lines(self) -> list[str]:
        if self.geometry_format == 'DMX':
            lines = [f'DMX encoding/model: {self.encoding_version}/{self.model_version}; up axis: {self.up_axis}']
        else:
            lines = [f'SMD up axis: {self.up_axis}']
        for geometry, path in self.geometry:
            lines.append(f'Geometry: {path}')
            clip_directory = path.with_suffix('')
            lines.extend(f'Vertex animation: {clip_directory / f"vcaanim_{clip.name}.dmx"}'
                         for clip in geometry.vertex_animations
                         if clip.export_sequence)
        return lines


def root(value: str, label: str) -> Path:
    if not value.strip():
        raise GraphBuildError(f'Configure {label} on the model output')
    if value.startswith('//') and not bpy.data.filepath:
        raise GraphBuildError(
            f'{label} uses a blend-relative path; save the .blend first')
    path = Path(bpy.path.abspath(value)).resolve()
    if path.exists() and not path.is_dir():
        raise GraphBuildError(f'{label} is not a directory: {path}')
    return path


def flex_shape_names(geometry) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        shape.name for obj in geometry_objects(geometry)
        if obj.type == 'MESH' and obj.data.shape_keys
        for shape in export_shape_keys(obj.data.shape_keys)))


def _muted_flex_names(geometry):
    return {obj.name: {shape.name for shape in obj.data.shape_keys.key_blocks[1:] if shape.mute}
            for obj in geometry_objects(geometry) if obj.type == 'MESH' and obj.data.shape_keys}


def omit_muted_entry_flexes(entry):
    if not (entry.flex_controllers or entry.flex_rule_set is not None or entry.flex_controller_source):
        return entry
    muted = set().union(*_muted_flex_names(entry.geometry).values())
    if not muted:
        return entry
    muted.difference_update(active := flex_shape_names(entry.geometry))
    controls = []
    for control in entry.flex_controllers:
        pairs = [(raw, scale) for raw, scale in zip(control.raw_names, control.wrinkle_scales)
                 if raw not in muted]
        if pairs or not control.raw_names:
            controls.append(replace(control, raw_names=tuple(raw for raw, _ in pairs),
                                    wrinkle_scales=tuple(scale for _, scale in pairs)))
    return replace(entry, flex_controllers=tuple(controls),
                   flex_rule_set=entry.flex_rule_set if active else None,
                   flex_controller_source=entry.flex_controller_source if active else None)


def _filter_advanced_flex(document, geometry):
    from SourceIO.library.utils import datamodel_v2 as dm

    muted = _muted_flex_names(geometry)
    if not any(muted.values()):
        return
    muted_names = set().union(*muted.values()) - set(flex_shape_names(geometry))
    operator = document.root['combinationOperator']
    expressions = []
    for target in operator['targets']:
        if target.dm_type != 'DmeFlexRules':
            continue
        rules = target['deltaStates']
        weights = target['deltaStateWeights']
        if len(rules) != len(weights):
            raise ValueError(f'Advanced flex rules for {target.name!r} have mismatched weights')
        keep = [i for i, rule in enumerate(rules) if rule.name not in muted.get(target.name, ())]
        target['deltaStates'] = dm.ElementArray(rules[i] for i in keep)
        target['deltaStateWeights'] = dm.Vector2Array([weights[i] for i in keep])
        expressions.extend(rule.get('expr', '') for rule in target['deltaStates'])
    expression_text = ' '.join(expr for expr in expressions if isinstance(expr, str))
    keep_controls = []
    for index, control in enumerate(operator['controls']):
        raw, scales = control['rawControlNames'], control['wrinkleScales']
        if len(raw) != len(scales):
            raise ValueError(f'Advanced flex control {control.name!r} has mismatched wrinkle scales')
        pairs = [(name, scale) for name, scale in zip(raw, scales) if name not in muted_names]
        if raw and not pairs and not re.search(rf'\b{re.escape(control.name)}\b', expression_text):
            continue
        keep_controls.append(index)
        if len(pairs) != len(raw):
            control['rawControlNames'] = dm.StringArray([name for name, _ in pairs])
            control['wrinkleScales'] = dm.FloatArray([scale for _, scale in pairs])
    controls = operator['controls']
    if len(keep_controls) != len(controls):
        operator['controls'] = dm.ElementArray(controls[i] for i in keep_controls)
        for field in ('controlValues', 'controlValuesLagged'):
            if field in operator:
                values = operator[field]
                if len(values) != len(controls):
                    raise ValueError(f'Advanced flex Text {field} must match its controls')
                operator[field] = dm.Vector3Array([values[i] for i in keep_controls])
    if 'dominators' in operator:
        operator['dominators'] = dm.ElementArray(
            rule for rule in operator['dominators']
            if not muted_names.intersection((*rule['dominators'], *rule['suppressed'])))


def advanced_flex_text(text, geometry):
    if not any(_muted_flex_names(geometry).values()):
        return text
    from SourceIO.library.utils import datamodel_v2 as dm

    document = dm.parse(text)
    _filter_advanced_flex(document, geometry)
    return dm.dump(document, encoding='keyvalues2')


def _rule_set_lines(rule_set) -> tuple[str, ...]:
    """Preview text of a flex rule set.

    Controllers (range, directly driven shape) and one
    ``mesh: shape = expression`` line per rule.
    """
    lines = []
    for control in rule_set.controls:
        raw = getattr(control, 'raw_names', ())
        lines.append(f'controller {control.name} '
                     f'[{control.minimum:g}..{control.maximum:g}]'
                     + (f' -> {", ".join(raw)}' if raw else ''))
    lines.extend(f'{rule.object_name}: {rule.shape_name} = {rule.expression}'
                 + (f' (wrinkle {rule.wrinkle_scale:g})'
                    if rule.wrinkle_scale else '')
                 for rule in rule_set.rules)
    return tuple(lines)


def _validate_flex_rules(entry) -> None:
    rule_set = entry.flex_rule_set
    geometry = entry.geometry
    if (rule_set.geometry.key != geometry.key
            or rule_set.geometry.source != geometry.source):
        raise GraphBuildError(
            f'Flex rules for {entry.name!r} must use its linked geometry')
    shapes = {}
    owners = set()
    for obj in geometry_objects(geometry):
        if obj.type != 'MESH' or obj.data.shape_keys is None:
            continue
        for shape in export_shape_keys(obj.data.shape_keys):
            owners.add(shape.name)
            shapes[(obj.name, shape.name)] = None
    if not shapes:
        raise GraphBuildError(
            f'Flex geometry {geometry.key!r} has no shape keys')
    # Generated stereo halves cover their source shape key.
    targets = {(rule.object_name, rule.source_shape or rule.shape_name)
               for rule in rule_set.rules}
    owners.update(rule.shape_name for rule in rule_set.rules
                  if rule.source_shape)
    missing = shapes.keys() - targets
    extra = targets - shapes.keys()
    if missing or extra:
        details = []
        if missing:
            details.append('missing ' + ', '.join(
                f'{obj}:{shape}' for obj, shape in sorted(missing)))
        if extra:
            details.append('unknown ' + ', '.join(
                f'{obj}:{shape}' for obj, shape in sorted(extra)))
        raise GraphBuildError(f'Flex rules for {geometry.key!r} have invalid '
                              'shape coverage: ' + '; '.join(details))
    raw_names = set()
    for control in rule_set.controls:
        if isinstance(control, FlexControllerRecipe):
            raw_names.update(control.raw_names)

    unknown = raw_names - owners
    if unknown:
        raise GraphBuildError(f'Flex controller raw names not found on '
                              f'geometry {geometry.key!r}: '
                              f'{", ".join(sorted(unknown))}')


def _flex_signature(entry):
    rule_set = entry.flex_rule_set
    rule_signature = None
    if rule_set is not None:
        rule_signature = (rule_set.geometry.key, rule_set.geometry.source, rule_set.controls, rule_set.rules)
    return entry.flex_controller_source, entry.flex_controllers, rule_signature


def _flex_sources(model: ModelRecipe,
                  geometry_format: str) -> tuple[FlexSource, ...]:
    signatures = {}
    result = []
    for entry in model.models + model.flex_entries:
        key = entry.geometry.key
        signature = _flex_signature(entry)
        if key in signatures:
            if signatures[key] != signature:
                raise GraphBuildError(f'Geometry {key!r} has conflicting '
                                      'flex controller/rule settings')
            continue
        signatures[key] = signature
        if (not entry.flex_controller_source and not entry.flex_controllers
                and entry.flex_rule_set is None):
            continue
        if geometry_format != 'DMX' or entry.directive != 'MODEL':
            raise GraphBuildError(
                'Flex controllers and rules require a DMX $model entry')
        shapes = set(flex_shape_names(entry.geometry))
        if not shapes:
            raise GraphBuildError(f'Flex geometry {key!r} has no shape keys')
        result.append(_flex_source(entry, shapes))
    return tuple(result)


def _flex_source(entry, shapes: set[str]) -> FlexSource:
    """The flex source an entry uses: graph rules, else node controllers, else an advanced Text."""
    if entry.flex_rule_set is not None:
        _validate_flex_rules(entry)
        return FlexSource(entry.geometry.key, f'{entry.name} ({len(entry.flex_rule_set.rules)} graph rules)',
                          _rule_set_lines(entry.flex_rule_set))
    if entry.flex_controllers:
        raw_names = {raw for control in entry.flex_controllers for raw in control.raw_names}
        missing = raw_names - shapes
        if missing:
            raise GraphBuildError(f'Flex shape keys not found on '
                                  f'geometry {entry.geometry.key!r}: '
                                  f'{", ".join(sorted(missing))}')
        return FlexSource(entry.geometry.key, f'{entry.name} ({len(entry.flex_controllers)} node controls)')
    return _advanced_flex_source(entry, shapes)


def _advanced_flex_source(entry, shapes: set[str]) -> FlexSource:
    key = entry.geometry.key
    if entry.geometry.auto_merge:
        raise GraphBuildError('Advanced flex Text cannot target '
                              'auto-merged collection meshes; use node '
                              'controls or graph rules instead')
    name = entry.flex_controller_source
    text = bpy.data.texts.get(name)
    if text is None:
        raise GraphBuildError(
            f'Flex controller Text {name!r} no longer exists')
    from SourceIO.library.utils import datamodel_v2
    content = text.as_string()
    if (not content.startswith('<!-- dmx encoding keyvalues2 ')
            or '-->' not in content.split('\n', 1)[0]):
        raise GraphBuildError(f'Invalid flex controller Text {name!r}: '
                              'expected a KeyValues2 DMX header')
    try:
        dm = datamodel_v2.parse(content)
        operator = dm.root['combinationOperator']
        controls = operator['controls']
        operator['targets']  # KeyError when the operator has no targets
        raw_names = {raw for control in controls
                     for raw in control['rawControlNames']}
        _filter_advanced_flex(dm, entry.geometry)
    except Exception as exc:
        raise GraphBuildError(
            f'Invalid flex controller Text {name!r}: {exc}') from exc
    if raw_names.isdisjoint(shapes.union(*_muted_flex_names(entry.geometry).values())):
        raise GraphBuildError(f'Flex controller Text {name!r} has no '
                              f'controls for shape keys on geometry '
                              f'{key!r}')
    return FlexSource(key, name)


def model_armature(model: ModelRecipe, rigs, feature: str):
    """The one armature used by the output's model entries and bodygroups."""
    keys = [item.geometry.key for item in model.models]
    keys.extend(item.key for group in model.bodygroups for item in group.entries if isinstance(item, GeometryRecipe))
    armatures = tuple(dict.fromkeys(rigs[key] for key in keys if rigs[key] is not None))
    if len(armatures) != 1:
        raise GraphBuildError(f'{feature} needs the model entries to use exactly one armature')
    return armatures[0]


def _used_bones(model: ModelRecipe, geometries, rigs) -> frozenset[str]:
    """``recipe_bones`` of a Source 1 model, and the bones its hand-written QC names (as exported)."""
    armature = model_armature(model, rigs, 'SFM IK rig') if model.sfm_rig is not None else None
    used = recipe_bones(
        model.models, (*model.procedural_bones, *model.axis_interps, *model.jiggle_bones, *model.aim_constraints,
                       *model.attachments, *model.hitboxes),
        model.sfm_rig, armature, ((geometry, rigs[geometry.key]) for geometry in geometries))
    qc = '\n'.join([item.text for item in model.raw_snippets] + ([model.collision.joint_qc] if model.collision else []))
    names = dict(model.bone_names)
    if qc.strip():
        for rig in {rig for rig in rigs.values() if rig is not None}:
            used.update(bone.name for bone in rig.data.bones if re.search(
                rf'(?<![\w.]){re.escape(names.get(bone.name, bone.name))}(?![\w.])', qc, re.IGNORECASE))
    return frozenset(used)


def _sfm_rig_script(model: ModelRecipe, rigs,
                    game_root: Path) -> tuple[Path, bytes]:
    """The SFM IK rig script of a model.

    It is validated against the armature of the model's $model/$body
    entries.
    """
    armature = model_armature(model, rigs, 'SFM IK rig')
    parents = {bone.name: bone.parent.name if bone.parent else None
               for bone in armature.data.bones}
    positions = {bone.name: tuple(armature.matrix_world @ bone.head_local)
                 for bone in armature.data.bones}
    text = render_sfm_rig(model.sfm_rig, parents, dict(model.bone_names),
                          model.model_path, positions)
    name = script_name(model.sfm_rig, model.model_path)
    path = game_root.joinpath(*PurePosixPath(SCRIPT_DIRECTORY).parts,
                              f'{name}.py')
    return path, text.encode('utf-8')


def _procedural_bones_vrd(model: ModelRecipe, rigs, qc_path: Path) -> tuple[Path, bytes]:
    """The $proceduralbones VRD of a model, next to its QC."""
    names = dict(model.bone_names)
    text = ''
    if model.procedural_bones:
        armature = model_armature(model, rigs, 'Procedural bones')
        text = render_vrd(model.procedural_bones, armature_rest_bones(armature, model.y_forward_bones),
                          names, model.scale)
    text += render_aims(model.aim_constraints, names, model.scale)
    return qc_path.with_suffix('.vrd'), text.encode('utf-8')


def advanced_flex(model: ModelRecipe) -> tuple[dict[str, AdvancedFlex], dict[str, str]]:
    """Parsed advanced flex Texts by geometry key, and why the others can't be used (by Text name)."""
    parsed, errors = {}, {}
    for entry in model.models + model.flex_entries:
        name = entry.flex_controller_source
        if name is None or entry.directive != 'MODEL':
            continue
        text = bpy.data.texts.get(name)
        if text is None:
            errors[name] = 'the Text no longer exists'
            continue
        try:
            parsed[entry.geometry.key] = parse_advanced_flex(
                advanced_flex_text(text.as_string(), entry.geometry))
        except ValueError as exc:
            errors[name] = str(exc)
    return parsed, errors


def _direct_issues(model: ModelRecipe) -> tuple[Issue, ...]:
    """``direct_support`` of a model, with its advanced flex Texts checked."""
    return direct_support(model, advanced_errors=advanced_flex(model)[1])


def source_qc_path(content_root: Path, model_path: str) -> Path:
    """Where the QC goes: ``<content root>/sourcefiles/<model name>/<model name>.qc``, so the
    sources stay apart from a ``models/`` folder a packaged model puts in the content root.
    Meshes, the VRD and the export cache sit next to it."""
    stem = PurePosixPath(model_path.strip().replace('\\', '/')).stem
    return content_root / 'sourcefiles' / stem / f'{stem}.qc'


def model_cache(output: SourceIOPropModelNode) -> ExportCache | None:
    """The output's export cache, if enabled.

    It is stored as ``<qc stem>.sourceio-cache.json`` next to the QC.
    """
    if not output.use_export_cache:
        return None
    try:
        qc_path = source_qc_path(root(output.content_root, 'content root'), output.model_path)
    except (GraphBuildError, ValueError):
        return None
    return ExportCache(cache_path(qc_path))


def _eyeball_vmts(model: ModelRecipe, material_names) -> ModelRecipe:
    """The model with each eyeball's Blender material name replaced by the VMT name its mesh slots export with."""
    def entry(item):
        eyes = []
        for eye in item.eyeballs:
            if eye.material not in material_names:
                raise GraphBuildError(f'Eyeball {eye.name!r} of {item.name!r}: material {eye.material!r} has no '
                                      'linked VMT node')
            eyes.append(replace(eye, material=material_names[eye.material]))
        return replace(item, eyeballs=tuple(eyes))
    return replace(model, models=tuple(map(entry, model.models)))


# Compiler backends that run the built-in studiomdl
_BUILTIN_BACKENDS = frozenset({'BUILTIN', 'DIRECT'})


@dataclass(frozen=True)
class _FormatSettings:
    geometry_format: str
    encoding_version: int
    model_version: int
    trim_weights: bool


def _collect_checked_model(output: SourceIOPropModelNode, resolver: GraphResolver) -> ModelRecipe:
    """The output's model recipe, minus muted flex shapes, after the checks that need no scene or disk."""
    model = collect_model(output, resolver)
    model = replace(model, models=tuple(map(omit_muted_entry_flexes, model.models)),
                    flex_entries=tuple(map(omit_muted_entry_flexes, model.flex_entries)))
    check_joint_collision(model)
    if not output.native_settings_confirmed:
        raise GraphBuildError('Review geometry up axis, collection merge '
                              'and triangulation (and DMX version for '
                              'DMX graphs) for this saved graph, then '
                              'enable Native settings reviewed')
    return model


def _material_slot_names(materials) -> dict[str, str]:
    """VMT name by Blender material name, so mesh slots resolve through their bound Blender Materials, not VMT
    filenames. Prefers the old same-named choice when multiple recipes provide skins."""
    material_names = {}
    material_paths = {}
    for item in materials:
        name = item.material.name
        stem = PurePosixPath(item.vmt_path).stem
        previous = material_paths.setdefault(stem.casefold(), item.vmt_path)
        if previous.casefold() != item.vmt_path.casefold():
            raise GraphBuildError(
                f'Conflicting material filename {stem!r}: '
                f'{previous!r} and {item.vmt_path!r}')
        if (name not in material_names
                or stem.casefold() == name.casefold()):
            material_names[name] = stem
    return material_names


def _check_geometry_sources(model: ModelRecipe, geometries) -> None:
    for geometry in geometries:
        if geometry.auto_merge and not isinstance(geometry.source, (bpy.types.Collection, tuple)):
            raise GraphBuildError('Auto-merge requires a Collection or Merge Geometry source')
    vca_models = {item.geometry.key for item in model.models if item.directive == 'MODEL'}
    for geometry in geometries:
        if geometry.vertex_animations and geometry.key not in vca_models:
            raise GraphBuildError('Vertex animations require a $model DMX geometry entry')


def _geometry_rigs(model: ModelRecipe, geometries) -> dict:
    """Rig of each geometry (by key); the weights, LOD and collision rig checks run here."""
    rigs = {}
    for geometry in geometries:
        rig = resolve_geometry_rig(geometry.source, geometry.rig)
        joints = bool(model.collision
                      and model.collision.mode == 'JOINTS'
                      and geometry.key == model.collision.geometry.key)
        validate_geometry_weights(geometry.source, rig, joints=joints)
        rigs[geometry.key] = rig
    for lod in model.lods:
        if rigs[lod.source.key] != rigs[lod.geometry.key]:
            raise GraphBuildError('LOD replacement rig must match its source geometry rig')
    if model.collision and model.collision.mode == 'JOINTS':
        model_rigs = {rigs[item.geometry.key] for item in model.models}
        model_rigs.update(rigs[item.key] for group in model.bodygroups for item in group.entries
                          if isinstance(item, GeometryRecipe))
        if rigs[model.collision.geometry.key] not in model_rigs:
            raise GraphBuildError('$collisionjoints rig must be used by a model entry or bodygroup')
    return rigs


def _check_material_slots(geometries, material_names) -> None:
    """Every material slot of a mesh (or beveled curve) must be bound to a linked VMT."""
    for geometry in geometries:
        for obj in geometry_objects(geometry):
            if obj.type != 'MESH' and not (obj.type == 'CURVE' and (obj.data.bevel_depth or obj.data.extrude)):
                continue
            for slot in obj.material_slots:
                if slot.material is not None and slot.material.name not in material_names:
                    raise GraphBuildError(
                        f'No linked VMT bound to {obj.type.lower()} slot '
                        f'{slot.material.name!r} on {obj.name!r}')


def _check_skin_materials(model: ModelRecipe, materials) -> None:
    vmt_stems = {PurePosixPath(item.vmt_path).stem.casefold() for item in materials}
    for family in model.skinfamilies:
        for name in family.materials:
            if name.casefold() not in vmt_stems:
                raise GraphBuildError(f'Skin material {name!r} has no linked VMT recipe')


def _cdmaterials(model: ModelRecipe, materials) -> tuple[str, ...]:
    """The model's own $cdmaterials, then the directory of each linked VMT."""
    explicit = list(model.material_dirs)
    for item in materials:
        directory = str(PurePosixPath(item.vmt_path).parent.relative_to('materials'))
        if directory != '.' and directory not in explicit:
            explicit.append(directory)
    return tuple(explicit)


def _geometry_files(qc_path: Path, geometries, geometry_format: str) -> tuple[tuple[object, Path], ...]:
    extension = geometry_format.lower()
    return tuple((item, qc_path.parent.joinpath(*PurePosixPath(f'{item.key}.{extension}').parts))
                 for item in geometries)


def _format_settings(output: SourceIOPropModelNode, geometry_format: str, geometries) -> _FormatSettings:
    """DMX encoding/model versions (SMD has none) and weight trimming of the output's geometry format."""
    if geometry_format == 'DMX' and output.compiler_backend in _BUILTIN_BACKENDS:
        # The built-in studiomdl reads every DMX version and reduces the weights to 3 itself (or fits them)
        return _FormatSettings('DMX', *BUILTIN_DMX_VERSIONS, trim_weights=False)
    if geometry_format == 'DMX':
        encoding_version = int(output.dmx_encoding_version)
        model_version = int(output.dmx_model_version)
        validate_versions(encoding_version, model_version)
        return _FormatSettings('DMX', encoding_version, model_version, output.dmx_trim_weights)
    if any(item.vertex_animations or item.stereo_balance_groups
           or (item.auto_merge and not isinstance(item.source, tuple)) for item in geometries):
        raise GraphBuildError('Vertex animations, stereo balance and collection auto-merge require DMX geometry')
    return _FormatSettings(geometry_format, 0, 0, output.dmx_trim_weights)


def _plan_assets(model: ModelRecipe, materials, rigs, nodes, qc_path: Path, game_root: Path):
    """Material files plus the SFM rig script, the VRD and the procedural constraints file the model needs."""
    assets = material_artifacts(materials, game_root)
    if model.sfm_rig is not None:
        assets += (_sfm_rig_script(model, rigs, game_root),)
    if model.procedural_bones or model.aim_constraints:
        assets += (_procedural_bones_vrd(model, rigs, qc_path),)
    if model.axis_interps:
        text = render_axis_interp(model.axis_interps, dict(model.bone_names), model.scale)
        assets += ((qc_path.with_suffix('.prc'), text.encode('utf-8')),)
    protect_source_textures(assets, nodes)
    return assets


def _is_planned_output(node, output) -> bool:
    """Another model output that is set up enough to export."""
    return bool(node != output and isinstance(node, SourceIOPropModelNode)
                and node.model_path.strip() and node.game_root.strip()
                and (node.inputs['Models'].is_linked or node.inputs['Bodygroups'].is_linked))


def _sibling_plan(sibling: SourceIOPropModelNode, game_root: Path) -> BuildPlan | None:
    """The sibling's plan, or None when it writes to another game root."""
    try:
        if root(sibling.game_root, 'game root') != game_root:
            return None
        return plan_model(sibling, check_shared=False, cache=model_cache(sibling))
    except GraphBuildError as exc:
        raise GraphBuildError(f'{sibling.name}: {exc}') from exc


def _check_sibling_outputs(output: SourceIOPropModelNode, plan: BuildPlan) -> None:
    """No other model output of the graph may share this one's output paths or write a different file to one of its
    asset paths."""
    own_assets = dict(plan.assets)
    for sibling in output.id_data.nodes:
        if not _is_planned_output(sibling, output):
            continue
        other = _sibling_plan(sibling, plan.game_root)
        if other is None:
            continue
        if other.model_file == plan.model_file or other.qc_path == plan.qc_path:
            raise GraphBuildError(
                f'Model outputs {output.name!r} and {sibling.name!r} share an output path')
        for destination, data in other.assets:
            if destination in plan.cached_assets:
                # Reused from disk: nothing new is written there.
                continue
            if destination in own_assets and destination in other.cached_assets:
                # Compare cached bytes only when paths overlap.
                data = destination.read_bytes()
            if destination in own_assets and own_assets[destination] != data:
                raise GraphBuildError(
                    f'Conflicting material recipes at {destination} '
                    f'between {output.name!r} and {sibling.name!r}')


def plan_model(output: SourceIOPropModelNode, *, check_shared: bool = True,
               encode_textures: bool = True,
               cache: ExportCache | None = None) -> BuildPlan:
    """Build the export plan.

    ``encode_textures=False`` leaves VTF artifacts empty (mesh-only export);
    with a ``cache``, textures unchanged since the last export are not
    encoded either.
    """
    resolver = GraphResolver()
    texture_keys, cached_assets = {}, set()
    if not encode_textures:
        stub_textures(resolver, output)
        # Asset comparison is meaningless with empty textures.
        check_shared = False
    elif cache is not None:
        texture_keys, cached_assets = cached_textures(
            resolver, output, root(output.game_root, 'game root'), cache)
    try:
        model = _collect_checked_model(output, resolver)
        content_root = root(output.content_root, 'content root')
        game_root = root(output.game_root, 'game root')
        qc_path = source_qc_path(content_root, model.model_path)
        nodes = tuple(resolver.upstream(output))
        materials = linked_materials(resolver, nodes)
        material_names = _material_slot_names(materials)
        model = _eyeball_vmts(model, material_names)
        geometries = model.geometries()
        _check_geometry_sources(model, geometries)
        rigs = _geometry_rigs(model, geometries)
        _check_material_slots(geometries, material_names)
        _check_skin_materials(model, materials)
        explicit = _cdmaterials(model, materials)
        # Direct export writes no mesh files; its plan follows the DMX route (the QC route equivalent of the preview,
        # flex and vertex animation checks)
        direct = output.compiler_backend == 'DIRECT'
        geometry_format = 'DMX' if direct else output.geometry_format
        geometry = _geometry_files(qc_path, geometries, geometry_format)
        paths = {item.key: path.relative_to(qc_path.parent).as_posix() for item, path in geometry}
        settings = _format_settings(output, geometry_format, geometries)
        render = bpy.context.scene.render
        qc_text = render_qc(model, explicit, paths,
                            vertex_animation_fps=render.fps / render.fps_base,
                            up_axis=output.dmx_up_axis)
        assets = _plan_assets(model, materials, rigs, nodes, qc_path, game_root)
        flex_sources = _flex_sources(model, settings.geometry_format)
        plan = BuildPlan(
            model, content_root, game_root, qc_path, settings.geometry_format, settings.encoding_version,
            settings.model_version, output.dmx_up_axis, output.compiler_backend, output.compiler_command,
            output.bst_engine_root, geometry, assets, qc_text, tuple(material_names.items()), flex_sources,
            cached_assets=frozenset(cached_assets), texture_keys=tuple(texture_keys.items()),
            trim_weights=settings.trim_weights, material_dirs=explicit,
            direct_issues=_direct_issues(model) if direct else (),
            fit_weight_poses=output.fit_weight_poses if output.compiler_backend in _BUILTIN_BACKENDS else 0,
            keep_vmts=output.keep_existing_vmts, used_bones=_used_bones(model, geometries, rigs))
        if check_shared:
            _check_sibling_outputs(output, plan)
        return plan
    except (ValueError, KeyError, TypeError) as exc:
        raise GraphBuildError(str(exc)) from exc


def graph_vmt_nodes(output: SourceIOPropModelNode) -> dict[str, tuple[bpy.types.Node, str]]:
    """(VMT node, VMT text) of every material the output's graph links, by lower-case VMT filename stem; textures
    aren't encoded."""
    resolver = GraphResolver()
    stub_textures(resolver, output)
    try:
        materials = [(node, resolver(node.outputs['Material'])) for node in resolver.upstream(output)
                     if isinstance(node, VMT_NODE_TYPES)]
    except (ValueError, KeyError, TypeError) as exc:
        raise GraphBuildError(str(exc)) from exc
    return {PurePosixPath(item.vmt_path).stem.casefold(): (node, item.vmt_text) for node, item in materials
            if isinstance(item, MaterialRecipe)}


def graph_jiggles(output: SourceIOPropModelNode) -> tuple[JiggleBoneRecipe, ...]:
    """Jiggle bone recipes of the output's graph."""
    resolver = GraphResolver()
    try:
        recipes = [resolver(node.outputs[0]) for node in resolver.upstream(output)
                   if node.bl_idname in ('SourceIOJiggleBoneNode', 'SourceIOJiggleChainNode') and not node.mute]
    except (ValueError, KeyError, TypeError) as exc:
        raise GraphBuildError(str(exc)) from exc
    rules = tuple(expand_jiggle_chains(recipes))
    if len({rule.bone.casefold() for rule in rules}) != len(rules):
        raise GraphBuildError("A bone can have only one jiggle rule")
    return rules


def graph_eyeballs(output: SourceIOPropModelNode) -> tuple[EyeballRecipe, ...]:
    """Eyeball recipes of the output's $model entries, in the order studiomdl stores them."""
    try:
        models = many_inputs(output, "Models", GraphResolver(), ModelEntryRecipe)
    except (ValueError, KeyError, TypeError) as exc:
        raise GraphBuildError(str(exc)) from exc
    return tuple(eye for entry in models for eye in entry.eyeballs)


# DMX binary encoding and model format written for the built-in studiomdl (the newest SourceIO writes)
BUILTIN_DMX_VERSIONS = (5, 18)


def store_direct_issues(output: SourceIOPropModelNode, issues) -> None:
    """Keep the last direct export check on the output node, which draws it."""
    output.direct_issues = '\n'.join(f'{issue.severity}\t{issue.message}' for issue in issues)
    output.direct_checked = True
