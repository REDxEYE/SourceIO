"""Resolve one model output, preview its manifest and build its artifacts."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from struct import error as StructError
from uuid import uuid4

import bpy

from SourceIO.blender_bindings.source1.model_export.compiler import (
    CompilationError, builtin_studiomdl, compile_builtin, compile_direct, compile_model, compile_with_source_tools,
    direct_command, validate_source_tools_compiler)
from SourceIO.blender_bindings.source1.model_export.direct_build import (
    AdvancedFlex, Issue, build_model, check_joint_collision, direct_support, parse_advanced_flex)
from SourceIO.blender_bindings.source1.model_export.dmx_axis import (
    orient_capture)
from SourceIO.blender_bindings.source1.model_export.dmx_builder import (
    _validate_versions, write_dmx, write_vca_sequences)
from SourceIO.blender_bindings.source1.model_export.dmx_capture import (
    capture_geometry, capture_vertex_animations, export_shape_keys)
from SourceIO.blender_bindings.source1.model_export.dmx_merge import (
    merge_collection_capture)
from SourceIO.blender_bindings.source1.model_export.dmx_stereo import (
    derive_rule_shapes)
from SourceIO.blender_bindings.source1.model_export.dmx_transform import (
    transform_capture)
from SourceIO.blender_bindings.source1.model_export.geometry_rig import (
    resolve_geometry_rig, validate_geometry_weights)
from SourceIO.blender_bindings.source1.model_export.material_assets import (
    BinaryArtifact, ExternalTextureSourceRecipe, ImageSourceRecipe,
    MaterialRecipe, VTFRecipe, bake_procedural, material_asset_path, texture_pixels)
from SourceIO.blender_bindings.source1.model_export.procedural_bones import (
    JiggleBoneRecipe, helper_rows, render_vrd)
from SourceIO.blender_bindings.source1.model_export.procedural_constraints import render_aims, render_axis_interp
from SourceIO.blender_bindings.source1.model_export.prop_qc import (
    FlexControllerRecipe, GeometryRecipe, ModelRecipe, eyes_attachment_aim, parse_bone_table,
    render_qc)
from SourceIO.blender_bindings.source1.model_export.sfm_rig import (
    SCRIPT_DIRECTORY, render_sfm_rig, script_name)
from SourceIO.blender_bindings.source1.model_export.smd_builder import (
    write_smd)
from SourceIO.blender_bindings.utils.bpy_utils import is_blender_5
from SourceIO.library.source1.model_package import package_model
from SourceIO.library.models.mdl.structs.header import MdlHeaderV44
from SourceIO.library.utils.file_utils import FileBuffer
from .export_cache import (ExportCache, cache_path, geometry_fingerprint,
                           node_fingerprint)
from .nodes.base_node import SourceIOTextureTreeNode
from .nodes.material_nodes import (SourceIOExternalTextureNode,
                                   SourceIOImageSourceNode,
                                   SourceIOVTFOutputNode, VMT_NODE_TYPES)
from .nodes.procedural_bone_nodes import armature_rest_bones
from .nodes.prop_nodes import (SourceIOModelEntryNode,
                               SourceIOPropGeometryNode,
                               SourceIOPropModelNode, collect_model)


class GraphBuildError(RuntimeError):
    pass


class GraphResolver:
    """Compute each upstream output once, preserving multi-input link order."""

    def __init__(self):
        self.cache = {}
        self.pixels = {}
        self.active = set()

    def pixels_for(self, value):
        if not isinstance(value, (ImageSourceRecipe, ExternalTextureSourceRecipe)):
            return value
        if value not in self.pixels:
            self.pixels[value] = texture_pixels(value)
        return self.pixels[value]

    def __call__(self, socket):
        if not socket.is_output:
            if not socket.links:
                return getattr(socket, 'default_value', None)
            if len(socket.links) != 1:
                raise GraphBuildError(
                    f'{socket.node.name}: {socket.name} needs one input')
            return self(socket.links[0].from_socket)
        node = socket.node
        key = (node, socket)
        if key in self.cache:
            return self.cache[key]
        if node in self.active:
            raise GraphBuildError(f'Cycle detected at {node.name}')
        self.active.add(node)
        try:
            if node.type == 'REROUTE':
                result = self(node.inputs[0])
            elif node.mute:
                link = next((item for item in node.internal_links
                             if item.to_socket == socket), None)
                if link is None:
                    raise GraphBuildError(
                        f'{node.name}: muted output has no bypass')
                result = self(link.from_socket)
            elif callable(getattr(node, 'recipe', None)):
                result = node.recipe(self)
            elif callable(getattr(node, 'process', None)):
                inputs = {item.name: self.pixels_for(self(item)) for item in node.inputs}
                if not getattr(node, 'accepts_procedural', False):
                    inputs = bake_procedural(inputs)
                try:
                    values = node.process(inputs) or {}
                except ValueError as exc:
                    # Texture ops raise ValueError without their node name; Export and Update Preview report
                    # GraphBuildError. Flex nodes name themselves and their callers catch ValueError.
                    if not isinstance(node, SourceIOTextureTreeNode):
                        raise
                    raise GraphBuildError(f'{node.name}: {exc}') from exc
                for output in node.outputs:
                    if output.name in values:
                        self.cache[(node, output)] = values[output.name]
                result = self.cache.get(key)
            else:
                raise GraphBuildError(
                    f'{node.name} is not an export graph node')
            if result is None:
                raise GraphBuildError(
                    f'{node.name}: output {socket.name} is unavailable')
            self.cache[key] = result
            return result
        finally:
            self.active.remove(node)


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

    @property
    def model_file(self) -> Path:
        return self.game_root / self.model.model_path

    def manifest(self) -> str:
        direct = self.compiler_backend == 'DIRECT'
        if direct:
            lines = [f'Compiled model: {self.model_file}',
                     'Direct export: built in memory, no QC or mesh files are written '
                     f'(the QC below is the QC route equivalent); up axis: {self.up_axis}']
            lines.extend(f'{issue.severity.capitalize()}: {issue.message}' for issue in self.direct_issues)
        else:
            lines = [f'QC: {self.qc_path}', f'Compiled model: {self.model_file}',
                     f'Geometry format: {self.geometry_format}']
        if self.model.scale != 1.0:
            lines.append(f'Model scale: {self.model.scale:g}')
        eyeballs = [eye for entry in self.model.models for eye in entry.eyeballs]
        if eyeballs and self.model.eye_position is None:
            lines.append('Warning: no eye position: unless an Attachment node named eyes sets it, the eyes attachment '
                         'sits between the eyeballs facing forward ("Place eye position" on the model output)')
        elif eyeballs and eyes_attachment_aim(eyeballs, self.model.eye_position) is None:
            lines.append('Warning: the eye position is not in front of the eyes: unless an Attachment node named '
                         'eyes sets it, the eyes attachment there faces forward')
        lines.extend(f'Bone rename: {source} -> {target}'
                     for source, target in self.model.bone_names
                     if source != target)
        if not direct:
            if self.geometry_format == 'DMX':
                lines.append(f'DMX encoding/model: {self.encoding_version}/'
                             f'{self.model_version}; up axis: {self.up_axis}')
            else:
                lines.append(f'SMD up axis: {self.up_axis}')
            for geometry, path in self.geometry:
                lines.append(f'Geometry: {path}')
                clip_directory = path.with_suffix('')
                lines.extend(f'Vertex animation: '
                             f'{clip_directory / f"vcaanim_{clip.name}.dmx"}'
                             for clip in geometry.vertex_animations
                             if clip.export_sequence)
        lines.extend(f'Asset: {path}' for path, _ in self.assets)
        for item in self.flex_sources:
            lines.append(f'Flex controllers: {item.label} -> {item.key}')
            lines.extend(f'    {line}' for line in item.detail)
        return '\n'.join(lines) + '\n\n' + self.qc_text


def _root(value: str, label: str) -> Path:
    if not value.strip():
        raise GraphBuildError(f'Configure {label} on the model output')
    if value.startswith('//') and not bpy.data.filepath:
        raise GraphBuildError(
            f'{label} uses a blend-relative path; save the .blend first')
    path = Path(bpy.path.abspath(value)).resolve()
    if path.exists() and not path.is_dir():
        raise GraphBuildError(f'{label} is not a directory: {path}')
    return path


_progress = None


class export_progress:
    """Drive Blender's progress indicator for one export action.

    Uses ``WindowManager.progress_*``. Export steps call ``_tick()``; the
    step total is an estimate, values past it are clamped.
    """

    def __init__(self, window_manager, total):
        self.window_manager = window_manager
        self.total = max(int(total), 1)
        self.done = 0

    def __enter__(self):
        global _progress
        self.window_manager.progress_begin(0, self.total)
        _progress = self
        return self

    def __exit__(self, *exc):
        global _progress
        _progress = None
        self.window_manager.progress_end()
        return False

    def step(self):
        self.done += 1
        self.window_manager.progress_update(min(self.done, self.total))


def _tick():
    if _progress is not None:
        _progress.step()


def _upstream_nodes(output):
    seen = set()
    queue = [output]
    while queue:
        node = queue.pop()
        if node in seen:
            continue
        seen.add(node)
        yield node
        for socket in node.inputs:
            queue.extend(link.from_node for link in socket.links)


def _artifacts(materials: tuple[MaterialRecipe, ...], game_root: Path):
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


def _protect_source_textures(assets, nodes):
    """Never write a VTF over an image used by this graph."""
    source_files = set()
    for node in nodes:
        if isinstance(node, SourceIOExternalTextureNode):
            source_path = node.source_path
        elif (isinstance(node, SourceIOImageSourceNode)
              and node.image is not None):
            source_path = node.image.filepath
        else:
            continue
        if source_path:
            source_files.add(Path(bpy.path.abspath(source_path)).resolve())
    for destination, _ in assets:
        if (destination.suffix.lower() == '.vtf'
                and destination.resolve() in source_files):
            raise GraphBuildError(f'VTF output would overwrite source '
                                  f'image {destination}; choose a '
                                  'different VTF path')


def _geometry_objects(geometry):
    if isinstance(geometry.source, bpy.types.Collection):
        return geometry.source.all_objects
    return (geometry.source,)


def _flex_shape_names(geometry) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        shape.name for obj in _geometry_objects(geometry)
        if obj.type == 'MESH' and obj.data.shape_keys
        for shape in export_shape_keys(obj.data.shape_keys)))


def _muted_flex_names(geometry):
    return {obj.name: {shape.name for shape in obj.data.shape_keys.key_blocks[1:] if shape.mute}
            for obj in _geometry_objects(geometry) if obj.type == 'MESH' and obj.data.shape_keys}


def _omit_muted_entry_flexes(entry):
    if not (entry.flex_controllers or entry.flex_rule_set is not None or entry.flex_controller_source):
        return entry
    muted = set().union(*_muted_flex_names(entry.geometry).values())
    if not muted:
        return entry
    muted.difference_update(active := _flex_shape_names(entry.geometry))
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
    muted_names = set().union(*muted.values()) - set(_flex_shape_names(geometry))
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


def _advanced_flex_text(text, geometry):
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
    for obj in _geometry_objects(geometry):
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


def _flex_sources(model: ModelRecipe,
                  geometry_format: str) -> tuple[FlexSource, ...]:
    signatures = {}
    result = []
    for entry in model.models + model.flex_entries:
        key = entry.geometry.key
        rule_signature = None
        if entry.flex_rule_set is not None:
            rule_signature = (entry.flex_rule_set.geometry.key,
                              entry.flex_rule_set.geometry.source,
                              entry.flex_rule_set.controls,
                              entry.flex_rule_set.rules)
        signature = (entry.flex_controller_source, entry.flex_controllers,
                     rule_signature)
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
        shapes = set(_flex_shape_names(entry.geometry))
        if not shapes:
            raise GraphBuildError(f'Flex geometry {key!r} has no shape keys')
        if entry.flex_rule_set is not None:
            _validate_flex_rules(entry)
            rule_count = len(entry.flex_rule_set.rules)
            result.append(FlexSource(
                key, f'{entry.name} ({rule_count} graph rules)',
                _rule_set_lines(entry.flex_rule_set)))
            continue
        if entry.flex_controllers:
            raw_names = {raw for control in entry.flex_controllers
                         for raw in control.raw_names}
            missing = raw_names - shapes
            if missing:
                raise GraphBuildError(f'Flex shape keys not found on '
                                      f'geometry {key!r}: '
                                      f'{", ".join(sorted(missing))}')
            control_count = len(entry.flex_controllers)
            result.append(FlexSource(
                key, f'{entry.name} ({control_count} node controls)'))
            continue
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
        result.append(FlexSource(key, name))
    return tuple(result)


def _model_armature(model: ModelRecipe, rigs, feature: str):
    """The one armature used by the output's model entries and bodygroups."""
    keys = [item.geometry.key for item in model.models]
    keys.extend(item.key for group in model.bodygroups for item in group.entries if isinstance(item, GeometryRecipe))
    armatures = tuple(dict.fromkeys(rigs[key] for key in keys if rigs[key] is not None))
    if len(armatures) != 1:
        raise GraphBuildError(f'{feature} needs the model entries to use exactly one armature')
    return armatures[0]


def _sfm_rig_script(model: ModelRecipe, rigs,
                    game_root: Path) -> tuple[Path, bytes]:
    """The SFM IK rig script of a model.

    It is validated against the armature of the model's $model/$body
    entries.
    """
    armature = _model_armature(model, rigs, 'SFM IK rig')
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
        armature = _model_armature(model, rigs, 'Procedural bones')
        text = render_vrd(model.procedural_bones, armature_rest_bones(armature), names, model.scale)
    text += render_aims(model.aim_constraints, names, model.scale)
    return qc_path.with_suffix('.vrd'), text.encode('utf-8')


def _advanced_flex(model: ModelRecipe) -> tuple[dict[str, AdvancedFlex], dict[str, str]]:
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
                _advanced_flex_text(text.as_string(), entry.geometry))
        except ValueError as exc:
            errors[name] = str(exc)
    return parsed, errors


def _direct_issues(model: ModelRecipe) -> tuple[Issue, ...]:
    """``direct_support`` of a model, with its advanced flex Texts checked."""
    return direct_support(model, advanced_errors=_advanced_flex(model)[1])


def _stub_textures(resolver, root_node):
    """Resolve VTF Output nodes to path-only recipes.

    VMTs then render without encoding any texture.
    """
    for node in _upstream_nodes(root_node):
        if isinstance(node, SourceIOVTFOutputNode):
            try:
                path = material_asset_path(node.vtf_name, '.vtf')
            except ValueError as exc:
                raise GraphBuildError(f'{node.name}: {exc}') from exc
            resolver.cache[(node, node.outputs['VTF'])] = VTFRecipe(
                BinaryArtifact(path, b''))


def _cached_textures(resolver, root_node, game_root: Path,
                     cache: ExportCache):
    """Stub VTF Outputs whose fingerprint matches the file on disk.

    Returns (fingerprints of the other outputs, stubbed paths).
    """
    keys, cached = {}, set()
    outputs = []
    counts = {}
    for node in _upstream_nodes(root_node):
        if not isinstance(node, SourceIOVTFOutputNode):
            continue
        try:
            relative = material_asset_path(node.vtf_name, '.vtf')
        except ValueError as exc:
            raise GraphBuildError(f'{node.name}: {exc}') from exc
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
        qc_path = source_qc_path(_root(output.content_root, 'content root'), output.model_path)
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
        _stub_textures(resolver, output)
        # Asset comparison is meaningless with empty textures.
        check_shared = False
    elif cache is not None:
        texture_keys, cached_assets = _cached_textures(
            resolver, output, _root(output.game_root, 'game root'), cache)
    try:
        model = collect_model(output, resolver)
        model = replace(model, models=tuple(map(_omit_muted_entry_flexes, model.models)),
                        flex_entries=tuple(map(_omit_muted_entry_flexes, model.flex_entries)))
        check_joint_collision(model)
        if not output.native_settings_confirmed:
            raise GraphBuildError('Review geometry up axis, collection merge '
                                  'and triangulation (and DMX version for '
                                  'DMX graphs) for this saved graph, then '
                                  'enable Native settings reviewed')
        content_root = _root(output.content_root, 'content root')
        game_root = _root(output.game_root, 'game root')
        qc_path = source_qc_path(content_root, model.model_path)
        nodes = tuple(_upstream_nodes(output))
        materials = []
        for node in nodes:
            if isinstance(node, VMT_NODE_TYPES):
                # Encodes the linked VTFs.
                materials.append(resolver(node.outputs['Material']))
                _tick()
        materials = tuple(materials)
        if any(not isinstance(item, MaterialRecipe) for item in materials):
            raise GraphBuildError(
                'A linked Material node returned an invalid recipe')
        materials = tuple(dict.fromkeys(materials))
        # Resolve mesh slots through their bound Blender Materials, not VMT
        # filenames. Prefer the old same-named choice when multiple recipes
        # provide skins.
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
        model = _eyeball_vmts(model, material_names)
        geometries = model.geometries()
        for geometry in geometries:
            if geometry.auto_merge and not isinstance(geometry.source,
                                                      bpy.types.Collection):
                raise GraphBuildError(
                    'Auto-merge requires a Collection geometry source')
        vca_models = {item.geometry.key for item in model.models
                      if item.directive == 'MODEL'}
        for geometry in geometries:
            if geometry.vertex_animations and geometry.key not in vca_models:
                raise GraphBuildError('Vertex animations require a $model '
                                      'DMX geometry entry')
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
                raise GraphBuildError('LOD replacement rig must match its '
                                      'source geometry rig')
        if model.collision and model.collision.mode == 'JOINTS':
            collision_rig = rigs[model.collision.geometry.key]
            model_rigs = {rigs[item.geometry.key] for item in model.models}
            model_rigs.update(rigs[item.key] for group in model.bodygroups for item in group.entries
                              if isinstance(item, GeometryRecipe))
            if collision_rig not in model_rigs:
                raise GraphBuildError('$collisionjoints rig must be used by a model entry or bodygroup')
        for geometry in geometries:
            for obj in _geometry_objects(geometry):
                if obj.type != 'MESH' and not (
                        obj.type == 'CURVE'
                        and (obj.data.bevel_depth or obj.data.extrude)):
                    continue
                for slot in obj.material_slots:
                    if (slot.material is not None
                            and slot.material.name not in material_names):
                        raise GraphBuildError(
                            f'No linked VMT bound to {obj.type.lower()} slot '
                            f'{slot.material.name!r} on {obj.name!r}')
        vmt_stems = {PurePosixPath(item.vmt_path).stem.casefold()
                     for item in materials}
        for family in model.skinfamilies:
            for name in family.materials:
                if name.casefold() not in vmt_stems:
                    raise GraphBuildError(
                        f'Skin material {name!r} has no linked VMT recipe')
        explicit = list(model.material_dirs)
        for item in materials:
            directory = str(PurePosixPath(item.vmt_path).parent.relative_to(
                'materials'))
            if directory != '.' and directory not in explicit:
                explicit.append(directory)
        # Direct export writes no mesh files; its plan follows the DMX route (the QC route equivalent of the preview,
        # flex and vertex animation checks)
        direct = output.compiler_backend == 'DIRECT'
        geometry_format = 'DMX' if direct else output.geometry_format
        extension = geometry_format.lower()
        geometry = tuple(
            (item, qc_path.parent.joinpath(
                *PurePosixPath(f'{item.key}.{extension}').parts))
            for item in geometries)
        paths = {item.key: path.relative_to(qc_path.parent).as_posix()
                 for item, path in geometry}
        trim_weights = output.dmx_trim_weights
        if geometry_format == 'DMX' and output.compiler_backend in {'BUILTIN', 'DIRECT'}:
            # The built-in studiomdl reads every DMX version and reduces the weights to 3 itself (or fits them)
            encoding_version, model_version = BUILTIN_DMX_VERSIONS
            trim_weights = False
        elif geometry_format == 'DMX':
            encoding_version = int(output.dmx_encoding_version)
            model_version = int(output.dmx_model_version)
            _validate_versions(encoding_version, model_version)
        else:
            encoding_version = model_version = 0
            if any(item.vertex_animations or item.stereo_balance_groups
                   or item.auto_merge for item in geometries):
                raise GraphBuildError('Vertex animations, stereo balance and '
                                      'auto-merge require DMX geometry')
        render = bpy.context.scene.render
        qc_text = render_qc(model, tuple(explicit), paths,
                            vertex_animation_fps=render.fps / render.fps_base,
                            up_axis=output.dmx_up_axis)
        assets = _artifacts(materials, game_root)
        if model.sfm_rig is not None:
            assets += (_sfm_rig_script(model, rigs, game_root),)
        if model.procedural_bones or model.aim_constraints:
            assets += (_procedural_bones_vrd(model, rigs, qc_path),)
        if model.axis_interps:
            text = render_axis_interp(model.axis_interps, dict(model.bone_names), model.scale)
            assets += ((qc_path.with_suffix('.prc'), text.encode('utf-8')),)
        _protect_source_textures(assets, nodes)
        flex_sources = _flex_sources(model, geometry_format)
        plan = BuildPlan(model, content_root, game_root, qc_path,
                         geometry_format, encoding_version,
                         model_version, output.dmx_up_axis,
                         output.compiler_backend, output.compiler_command,
                         output.bst_engine_root, geometry, assets, qc_text,
                         tuple(material_names.items()), flex_sources,
                         frozenset(cached_assets),
                         tuple(texture_keys.items()),
                         trim_weights, tuple(explicit),
                         _direct_issues(model) if direct else (),
                         output.fit_weight_poses if output.compiler_backend in {'BUILTIN', 'DIRECT'} else 0,
                         output.keep_existing_vmts)
        if check_shared:
            own_assets = dict(plan.assets)
            for sibling in output.id_data.nodes:
                if sibling == output or not isinstance(sibling,
                                                       SourceIOPropModelNode):
                    continue
                if (not sibling.model_path.strip()
                        or not sibling.game_root.strip()
                        or not (sibling.inputs['Models'].is_linked or sibling.inputs['Bodygroups'].is_linked)):
                    continue
                try:
                    if _root(sibling.game_root, 'game root') != game_root:
                        continue
                    other = plan_model(sibling, check_shared=False,
                                       cache=model_cache(sibling))
                except GraphBuildError as exc:
                    raise GraphBuildError(f'{sibling.name}: {exc}') from exc
                if (other.model_file == plan.model_file
                        or other.qc_path == plan.qc_path):
                    raise GraphBuildError(
                        f'Model outputs {output.name!r} and '
                        f'{sibling.name!r} share an output path')
                for destination, data in other.assets:
                    if destination in plan.cached_assets:
                        # Reused from disk: nothing new is written there.
                        continue
                    if (destination in own_assets
                            and destination in other.cached_assets):
                        # Compare cached bytes only when paths overlap.
                        data = destination.read_bytes()
                    if (destination in own_assets
                            and own_assets[destination] != data):
                        raise GraphBuildError(
                            f'Conflicting material recipes at {destination} '
                            f'between {output.name!r} and {sibling.name!r}')
        return plan
    except (ValueError, KeyError, TypeError) as exc:
        raise GraphBuildError(str(exc)) from exc


def _atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _merged_entry(entry, mesh_name):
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


def _write_if_changed(path: Path, data: bytes) -> bool:
    try:
        if path.read_bytes() == data:
            return False
    except OSError:
        pass
    _atomic_write(path, data)
    return True


def _write_assets(assets, cached=frozenset(), keys=(),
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
            _atomic_write(path, data)
        elif not _write_if_changed(path, data):
            if cache is not None and path in keys:
                # Identical bytes are already on disk.
                cache.record(path, keys[path], written=False)
            continue
        if cache is not None and path in keys:
            cache.record(path, keys[path])


def export_plan(plan: BuildPlan, cache: ExportCache | None = None):
    export_geometry(plan, cache)
    _write_assets(plan.assets, plan.cached_assets, plan.texture_keys, cache, plan.keep_vmts)
    _write_if_changed(plan.qc_path, plan.qc_text.encode('utf-8'))
    _tick()


def export_geometry(plan: BuildPlan, cache: ExportCache | None = None):
    """Write the DMX/SMD meshes (with flex data and VCA sequences) only.

    With a ``cache``, meshes whose inputs and settings are unchanged since
    the last export are skipped.
    """
    entries = {entry.geometry.key: entry
               for entry in plan.model.models + plan.model.flex_entries
               if entry.directive == 'MODEL'}
    for entry in entries.values():
        if (entry.flex_controller_source and bpy.data.texts.get(
                entry.flex_controller_source) is None):
            raise GraphBuildError(f'Flex controller Text '
                                  f'{entry.flex_controller_source!r} was '
                                  'removed during export')
    collision = plan.model.collision
    for geometry, path in plan.geometry:
        _tick()
        source = geometry.source
        rig = geometry.rig
        joints = bool(collision and collision.mode == 'JOINTS'
                      and geometry.key == collision.geometry.key)
        entry = entries.get(geometry.key)
        advanced_text = (
            _advanced_flex_text(bpy.data.texts[entry.flex_controller_source].as_string(), geometry)
            if entry and entry.flex_controller_source else None)
        key = None
        if cache is not None:
            settings = (plan.geometry_format, plan.encoding_version,
                        plan.model_version, plan.up_axis, plan.model.scale,
                        plan.model.bone_names, plan.material_names, joints,
                        repr(entry), plan.trim_weights, advanced_text)
            try:
                key = geometry_fingerprint(
                    geometry, resolve_geometry_rig(source, rig), settings)
            except (ValueError, TypeError, RuntimeError,
                    ReferenceError) as exc:
                # The scene changed since planning, e.g. a deleted object.
                raise GraphBuildError(
                    f'Geometry {geometry.key!r} changed during export: '
                    f'{exc}') from exc
            if cache.fresh(path, key):
                continue
        if plan.geometry_format == 'SMD':
            try:
                capture = capture_geometry(
                    source, rig, material_names=dict(plan.material_names),
                    include_shapes=False)
                capture = transform_capture(capture, plan.model.scale,
                                            dict(plan.model.bone_names))
                capture = orient_capture(capture, plan.up_axis)
                write_smd(capture, path, joints=joints)
            except (ValueError, TypeError) as exc:
                raise GraphBuildError(
                    f'Native SMD {geometry.key!r}: {exc}') from exc
            if cache is not None:
                cache.record(path, key)
            continue
        try:
            options = dict(
                material_names=dict(plan.material_names),
                stereo_balance_groups=dict(geometry.stereo_balance_groups))
            if geometry.vertex_animations:
                capture = capture_vertex_animations(
                    source, geometry.vertex_animations, rig, **options)
            else:
                capture = capture_geometry(source, rig, **options)
            if geometry.auto_merge:
                capture = merge_collection_capture(capture)
                entry = _merged_entry(entry, capture.source_name)
            if entry is not None and entry.flex_rule_set is not None:
                capture = derive_rule_shapes(capture,
                                             entry.flex_rule_set.rules)
            capture = transform_capture(capture, plan.model.scale,
                                        dict(plan.model.bone_names))
            capture = orient_capture(capture, plan.up_axis)
            write_dmx(capture, path, encoding_version=plan.encoding_version,
                      model_version=plan.model_version, entry=entry,
                      advanced_text=advanced_text,
                      trim_weights=plan.trim_weights)
            if any(clip.export_sequence
                   for clip in geometry.vertex_animations):
                write_vca_sequences(capture, path.with_suffix(''),
                                    encoding_version=plan.encoding_version,
                                    model_version=plan.model_version)
        except (ValueError, TypeError) as exc:
            raise GraphBuildError(
                f'Native DMX {geometry.key!r}: {exc}') from exc
        if cache is not None:
            cache.record(path, key)


def build_direct(plan: BuildPlan):
    """The pylib.studiomdl Model of a plan (direct export): meshes and flexes are captured like the DMX route's,
    nothing is written."""
    studiomdl = builtin_studiomdl()
    model = plan.model
    advanced, errors = _advanced_flex(model)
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
        _tick()
        key = geometry.key
        try:
            rigs[key] = resolve_geometry_rig(geometry.source, geometry.rig)
            capture = capture_geometry(geometry.source, geometry.rig, material_names=dict(plan.material_names),
                                       stereo_balance_groups=dict(geometry.stereo_balance_groups),
                                       include_shapes=key in mesh_keys)
            if geometry.auto_merge:
                capture = merge_collection_capture(capture)
                if key in entries:
                    entries[key] = _merged_entry(entries[key], capture.source_name)
            entry = entries.get(key)
            if key in mesh_keys and entry is not None and entry.flex_rule_set is not None:
                capture = derive_rule_shapes(capture, entry.flex_rule_set.rules)
            capture = transform_capture(capture, model.scale, dict(model.bone_names))
            captures[key] = orient_capture(capture, plan.up_axis)
        except (ValueError, TypeError, ReferenceError) as exc:
            raise GraphBuildError(f'Direct export {key!r}: {exc}') from exc
    helpers = ()
    if model.procedural_bones:
        armature = _model_armature(model, rigs, 'Procedural bones')
        helpers = helper_rows(model.procedural_bones, armature_rest_bones(armature),
                              dict(model.bone_names), model.scale)
    try:
        return build_model(studiomdl, model, captures, material_dirs=plan.material_dirs, helpers=helpers,
                           advanced=advanced, entries=entries, fit_weight_poses=plan.fit_weight_poses,
                           up_axis=plan.up_axis)
    except (ValueError, KeyError, studiomdl.StudioMdlError) as exc:
        raise GraphBuildError(f'Direct export: {exc}') from exc


def export_materials(output: SourceIOPropModelNode,
                     cache: ExportCache | None = None) -> tuple[Path, ...]:
    """Write every linked VMT and VTF of a model output.

    Meshes, flexes and the QC are untouched.
    """
    game_root = _root(output.game_root, 'game root')
    resolver = GraphResolver()
    keys, cached = ({}, set()) if cache is None else _cached_textures(
        resolver, output, game_root, cache)
    try:
        materials = []
        for node in _upstream_nodes(output):
            if isinstance(node, VMT_NODE_TYPES):
                materials.append(resolver(node.outputs['Material']))
                _tick()
        materials = tuple(dict.fromkeys(materials))
    except (ValueError, KeyError, TypeError) as exc:
        raise GraphBuildError(str(exc)) from exc
    if not materials:
        raise GraphBuildError(f'{output.name}: no VMT nodes are linked')
    if any(not isinstance(item, MaterialRecipe) for item in materials):
        raise GraphBuildError(
            'A linked Material node returned an invalid recipe')
    assets = _artifacts(materials, game_root)
    _protect_source_textures(assets, _upstream_nodes(output))
    _write_assets(assets, frozenset(cached), tuple(keys.items()), cache, output.keep_existing_vmts)
    return tuple(path for path, _ in assets)


def sync_vmt(material_node) -> tuple[Path, ...]:
    """Write only this node's VMT text (no texture encoding).

    It goes to the game root of every model output using the node.
    """
    tree = material_node.id_data
    outputs = [node for node in tree.nodes
               if isinstance(node, SourceIOPropModelNode)
               and material_node in set(_upstream_nodes(node))]
    if not outputs:
        raise GraphBuildError(f'{material_node.name}: connect it to a '
                              'Source 1 model output first')
    resolver = GraphResolver()
    _stub_textures(resolver, material_node)
    try:
        material = resolver(material_node.outputs['Material'])
    except (ValueError, KeyError, TypeError) as exc:
        raise GraphBuildError(str(exc)) from exc
    written = []
    for root in dict.fromkeys(_root(output.game_root, 'game root')
                              for output in outputs):
        path = root.joinpath(*PurePosixPath(material.vmt_path).parts)
        _atomic_write(path, material.vmt_text.encode('utf-8'))
        written.append(path)
    return tuple(written)


def graph_vmts(output: SourceIOPropModelNode) -> dict[str, str]:
    """VMT text of every material the output's graph links, by lower-case VMT filename stem; textures aren't
    encoded."""
    resolver = GraphResolver()
    _stub_textures(resolver, output)
    try:
        materials = [resolver(node.outputs['Material']) for node in _upstream_nodes(output)
                     if isinstance(node, VMT_NODE_TYPES)]
    except (ValueError, KeyError, TypeError) as exc:
        raise GraphBuildError(str(exc)) from exc
    return {PurePosixPath(item.vmt_path).stem.casefold(): item.vmt_text for item in materials
            if isinstance(item, MaterialRecipe)}


def graph_jiggles(output: SourceIOPropModelNode) -> tuple[JiggleBoneRecipe, ...]:
    """Jiggle bone recipes of the output's graph."""
    resolver = GraphResolver()
    try:
        recipes = [resolver(node.outputs[0]) for node in _upstream_nodes(output)
                   if node.bl_idname == 'SourceIOJiggleBoneNode' and not node.mute]
    except (ValueError, KeyError, TypeError) as exc:
        raise GraphBuildError(str(exc)) from exc
    return tuple(item for item in recipes if isinstance(item, JiggleBoneRecipe))


# DMX binary encoding and model format written for the built-in studiomdl (the newest SourceIO writes)
BUILTIN_DMX_VERSIONS = (5, 18)


def compile_plan(plan: BuildPlan, cache: ExportCache | None = None) -> str:
    # Validate the backend before writing anything
    if plan.compiler_backend == 'COMMAND':
        argv = direct_command(plan.qc_path, plan.game_root,
                              plan.compiler_command)
    elif plan.compiler_backend in {'BUILTIN', 'DIRECT'}:
        builtin_studiomdl()
    else:
        engine = _root(plan.bst_engine_root, 'BST engine root')
        state = validate_source_tools_compiler(plan.game_root, engine)
    if plan.compiler_backend == 'DIRECT':
        errors = [issue.message for issue in plan.direct_issues if issue.severity == 'ERROR']
        if errors:
            error = CompilationError("Direct export can't build this model:\n" + '\n'.join(
                f'- {message}' for message in errors))
            error.log = str(error)
            raise error
        model = build_direct(plan)
        # Materials, the SFM rig and the VRD are written as for the QC route; meshes and the QC are not
        _write_assets(plan.assets, plan.cached_assets, plan.texture_keys, cache, plan.keep_vmts)
        _tick()
    else:
        export_plan(plan, cache)
    model_file = plan.model_file
    before = model_file.stat().st_mtime_ns if model_file.is_file() else None
    if plan.compiler_backend == 'COMMAND':
        output = compile_direct(plan.qc_path, argv)
    elif plan.compiler_backend == 'BUILTIN':
        output = compile_builtin(plan.qc_path, plan.game_root, plan.fit_weight_poses)
    elif plan.compiler_backend == 'DIRECT':
        output = compile_model(model, plan.game_root)
    else:
        output = compile_with_source_tools(plan.qc_path, plan.game_root,
                                           engine, state)
    if not model_file.is_file() or model_file.stat().st_mtime_ns == before:
        detail = f'\n{output}' if output else ''
        raise CompilationError(f'Compiler returned without updating '
                               f'{model_file}{detail}')
    return output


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


class _GraphAction(bpy.types.Operator):
    output_node: bpy.props.StringProperty()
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
        upstream = tuple(_upstream_nodes(output))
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
                    node.resize_warning for node in _upstream_nodes(output)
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
            if self.action == 'MATERIALS':
                written = export_materials(output, cache)
                self.report({'INFO'}, f'Material files under '
                                      f'{output.game_root}: {len(written)}'
                                      f'{self._cache_note(cache)}')
                return {'FINISHED'}
            if self.action == 'MESHES':
                plan = plan_model(output, encode_textures=False)
                export_geometry(plan, cache)
                self.report({'INFO'}, f'Mesh files: {len(plan.geometry)}'
                                      f'{self._cache_note(cache)}')
                return {'FINISHED'}
            if self.action == 'CHECK':
                plan = plan_model(output, encode_textures=False)
                store_direct_issues(output, plan.direct_issues)
                errors = sum(issue.severity == 'ERROR' for issue in plan.direct_issues)
                self.report({'WARNING' if errors else 'INFO'},
                            f'Direct export: {errors} errors, {len(plan.direct_issues) - errors} warnings'
                            if plan.direct_issues else 'Direct export supports everything in this model')
                return {'FINISHED'}
            # The preview only needs texture paths, never the encoded VTF
            # data.
            plan = plan_model(output,
                              encode_textures=self.action != 'PREVIEW',
                              cache=cache)
            if plan.compiler_backend == 'DIRECT':
                store_direct_issues(output, plan.direct_issues)
            if self.action == 'PREVIEW':
                text = preview_text(f'SourceIO export preview - {output.name}')
                text.clear()
                text.write(plan.manifest())
                for path, data in plan.assets:
                    kind = {'.vmt': 'VMT', '.py': 'SFM rig', '.vrd': 'VRD'}.get(path.suffix.lower())
                    if kind is None:
                        continue
                    root = (plan.content_root if kind == 'VRD' else plan.game_root)
                    relative = path.relative_to(root).as_posix()
                    asset_text = preview_text(
                        f'SourceIO {kind} preview - {output.name} '
                        f'- {relative}')
                    asset_text.clear()
                    asset_text.write(data.decode('utf-8'))
                self.report({'INFO'},
                            f'Preview written to Blender text {text.name!r}')
            elif self.action == 'EXPORT':
                export_plan(plan, cache)
                self.report({'INFO'}, f'Exported {plan.qc_path}'
                                      f'{self._cache_note(cache)}')
            else:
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
        except (GraphBuildError, CompilationError, OSError,
                RuntimeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class SourceIO_OP_PreviewExportGraph(_GraphAction):
    bl_idname = 'sourceio.preview_export_graph'
    bl_label = 'Preview Source 1 export'
    action = 'PREVIEW'


class SourceIO_OP_ExportModelGraph(_GraphAction):
    bl_idname = 'sourceio.export_model_graph'
    bl_label = 'Export Source 1 model assets'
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

    output_node: bpy.props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    filter_folder: bpy.props.BoolProperty(default=True, options={'HIDDEN', 'SKIP_SAVE'})
    directory: bpy.props.StringProperty(subtype='DIR_PATH', options={'SKIP_SAVE'})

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
            game_root = _root(output.game_root, 'game root')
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


def store_direct_issues(output: SourceIOPropModelNode, issues) -> None:
    """Keep the last direct export check on the output node, which draws it."""
    output.direct_issues = '\n'.join(f'{issue.severity}\t{issue.message}' for issue in issues)
    output.direct_checked = True


class SourceIO_OP_GenerateBoneTable(bpy.types.Operator):
    bl_idname = 'sourceio.generate_bone_table'
    bl_label = 'Generate bone table'
    bl_description = ('Fill the rename table with every bone of the rigs '
                      'used by the connected model outputs; existing renames '
                      'are kept')
    rename_node: bpy.props.StringProperty()

    @classmethod
    def poll(cls, context):
        return _GraphAction.poll(context)

    def execute(self, context):
        tree = context.space_data.edit_tree
        node = tree.nodes.get(self.rename_node) or context.active_node
        if getattr(node, 'bl_idname', '') != 'SourceIOBoneRenameNode':
            self.report({'ERROR'}, 'Select a bone rename table node')
            return {'CANCELLED'}
        outputs = [item for item in tree.nodes
                   if isinstance(item, SourceIOPropModelNode)
                   and node in set(_upstream_nodes(item))]
        if not outputs:
            self.report({'ERROR'},
                        'Connect the table to a Source 1 model output first')
            return {'CANCELLED'}
        rigs = []
        resolver = GraphResolver()
        for output in outputs:
            for geometry_node in _upstream_nodes(output):
                if not isinstance(geometry_node, SourceIOPropGeometryNode):
                    continue
                try:
                    geometry = resolver(geometry_node.outputs[0])
                    rig = (resolve_geometry_rig(geometry.source, geometry.rig)
                           if isinstance(geometry, GeometryRecipe) else None)
                except (ValueError, RuntimeError):
                    continue
                if rig is not None and rig not in rigs:
                    rigs.append(rig)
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
        lines = ['# Blender bone name = exported bone name',
                 '# Edit the right side; lines may be removed.']
        listed = set()
        for rig in rigs:
            lines.append(f'# {rig.name}')
            for bone in rig.data.bones:
                if bone.name not in listed:
                    listed.add(bone.name)
                    target = existing.get(bone.name, bone.name)
                    lines.append(f'{bone.name} = {target}')
        stale = [(source, target) for source, target in existing.items()
                 if source not in listed]
        if stale:
            lines.append('# Not found on the connected rigs')
            lines.extend(f'{source} = {target}' for source, target in stale)
        text = node.table or bpy.data.texts.new(f'{node.name} bones')
        text.clear()
        text.write('\n'.join(lines) + '\n')
        node.table = text
        self.report({'INFO'},
                    f'Wrote {len(listed)} bones to {text.name!r}')
        return {'FINISHED'}


class SourceIO_OP_SyncVMT(bpy.types.Operator):
    bl_idname = 'sourceio.sync_vmt'
    bl_label = 'Sync VMT to disk'
    bl_description = 'Write this VMT file only (textures are not re-encoded)'
    material_node: bpy.props.StringProperty()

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
    bl_options = {'REGISTER', 'UNDO'}

    action: bpy.props.EnumProperty(items=(
        ('ADD', 'Add', 'Add a controller for an unused shape key'),
        ('REMOVE', 'Remove', 'Remove the selected controller'),
        ('POPULATE', 'Populate',
         'Add controllers for all unassigned shape keys'),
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
            shapes = _flex_shape_names(geometry)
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
