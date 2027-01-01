"""Cut geometry over studiomdl's per-model vertex limit into pieces that carry only their own flex keys.

studiomdl cuts a model with too many vertices into pieces itself, but copies every flex key of the model into every
piece (``CClampedSource::CopyFlexKeys``), so a large flexed body passes the 512 flex key limit. Splitting the
capture first, each piece keeps only the shapes that move it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from .direct_build import AdvancedFlex
from .dmx_flex import _automatic_underscore_rules
from .dmx_types import Capture, Mesh, Shape, shape_normal_delta
from .prop_qc import BlankRecipe, FlexControllerRecipe, ModelEntryRecipe, ModelRecipe

# studiomdl cuts a model once its vertices (unique mesh/material/vertex/normal/UV corners) reach MAXSTUDIOVERTS / 3
# = 21845 (measured with pylib); a piece may hold one less.
MODEL_VERTEX_LIMIT = 21844
# Deltas the DMX and direct builders write (see ``dmx_builder._Builder.delta``)
_MOVE_EPSILON = 1e-6


def _unit(values) -> np.ndarray:
    normals = np.asarray(values, dtype=np.float64)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    return normals / np.maximum(lengths, 1e-12)


def moved_faces(mesh: Mesh) -> np.ndarray:
    """(faces, shapes) bools: the shape moves a corner of the face (its vertex, or the face's corner normal)."""
    flags = np.zeros((len(mesh.faces), len(mesh.shapes)), dtype=bool)
    if not mesh.shapes:
        return flags
    base = np.asarray(mesh.positions, dtype=np.float64)
    base_normals = _unit(mesh.faces['normals'])
    corners = mesh.faces['vertices']
    for index, shape in enumerate(mesh.shapes):
        moved = (np.abs(np.asarray(shape.positions, dtype=np.float64) - base) > _MOVE_EPSILON).any(axis=1)
        normal = (np.abs(shape_normal_delta(shape, _unit, base_normals)) > _MOVE_EPSILON).any(axis=2)
        flags[:, index] = (moved[corners] | normal).any(axis=1)
    return flags


class _Faces:
    """Every face of a capture, flattened: its corners' vertex ids as studiomdl counts them, and whether a shape
    moves it (pylib's flex optimization gives flexed and static faces separate vertices)."""

    def __init__(self, capture: Capture):
        self.mesh = np.concatenate([np.full(len(mesh.faces), index) for index, mesh in enumerate(capture.meshes)])
        self.face = np.concatenate([np.arange(len(mesh.faces)) for mesh in capture.meshes])
        rows = np.concatenate([self._corner_rows(index, mesh) for index, mesh in enumerate(capture.meshes)])
        rows += 0.0  # -0.0 and 0.0 are one value
        keys = np.ascontiguousarray(rows).view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1])))
        self.corners = np.unique(keys.ravel(), return_inverse=True)[1].reshape(-1, 3)
        self.moves = [moved_faces(mesh) for mesh in capture.meshes]
        self.moved = np.concatenate([flags.any(axis=1) for flags in self.moves])

    @staticmethod
    def _corner_rows(index: int, mesh: Mesh) -> np.ndarray:
        faces = mesh.faces
        count = len(faces) * 3
        return np.concatenate([np.full((count, 1), index, dtype=np.float64),
                               np.repeat(faces['material'], 3)[:, None].astype(np.float64),
                               faces['vertices'].reshape(-1, 1).astype(np.float64),
                               faces['normals'].reshape(-1, 3).astype(np.float64),
                               faces['uvs'].reshape(-1, 2).astype(np.float64)], axis=1)

    def count(self, selection) -> int:
        """Compiled vertices of the faces at ``selection`` (indices or mask)."""
        corners, moved = self.corners[selection], self.moved[selection]
        return len(np.unique(corners[moved])) + len(np.unique(corners[~moved]))


def compiled_vertex_count(capture: Capture) -> int:
    """Vertices studiomdl gives the capture as one model, after pylib's flex optimization."""
    if not capture.meshes:
        return 0
    return _Faces(capture).count(slice(None))


def _morton(centres: np.ndarray) -> np.ndarray:
    """Z-order of face centres (10 bits per axis), so consecutive faces stay close together."""
    low, high = centres.min(axis=0), centres.max(axis=0)
    cells = ((centres - low) / np.maximum(high - low, 1e-9) * 1023).astype(np.uint64)
    code = np.zeros(len(centres), dtype=np.uint64)
    for bit in range(10):
        for axis in range(3):
            code |= ((cells[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
    return code


def _face_order(capture: Capture, faces: _Faces, first_materials: frozenset[str]) -> tuple[np.ndarray, np.ndarray]:
    """Face order: first-material faces first; then per mesh, faces grouped by the rarest shape that moves them (a
    local shape's faces end up together, whatever larger shapes also move them), static faces last (they fill the
    last pieces, which then need no flex keys), in space within a group. Also returns the first-material mask.

    Shapes that move most of the mesh land in every piece whatever the order; on a body with 136 shapes (23 moving
    over half of it) this order gave 465 flex keys over 9 pieces, grouping by the exact set of shapes 544."""
    first = np.concatenate([
        np.isin(mesh.faces['material'], [index for index, name in enumerate(mesh.materials)
                                         if name in first_materials])
        for mesh in capture.meshes])
    rarest = np.concatenate([
        np.where(flags.any(axis=1), np.where(flags, flags.mean(axis=0), 2.0).argmin(axis=1), flags.shape[1])
        if flags.shape[1] else np.zeros(len(flags), dtype=np.int64)
        for flags in faces.moves])
    centres = np.concatenate([np.asarray(mesh.positions, dtype=np.float64)[mesh.faces['vertices']].mean(axis=1)
                              for mesh in capture.meshes])
    return np.lexsort((_morton(centres), rarest, faces.mesh, ~first)), first


def _piece_mesh(mesh: Mesh, face_indices: np.ndarray, moves: np.ndarray, linked=()) -> Mesh:
    faces = np.array(mesh.faces[face_indices])
    used, inverse = np.unique(faces['vertices'], return_inverse=True)
    faces['vertices'] = inverse.reshape(-1, 3)

    def frozen(array):
        array = np.ascontiguousarray(array)
        array.setflags(write=False)
        return array

    kept = {shape.name for index, shape in enumerate(mesh.shapes) if moves[face_indices, index].any()}
    for group in linked:
        if kept & group:
            kept |= group
    shapes = tuple(
        Shape(shape.name, frozen(np.asarray(shape.positions)[used]), frozen(np.asarray(shape.normals)[face_indices]),
              tuple((sign, frozen(np.asarray(term)[face_indices])) for sign, term in shape.normal_terms))
        for shape in mesh.shapes if shape.name in kept)
    return replace(
        mesh, positions=frozen(np.asarray(mesh.positions)[used]), faces=frozen(faces),
        weights=tuple(mesh.weights[i] for i in used.tolist()) if mesh.weights else (),
        shapes=shapes,
        balance=tuple(mesh.balance[i] for i in used.tolist()) if mesh.balance is not None else None,
        tangents=frozen(np.asarray(mesh.tangents)[face_indices]) if mesh.tangents is not None else None)


def split_capture(capture: Capture, limit: int = MODEL_VERTEX_LIMIT,
                  first_materials: frozenset[str] = frozenset(),
                  linked: tuple[frozenset[str], ...] = ()) -> tuple[Capture, ...]:
    """``(capture,)`` when it compiles to at most ``limit`` vertices, else pieces within it.

    Each piece has the capture's rig and name; its meshes keep their names and hold their faces of the piece, with
    only the shapes that move one of them, plus the rest of any ``linked`` group (``linked_shapes``) one of them is
    in. Vertices on a seam are in both pieces, with the same data. Faces of ``first_materials`` (eyeball materials)
    all go in the first piece."""
    faces = _Faces(capture) if capture.meshes else None
    if faces is None or faces.count(slice(None)) <= limit:
        return (capture,)
    if capture.vertex_animations:
        raise ValueError(f'{capture.source_name!r}: geometry with vertex animations cannot be split')
    order, first = _face_order(capture, faces, first_materials)
    pieces, start = [], 0
    while start < len(order):
        # Largest end whose faces fit: the count only grows with more faces
        low, high = start + 1, len(order)
        while low < high:
            middle = (low + high + 1) // 2
            if faces.count(order[start:middle]) <= limit:
                low = middle
            else:
                high = middle - 1
        if faces.count(order[start:low]) > limit:
            raise ValueError(f'{capture.source_name!r}: a face has more than {limit} vertices')
        pieces.append(np.sort(order[start:low]))
        start = low
    if any(first[piece].any() for piece in pieces[1:]):
        raise ValueError(f'{capture.source_name!r}: the eyeball meshes alone pass {limit} vertices')
    result = []
    for piece in pieces:
        meshes = []
        for index, mesh in enumerate(capture.meshes):
            chosen = faces.face[piece[faces.mesh[piece] == index]]
            if len(chosen):
                meshes.append(_piece_mesh(mesh, chosen, faces.moves[index], linked))
        result.append(replace(capture, meshes=tuple(meshes)))
    return tuple(result)


def object_vertex_count(objects, depsgraph) -> int:
    """Vertices studiomdl gives the evaluated meshes of ``objects`` (unique material/vertex/normal/UV corners, like
    a capture's), without capturing them: shape keys and pose as they are now, flex optimization not counted."""
    from .geometry_capture import _foreach, _generated_uvs, _triangle_loops

    total = 0
    for obj in objects:
        if obj.type not in {'MESH', 'CURVE'}:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        if mesh is None:
            continue
        try:
            try:
                vertices, loops, polygons, triangle_normals = _triangle_loops(mesh, obj.name)
            except ValueError:  # no faces: the capture reports it
                continue
            normals = _foreach(mesh.corner_normals, 'vector', np.float32, 3)[loops]
            uv = mesh.uv_layers.active
            uvs = (_foreach(uv.data, 'uv', np.float32, 2)[loops] if uv is not None else
                   _generated_uvs(_foreach(mesh.vertices, 'co', np.float32, 3).astype(np.float64), vertices,
                                  triangle_normals))
            materials = np.minimum(_foreach(mesh.polygons, 'material_index', np.int32)[polygons],
                                   len(obj.material_slots))
            rows = np.concatenate([np.repeat(materials, 3)[:, None].astype(np.float64),
                                   vertices.reshape(-1, 1).astype(np.float64),
                                   normals.reshape(-1, 3).astype(np.float64),
                                   np.asarray(uvs, dtype=np.float64).reshape(-1, 2)], axis=1) + 0.0
            total += len(np.unique(np.ascontiguousarray(rows).view(np.dtype((np.void, rows.itemsize * 7)))))
        finally:
            evaluated.to_mesh_clear()
    return total


def bodygroup_option_keys(model: ModelRecipe) -> set[str]:
    return {item.key for group in model.bodygroups for item in group.entries if not isinstance(item, BlankRecipe)}


def splittable_keys(model: ModelRecipe) -> set[str]:
    """Geometry keys of the always-on ($model / $body) entries that may be written in pieces: not also a bodygroup
    option, LOD or collision mesh, nor with vertex animations (their sequences name one file)."""
    keys = {entry.geometry.key for entry in model.models
            if not entry.geometry.vertex_animations} - bodygroup_option_keys(model)
    keys -= {lod.source.key for lod in model.lods} | {lod.geometry.key for lod in model.lods}
    if model.collision is not None:
        keys.discard(model.collision.geometry.key)
    return keys


def piece_path(path, index: int):
    """File of piece ``index`` (from 1) of a geometry written to ``path``."""
    return path if index == 1 else path.with_name(f'{path.stem}_{index}{path.suffix}')


def whole_entry(entry: ModelEntryRecipe | None, owner: ModelEntryRecipe, capture: Capture) -> ModelEntryRecipe | None:
    """The flex settings every piece of ``capture`` is restricted from (``piece_entry``): ``entry`` (the flex
    settings the unsplit geometry is written with; None for a $body, which gets default controllers) with its
    automatic underscore rules made explicit. Without one, ``owner`` (the geometry's $model/$body entry) stripped of
    flex settings carries those rules, or None when there are none."""
    if entry is not None:
        return explicit_entry(entry, capture)
    bare = replace(owner, flex_controllers=(), flex_rule_set=None, flex_controller_source=None, eyeballs=())
    rules = _automatic_underscore_rules(capture, bare)
    return None if rules is None else replace(bare, flex_rule_set=rules)


def linked_shapes(entry: ModelEntryRecipe | None, advanced: AdvancedFlex | None) -> tuple[frozenset[str], ...]:
    """Shapes one controller drives together (two raw names: a two-way slider), which a piece holds all or none
    of, so the controller means the same in every piece."""
    controls = []
    if entry is not None:
        controls.extend(entry.flex_controllers)
        if entry.flex_rule_set is not None:
            controls.extend(entry.flex_rule_set.controls)
    raw = [getattr(control, 'raw_names', ()) for control in controls]
    if advanced is not None:
        raw.extend(control.raw for control in advanced.controls)
    return tuple(frozenset(names) for names in raw if len(names) > 1)


def piece_flex(pieces: tuple[Capture, ...], entry: ModelEntryRecipe | None,
               advanced: AdvancedFlex | None) -> list[tuple[ModelEntryRecipe | None, AdvancedFlex | None]]:
    """Each piece's (entry, parsed advanced flex), both restricted from the whole geometry's."""
    return [(piece_entry(entry, piece), piece_advanced(advanced, piece) if advanced is not None else None)
            for piece in pieces]


def check_piece_keys(model: ModelRecipe, geometry, count: int) -> None:
    """Refuse pieces 2..``count`` of ``geometry`` whose file another geometry of ``model`` already uses."""
    keys = {item.key for item in model.geometries()}
    for index in range(2, count + 1):
        key = replace(geometry, basename=f'{geometry.basename}_{index}').key
        if key in keys:
            raise ValueError(f'Part {index} of {geometry.key!r} would be written as {key!r}, which another geometry '
                             'already uses; rename one of them')


def expand_model(model: ModelRecipe, pieces: Mapping[str, int]) -> ModelRecipe:
    """``model`` with each entry whose geometry is written in n > 1 pieces followed by its pieces 2..n: geometry
    ``<basename>_<k>``, entry ``<name>_<k>``, no eyeballs (they stay on the first)."""
    if all(count == 1 for count in pieces.values()):
        return model
    models = []
    for entry in model.models:
        models.append(entry)
        count = pieces.get(entry.geometry.key, 1)
        check_piece_keys(model, entry.geometry, count)
        for index in range(2, count + 1):
            geometry = replace(entry.geometry, basename=f'{entry.geometry.basename}_{index}')
            models.append(replace(entry, name=f'{entry.name}_{index}', geometry=geometry, eyeballs=()))
    return replace(model, models=tuple(models))


def split_report(key: str, capture: Capture, pieces: tuple[Capture, ...]) -> str:
    """The compile log line of a geometry written in pieces."""
    def keys(item):
        return sum(len(mesh.shapes) for mesh in item.meshes)

    return (f'Split: {key} -> {len(pieces)} parts ({compiled_vertex_count(capture):,} vertices, limit '
            f'{MODEL_VERTEX_LIMIT:,}); flex keys {keys(capture)} -> {sum(map(keys, pieces))}')


def _piece_shapes(piece: Capture) -> dict[str, set[str]]:
    """Shape names of each mesh of a piece."""
    return {mesh.name: {shape.name for shape in mesh.shapes} for mesh in piece.meshes}


def explicit_entry(entry: ModelEntryRecipe, capture: Capture) -> ModelEntryRecipe:
    """``entry`` with the flex rules the DMX writer would derive from the whole capture's underscore names
    (``A_B`` correctives) made explicit, so a piece holding ``A_B`` without ``A`` still declares ``A``; unchanged when
    it has flex settings of its own or there is nothing to derive."""
    rules = _automatic_underscore_rules(capture, entry)
    return entry if rules is None else replace(entry, flex_rule_set=rules)


def _kept_raw(control, names: set[str]):
    pairs = [(raw, scale) for raw, scale in zip(control.raw_names, control.wrinkle_scales or (0.0,) * len(
        control.raw_names)) if raw in names]
    return replace(control, raw_names=tuple(raw for raw, _ in pairs),
                   wrinkle_scales=tuple(scale for _, scale in pairs))


def piece_entry(entry: ModelEntryRecipe | None, piece: Capture) -> ModelEntryRecipe | None:
    """``entry``'s flex settings restricted to the shapes of ``piece``: rules only for its (mesh, shape) targets,
    controllers without raw names of other shapes. A direct controller left with none is dropped; the controls of a
    rule set are all kept, as its expressions may read any of them. Advanced flex Text: ``piece_advanced_text``."""
    if entry is None:
        return None
    shapes = _piece_shapes(piece)
    names = set().union(*shapes.values()) if shapes else set()
    controllers = tuple(_kept_raw(control, names) for control in entry.flex_controllers
                        if not control.raw_names or set(control.raw_names) & names)
    rule_set = entry.flex_rule_set
    if rule_set is not None:
        rule_set = replace(
            rule_set,
            controls=tuple(_kept_raw(control, names) if isinstance(control, FlexControllerRecipe) else control
                           for control in rule_set.controls),
            rules=tuple(rule for rule in rule_set.rules if rule.shape_name in shapes.get(rule.object_name, ())))
    return replace(entry, flex_controllers=controllers, flex_rule_set=rule_set)


def drop_flex_targets(document, dropped: Mapping[str, set[str]], dropped_names: set[str],
                      meshes: set[str] | None = None) -> None:
    """Remove flex rules and raw controls from an advanced flex document (its ``combinationOperator``).

    ``dropped``: mesh name -> shapes whose rules go; ``dropped_names``: shapes no mesh keeps (raw controls and
    domination rules naming them go; a control left without raw names goes unless an expression reads it);
    ``meshes``: when given, targets of other meshes go too."""
    from SourceIO.library.utils import datamodel_v2 as dm

    operator = document.root['combinationOperator']
    expressions = []
    targets = []
    for target in operator['targets']:
        if meshes is not None and target.name not in meshes:
            continue
        targets.append(target)
        if target.dm_type != 'DmeFlexRules':
            continue
        rules = target['deltaStates']
        weights = target['deltaStateWeights']
        if len(rules) != len(weights):
            raise ValueError(f'Advanced flex rules for {target.name!r} have mismatched weights')
        keep = [i for i, rule in enumerate(rules) if rule.name not in dropped.get(target.name, ())]
        target['deltaStates'] = dm.ElementArray(rules[i] for i in keep)
        target['deltaStateWeights'] = dm.Vector2Array([weights[i] for i in keep])
        expressions.extend(rule.get('expr', '') for rule in target['deltaStates'])
    if meshes is not None:
        operator['targets'] = dm.ElementArray(targets)
    expression_text = ' '.join(expr for expr in expressions if isinstance(expr, str))
    keep_controls = []
    for index, control in enumerate(operator['controls']):
        raw, scales = control['rawControlNames'], control['wrinkleScales']
        if len(raw) != len(scales):
            raise ValueError(f'Advanced flex control {control.name!r} has mismatched wrinkle scales')
        pairs = [(name, scale) for name, scale in zip(raw, scales) if name not in dropped_names]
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
            if not dropped_names.intersection((*rule['dominators'], *rule['suppressed'])))


def piece_advanced_text(text: str, piece: Capture) -> str:
    """An advanced flex Text restricted to the meshes and shapes of ``piece`` (see ``drop_flex_targets``)."""
    from SourceIO.library.utils import datamodel_v2 as dm

    document = dm.parse(text)
    shapes = _piece_shapes(piece)
    kept = set().union(*shapes.values()) if shapes else set()
    operator = document.root['combinationOperator']
    dropped = {target.name: {rule.name for rule in target['deltaStates']} - shapes.get(target.name, set())
               for target in operator['targets'] if target.dm_type == 'DmeFlexRules'}
    named = {name for control in operator['controls'] for name in control['rawControlNames']}
    drop_flex_targets(document, dropped, named - kept, meshes=set(shapes))
    return dm.dump(document, encoding='keyvalues2')


def piece_advanced(advanced: AdvancedFlex, piece: Capture) -> AdvancedFlex:
    """The direct route's parsed advanced flex, restricted like ``piece_advanced_text``; local-variable rules stay."""
    shapes = _piece_shapes(piece)
    kept = set().union(*shapes.values()) if shapes else set()
    targets = []
    for kind, mesh, rules in advanced.targets:
        if mesh not in shapes:
            continue
        targets.append((kind, mesh, tuple(rule for rule in rules
                                          if rule[0] == 'local' or rule[1] in shapes[mesh])))
    expression_text = ' '.join(rule[2] for _, _, rules in targets for rule in rules)
    controls = []
    for control in advanced.controls:
        scales = control.wrinkle_scales or (0.0,) * len(control.raw)
        pairs = [(raw, scale) for raw, scale in zip(control.raw, scales) if raw in kept]
        if control.raw and not pairs and not re.search(rf'\b{re.escape(control.name)}\b', expression_text):
            continue
        controls.append(replace(control, raw=tuple(raw for raw, _ in pairs),
                                wrinkle_scales=tuple(scale for _, scale in pairs) if control.wrinkle_scales else ()))
    named = {raw for control in advanced.controls for raw in control.raw}
    gone = named - kept
    dominators = tuple(rule for rule in advanced.dominators if not gone.intersection((*rule[0], *rule[1])))
    return AdvancedFlex(tuple(controls), dominators, tuple(targets))
