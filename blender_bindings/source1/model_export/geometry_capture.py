"""Snapshot evaluated Blender geometry as immutable values.

Mesh positions remain object-local and pre-skin; world and parent transforms
are retained. Other evaluated modifiers are kept.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from typing import Collection, Mapping

import bpy
import numpy as np
from mathutils import Matrix

from . import dmx_types
from .geometry_rig import resolve_geometry_rig, rigid_parent, source_objects, validate_geometry_weights
from .prop_qc import corrective_parts


def _vector(value) -> tuple:
    return tuple(float(component) for component in value)


def _matrix(value) -> dmx_types.Matrix4:
    return tuple(_vector(row) for row in value)


def _bone_parented(obj) -> bool:
    while obj is not None:
        if obj.parent is not None and obj.parent_type == 'BONE':
            return True
        obj = obj.parent
    return False


def rest_world_matrix(obj, depsgraph=None) -> Matrix:
    """World matrix of ``obj`` with every bone parent in its ancestor chain
    (including ``obj`` itself) in the rest pose.

    Evaluated when a depsgraph is given, else the object's current matrices.
    """
    def evaluated(item):
        return item if depsgraph is None else item.evaluated_get(depsgraph)

    world = evaluated(obj).matrix_world.copy()
    if not _bone_parented(obj):
        return world
    parent = obj.parent
    parent_rest = rest_world_matrix(parent, depsgraph)
    if obj.parent_type != 'BONE':
        return parent_rest @ evaluated(parent).matrix_world.inverted() @ world
    armature = evaluated(parent)
    pose_bone = armature.pose.bones.get(obj.parent_bone)
    rest_bone = armature.data.bones.get(obj.parent_bone)
    if pose_bone is None or rest_bone is None:
        raise ValueError(f'{obj.name!r} has an unavailable parent bone '
                         f'{obj.parent_bone!r}')
    pose_world = armature.matrix_world @ pose_bone.matrix
    return (parent_rest @ rest_bone.matrix_local @ pose_world.inverted()
            @ world)


def _rig_snapshot(rig, depsgraph):
    if rig is None:
        return None
    roots = sorted((bone for bone in rig.data.bones if bone.parent is None),
                   key=lambda bone: bone.name)
    result = []

    def add_bone(bone):
        result.append(dmx_types.Bone(
            bone.name, bone.parent.name if bone.parent else None,
            _matrix(bone.matrix_local)))
        for child in sorted(bone.children, key=lambda item: item.name):
            add_bone(child)

    for root in roots:
        add_bone(root)
    world = _matrix(rig.evaluated_get(depsgraph).matrix_world)
    return dmx_types.Rig(rig.name, world, tuple(result))


def _without_unused_bones(snapshot, rig, meshes, keep_bones):
    """Drop the bones with Deform off that neither are nor lead to a deforming, weighted or kept bone."""
    parents = {bone.name: bone.parent for bone in snapshot.bones}
    used = {bone.name for bone in rig.data.bones if bone.use_deform}
    used.update(keep_bones)
    used.update(mesh.parent_bone for mesh in meshes)
    used.update(name for mesh in meshes for vertex in mesh.weights for name, _ in vertex)
    kept = set()
    for name in used:
        while name in parents and name not in kept:
            kept.add(name)
            name = parents[name]
    return dmx_types.Rig(snapshot.name, snapshot.matrix_world,
                         tuple(bone for bone in snapshot.bones if bone.name in kept))


def _foreach(items, name: str, dtype, width: int = 1) -> np.ndarray:
    array = np.empty(len(items) * width, dtype=dtype)
    items.foreach_get(name, array)
    return array.reshape(-1, width) if width > 1 else array


def _triangle_loops(mesh, label: str):
    """Calculate the loop triangles and require at least one exportable face."""
    mesh.calc_loop_triangles()
    triangles = mesh.loop_triangles
    if not triangles:
        raise ValueError(f'{label!r} has no exportable faces')
    return triangles


def _generated_uvs(positions, vertices, normals):
    # Project along the dominant face normal using mesh-wide bounds so
    # coplanar neighboring triangles share UV coordinates.
    origin = positions.min(axis=0)
    span = positions.max(axis=0) - origin
    span = np.where(span == 0, 1.0, span)
    axes = np.array(((1, 2), (0, 2), (0, 1)))[np.abs(normals).argmax(axis=1)]
    axes = axes[:, None, :]
    return (positions[vertices[:, :, None], axes] - origin[axes]) / span[axes]


def material_key(material: bpy.types.Material) -> int:
    """Identify a Blender material, including linked datablocks, within this session."""
    return material.session_uid


def _loop_tangents(mesh, uv, positions, vertices, loops, normals, coords):
    def read(source, indices):
        vectors = _foreach(source.loops, 'tangent', np.float32, 3)[indices]
        signs = _foreach(source.loops, 'bitangent_sign', np.float32)[indices]
        tangents = np.empty((*signs.shape, 4), dtype=np.float32)
        tangents[..., :3] = vectors
        tangents[..., 3] = signs
        tangents.setflags(write=False)
        return tangents

    if not np.any(_foreach(mesh.polygons, 'loop_total', np.int32) > 4):
        mesh.calc_tangents(uvmap=uv.name)
        return read(mesh, loops)

    # Blender's tangent generator rejects n-gons; give it the already
    # captured tessellation, with the original UVs and split normals.
    triangles = bpy.data.meshes.new('SourceIO tangent capture')
    try:
        triangles.from_pydata(positions.tolist(), (), vertices.tolist())
        layer = triangles.uv_layers.new()
        layer.data.foreach_set('uv', coords.ravel())
        triangles.normals_split_custom_set(normals[loops].reshape(-1, 3).tolist())
        triangles.calc_tangents(uvmap=layer.name)
        return read(triangles, slice(None, None)).reshape(*loops.shape, 4)
    finally:
        bpy.data.meshes.remove(triangles)


def _sample(obj, depsgraph, material_names: Mapping[str, str], rig_bones,
            label: str, balance_group: str | None = None, *, rigid_bone: str | None = None,
            include_tangents=False, include_material_keys=False, include_loop_order=False):
    """Evaluate positions, triangles, weights and balance of ``obj``.

    Also returns the loop indices of every triangle and, if requested, the vertex order of the mesh loops.
    """
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True,
                             depsgraph=depsgraph)
    if mesh is None:
        raise ValueError(f'{label!r} cannot be evaluated as a mesh')
    try:
        triangles = _triangle_loops(mesh, label)
        vertices = _foreach(triangles, 'vertices', np.int64, 3)
        loops = _foreach(triangles, 'loops', np.int64, 3)
        polygons = _foreach(triangles, 'polygon_index', np.int64)
        coordinates = _foreach(mesh.vertices, 'co', np.float32, 3)
        positions = _frozen(coordinates)
        normals = _foreach(mesh.corner_normals, 'vector', np.float32, 3)
        uv = mesh.uv_layers.active
        tangents = None
        if uv is not None:
            coords = _foreach(uv.data, 'uv', np.float32, 2)[loops]
            if include_tangents:
                tangents = _loop_tangents(mesh, uv, positions, vertices, loops, normals, coords)
        else:
            coords = _generated_uvs(coordinates.astype(np.float64), vertices,
                                    _foreach(triangles, 'normal', np.float32, 3))
        # Slots past the end (and empty slots) export without a material.
        slots = [slot.material for slot in obj.material_slots]
        slot_names = tuple(material_names.get(material.name, material.name)
                           if material else None for material in slots) + (None,)
        slot_keys = (tuple(material_key(material) if material else None for material in slots) + (None,)
                     if include_material_keys else ())
        faces = np.empty(len(vertices), dtype=dmx_types.FACE_DTYPE)
        faces['vertices'] = vertices
        faces['normals'] = normals[loops]
        faces['uvs'] = coords
        faces['material'] = np.minimum(
            _foreach(mesh.polygons, 'material_index', np.int32)[polygons],
            len(slots))
        faces.setflags(write=False)
        weights = ()
        if rig_bones is not None and rigid_bone in rig_bones:
            # Every vertex follows the parent bone, whatever the vertex groups say.
            weights = (((rigid_bone, 1.0),),) * len(mesh.vertices)
        elif rig_bones is not None:
            groups = {group.index: group.name for group in obj.vertex_groups if group.name in rig_bones}
            name_for_group = groups.get
            rows = []
            missing = []
            for vertex in mesh.vertices:
                row = []
                for item in vertex.groups:
                    if (name := name_for_group(item.group)) is not None and (weight := item.weight) > 0:
                        row.append((name, weight))
                if row:
                    row.sort()
                else:
                    missing.append(len(rows))
                rows.append(tuple(row))
            weights = tuple(rows)
            if (missing and len(missing) == len(weights) and obj.parent_type == 'BONE'
                    and obj.parent_bone in rig_bones):
                # Rigid bone parenting: every vertex follows the parent bone.
                weights = (((obj.parent_bone, 1.0),),) * len(weights)
                missing = []
            if missing:
                shown = (', '.join(map(str, missing[:8]))
                         + (', ...' if len(missing) > 8 else ''))
                raise ValueError(
                    f'{label!r} has {len(missing)} vertices with no weights '
                    f'for the selected rig (evaluated vertex indices: '
                    f'{shown}); assign them to a bone group (Edit Mode > Select > '
                    'Select All by Trait > Ungrouped Vertices finds the ones in no group)')
        balance = None
        if balance_group is not None:
            group = obj.vertex_groups.get(balance_group)
            if group is None:
                raise ValueError(f'{label!r} has no stereo balance group '
                                 f'{balance_group!r}')
            balance = tuple(next((item.weight for item in vertex.groups
                                  if item.group == group.index), 0.0)
                            for vertex in mesh.vertices)
        order = _loop_vertex_order(mesh) if include_loop_order else None
        return positions, faces, slot_names, weights, loops, balance, tangents, slot_keys, order
    finally:
        evaluated.to_mesh_clear()


def _loop_vertex_order(mesh):
    # Raw attribute: mesh.loops computes vertex_index one loop at a time.
    if mesh.loops:
        return _foreach(mesh.attributes['.corner_vert'].data, 'value', np.int32)
    return np.empty(0, dtype=np.int32)


def _sample_loops(obj, depsgraph, label: str):
    """Vertex count, triangle loop indices and loop vertex order at bind pose."""
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True,
                             depsgraph=depsgraph)
    if mesh is None:
        raise ValueError(f'{label!r} cannot be evaluated as a mesh')
    try:
        return (len(mesh.vertices), _foreach(_triangle_loops(mesh, label), 'loops', np.int64, 3),
                _loop_vertex_order(mesh))
    finally:
        evaluated.to_mesh_clear()


def _frozen(array):
    """Immutable numpy view for values stored on frozen capture dataclasses."""
    array = np.ascontiguousarray(array)
    array.setflags(write=False)
    return array


def _animated_paths(key) -> set[str]:
    """Data paths (relative to the Key datablock) with an fcurve or driver."""
    anim = key.animation_data
    if anim is None:
        return set()
    curves = list(anim.drivers)
    actions = [anim.action] + [strip.action for track in anim.nla_tracks
                               for strip in track.strips]
    for action in filter(None, actions):
        if hasattr(action, 'layers'):  # Blender 4.4+ slotted actions
            curves.extend(fcurve for layer in action.layers
                          for strip in layer.strips
                          for bag in strip.channelbags
                          for fcurve in bag.fcurves)
        else:
            curves.extend(action.fcurves)
    return {fcurve.data_path for fcurve in curves}


def _sample_shape(obj, depsgraph, label: str):
    """Evaluate vertex positions, per-loop normals and the loop vertex order.

    Loop triangulation is deliberately not returned: Blender re-tessellates
    quads and n-gons from the current vertex positions, so a shape key can
    flip a diagonal without changing the mesh. Shapes reuse the base
    triangles.
    """
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True,
                             depsgraph=depsgraph)
    if mesh is None:
        raise ValueError(f'{label!r} cannot be evaluated as a mesh')
    try:
        positions = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get('co', positions)
        order = _loop_vertex_order(mesh)
        normals = np.empty(len(mesh.corner_normals) * 3, dtype=np.float32)
        mesh.corner_normals.foreach_get('vector', normals)
        return positions.reshape(-1, 3), normals.reshape(-1, 3), order
    finally:
        evaluated.to_mesh_clear()


def _in_context_correctives(shapes, key_blocks, source, depsgraph, label: str, base_loops, base_order):
    """Each corrective (``prop_qc.corrective_parts``) resampled with its parts applied, with the terms
    (``Shape.normal_terms``) that make its normal delta the in-context one minus its parts' deltas.

    Source adds the normal deltas of the active flexes. Sampled alone, a corrective is the base plus a
    correction, whose normals say nothing about the combined shape. Positions do add up: they stay."""
    correctives = corrective_parts(shape.name for shape in shapes)
    if not correctives:
        return shapes
    inputs = {shape.name: frozenset(correctives.get(shape.name, (shape.name,))) for shape in shapes}
    context = {shape.name: shape.normals for shape in shapes if shape.name not in correctives}
    signs = {}
    for name in sorted(correctives, key=lambda item: len(correctives[item])):  # fewer parts first
        applied = [other for other in inputs if inputs[other] <= inputs[name]]
        for other in applied:
            key_blocks[other].value = 1.0
        depsgraph.update()
        _, loop_normals, order = _sample_shape(source, depsgraph, label)
        for other in applied:
            key_blocks[other].value = 0.0
        if not np.array_equal(order, base_order):
            raise ValueError(f'Capture: {label!r} corrective {name!r} with its parts applied changes vertex '
                             'order')
        context[name] = _frozen(loop_normals[base_loops])
        # Minus the deltas of the shapes made of fewer of its parts, each a signed sum of in-context normals.
        weights = {name: 1.0}
        for other in applied:
            if other != name:
                for term, sign in signs.get(other, {other: 1.0}).items():
                    weights[term] = weights.get(term, 0.0) - sign
        signs[name] = weights
    return [replace(shape, normals=context[shape.name],
                    normal_terms=tuple((sign, context[term]) for term, sign in signs[shape.name].items()
                                       if term != shape.name and sign))
            if shape.name in correctives else shape for shape in shapes]


def export_shape_keys(keys):
    return (key for key in keys.key_blocks[1:] if not key.mute) if keys else ()


def _capture_mesh(obj, depsgraph, material_names, rig_bones,
                  balance_group=None, *, include_shapes=True, include_tangents=False, include_material_keys=False):
    if obj.type == 'CURVE' and obj.data.shape_keys is not None:
        raise ValueError(f'{obj.name!r} curve shape keys are not supported')
    keys = obj.data.shape_keys if obj.type == 'MESH' else None
    has_keys = bool(keys and len(keys.key_blocks) > 1)
    shape_names = tuple(key.name for key in export_shape_keys(keys)) if include_shapes else ()
    clone = None
    data = None
    collection = None
    try:
        # Sample pre-skin geometry: a posed armature must not deform bind
        # positions or shape keys before the DMX joints skin them.
        unskin = rig_bones is not None and any(
            modifier.type == 'ARMATURE' and modifier.show_viewport
            for modifier in obj.modifiers)
        if has_keys or unskin:
            if has_keys:
                data = obj.data.copy()
            clone = obj.copy()
            if data is not None:
                clone.data = data
                clone.show_only_shape_key = False
            if unskin:
                for modifier in clone.modifiers:
                    if modifier.type == 'ARMATURE':
                        modifier.show_viewport = False
            collection = bpy.data.collections.new('SourceIO DMX capture')
            bpy.context.scene.collection.children.link(collection)
            collection.objects.link(clone)
            if has_keys:
                # The copy still carries the drivers/actions; they would
                # overwrite the sampled values on every depsgraph update.
                data.shape_keys.animation_data_clear()
                for key in data.shape_keys.key_blocks:
                    if not keys.use_relative:
                        key.mute = False
                    if keys.use_relative:
                        # Sampling 0 and 1 must not be clamped by the slider.
                        key.slider_max = max(key.slider_max, 1.0)
                        key.slider_min = min(key.slider_min, 0.0)
                        key.value = 0.0
                if not keys.use_relative:
                    data.shape_keys.eval_time = (
                        data.shape_keys.key_blocks[0].frame)
            depsgraph.update()
        source = clone or obj
        parent, parent_type = (obj.parent.name, obj.parent_type) if obj.parent else (None, None)
        parent_bone = obj.parent_bone if parent_type == 'BONE' else None
        if rigid := rigid_parent(obj):
            parent, parent_type, parent_bone = rigid[0].name, 'BONE', rigid[1]
        positions, faces, materials, weights, base_loops, balance, tangents, slot_keys, base_order = _sample(
            source, depsgraph, material_names, rig_bones, obj.name,
            balance_group, rigid_bone=parent_bone if rigid else None, include_tangents=include_tangents,
            include_material_keys=include_material_keys, include_loop_order=bool(shape_names))
        shapes = []
        for name in shape_names:
            key = data.shape_keys.key_blocks[name]
            if keys.use_relative:
                key.value = 1.0
            else:
                data.shape_keys.eval_time = key.frame
            depsgraph.update()
            shape_positions, loop_normals, order = _sample_shape(
                source, depsgraph, obj.name)
            if (len(shape_positions) != len(positions)
                    or not np.array_equal(order, base_order)):
                raise ValueError(
                    f'Capture: {obj.name!r} shape {name!r} changes vertex '
                    f'count ({len(positions)} -> {len(shape_positions)}) or '
                    'vertex order')
            shape_normals = _frozen(loop_normals[base_loops])
            shapes.append(dmx_types.Shape(
                name, _frozen(shape_positions), shape_normals))
            if keys.use_relative:
                key.value = 0.0
        if shapes and keys.use_relative:
            shapes = _in_context_correctives(shapes, data.shape_keys.key_blocks, source, depsgraph, obj.name,
                                             base_loops, base_order)
        return dmx_types.Mesh(
            obj.name, _matrix(rest_world_matrix(obj, depsgraph)),
            parent, parent_type, parent_bone,
            positions, faces, materials, weights, tuple(shapes), balance, tangents, slot_keys)
    finally:
        if clone is not None:
            bpy.data.objects.remove(clone, do_unlink=True)
        if data is not None:
            bpy.data.meshes.remove(data)
        if collection is not None:
            bpy.data.collections.remove(collection, do_unlink=True)


def capture_geometry(source, rig=None, *,
                     material_names: Mapping[str, str] | None = None,
                     stereo_balance_groups: Mapping[str, str] | None = None,
                     include_shapes: bool = True, include_tangents: bool = False,
                     include_material_keys: bool = False,
                     keep_bones: Collection[str] | None = None) -> dmx_types.Capture:
    """Evaluate an object, collection or ordered tuple of objects into immutable values.

    With ``keep_bones`` (Blender names of the bones the model refers to), bones with Deform off that nothing uses are
    left out of the rig; without it every bone is captured.

    The active scene, frame, original shape values/modifiers, and source mesh
    datablocks are preserved after success or failure. Temporary copies for
    shape-key and pre-skin evaluation are removed on both paths.
    """
    if not isinstance(source, (bpy.types.Object, bpy.types.Collection, tuple)):
        raise ValueError('Geometry source must be an Object, Collection or ordered tuple of Objects')
    if (isinstance(source, bpy.types.Object)
            and source.type not in {'MESH', 'CURVE'}):
        raise ValueError(f'{source.name!r} is not a mesh or curve')
    members = [obj for obj in source_objects(source) if obj.type in {'MESH', 'CURVE'}]
    if not isinstance(source, tuple):
        members.sort(key=lambda obj: obj.name)
    name = getattr(source, 'name', 'Merged geometry')
    if not members:
        raise ValueError(f'{name!r} has no mesh or curve objects')
    rig = resolve_geometry_rig(source, rig)
    validate_geometry_weights(source, rig)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    rig_snapshot = _rig_snapshot(rig, depsgraph)
    bone_names = ({bone.name for bone in rig_snapshot.bones}
                  if rig_snapshot else None)
    balances = stereo_balance_groups or {}
    unknown = set(balances) - {obj.name for obj in members}
    if unknown:
        raise ValueError(f'Stereo balance group refers to unknown mesh '
                         f'{sorted(unknown)[0]!r}')
    meshes = tuple(_capture_mesh(obj, depsgraph, material_names or {},
                                 bone_names, balances.get(obj.name),
                                 include_shapes=include_shapes, include_tangents=include_tangents,
                                 include_material_keys=include_material_keys)
                   for obj in members)
    if rig_snapshot is not None:
        # A given rig stands in for the one the mesh hangs from.
        meshes = tuple(replace(mesh, parent=rig.name)
                       if mesh.parent_type == 'BONE' and mesh.parent_bone in bone_names else mesh for mesh in meshes)
    if rig_snapshot is not None and keep_bones is not None:
        rig_snapshot = _without_unused_bones(rig_snapshot, rig, meshes, keep_bones)
    return dmx_types.Capture(name, meshes, rig_snapshot)


def capture_vertex_animations(
        source, ranges, rig=None, *,
        material_names: Mapping[str, str] | None = None,
        stereo_balance_groups: Mapping[str, str] | None = None,
        keep_bones: Collection[str] | None = None
) -> dmx_types.Capture:
    """Capture end-exclusive frame ranges against local bind geometry."""
    ranges = tuple(ranges)
    names = set()
    for clip in ranges:
        if not isinstance(clip, dmx_types.VertexAnimationRange):
            raise ValueError('Vertex animation ranges must be '
                             'VertexAnimationRange values')
        if not clip.name or not clip.name.strip() or clip.name in names:
            raise ValueError(f'Duplicate or empty vertex animation clip name '
                             f'{clip.name!r}')
        if (type(clip.start_frame) is not int
                or type(clip.end_frame) is not int
                or clip.end_frame <= clip.start_frame):
            raise ValueError(f'Vertex animation {clip.name!r} requires an '
                             'integer, nonempty [start_frame, end_frame) '
                             'range')
        names.add(clip.name)

    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    original_frame = scene.frame_current
    original_subframe = scene.frame_subframe
    selected = tuple(bpy.context.selected_objects)
    active = view_layer.objects.active
    try:
        capture = capture_geometry(
            source, rig, material_names=material_names,
            stereo_balance_groups=stereo_balance_groups, keep_bones=keep_bones)
        if not ranges:
            return capture
        members = {obj.name: obj for obj in source_objects(source)
                   if obj.type in {'MESH', 'CURVE'}}
        if set(members) != {mesh.name for mesh in capture.meshes}:
            raise ValueError('Vertex animation source mesh mapping changed '
                             'during capture')
        depsgraph = bpy.context.evaluated_depsgraph_get()
        bind_inverse = {}
        for mesh in capture.meshes:
            try:
                bind_inverse[mesh.name] = Matrix(mesh.matrix_world).inverted()
            except ValueError as exc:
                raise ValueError(
                    f'{mesh.name!r} has a singular bind transform') from exc
            for clip in ranges:
                for index in range(clip.end_frame - clip.start_frame):
                    shape_name = f'{clip.name}-{index}'
                    if any(shape.name == shape_name for shape in mesh.shapes):
                        raise ValueError(
                            f'{mesh.name!r} vertex animation sample '
                            f'{shape_name!r} collides with a shape key')

        fps = scene.render.fps / scene.render.fps_base
        animations = []
        with ExitStack() as copies:
            sample_objects = {}
            for mesh in capture.meshes:
                obj = members[mesh.name]
                unskin = capture.rig is not None and any(
                    modifier.type == 'ARMATURE' and modifier.show_viewport
                    for modifier in obj.modifiers)
                shape_keys = getattr(obj.data, 'shape_keys', None)
                if not unskin and shape_keys is None:
                    sample_objects[mesh.name] = obj
                    continue
                collection = bpy.data.collections.new(
                    'SourceIO DMX animation capture')
                copies.callback(bpy.data.collections.remove, collection,
                                do_unlink=True)
                scene.collection.children.link(collection)
                clone = obj.copy()
                if shape_keys is not None:
                    clone.show_only_shape_key = False
                    clone.data = obj.data.copy()
                    copies.callback(bpy.data.meshes.remove, clone.data)
                    keys = clone.data.shape_keys
                    animated = _animated_paths(keys)
                    # Animated keys keep their fcurves/drivers so the clips
                    # sample them; only static keys are zeroed.
                    for key in keys.key_blocks:
                        if key.path_from_id('value') not in animated:
                            key.value = 0.0
                            key.mute = True
                    if (not keys.use_relative
                            and 'eval_time' not in animated):
                        keys.eval_time = keys.key_blocks[0].frame
                copies.callback(bpy.data.objects.remove, clone,
                                do_unlink=True)
                collection.objects.link(clone)
                clone.select_set(False)
                if unskin:
                    for modifier in clone.modifiers:
                        if modifier.type == 'ARMATURE':
                            modifier.show_viewport = False
                sample_objects[mesh.name] = clone
            depsgraph.update()
            baselines = {}
            for mesh in capture.meshes:
                sample_object = sample_objects[mesh.name]
                vertex_count, base_loops, base_order = _sample_loops(
                    sample_object, depsgraph, mesh.name)
                if vertex_count != len(mesh.positions):
                    raise ValueError(f'{mesh.name!r} has an unrepresentable '
                                     'vertex animation bind vertex count')
                baselines[mesh.name] = base_loops, base_order
            for clip in ranges:
                frames = {mesh.name: [] for mesh in capture.meshes}
                for index, frame in enumerate(range(clip.start_frame,
                                                    clip.end_frame)):
                    scene.frame_set(frame)
                    for mesh in capture.meshes:
                        obj = members[mesh.name]
                        positions, loop_normals, order = _sample_shape(
                            sample_objects[mesh.name], depsgraph, mesh.name)
                        base_loops, base_order = baselines[mesh.name]
                        if (len(positions) != len(mesh.positions)
                                or not np.array_equal(order, base_order)):
                            raise ValueError(
                                f'{mesh.name!r} clip {clip.name!r} frame '
                                f'{frame} changes vertex count or vertex '
                                'order')
                        transform = bind_inverse[mesh.name] @ rest_world_matrix(
                            obj, depsgraph)
                        try:
                            normal_transform = (
                                transform.to_3x3().inverted().transposed())
                        except ValueError as exc:
                            raise ValueError(
                                f'{mesh.name!r} clip {clip.name!r} frame '
                                f'{frame} has a singular transform') from exc
                        matrix = np.asarray(transform, dtype=np.float32)
                        transformed_positions = _frozen(
                            positions @ matrix[:3, :3].T + matrix[:3, 3])
                        normals = (loop_normals[base_loops].astype(np.float64)
                                   @ np.asarray(normal_transform,
                                                dtype=np.float64).T)
                        lengths = np.linalg.norm(normals, axis=2,
                                                 keepdims=True)
                        transformed_normals = _frozen(
                            normals / np.where(lengths > 0, lengths, 1.0))
                        frames[mesh.name].append(dmx_types.Shape(
                            f'{clip.name}-{index}', transformed_positions,
                            transformed_normals))
                animations.extend(
                    dmx_types.VertexAnimation(
                        clip.name, mesh.name, tuple(frames[mesh.name]),
                        clip.export_sequence, fps)
                    for mesh in capture.meshes)
        return dmx_types.Capture(capture.source_name, capture.meshes,
                                 capture.rig, tuple(animations))
    finally:
        scene.frame_set(original_frame, subframe=original_subframe)
        for obj in tuple(bpy.context.selected_objects):
            obj.select_set(False)
        for obj in selected:
            obj.select_set(True)
        view_layer.objects.active = active
