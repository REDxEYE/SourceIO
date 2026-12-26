"""Resolve a model output node into its model recipe."""

from dataclasses import replace
from math import atan2, cos, degrees, pi, radians

from mathutils import Euler, Matrix, Vector

from SourceIO.blender_bindings.source1.export_graph.flex_rules import geometry_objects
from SourceIO.blender_bindings.source1.export_graph.resolver import (
    GraphResolver, many_inputs, one_input, optional_many, optional_one, text_or_string, upstream_nodes)
from SourceIO.blender_bindings.source1.model_export.geometry_capture import rest_world_matrix
from SourceIO.blender_bindings.source1.model_export.geometry_rig import resolve_geometry_rig
from SourceIO.blender_bindings.source1.model_export.procedural_bones import (
    JIGGLE_Y_FORWARD, HelperBoneRecipe, JiggleBoneRecipe, JiggleChainRecipe, expand_jiggle_chains)
from SourceIO.blender_bindings.source1.model_export.procedural_constraints import AimRecipe, AxisInterpRecipe
from SourceIO.blender_bindings.source1.model_export.prop_qc import (
    AttachmentRecipe, BodygroupRecipe, BoneRenameRecipe, CollisionRecipe, FlexRuleSetRecipe, GeometryRecipe,
    HitboxRecipe, IdleRecipe, LODRecipe, ModelEntryRecipe, ModelRecipe, RawQcRecipe, SkinFamilyRecipe,
    eyes_attachment_aim)
from SourceIO.blender_bindings.source1.model_export.sfm_rig import IKRigRecipe, resolve_rig
from SourceIO.blender_bindings.ui.export_nodes.nodes.prop_nodes import (
    SourceIOMergeGeometryNode, SourceIOPropGeometryNode, SourceIOPropModelNode)


def material_dirs(output):
    return tuple(line.strip() for line in
                 text_or_string(output.material_dirs_text, output.material_dirs).splitlines()
                 if line.strip())


def model_outputs(tree, node):
    """Model outputs the node feeds."""
    return [output for output in tree.nodes
            if isinstance(output, SourceIOPropModelNode)
            and node in set(upstream_nodes(output))]


def output_rigs(output, resolver=None):
    """Armatures of the geometry exported by a model output, in graph order (geometry that fails to resolve is
    skipped)."""
    resolver = resolver or GraphResolver()
    for geometry_node in upstream_nodes(output):
        if not isinstance(geometry_node, (SourceIOPropGeometryNode, SourceIOMergeGeometryNode)):
            continue
        try:
            geometry = resolver(geometry_node.outputs[0])
            rig = (
                resolve_geometry_rig(geometry.source, geometry.rig)
                if isinstance(geometry, GeometryRecipe) else None)
        except (ValueError, RuntimeError):
            continue
        if rig is not None:
            yield rig


def output_armature(output, resolver=None):
    """Armature of the geometry exported by a model output."""
    return next(output_rigs(output, resolver), None)


def connected_armature(tree, node):
    """Armature of the geometry exported by the model outputs of a node."""
    resolver = GraphResolver()
    for output in model_outputs(tree, node):
        rig = output_armature(output, resolver)
        if rig is not None:
            return rig
    return None


def bone_table_text(rigs, existing: dict[str, str]) -> tuple[str, int]:
    """Rename table text listing every bone of the rigs (existing renames kept, renames of unknown bones last), and
    the number of bones listed."""
    lines = ['# Blender bone name = exported bone name',
             '# Edit the right side; lines may be removed.']
    listed = set()
    for rig in rigs:
        lines.append(f'# {rig.name}')
        for bone in rig.data.bones:
            if bone.name not in listed:
                listed.add(bone.name)
                lines.append(f'{bone.name} = {existing.get(bone.name, bone.name)}')
    stale = [(source, target) for source, target in existing.items() if source not in listed]
    if stale:
        lines.append('# Not found on the connected rigs')
        lines.extend(f'{source} = {target}' for source, target in stale)
    return '\n'.join(lines) + '\n', len(listed)


def bone_space(armature, bone_name, world, label):
    """Position and QC angles (pitch, yaw, roll) of a world matrix in the rest space of the bone."""
    if armature is not None:
        bone = armature.data.bones.get(bone_name)
        if bone is None:
            raise ValueError(f"{label}: bone {bone_name!r} is not in armature {armature.name!r}")
        world = (armature.matrix_world @ bone.matrix_local).inverted() @ world
    location, rotation, _ = world.decompose()
    # QC angles are pitch, yaw, roll: turns around Y, Z and X.
    matrix = rotation.to_matrix()
    angles = rotation.to_euler('XYZ')
    roll, pitch, yaw = angles.x, angles.y, angles.z
    if abs(cos(pitch)) < 1e-3:
        # Pitched straight up or down (within float32 noise, ~0.06 degrees), any yaw and roll adding up to the same
        # turn are equal: keep it all in yaw, as QC authors write it (an upright head bone facing forward: -90 -90 0,
        # not -90 0 -90)
        roll, yaw = 0.0, atan2(-matrix[0][1], matrix[1][1])
    else:
        # The same rotation is also (roll + 180, 180 - pitch, yaw + 180); write the smaller (-90.5 -90 0, not
        # -89.5 90 180)
        other = [(angle + pi) % (2 * pi) - pi for angle in (roll + pi, pi - pitch, yaw + pi)]
        if sum(map(abs, other)) < sum(map(abs, (roll, pitch, yaw))) - 1e-6:
            roll, pitch, yaw = other
    return tuple(location), tuple(degrees(angle) + 0.0 for angle in (pitch, yaw, roll))


def _eye_attachments(models, eye_position):
    """Attachments for the eyes: ``eyes``, the one the engine aims the eyes from (C_BaseAnimating looks it up by
    name), and one per eyeball named after it (``lefteye`` / ``righteye``), on the bone shared by the eyeballs' bones
    (the head, not an eye bone that may turn). ``eyes`` sits at the eye position (usually the bridge of the nose),
    +X from between the eyeballs toward it; without one, between the eyeballs, +X along the model's forward
    (Blender -Y, the eyeballs' forward). +Z stays as near the model's up as +X allows. Each eye's attachment has the
    same rotation and the same offset from its eyeball as ``eyes`` from between them."""
    eyes = [(entry, eye) for entry in models for eye in entry.eyeballs]
    if not eyes:
        return ()
    entry, first = eyes[0]
    between = sum((Vector(eye.position) for _, eye in eyes), Vector()) / len(eyes)
    center = Vector(eye_position) if eye_position is not None else between
    rig = resolve_geometry_rig(entry.geometry.source, entry.geometry.rig)
    bone = first.bone
    if rig is not None and all(eye.bone in rig.data.bones for _, eye in eyes):
        shared = [rig.data.bones[first.bone], *rig.data.bones[first.bone].parent_recursive]
        for _, eye in eyes[1:]:
            chain = {item.name for item in (rig.data.bones[eye.bone], *rig.data.bones[eye.bone].parent_recursive)}
            shared = [item for item in shared if item.name in chain]
        if shared:
            bone = shared[0].name
    aim = eyes_attachment_aim([eye for _, eye in eyes], eye_position)
    forward = Vector(aim if aim is not None else (0.0, -1.0, 0.0))
    up = Vector((0.0, 0.0, 1.0))
    up -= forward * up.dot(forward)
    if up.length < 1e-6:  # aimed straight up or down: +Z toward the model's back or front
        up = Vector((0.0, 1.0, 0.0)) - forward * forward.y
    up.normalize()
    frame = Matrix((forward, up.cross(forward), up)).transposed().to_4x4()
    offset = center - between
    result = []
    for name, point in (("eyes", center), *((eye.name, Vector(eye.position) + offset) for _, eye in eyes)):
        position, rotation = bone_space(rig, bone, Matrix.Translation(point) @ frame, f"Eyeball {first.name!r}")
        result.append(AttachmentRecipe(name, bone, position, rotation))
    return tuple(result)


def _eye_position(output_node):
    if not output_node.use_eye_position:
        return None
    if output_node.eye_position_empty is not None:
        return tuple(rest_world_matrix(output_node.eye_position_empty).translation)
    return tuple(output_node.eye_position)


def _with_eye_attachments(attachments, models, eye_position):
    """The attachments plus the eye ones no Attachment node of the same name already sets."""
    taken = {item.name.casefold() for item in attachments}
    for item in _eye_attachments(models, eye_position):
        if item.name.casefold() not in taken:
            taken.add(item.name.casefold())
            attachments += (item,)
    return attachments


def _rebase_jiggle_offsets(model):
    """Keep bone-local data in place when the exported rest frame changes."""
    swapped = set(model.y_forward_bones)
    if not swapped:
        return model
    basis = Matrix(JIGGLE_Y_FORWARD)
    inverse = basis.transposed()

    def attachment(item):
        if item.bone not in swapped:
            return item
        pitch, yaw, roll = map(radians, item.rotation)
        local = Euler((roll, pitch, yaw)).to_matrix().to_4x4()
        local.translation = item.position
        position, rotation = bone_space(None, item.bone, inverse @ local, item.name)
        return replace(item, position=position, rotation=rotation)

    def hitbox(item):
        if item.bone not in swapped:
            return item
        lo, hi = item.minimum, item.maximum
        return replace(item, minimum=(lo[0], -hi[2], lo[1]), maximum=(hi[0], -lo[2], hi[1]))

    def helper(item):
        if item.control not in swapped:
            return item
        triggers = []
        for trigger in item.triggers:
            rotation = Euler(trigger.control_rotation).to_matrix().to_4x4()
            triggers.append(replace(trigger, control_rotation=tuple((inverse @ rotation @ basis).to_euler())))
        return replace(item, triggers=tuple(triggers))

    return replace(model, attachments=tuple(map(attachment, model.attachments)),
                   hitboxes=tuple(map(hitbox, model.hitboxes)),
                   procedural_bones=tuple(map(helper, model.procedural_bones)))


def recipe_bones(models, items, sfm_rig, armature, geometry_rigs) -> set[str]:
    """Blender names of the bones a model needs even with Deform off: those its eyeballs, ``items`` (attachments,
    hitboxes, procedural bones) and SFM rig (on ``armature``) name, those with weights and those exported objects are
    parented to. ``geometry_rigs``: (geometry, rig) of all of them, so that every mesh gets the same bones."""
    used = {eye.bone for entry in models for eye in entry.eyeballs}
    for item in expand_jiggle_chains(items):
        used.add(item.bone)
        if isinstance(item, (HelperBoneRecipe, AxisInterpRecipe)):
            used.add(item.control)
        elif isinstance(item, AimRecipe):
            used.add(item.parent)
            if not item.attachment:
                used.add(item.target)
    if sfm_rig is not None:
        parents = {bone.name: bone.parent.name if bone.parent else None for bone in armature.data.bones}
        used.update(resolve_rig(sfm_rig, parents).bones(), sfm_rig.hidden_bones)
    for geometry, rig in geometry_rigs:
        if rig is None:
            continue
        for obj in geometry_objects(geometry):
            if obj.parent_type == 'BONE':
                used.add(obj.parent_bone)
            if obj.type != 'MESH':
                continue
            groups = {group.index: group.name for group in obj.vertex_groups
                      if group.name in rig.data.bones and not rig.data.bones[group.name].use_deform}
            if groups:
                used.update(groups[item.group] for vertex in obj.data.vertices for item in vertex.groups
                            if item.weight > 0 and item.group in groups)
    return used


def collect_model_entries(output, resolve) -> tuple[ModelEntryRecipe, ...]:
    return many_inputs(output, "Models", resolve, ModelEntryRecipe)


def collect_model(output_node: SourceIOPropModelNode, resolve) -> ModelRecipe:
    """Resolve one output; callback receives each upstream output socket."""
    from SourceIO.blender_bindings.source1.export_graph.flex_rules import bind_flex_rules
    models = collect_model_entries(output_node, resolve)
    bodygroups = many_inputs(output_node, "Bodygroups", resolve, BodygroupRecipe)
    shared = optional_many(output_node, "Flex Rules", resolve, FlexRuleSetRecipe)
    models, flex_entries = bind_flex_rules(models, shared, bodygroups)
    renames = optional_one(output_node, "Bone names", resolve, BoneRenameRecipe)
    sfm_rig = optional_one(output_node, "SFM rig", resolve, IKRigRecipe)
    procedural = tuple(expand_jiggle_chains(optional_many(
        output_node, "Procedural bones", resolve,
        (HelperBoneRecipe, JiggleBoneRecipe, JiggleChainRecipe, AxisInterpRecipe, AimRecipe))))
    procedural_bones = tuple(item for item in procedural if isinstance(item, HelperBoneRecipe))
    jiggle_bones = tuple(item for item in procedural if isinstance(item, JiggleBoneRecipe))
    idle = one_input(output_node, "Idle", resolve, IdleRecipe)
    if idle is None and output_node.auto_idle:
        idle = IdleRecipe()
    eye_position = _eye_position(output_node)
    attachments = _with_eye_attachments(
        many_inputs(output_node, "Attachments", resolve, AttachmentRecipe), models, eye_position)
    result = ModelRecipe(
        model_path=output_node.model_path.strip().replace('\\', '/'), models=models,
        mostlyopaque=output_node.mostlyopaque,
        ambientboost=output_node.ambientboost,
        material_dirs=material_dirs(output_node),
        bodygroups=bodygroups, flex_entries=flex_entries,
        scale=output_node.model_scale,
        bone_names=renames.names if renames else (),
        skinfamilies=many_inputs(output_node, "Skin families", resolve,
                           SkinFamilyRecipe),
        lods=many_inputs(output_node, "LODs", resolve, LODRecipe),
        collision=one_input(output_node, "Collision", resolve, CollisionRecipe),
        attachments=attachments,
        hitboxes=many_inputs(output_node, "Hitboxes", resolve, HitboxRecipe),
        idle=idle,
        raw_snippets=many_inputs(output_node, "Raw QC", resolve, RawQcRecipe),
        sfm_rig=sfm_rig, procedural_bones=procedural_bones, jiggle_bones=jiggle_bones, eye_position=eye_position,
        max_eye_deflection=(output_node.max_eye_deflection if output_node.use_max_eye_deflection else None),
        eye_range=output_node.eye_range,
        static_prop=output_node.static_prop,
        axis_interps=tuple(item for item in procedural if isinstance(item, AxisInterpRecipe)),
        aim_constraints=tuple(item for item in procedural if isinstance(item, AimRecipe)),
    )
    result.geometries()
    return _rebase_jiggle_offsets(result)
