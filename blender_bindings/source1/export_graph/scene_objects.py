"""Scene objects the export graph creates for its nodes: attachment, eyeball and eye position empties."""
from __future__ import annotations

import bpy
from mathutils import Euler, Matrix, Vector

from SourceIO.blender_bindings.source1.export_graph.model import connected_armature
from SourceIO.blender_bindings.source1.export_graph.resolver import upstream_nodes
from SourceIO.blender_bindings.source1.model_export.geometry_capture import rest_world_matrix
from SourceIO.blender_bindings.ui.export_nodes.nodes.prop_nodes import SourceIOEyeballNode

# Custom property marking the empty "Place eye position" created; only that one is deleted when storing.
EYE_POSITION_TAG = "sourceio_eye_position"


def attach_to_bone(obj, armature, bone_name, rest_world):
    """Parent an object to a bone so that it follows the pose and sits at
    ``rest_world`` while the bone is in its rest pose.
    """
    pose_bone = armature.pose.bones[bone_name]
    bone = pose_bone.bone
    world = armature.matrix_world
    deform = pose_bone.matrix @ bone.matrix_local.inverted()  # the bone's pose change, in armature space
    if bone.use_relative_parent:
        parent = deform  # Relative Parenting: children follow only that change
    else:
        parent = pose_bone.matrix @ Matrix.Translation((0, bone.length, 0))  # else they sit at the bone's tail
    obj.parent = armature
    obj.parent_type = 'BONE'
    obj.parent_bone = bone_name
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_basis = (world @ parent).inverted() @ world @ deform @ world.inverted() @ rest_world


def _node_armature_bone(tree, node):
    """The armature of a node (taking the connected output's rig when it has none, and storing it on the node) and
    the node's bone in it, if any."""
    armature = node.armature or connected_armature(tree, node)
    if armature is None:
        return None, None
    node.armature = armature
    return armature, armature.data.bones.get(node.bone.strip())


def _place(empty, armature, bone, scene, rest_world, rest_local=None):
    """Link the empty next to its armature (else into the scene) and put it at ``rest_world``, on the bone when
    there is one."""
    for collection in (armature.users_collection if armature else ()) or (scene.collection,):
        collection.objects.link(empty)
    if bone is not None:
        attach_to_bone(empty, armature, bone.name, rest_world)
    else:
        empty.matrix_basis = rest_local if rest_local is not None else rest_world


def spawn_attachment_empty(tree, node, scene):
    """Create the empty of an Attachment node at its Position and Rotation,
    parented to its bone when the armature has it.
    """
    armature, bone = _node_armature_bone(tree, node)
    pitch, yaw, roll = node.rotation
    rest = Matrix.Translation(node.position) @ Euler(
        (roll, pitch, yaw), 'XYZ').to_matrix().to_4x4()
    empty = bpy.data.objects.new(
        node.attachment_name.strip() or "attachment", None)
    empty.empty_display_type = 'ARROWS'
    if bone is not None:
        empty.empty_display_size = max(bone.length * 0.5, 1e-3)
        world = armature.matrix_world @ bone.matrix_local @ rest
    else:
        world = rest
    _place(empty, armature, bone, scene, world, rest)
    node.empty = empty
    return empty


def spawn_eyeball_empty(tree, node, scene):
    """Create a sphere empty the size of an Eyeball node's eye at its Position, parented to its bone when the armature
    has it; the node then takes its center and diameter from the empty.
    """
    armature, bone = _node_armature_bone(tree, node)
    empty = bpy.data.objects.new(node.eyeball_name.strip() or "eyeball", None)
    empty.empty_display_type = 'SPHERE'
    empty.empty_display_size = max(node.diameter / 2, 1e-3)
    _place(empty, armature, bone, scene, Matrix.Translation(node.position))
    node.empty = empty
    node.diameter_from_empty = True
    return empty


def _stored_eye_position(output, empty):
    """Keep the placed empty's rest position in Eye position, turn $eyeposition on and delete the empty."""
    output.eye_position = rest_world_matrix(empty).translation
    output.eye_position_empty = None
    bpy.data.objects.remove(empty, do_unlink=True)
    output.use_eye_position = True


def _eye_position_start(output, empty, eyes):
    """Where a placed eye position starts: the picked object, the stored position, or between the eyeballs."""
    if empty is not None:  # an object the user picked: start from it, never delete it
        return rest_world_matrix(empty).translation
    centers = [rest_world_matrix(node.empty).translation if node.empty else Vector(node.position) for node in eyes]
    if output.use_eye_position or not centers:
        return Vector(output.eye_position)
    return sum(centers, Vector()) / len(centers)


def toggle_eye_position_empty(tree, output, scene):
    """Place, then store a model output's eye position (the eyes attachment and $eyeposition).

    Placing creates an empty between the output's eyeballs (at the Eye position object, or Eye position, when set),
    parented to the first eyeball's bone when its armature has that bone, and uses it. Storing (the Eye position
    object is that empty) keeps its rest position in Eye position, turns $eyeposition on and deletes the empty.
    Returns the created empty, or None after storing.
    """
    empty = output.eye_position_empty
    if empty is not None and empty.get(EYE_POSITION_TAG):
        _stored_eye_position(output, empty)
        return None
    upstream = set(upstream_nodes(output))
    eyes = [node for node in tree.nodes if isinstance(node, SourceIOEyeballNode) and node in upstream]
    point = _eye_position_start(output, empty, eyes)
    armature = bone = None
    if eyes:
        armature = eyes[0].armature or connected_armature(tree, eyes[0])
        bone = armature.data.bones.get(eyes[0].bone.strip()) if armature is not None else None
    empty = bpy.data.objects.new("eye position", None)
    empty[EYE_POSITION_TAG] = True
    empty.empty_display_type = 'PLAIN_AXES'
    empty.empty_display_size = max((eyes[0].diameter if eyes else 0.0) / 2, 1e-3)
    empty.show_in_front = True
    _place(empty, armature, bone, scene, Matrix.Translation(point))
    output.eye_position_empty = empty
    return empty
