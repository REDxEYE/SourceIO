"""Procedural bones in an export graph: capturing and posing helper bone triggers, the live helper preview, and
creating Helper bone, Jiggle bone and constraint nodes from recipes, a VRD file or a rebuilt MDL."""

from math import radians

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Euler, Matrix

from SourceIO.blender_bindings.source1.model_export.procedural_bones import (
    JIGGLE_DEFAULTS, JIGGLE_Y_FORWARD, evaluate_helper, helpers_from_vrd, parse_vrd, pose_delta)
from SourceIO.blender_bindings.source1.model_export.prop_qc import BoneRenameRecipe
from SourceIO.blender_bindings.ui.export_nodes.nodes.procedural_bone_nodes import (
    JIGGLE_ANGLE_LIMITS, JIGGLE_BASE_SIDES, SourceIOHelperBoneNode, SourceIOWristTwistNode)
from SourceIO.blender_bindings.ui.export_nodes.nodes.base_node import tag_redraw
from SourceIO.blender_bindings.ui.export_nodes.nodes.prop_nodes import SourceIOPropModelNode
from .model import connected_armature, output_armature
from .resolver import GraphResolver, one_input

# Helper node pointer -> (trigger shares, error) of the last live preview.
preview_state = {}
_previewing = False
_PREVIEW_HANDLERS = (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.frame_change_post)


def armature_rest_bones(armature, y_forward_bones=()):
    """``bone -> (parent, matrix_local)`` of an armature for VRD rendering."""
    bones = {}
    for bone in armature.data.bones:
        rest = np.array(bone.matrix_local)
        if bone.name in y_forward_bones:
            rest = rest @ JIGGLE_Y_FORWARD
        bones[bone.name] = (bone.parent.name if bone.parent else None, rest)
    return bones


def helper_armature(node):
    """The armature a helper or jiggle node is set to, else the rig of the model output it feeds."""
    return node.armature or connected_armature(node.id_data, node)


def _local(matrix_of, bone):
    """Parent-relative matrix of a bone from a per-bone matrix getter."""
    matrix = matrix_of(bone)
    if bone.parent is not None:
        matrix = matrix_of(bone.parent).inverted() @ matrix
    return np.array(matrix)


def _rest_local(bone):
    return _local(lambda item: item.matrix_local, bone)


def capture_trigger(node, trigger, armature):
    """Store the armature's current control and helper pose in a trigger."""
    deltas = {}
    for name in (node.control_bone.strip(), node.bone.strip()):
        pose_bone = armature.pose.bones[name]
        deltas[name] = pose_delta(
            _rest_local(pose_bone.bone),
            _local(lambda bone: armature.pose.bones[bone.name].matrix, pose_bone.bone))
    trigger.control_rotation = deltas[node.control_bone.strip()][0]
    trigger.helper_rotation, trigger.helper_location = deltas[node.bone.strip()]


def pose_trigger(node, trigger, armature):
    """Pose the control and helper bones like a trigger (their own pose channels; constraints may still override
    them)."""
    control = armature.pose.bones[node.control_bone.strip()]
    control.matrix_basis = Matrix.LocRotScale(control.location, Euler(trigger.control_rotation, 'XYZ'), control.scale)
    helper = armature.pose.bones[node.bone.strip()]
    helper.matrix_basis = Matrix.LocRotScale(
        trigger.helper_location, Euler(trigger.helper_rotation, 'XYZ'), helper.scale)


def _helper_bones(node, armature):
    """Validated (helper, control) Blender bones of a node."""
    bones = armature.data.bones
    helper = bones.get(node.bone.strip())
    control = bones.get(node.control_bone.strip())
    if helper is None or control is None:
        raise ValueError(f"Set the helper and control bones of {armature.name!r}")
    if helper.parent is None or control.parent is None:
        raise ValueError("Helper and control bones need parent bones")
    ancestor = control
    while ancestor is not None:
        if ancestor == helper:
            raise ValueError("Control bone is a child of the helper")
        ancestor = ancestor.parent
    return helper, control


def preview_helper(node, armature) -> bool:
    """Pose a node's helper bone from its control like the game does.

    Returns whether the helper's pose changed. Assumes the helper's pose channels drive it (no constraints overriding
    them).
    """
    helper, control = _helper_bones(node, armature)
    pose = armature.pose.bones
    control_pose = pose[control.name]
    rest = _rest_local(helper)
    result = evaluate_helper(
        node.recipe(), rest, _rest_local(control), np.array(control_pose.parent.matrix.inverted() @ control_pose.matrix))
    preview_state[node.as_pointer()] = (result.weights, None)
    basis = np.linalg.inv(rest) @ result.matrix
    helper_pose = pose[helper.name]
    if np.allclose(np.array(helper_pose.matrix_basis), basis, atol=1e-6):
        return False
    helper_pose.matrix_basis = Matrix(basis.tolist())
    return True


def _previewed_nodes():
    for tree in bpy.data.node_groups:
        if tree.bl_idname != 'sourceio.model_definition':
            continue
        for node in tree.nodes:
            if isinstance(node, (SourceIOHelperBoneNode, SourceIOWristTwistNode)) and node.live_preview and not node.mute:
                yield node


def _update_preview(node) -> bool:
    """Run one node's live preview; returns whether a pose or the displayed trigger shares changed."""
    before = preview_state.get(node.as_pointer())
    try:
        armature = helper_armature(node)
        if armature is None:
            raise ValueError("Pick an armature, or connect the node to rigged geometry")
        changed = preview_helper(node, armature)
    except ValueError as exc:
        changed = False
        preview_state[node.as_pointer()] = ((), str(exc))
    return changed or preview_state.get(node.as_pointer()) != before


def update_previews():
    """Run every enabled live preview once; returns whether a pose or the displayed trigger shares changed."""
    global _previewing
    if _previewing:
        return False
    _previewing = True
    changed = False
    try:
        for node in _previewed_nodes():
            changed |= _update_preview(node)
        return changed
    finally:
        _previewing = False


@persistent
def _preview_handler(*_):
    if update_previews():
        tag_redraw('NODE_EDITOR')


def preview_toggled(node):
    """Update of a Helper bone node's Live preview property: start the preview, or reset the helper's pose."""
    if node.live_preview:
        update_previews()
        return
    preview_state.pop(node.as_pointer(), None)
    armature = helper_armature(node)
    helper = armature and armature.pose.bones.get(node.bone.strip())
    if helper is not None:
        helper.matrix_basis = Matrix.Identity(4)


def register_preview():
    for handlers in _PREVIEW_HANDLERS:
        if _preview_handler not in handlers:
            handlers.append(_preview_handler)


def unregister_preview():
    for handlers in _PREVIEW_HANDLERS:
        if _preview_handler in handlers:
            handlers.remove(_preview_handler)


def _link_procedural(output, nodes):
    # The newest link of a multi-input socket comes first: link in reverse to keep the creation order.
    for node in reversed(nodes):
        output.id_data.links.new(node.outputs[0], output.inputs["Procedural bones"])


def _grid_origin(output, count, location, row_offset):
    """Top left corner of a grid of at most four columns of nodes, to the left of the output."""
    columns = min(count, 4)
    x, y = location if location is not None else (output.location.x - 60 - columns * 280, output.location.y + row_offset)
    return x, y, columns


def _fill_helper_node(node, armature, helper):
    node.armature = armature
    node.bone, node.control_bone = helper.bone, helper.control
    node.label = helper.bone
    for item in helper.triggers:
        trigger = node.triggers.add()
        trigger.tolerance = item.tolerance
        trigger.control_rotation = item.control_rotation
        trigger.helper_rotation = item.helper_rotation
        trigger.helper_location = item.helper_location


def _fill_jiggle_node(node, armature, jiggle):
    node.armature = armature
    node.label = node.bone = jiggle.bone
    node.flexible, node.rigid, node.base_spring = jiggle.flexible, jiggle.rigid, jiggle.base_spring
    node.allow_length_flex = jiggle.allow_length_flex
    node.y_forward = jiggle.y_forward
    for name in JIGGLE_DEFAULTS:
        setattr(node, name, getattr(jiggle, name))
    for name in JIGGLE_ANGLE_LIMITS:
        value = getattr(jiggle, f"{name}_constraint")
        setattr(node, f"use_{name}_constraint", value is not None)
        if value is not None:
            setattr(node, f"{name}_constraint", value)
    for side in JIGGLE_BASE_SIDES:
        setattr(node, f"base_{side}_constraint", getattr(jiggle, f"base_{side}_constraint"))


def _add_grid_nodes(output, armature, recipes, location, node_type, fill, row_offset, row_height):
    """Add a node of a type per recipe in a grid, filled by ``fill(node, armature, recipe)``, and link them to the
    output."""
    x, y, columns = _grid_origin(output, len(recipes), location, row_offset)
    created = []
    for index, recipe in enumerate(recipes):
        node = output.id_data.nodes.new(node_type)
        node.location = (x + (index % columns) * 280, y - (index // columns) * row_height)
        fill(node, armature, recipe)
        created.append(node)
    _link_procedural(output, created)
    return created


def add_helper_nodes(output, armature, helpers, location=None):
    """Add a linked Helper bone node per helper recipe (names are Blender bone names)."""
    return _add_grid_nodes(output, armature, helpers, location, "SourceIOHelperBoneNode", _fill_helper_node, 0, 320)


def add_jiggle_nodes(output, armature, jiggles, location=None):
    """Add a linked Jiggle bone node per jiggle recipe (names are Blender bone names)."""
    return _add_grid_nodes(output, armature, jiggles, location, "SourceIOJiggleBoneNode", _fill_jiggle_node, -700, 700)


def add_constraint_nodes(output, axes, aims):
    """Add a linked Axis interpolation node per axis rule and an Aim constraint node per aim rule."""
    tree = output.id_data
    for rule in reversed(axes):
        node = tree.nodes.new('SourceIOAxisInterpNode')
        node.label = node.bone = rule.bone
        node.control, node.axis = rule.control, rule.axis
        for pose, (position, rotation) in zip(node.poses, rule.poses):
            pose.position = position
            pose.rotation = tuple(map(radians, rotation))
        tree.links.new(node.outputs[0], output.inputs['Procedural bones'])
    for rule in reversed(aims):
        node = tree.nodes.new('SourceIOAimConstraintNode')
        node.label = node.bone = rule.bone
        node.parent_bone, node.target, node.attachment = rule.parent, rule.target, rule.attachment
        node.aim, node.up, node.position = rule.aim, rule.up, rule.position
        tree.links.new(node.outputs[0], output.inputs['Procedural bones'])


def _output_bone_names(output):
    renames = one_input(output, "Bone names", GraphResolver(), BoneRenameRecipe)
    return dict(renames.names) if renames else {}


def import_vrd(output, text, location=None):
    """Add a Helper bone node per VRD helper, linked to a model output.

    VRD names are matched through the output's bone rename table and values are converted for its rig and model scale.
    """
    armature = output_armature(output)
    if armature is None:
        raise ValueError(f"{output.name}: connect rigged geometry first")
    helpers = helpers_from_vrd(parse_vrd(text), armature_rest_bones(armature), _output_bone_names(output),
                               output.model_scale)
    return add_helper_nodes(output, armature, helpers, location)


def vrd_target_output(context):
    """The active model output, else the only one in the edited tree."""
    tree = context.space_data.edit_tree
    if isinstance(context.active_node, SourceIOPropModelNode):
        return context.active_node
    outputs = [node for node in tree.nodes if isinstance(node, SourceIOPropModelNode)]
    return outputs[0] if len(outputs) == 1 else None
