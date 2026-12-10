"""Operators of the SFM IK rig node."""
import bpy

from SourceIO.blender_bindings.source1.export_graph.model import connected_armature, model_outputs
from SourceIO.blender_bindings.source1.export_graph.rig_graph import (
    create_heel_attachments, create_pole_targets, detect_rig_bones)
from SourceIO.blender_bindings.ui.export_nodes.nodes.sfm_rig_nodes import SourceIOSfmIkRigNode
from .node_operator import ModelTreeOperator


class _RigNodeOperator(ModelTreeOperator):
    rig_node: bpy.props.StringProperty(description='Name of the SFM IK rig node to act on')

    def _target(self, context):
        """The edited tree, the rig node and its armature; the last two are None after a reported error."""
        tree = context.space_data.edit_tree
        node = tree.nodes.get(self.rig_node) or context.active_node
        if not isinstance(node, SourceIOSfmIkRigNode):
            self.report({'ERROR'}, 'Select an SFM IK rig node')
            return tree, None, None
        armature = node.armature or connected_armature(tree, node)
        if armature is None:
            self.report({'ERROR'}, 'Pick an armature, or connect the rig to a model output with rigged geometry')
            return tree, None, None
        return tree, node, armature

    def _report(self, made, existing, what, skipped):
        message = f'Created {made} {what}'
        if existing:
            message += f', {existing} already exist'
        if skipped:
            message += '; skipped ' + '; '.join(skipped)
        self.report({'WARNING'} if skipped else {'INFO'}, message)


class SourceIO_OP_DetectSfmRigBones(_RigNodeOperator):
    bl_idname = "sourceio.detect_sfm_rig_bones"
    bl_label = "Detect bones"
    bl_description = (
        "Fill pelvis, chest and head from the armature (the node's, or the "
        "rig of the connected model output) and add an IK chain node for "
        "every arm and leg found. Hands, feet, pelvis and head are found by "
        "name, the rest by hierarchy")

    def execute(self, context):
        tree, node, armature = self._target(context)
        if node is None:
            return {'CANCELLED'}
        created, found, missing = detect_rig_bones(tree, node, armature)
        message = f'{armature.name}: added {len(created)} IK chains, {found - len(created)} already connected'
        if missing:
            message += '; not found: ' + ', '.join(missing)
        self.report({'WARNING'} if missing else {'INFO'}, message)
        return {'FINISHED'}


class SourceIO_OP_CreateSfmPoleTargets(_RigNodeOperator):
    bl_idname = "sourceio.create_sfm_pole_targets"
    bl_label = "Pole targets"
    bl_description = (
        "Create an empty for every knee, elbow and chain pole control that "
        "has none, where the rig would put it by itself. Move the empties to "
        "choose the direction each limb bends in")

    def execute(self, context):
        tree, node, armature = self._target(context)
        if node is None:
            return {'CANCELLED'}
        made, existing, skipped = create_pole_targets(node, armature, context.scene)
        self._report(made, existing, 'pole targets', skipped)
        return {'FINISHED'}


class SourceIO_OP_CreateSfmHeelAttachments(_RigNodeOperator):
    bl_idname = "sourceio.create_sfm_heel_attachments"
    bl_label = "Heel attachments"
    bl_description = (
        "Add the heel attachment the foot roll slider needs for every leg "
        "with a toe bone, as Attachment nodes on the connected model output. "
        "They are placed under the ankle at the height of the toe bone")

    def execute(self, context):
        tree, node, armature = self._target(context)
        if node is None:
            return {'CANCELLED'}
        if not model_outputs(tree, node):
            self.report({'ERROR'}, 'Connect the rig to a model output first')
            return {'CANCELLED'}
        made, existing, skipped = create_heel_attachments(tree, node, armature, context.scene)
        self._report(made, existing, 'heel attachments', skipped)
        return {'FINISHED'}


classes = (SourceIO_OP_DetectSfmRigBones, SourceIO_OP_CreateSfmPoleTargets, SourceIO_OP_CreateSfmHeelAttachments)
