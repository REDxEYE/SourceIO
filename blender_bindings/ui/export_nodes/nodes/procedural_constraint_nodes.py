"""Nodes for the procedural constraints compiled in Source 1 MDLs."""
from math import degrees

import bpy
from bpy.types import Node, PropertyGroup

from SourceIO.blender_bindings.source1.model_export.procedural_constraints import AimRecipe, AxisInterpRecipe
from .base_node import SourceIOModelTreeNode, draw_bone_prop


def _bone_field(node, layout, name):
    from SourceIO.blender_bindings.source1.export_graph.model import connected_armature
    draw_bone_prop(layout, node, name, connected_armature(node.id_data, node))


class SourceIO_PG_AxisPose(PropertyGroup):
    """Bone position and rotation for one direction of the control bone's axis"""
    position: bpy.props.FloatVectorProperty(
        name='Position', subtype='TRANSLATION',
        description='Bone position for this direction of the control axis, written to the VRD axis line')
    rotation: bpy.props.FloatVectorProperty(
        name='Pitch, yaw, roll', subtype='EULER',
        description='Bone rotation for this direction of the control axis, written to the VRD axis line in degrees')


class SourceIOAxisInterpNode(SourceIOModelTreeNode, Node):
    bl_idname = 'SourceIOAxisInterpNode'
    bl_label = 'Axis interpolation bone'
    bl_description = 'Move and turn a bone as a control bone rotates, using six axis poses (VRD axis interpolation)'

    bone: bpy.props.StringProperty(name='Bone', description='Bone the engine moves and rotates')
    control: bpy.props.StringProperty(
        name='Control bone', description='Bone whose rotation selects and blends the six axis poses')
    axis: bpy.props.IntProperty(
        name='Axis (X=1, Y=2, Z=3)', min=1, max=3, default=1,
        description='Axis number written on the VRD bone line: 1 = X, 2 = Y, 3 = Z')
    poses: bpy.props.CollectionProperty(
        type=SourceIO_PG_AxisPose, description='Poses for +X, -X, +Y, -Y, +Z and -Z of the control bone')
    show_poses: bpy.props.BoolProperty(name='Show poses', description='Show the six axis poses on the node')

    def init(self, context):
        self.width = 255
        self.outputs.new('SourceIOProceduralBoneSocket', 'Axis interpolation')
        for _ in range(6):
            self.poses.add()

    def draw_buttons(self, context, layout):
        for name in ('bone', 'control'):
            _bone_field(self, layout, name)
        layout.prop(self, 'axis')
        layout.prop(self, 'show_poses')
        if self.show_poses:
            for direction, pose in zip(('+X', '-X', '+Y', '-Y', '+Z', '-Z'), self.poses):
                box = layout.box()
                box.label(text=direction)
                box.prop(pose, 'position')
                box.prop(pose, 'rotation')

    def recipe(self, resolve=None):
        return AxisInterpRecipe(self.bone.strip(), self.control.strip(), self.axis,
                                tuple((tuple(pose.position), tuple(map(degrees, pose.rotation))) for pose in self.poses))


class SourceIOAimConstraintNode(SourceIOModelTreeNode, Node):
    bl_idname = 'SourceIOAimConstraintNode'
    bl_label = 'Aim constraint bone'
    bl_description = 'Make a bone point at a target bone or attachment (VRD <aimconstraint>)'

    bone: bpy.props.StringProperty(name='Bone', description='Bone that is rotated to aim at the target')
    parent_bone: bpy.props.StringProperty(
        name='Parent bone', description='Parent of the aiming bone, written on the <aimconstraint> line')
    target: bpy.props.StringProperty(
        name='Target', description='Bone, or attachment when Aim at attachment is on, the bone points at')
    attachment: bpy.props.BoolProperty(
        name='Aim at attachment', description='Aim at an attachment by name instead of at a bone')
    aim: bpy.props.FloatVectorProperty(
        name='Aim direction', default=(1, 0, 0), description='Bone axis that points at the target (<aimvector>)')
    up: bpy.props.FloatVectorProperty(
        name='Up direction', default=(0, 0, 1), description='Bone axis that points up while aiming (<upvector>)')
    position: bpy.props.FloatVectorProperty(
        name='Base position', subtype='TRANSLATION',
        description='Position of the bone relative to its parent, converted to Source units (<basepos>)')

    def init(self, context):
        self.width = 240
        self.outputs.new('SourceIOProceduralBoneSocket', 'Aim constraint')

    def draw_buttons(self, context, layout):
        for name in ('bone', 'parent_bone'):
            _bone_field(self, layout, name)
        layout.prop(self, 'attachment')
        if self.attachment:
            layout.prop(self, 'target')
        else:
            _bone_field(self, layout, 'target')
        for name in ('aim', 'up', 'position'):
            layout.prop(self, name)

    def recipe(self, resolve=None):
        return AimRecipe(self.bone.strip(), self.parent_bone.strip(), self.target.strip(), self.attachment,
                         tuple(self.aim), tuple(self.up), tuple(self.position))


classes = (SourceIO_PG_AxisPose, SourceIOAxisInterpNode, SourceIOAimConstraintNode)
