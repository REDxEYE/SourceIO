"""Nodes for the procedural constraints compiled in Source 1 MDLs."""
from math import degrees, radians

import bpy
from bpy.types import Node, PropertyGroup

from SourceIO.blender_bindings.source1.model_export.procedural_constraints import AimRecipe, AxisInterpRecipe
from .prop_nodes import _PropNode, _connected_armature


def _bone_field(node, context, layout, name):
    rig = _connected_armature(node.id_data, node)
    if rig is None:
        layout.prop(node, name)
    else:
        layout.prop_search(node, name, rig.data, 'bones')


class SourceIO_PG_AxisPose(PropertyGroup):
    position: bpy.props.FloatVectorProperty(name='Position', subtype='TRANSLATION')
    rotation: bpy.props.FloatVectorProperty(name='Pitch, yaw, roll', subtype='EULER')


class SourceIOAxisInterpNode(_PropNode, Node):
    bl_idname = 'SourceIOAxisInterpNode'
    bl_label = 'Axis interpolation bone'

    bone: bpy.props.StringProperty(name='Bone')
    control: bpy.props.StringProperty(name='Control bone')
    axis: bpy.props.IntProperty(name='Axis (X=1, Y=2, Z=3)', min=1, max=3, default=1)
    poses: bpy.props.CollectionProperty(type=SourceIO_PG_AxisPose)
    show_poses: bpy.props.BoolProperty(name='Show poses')

    def init(self, context):
        self.width = 255
        self.outputs.new('SourceIOProceduralBoneSocket', 'Axis interpolation')
        for _ in range(6):
            self.poses.add()

    def draw_buttons(self, context, layout):
        for name in ('bone', 'control'):
            _bone_field(self, context, layout, name)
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


class SourceIOAimConstraintNode(_PropNode, Node):
    bl_idname = 'SourceIOAimConstraintNode'
    bl_label = 'Aim constraint bone'

    bone: bpy.props.StringProperty(name='Bone')
    parent_bone: bpy.props.StringProperty(name='Parent bone')
    target: bpy.props.StringProperty(name='Target')
    attachment: bpy.props.BoolProperty(name='Aim at attachment')
    aim: bpy.props.FloatVectorProperty(name='Aim direction', default=(1, 0, 0))
    up: bpy.props.FloatVectorProperty(name='Up direction', default=(0, 0, 1))
    position: bpy.props.FloatVectorProperty(name='Base position', subtype='TRANSLATION')

    def init(self, context):
        self.width = 240
        self.outputs.new('SourceIOProceduralBoneSocket', 'Aim constraint')

    def draw_buttons(self, context, layout):
        for name in ('bone', 'parent_bone'):
            _bone_field(self, context, layout, name)
        layout.prop(self, 'attachment')
        if self.attachment:
            layout.prop(self, 'target')
        else:
            _bone_field(self, context, layout, 'target')
        for name in ('aim', 'up', 'position'):
            layout.prop(self, name)

    def recipe(self, resolve=None):
        return AimRecipe(self.bone.strip(), self.parent_bone.strip(), self.target.strip(), self.attachment,
                         tuple(self.aim), tuple(self.up), tuple(self.position))


def add_constraint_nodes(output, axes, aims):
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


classes = (SourceIO_PG_AxisPose, SourceIOAxisInterpNode, SourceIOAimConstraintNode)
