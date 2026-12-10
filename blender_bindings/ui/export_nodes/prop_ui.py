"""Operators that create the scene objects of prop graph nodes."""
from __future__ import annotations

import bpy

from SourceIO.blender_bindings.source1.export_graph.scene_objects import (
    spawn_attachment_empty, spawn_eyeball_empty, toggle_eye_position_empty)
from SourceIO.blender_bindings.ui.export_nodes.nodes.prop_nodes import (
    SourceIOEyeballNode, SourceIOPropAttachmentNode, SourceIOPropModelNode)


def _in_model_editor(context) -> bool:
    space = context.space_data
    return bool(space and space.type == 'NODE_EDITOR' and space.edit_tree
                and space.edit_tree.bl_idname == 'sourceio.model_definition')


class _SpawnEmpty:
    """Create an empty for the named (else active) node and use it. Not registered: subclassing a registered
    operator class loses the parent's Python class (Blender warns on every draw that shows its button)."""
    bl_options = {'REGISTER', 'UNDO'}
    node_name: bpy.props.StringProperty(description='Name of the node to create the empty for')
    _node_type = None
    _node_label = ''
    spawn = None

    @classmethod
    def poll(cls, context):
        return _in_model_editor(context)

    def execute(self, context):
        tree = context.space_data.edit_tree
        node = tree.nodes.get(self.node_name) or context.active_node
        if not isinstance(node, self._node_type):
            self.report({'ERROR'}, f'Select {self._node_label} node')
            return {'CANCELLED'}
        if node.empty is not None:
            self.report({'ERROR'}, f'{node.name} already uses an empty')
            return {'CANCELLED'}
        empty = self.spawn(tree, node, context.scene)
        if empty.parent is not None:
            self.report({'INFO'}, f'Created {empty.name} on bone '
                                  f'{empty.parent_bone}')
        else:
            self.report({'WARNING'},
                        f'Created {empty.name} unparented: no armature '
                        f'with bone {node.bone.strip()!r}')
        return {'FINISHED'}


class SourceIO_OP_SpawnAttachmentEmpty(_SpawnEmpty, bpy.types.Operator):
    bl_idname = "sourceio.spawn_attachment_empty"
    bl_label = "Create empty"
    bl_description = (
        "Create an empty at the attachment's Position and Rotation and use "
        "it instead. It is parented to the bone when the armature (the "
        "node's, or the rig of the connected model output) has that bone")
    _node_type = SourceIOPropAttachmentNode
    _node_label = 'an Attachment'
    spawn = staticmethod(spawn_attachment_empty)


class SourceIO_OP_SpawnEyeballEmpty(_SpawnEmpty, bpy.types.Operator):
    bl_idname = "sourceio.spawn_eyeball_empty"
    bl_label = "Create empty"
    bl_description = (
        "Create a sphere empty at the eyeball's Position, sized by its Diameter, and use it for both. It is "
        "parented to the bone when the armature (the node's, or the rig of the connected model output) has that "
        "bone")
    _node_type = SourceIOEyeballNode
    _node_label = 'an Eyeball'
    spawn = staticmethod(spawn_eyeball_empty)


class SourceIO_OP_PlaceEyePosition(bpy.types.Operator):
    bl_idname = "sourceio.place_eye_position"
    bl_label = "Place eye position"
    bl_description = (
        "Create an empty between the eyeballs to place the eye position in the viewport (usually on the bridge of "
        "the nose): the eyes attachment sits there, facing it from between the eyes, and $eyeposition copies it. "
        "Press again to store its position and delete the empty")
    bl_options = {'REGISTER', 'UNDO'}
    node_name: bpy.props.StringProperty(description='Name of the model output node to place the eye position for')

    @classmethod
    def poll(cls, context):
        return _in_model_editor(context)

    def execute(self, context):
        tree = context.space_data.edit_tree
        node = tree.nodes.get(self.node_name) or context.active_node
        if not isinstance(node, SourceIOPropModelNode):
            self.report({'ERROR'}, 'Select a model output node')
            return {'CANCELLED'}
        empty = toggle_eye_position_empty(tree, node, context.scene)
        if empty is None:
            self.report({'INFO'}, 'Eye position stored: ({:.4g}, {:.4g}, {:.4g})'.format(*node.eye_position))
        else:
            self.report({'INFO'}, f'Move {empty.name} to the eye position, then press again')
        return {'FINISHED'}


classes = (SourceIO_OP_SpawnAttachmentEmpty, SourceIO_OP_SpawnEyeballEmpty, SourceIO_OP_PlaceEyePosition)
