"""Base of the operators that edit the model definition tree open in a node editor."""
import bpy


class ModelTreeOperator(bpy.types.Operator):
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return bool(space and space.type == 'NODE_EDITOR' and space.edit_tree
                    and space.edit_tree.bl_idname == 'sourceio.model_definition')
