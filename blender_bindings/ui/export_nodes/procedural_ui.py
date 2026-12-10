"""Operators of the procedural bone nodes."""
from pathlib import Path

import bpy
from bpy_extras.io_utils import ImportHelper

from SourceIO.blender_bindings.source1.export_graph.procedural_graph import (
    capture_trigger, helper_armature, import_vrd, pose_trigger, vrd_target_output)
from SourceIO.blender_bindings.source1.model_export.procedural_bones import MAX_TRIGGERS
from SourceIO.blender_bindings.ui.export_nodes.nodes.procedural_bone_nodes import SourceIOHelperBoneNode
from SourceIO.blender_bindings.ui.export_nodes.nodes.prop_nodes import SourceIOPropModelNode
from .node_operator import ModelTreeOperator


class SourceIO_OP_EditHelperTriggers(ModelTreeOperator):
    bl_idname = "sourceio.edit_helper_triggers"
    bl_label = "Edit helper bone triggers"
    bl_description = "Add, recapture, preview or remove a helper bone trigger"

    action: bpy.props.EnumProperty(description='What to do with the trigger', items=(
        ('ADD', "Add", "Add a trigger from the current pose of the control and helper bones"),
        ('UPDATE', "Update", "Replace the trigger with the current pose of the control and helper bones"),
        ('POSE', "Pose", "Pose the control and helper bones like the trigger (with Live preview on, the helper shows "
                         "the game's result instead)"),
        ('REMOVE', "Remove", "Remove the trigger"),
    ))
    node_name: bpy.props.StringProperty(description='Name of the Helper bone node to edit')
    index: bpy.props.IntProperty(description='Position of the trigger in the node\'s list', default=-1)

    @classmethod
    def description(cls, context, properties):
        return next(item.description for item in
                    cls.bl_rna.properties['action'].enum_items
                    if item.identifier == properties.action)

    def _fail(self, message):
        self.report({'ERROR'}, message)
        return {'CANCELLED'}

    def _pose(self, context, node, armature):
        pose_trigger(node, node.triggers[self.index], armature)
        context.view_layer.update()
        return {'FINISHED'}

    def _record(self, context, node, armature):
        """Add a trigger, or replace the one at ``index``, with the current pose."""
        if node.live_preview:
            return self._fail("Turn off Live preview to record a trigger: it is posing the helper")
        if self.action == 'UPDATE':
            trigger = node.triggers[self.index]
        elif len(node.triggers) >= MAX_TRIGGERS:
            return self._fail(f"Source allows at most {MAX_TRIGGERS} triggers")
        else:
            trigger = node.triggers.add()
            if len(node.triggers) > 1:
                trigger.tolerance = node.triggers[-2].tolerance
        context.view_layer.update()
        capture_trigger(node, trigger, armature)
        return {'FINISHED'}

    def execute(self, context):
        node = context.space_data.edit_tree.nodes.get(self.node_name) or context.active_node
        if not isinstance(node, SourceIOHelperBoneNode):
            return self._fail("Select a Helper bone node")
        if self.action != 'ADD' and not 0 <= self.index < len(node.triggers):
            return self._fail(f"{node.name} has no trigger {self.index + 1}")
        if self.action == 'REMOVE':
            node.triggers.remove(self.index)
            return {'FINISHED'}
        armature = helper_armature(node)
        if armature is None:
            return self._fail("Pick an armature, or connect the node to a model output with rigged geometry")
        for label, name in (("helper", node.bone.strip()), ("control", node.control_bone.strip())):
            if name not in armature.pose.bones:
                return self._fail(f"Set a {label} bone of {armature.name!r}")
        if self.action == 'POSE':
            return self._pose(context, node, armature)
        return self._record(context, node, armature)


class SourceIO_OP_ImportVrd(ModelTreeOperator, ImportHelper):
    bl_idname = "sourceio.import_vrd"
    bl_label = "Import VRD"
    bl_description = (
        "Add Helper bone nodes for the helpers of a $proceduralbones VRD file, linked to the model output and "
        "converted for its rig, bone rename table and model scale")
    filename_ext = ".vrd"
    filter_glob: bpy.props.StringProperty(
        description='File name filter of the file browser', default="*.vrd", options={'HIDDEN'})
    output_node: bpy.props.StringProperty(
        description='Name of the model output node that gets the helper bones', options={'HIDDEN'})

    def execute(self, context):
        output = (context.space_data.edit_tree.nodes.get(self.output_node) or vrd_target_output(context))
        if not isinstance(output, SourceIOPropModelNode):
            self.report({'ERROR'}, "Select a Source 1 model output")
            return {'CANCELLED'}
        try:
            text = Path(self.filepath).read_text(encoding='utf-8', errors='replace')
            created = import_vrd(output, text)
        except (OSError, ValueError, RuntimeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Added {len(created)} helper bones to {output.name}")
        return {'FINISHED'}


classes = (SourceIO_OP_EditHelperTriggers, SourceIO_OP_ImportVrd)
