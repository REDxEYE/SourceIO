"""Operators that work on the rig of a model: export skeletons and the SFM IK rig node."""
import bpy

from SourceIO.blender_bindings.source1.export_graph.model import connected_armature, model_outputs
from SourceIO.blender_bindings.source1.export_graph.rig_graph import (
    create_heel_attachments, create_pole_targets, detect_rig_bones)
from SourceIO.blender_bindings.source1.model_export.export_skeleton import create_export_skeleton, driver_bones
from SourceIO.blender_bindings.source1.model_export.geometry_rig import resolve_geometry_rig, source_objects
from SourceIO.blender_bindings.ui.export_nodes.nodes.prop_nodes import SourceIOPropGeometryNode
from SourceIO.blender_bindings.ui.export_nodes.nodes.sfm_rig_nodes import SourceIOSfmIkRigNode
from .node_operator import ModelTreeOperator


SOURCE_BONE_LIMIT = 128  # MAXSTUDIOBONES


class SourceIO_OP_CreateExportSkeleton(ModelTreeOperator):
    bl_idname = "sourceio.create_export_skeleton"
    bl_label = "Create export skeleton"
    bl_description = (
        "For meshes on a control rig (Auto-Rig Pro, Rigify, ...): create an armature with only its deform bones, "
        "parented to each other in a plain hierarchy, and export the geometry of this rig with it. "
        "Check the parents of the new armature and edit them if needed")

    geometry_node: bpy.props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    follow_control_rig: bpy.props.BoolProperty(
        name='Follow control rig', options={'SKIP_SAVE'},
        description='Add Copy Transforms constraints so the export bones follow the control rig pose')
    test_on_meshes: bpy.props.BoolProperty(
        name='Test on meshes', options={'SKIP_SAVE'},
        description='Redirect Armature modifiers on the affected meshes to the export skeleton. Undo restores them')

    def invoke(self, context, _event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        tree = context.space_data.edit_tree
        rigs = {}
        for node in tree.nodes:
            if isinstance(node, SourceIOPropGeometryNode):
                source = node.obj if node.source_type == 'OBJECT' else node.collection
                try:
                    rigs[node.name] = source and resolve_geometry_rig(source, node.rig)
                except ValueError as error:
                    if node.name == self.geometry_node:
                        self.report({'ERROR'}, str(error))
                        return {'CANCELLED'}
        rig = rigs.get(self.geometry_node)
        if rig is None:
            self.report({'ERROR'}, 'Pick geometry with an armature first')
            return {'CANCELLED'}
        if all(bone.use_deform for bone in rig.data.bones):
            self.report({'ERROR'}, f'{rig.name} has only deform bones; it can be exported as it is')
            return {'CANCELLED'}
        nodes = [tree.nodes[name] for name, other in rigs.items() if other == rig]
        objects = {obj for node in nodes
                   for obj in source_objects(node.obj if node.source_type == 'OBJECT' else node.collection)}
        parent_bones = {obj.parent_bone for obj in objects if obj.parent == rig and obj.parent_type == 'BONE'}
        modifiers = []
        if self.test_on_meshes:
            for obj in objects:
                if obj.type != 'MESH':
                    continue
                for modifier in obj.modifiers:
                    if modifier.type != 'ARMATURE' or modifier.object != rig:
                        continue
                    if not obj.is_editable or modifier.is_property_readonly('object'):
                        self.report({'ERROR'}, f'{obj.name}: Armature modifier {modifier.name!r} is not editable')
                        return {'CANCELLED'}
                    modifiers.append(modifier)
        skeleton = create_export_skeleton(rig, parent_bones | driver_bones(objects, rig),
                                          follow_control_rig=self.follow_control_rig)
        for modifier in modifiers:
            modifier.object = skeleton
        for node in nodes:
            node.rig = skeleton
        for node in tree.nodes:
            # Nodes of add-ons may compute theirs from the nodes they are linked to.
            if 'armature' in node.bl_rna.properties and node.armature == rig:
                node.armature = skeleton
        bones = skeleton.data.bones
        roots = [bone.name for bone in bones if bone.parent is None]
        message = f'{skeleton.name}: {len(bones)} of {len(rig.data.bones)} bones'
        if self.test_on_meshes:
            message += f'; redirected {len(modifiers)} Armature modifiers'
        if len(roots) > 1:
            message += f'; {len(roots)} have no parent, check them: ' + ', '.join(roots[:8])
        if len(bones) > SOURCE_BONE_LIMIT:
            message += f'; Source allows {SOURCE_BONE_LIMIT} bones, remove {len(bones) - SOURCE_BONE_LIMIT} or more'
        self.report({'WARNING'} if len(roots) > 1 or len(bones) > SOURCE_BONE_LIMIT else {'INFO'}, message)
        return {'FINISHED'}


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


classes = (SourceIO_OP_CreateExportSkeleton, SourceIO_OP_DetectSfmRigBones, SourceIO_OP_CreateSfmPoleTargets,
           SourceIO_OP_CreateSfmHeelAttachments)
