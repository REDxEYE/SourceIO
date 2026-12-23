"""Nodes that describe a Source Filmmaker IK rig script written next to the
exported model."""

import bpy
from bpy.types import Node

from SourceIO.blender_bindings.source1.export_graph.resolver import many_inputs
from SourceIO.blender_bindings.source1.model_export.geometry_capture import rest_world_matrix
from SourceIO.blender_bindings.source1.model_export.sfm_rig import (
    BONE_FIELDS, DEFAULT_HIDDEN_GROUPS, ConstraintRecipe, FingerRecipe, FKChainRecipe, IKChainRecipe, IKRigRecipe)
from .base_node import PersistentRecipeNode, SourceIOModelTreeNode, draw_bone_prop
from .prop_nodes import PropSocket


def _pole_property(label):
    return bpy.props.PointerProperty(
        name=label, type=bpy.types.Object,
        description="Object marking where this pole control goes; blank "
                    "derives it from the bend of the limb")


def _pole(obj):
    return None if obj is None else tuple(rest_world_matrix(obj).translation)


class SourceIOSfmRigSocket(PropSocket):
    """The finished SFM IK rig, written next to the model as a rig script"""
    bl_idname = "SourceIOSfmRigSocket"
    bl_label = "SFM IK rig"
    color = (0.25, 0.75, 0.55, 1.0)


class SourceIOSfmIkChainSocket(PropSocket):
    """An IK limb (chain, arm or leg) of the SFM rig"""
    bl_idname = "SourceIOSfmIkChainSocket"
    bl_label = "SFM IK chain"
    color = (0.55, 0.75, 0.25, 1.0)


class SourceIOSfmFkChainSocket(PropSocket):
    """An FK chain of the SFM rig, e.g. a tail"""
    bl_idname = "SourceIOSfmFkChainSocket"
    bl_label = "SFM FK chain"
    color = (0.75, 0.65, 0.25, 1.0)


class SourceIOSfmConstraintSocket(PropSocket):
    """A finger or constraint of the SFM rig"""
    bl_idname = "SourceIOSfmConstraintSocket"
    bl_label = "SFM constraint"
    color = (0.75, 0.35, 0.35, 1.0)


# Part inputs of the rig node; new ones go last so saved nodes can get them.
# Finger nodes plug into Constraints.
RIG_INPUTS = (("SourceIOSfmIkChainSocket", "IK chains"),
              ("SourceIOSfmFkChainSocket", "FK chains"),
              ("SourceIOSfmConstraintSocket", "Constraints"))


def _csv(text):
    return tuple(name.strip() for name in text.split(",") if name.strip())


def _bone_property(label, description=""):
    return bpy.props.StringProperty(name=label, description=description)


class SourceIOSfmIkRigNode(PersistentRecipeNode, SourceIOModelTreeNode, Node):
    bl_idname = "SourceIOSfmIkRigNode"
    bl_label = "SFM IK rig"
    bl_description = "Collect IK chains, FK chains and constraints into an SFM rig script written next to the model"

    armature: bpy.props.PointerProperty(
        name="Armature",
        description="Used to pick and detect bones; the export validates "
                    "against the model's rig",
        type=bpy.types.Object, poll=lambda self, obj: obj.type == "ARMATURE")
    script_name: bpy.props.StringProperty(
        name="Script name",
        description="Name in SFM's Rig menu; blank uses rig_ik_<model name>")
    foot_roll: bpy.props.BoolProperty(
        name="Foot roll", default=True,
        description="Add the foot roll slider for feet with a toe bone when "
                    "the model has pvt_heel_R / pvt_heel_L attachments")
    hidden_groups: bpy.props.StringProperty(
        name="Hide groups", default=", ".join(DEFAULT_HIDDEN_GROUPS),
        description="Comma separated SFM control groups hidden while the "
                    "rig is attached. Add Unknown and Other to match "
                    "Valve's rig when every extra bone is covered elsewhere")

    hide_driven_bones: bpy.props.BoolProperty(
        name="Hide driven bones", default=True,
        description="Move the bones the rig drives into a hidden control "
                    "group so they cannot be selected instead of a rig "
                    "handle; other bones stay visible in Unknown (as "
                    "rig_universal does)")
    hidden_bones: bpy.props.StringProperty(
        name="Also hide bones",
        description="Comma separated extra bones to hide with the rig, e.g. "
                    "helper bones that overlap a handle")

    pelvis: _bone_property(
        "Pelvis",
        "Root of the body; rig_pelvis moves everything above, rig_hips only "
        "the pelvis")
    chest: _bone_property(
        "Chest",
        "Last spine bone; every bone between it and the pelvis gets "
        "a spine control")
    head: _bone_property(
        "Head", "Bones between it and the chest get neck controls")

    def init(self, context):
        self.ensure_node_id()
        self.width = 260
        for socket_type, name in RIG_INPUTS:
            self.inputs.new(socket_type, name, use_multi_input=True)
        self.outputs.new("SourceIOSfmRigSocket", "SFM rig")

    def draw_buttons(self, context, layout):
        layout.prop(self, "armature")
        layout.operator(
            "sourceio.detect_sfm_rig_bones", icon='VIEWZOOM'
        ).rig_node = self.name
        row = layout.row(align=True)
        row.operator(
            "sourceio.create_sfm_pole_targets", icon='EMPTY_AXIS'
        ).rig_node = self.name
        row.operator(
            "sourceio.create_sfm_heel_attachments", icon='PIVOT_CURSOR'
        ).rig_node = self.name
        layout.prop(self, "script_name")
        body = layout.column(align=True)
        for name in ("pelvis", "chest", "head"):
            draw_bone_prop(body, self, name, self.armature)
        layout.prop(self, "foot_roll")
        layout.prop(self, "hidden_groups")
        layout.prop(self, "hide_driven_bones")
        layout.prop(self, "hidden_bones")

    def recipe(self, resolve=None):
        try:
            parts = many_inputs(self, "Constraints", resolve, (ConstraintRecipe, FingerRecipe))
            return IKRigRecipe(
                chains=many_inputs(self, "IK chains", resolve, IKChainRecipe),
                fk_chains=many_inputs(self, "FK chains", resolve, FKChainRecipe),
                fingers=tuple(part for part in parts
                              if isinstance(part, FingerRecipe)),
                constraints=tuple(part for part in parts
                                  if isinstance(part, ConstraintRecipe)),
                script_name=self.script_name.strip(), foot_roll=self.foot_roll,
                hidden_groups=_csv(self.hidden_groups),
                hide_driven_bones=self.hide_driven_bones,
                hidden_bones=_csv(self.hidden_bones),
                node_id=self.ensure_node_id(),
                **{name: getattr(self, name).strip() for name in BONE_FIELDS})
        except ValueError as exc:
            raise ValueError(f"{self.name}: {exc}") from exc


def _rig_armature(node):
    """Armature of the rig node this part is linked to, for bone pickers."""
    for link in node.outputs[0].links:
        armature = getattr(link.to_node, "armature", None)
        if armature is not None:
            return armature
    return None


class SourceIOSfmIkChainNode(PersistentRecipeNode, SourceIOModelTreeNode, Node):
    bl_idname = "SourceIOSfmIkChainNode"
    bl_label = "SFM IK chain"
    bl_description = "A limb with an IK handle and pole control in the SFM rig"

    kind: bpy.props.EnumProperty(name="Kind", items=(
        ("CHAIN", "Chain", "Controls rig_<name> and rig_<name>_pole"),
        ("ARM", "Arm",
         "Controls rig_hand_<name>, rig_elbow_<name> and an optional "
         "rig_collar_<name>"),
        ("LEG", "Leg",
         "Controls rig_foot_<name>, rig_knee_<name>, an optional "
         "rig_toe_<name> and foot roll"),
    ), default="CHAIN", description="Kind of limb; sets which rig controls are created")
    chain_name: bpy.props.StringProperty(
        name="Name", default="limb",
        description="Suffix of the control names. The biped's own limbs are "
                    "named R and L, so use e.g. R2 or mid_L for more arms "
                    "or legs")
    start_bone: _bone_property("Start bone", "Upper bone of the limb")
    end_bone: _bone_property(
        "End bone",
        "Bone that follows the IK handle; must be the grandchild of the "
        "start bone")
    collar_bone: _bone_property(
        "Collar bone",
        "Optional parent of the start bone that gets its own control")
    toe_bone: _bone_property(
        "Toe bone",
        "Optional child of the end bone; enables the foot roll slider")
    heel_attachment: bpy.props.StringProperty(
        name="Heel attachment",
        description="Attachment the foot rolls around; blank uses "
                    "pvt_heel_<name>")
    group: bpy.props.StringProperty(
        name="Control group",
        description="SFM control group; blank picks one from the kind "
                    "and name")
    pole_target: _pole_property("Pole target")

    def init(self, context):
        self.ensure_node_id()
        self.width = 240
        self.outputs.new("SourceIOSfmIkChainSocket", "IK chain")

    def draw_buttons(self, context, layout):
        layout.prop(self, "kind")
        layout.prop(self, "chain_name")
        armature = _rig_armature(self)
        if self.kind == "ARM":
            draw_bone_prop(layout, self, "collar_bone", armature)
        draw_bone_prop(layout, self, "start_bone", armature)
        draw_bone_prop(layout, self, "end_bone", armature)
        layout.prop(self, "pole_target")
        if self.kind == "LEG":
            draw_bone_prop(layout, self, "toe_bone", armature)
            if self.toe_bone.strip():
                layout.prop(self, "heel_attachment")
        layout.prop(self, "group")

    def recipe(self, resolve=None):
        try:
            return IKChainRecipe(
                self.chain_name.strip(), self.start_bone.strip(),
                self.end_bone.strip(), self.kind,
                collar=self.collar_bone.strip() if self.kind == "ARM" else "",
                toe=self.toe_bone.strip() if self.kind == "LEG" else "",
                group=self.group.strip(),
                heel_attachment=(self.heel_attachment.strip()
                                 if self.kind == "LEG" else ""),
                pole=_pole(self.pole_target), node_id=self.ensure_node_id())
        except ValueError as exc:
            raise ValueError(f"{self.name}: {exc}") from exc


class SourceIOSfmFkChainNode(PersistentRecipeNode, SourceIOModelTreeNode, Node):
    bl_idname = "SourceIOSfmFkChainNode"
    bl_label = "SFM FK chain"
    bl_description = "A chain of bones that each get an FK control in the SFM rig"

    chain_name: bpy.props.StringProperty(
        name="Name", default="tail",
        description="Controls are named rig_<name>_0, rig_<name>_1, ... "
                    "(rig_<name> for a single bone)")
    start_bone: _bone_property(
        "Start bone", "First bone that gets a rig control")
    end_bone: _bone_property(
        "End bone",
        "Descendant of the start bone ending the chain; blank for one control")
    group: bpy.props.StringProperty(
        name="Control group",
        description="SFM control group; blank uses RigExtra")

    def init(self, context):
        self.ensure_node_id()
        self.width = 220
        self.outputs.new("SourceIOSfmFkChainSocket", "FK chain")

    def draw_buttons(self, context, layout):
        layout.prop(self, "chain_name")
        armature = _rig_armature(self)
        draw_bone_prop(layout, self, "start_bone", armature)
        draw_bone_prop(layout, self, "end_bone", armature)
        layout.prop(self, "group")

    def recipe(self, resolve=None):
        try:
            return FKChainRecipe(
                self.chain_name.strip(), self.start_bone.strip(),
                self.end_bone.strip(), self.group.strip(), node_id=self.ensure_node_id())
        except ValueError as exc:
            raise ValueError(f"{self.name}: {exc}") from exc


_CURL_AXES = {"X": (1.0, 0.0, 0.0), "-X": (-1.0, 0.0, 0.0),
              "Y": (0.0, 1.0, 0.0), "-Y": (0.0, -1.0, 0.0),
              "Z": (0.0, 0.0, 1.0), "-Z": (0.0, 0.0, -1.0)}


class SourceIOSfmFingerNode(PersistentRecipeNode, SourceIOModelTreeNode, Node):
    bl_idname = "SourceIOSfmFingerNode"
    bl_label = "SFM finger"
    bl_description = "A finger with per-bone controls and a curl slider in the SFM rig"

    finger_name: bpy.props.StringProperty(
        name="Name", default="index_R",
        description="Controls are named rig_<name>_0, rig_<name>_1, ... and "
                    "the curl slider rig_curl_<name>")
    start_bone: _bone_property(
        "Root bone", "First finger bone; its control bends the finger root")
    end_bone: _bone_property("Tip bone", "Last finger bone")
    group: bpy.props.StringProperty(
        name="Control group",
        description="SFM control group; blank uses RigExtra")
    curl_axis: bpy.props.EnumProperty(
        name="Curl axis",
        items=[(key, key, f"Bend around each bone's local {key} axis")
               for key in _CURL_AXES],
        default="X",
        description="Axis of the finger bones that curls them towards the "
                    "palm; check by rotating a finger bone around it in "
                    "Blender")
    curl_angle: bpy.props.FloatProperty(
        name="Curl angle", default=90.0, min=-180.0, max=180.0,
        description="Degrees every joint bends with the slider at 1")
    curl_default: bpy.props.FloatProperty(
        name="Slider rest", default=0.2, min=0.0, max=0.99,
        description="Slider value of the modelled pose; lower values bend "
                    "the finger back")

    def init(self, context):
        self.ensure_node_id()
        self.width = 220
        self.outputs.new("SourceIOSfmConstraintSocket", "Constraint")

    def draw_buttons(self, context, layout):
        layout.prop(self, "finger_name")
        armature = _rig_armature(self)
        draw_bone_prop(layout, self, "start_bone", armature)
        draw_bone_prop(layout, self, "end_bone", armature)
        layout.prop(self, "group")
        layout.prop(self, "curl_axis")
        layout.prop(self, "curl_angle")
        layout.prop(self, "curl_default")

    def recipe(self, resolve=None):
        try:
            return FingerRecipe(
                self.finger_name.strip(), self.start_bone.strip(),
                self.end_bone.strip(), self.group.strip(),
                _CURL_AXES[self.curl_axis], float(self.curl_angle),
                float(self.curl_default), node_id=self.ensure_node_id())
        except ValueError as exc:
            raise ValueError(f"{self.name}: {exc}") from exc


class SourceIOSfmConstraintNode(PersistentRecipeNode, SourceIOModelTreeNode, Node):
    bl_idname = "SourceIOSfmConstraintNode"
    bl_label = "SFM constraint"
    bl_description = "A point, orient, parent or aim constraint, or a rotation slider, on a bone in the SFM rig"

    kind: bpy.props.EnumProperty(name="Type", items=(
        ("POINT", "Point",
         "Constrained object follows the position of its targets"),
        ("ORIENT", "Orient",
         "Constrained object follows the rotation of its targets"),
        ("PARENT", "Parent",
         "Constrained object follows position and rotation as if parented"),
        ("AIM", "Aim", "Constrained object points at its targets"),
        ("ROTATION", "Rotation slider",
         "A slider turns the constrained object around an axis"),
    ), default="ORIENT", description="How the constrained object follows its targets")
    slave: bpy.props.StringProperty(
        name="Constrained",
        description="Bone or rig control (rig_...) that is constrained")
    targets: bpy.props.StringProperty(
        name="Targets",
        description="Comma separated bones or rig controls (rig_hand_R, "
                    "rig_tail_2, ...), each with an optional weight: "
                    "rig_hand_R=0.5, rig_elbow_R=0.5")
    maintain_offset: bpy.props.BoolProperty(
        name="Maintain offset", default=True,
        description="Keep the constrained object where it is in the "
                    "reference pose")
    slider_name: bpy.props.StringProperty(
        name="Slider name", default="rig_slider",
        description="Name of the slider control in SFM")
    axis: bpy.props.EnumProperty(
        name="Axis", items=(("X", "X", ""), ("Y", "Y", ""), ("Z", "Z", "")),
        default="X", description="Axis the slider rotates the constrained bone around")
    degrees: bpy.props.FloatProperty(
        name="Degrees", default=90.0,
        description="Rotation over the whole slider range")
    slider_default: bpy.props.FloatProperty(
        name="Default", default=0.5, min=0.0, max=1.0,
        description="Slider position of the reference pose")
    group: bpy.props.StringProperty(
        name="Control group",
        description="Group of the slider; blank uses RigExtra")

    def init(self, context):
        self.ensure_node_id()
        self.width = 240
        self.outputs.new("SourceIOSfmConstraintSocket", "Constraint")

    def draw_buttons(self, context, layout):
        layout.prop(self, "kind")
        draw_bone_prop(layout, self, "slave", _rig_armature(self))
        if self.kind == "ROTATION":
            for name in ("slider_name", "axis", "degrees", "slider_default",
                         "group"):
                layout.prop(self, name)
        else:
            layout.prop(self, "targets")
            layout.prop(self, "maintain_offset")

    def _targets(self):
        """``(name, weight)`` of the comma separated targets; the weight defaults to 1."""
        targets = []
        for item in self.targets.split(","):
            name, _, weight = item.partition("=")
            if not item.strip():
                continue
            try:
                targets.append((name.strip(), float(weight) if weight.strip() else 1.0))
            except ValueError:
                raise ValueError(f"target weight {weight.strip()!r} is not a number") from None
        return tuple(targets)

    def _rotation_recipe(self):
        return ConstraintRecipe(
            "ROTATION", self.slave.strip(), name=self.slider_name.strip(),
            axis=tuple(float(self.axis == axis) for axis in "XYZ"), degrees=self.degrees,
            default=self.slider_default, group=self.group.strip(), node_id=self.ensure_node_id())

    def recipe(self, resolve=None):
        try:
            if self.kind == "ROTATION":
                return self._rotation_recipe()
            return ConstraintRecipe(self.kind, self.slave.strip(), self._targets(), self.maintain_offset,
                                    node_id=self.ensure_node_id())
        except ValueError as exc:
            raise ValueError(f"{self.name}: {exc}") from exc


sockets = (SourceIOSfmRigSocket, SourceIOSfmIkChainSocket,
           SourceIOSfmFkChainSocket, SourceIOSfmConstraintSocket)
classes = sockets + (SourceIOSfmIkRigNode, SourceIOSfmIkChainNode,
                     SourceIOSfmFkChainNode, SourceIOSfmFingerNode,
                     SourceIOSfmConstraintNode)
