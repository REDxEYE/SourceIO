"""Nodes for studiomdl procedural bones ($proceduralbones VRD).

A Helper bone node is one VRD ``<helper>``: a bone posed by the engine from the rotation of a control bone. Its triggers
are poses captured from the armature: pose the control (and the helper the way it should follow) and add a trigger.
Values are stored relative to the rest pose, as pose bones show them, so they survive bone renames and model scale
changes.
"""

import bpy
from bpy.types import Node, PropertyGroup

from SourceIO.blender_bindings.source1.model_export.procedural_bones import (
    DEFAULT_TOLERANCE, JIGGLE_BASE_RANGE, JIGGLE_DEFAULTS, HelperBoneRecipe, HelperTriggerRecipe, JiggleBoneRecipe)
from .base_node import SourceIOModelTreeNode, draw_bone_prop
from .prop_nodes import PropSocket

# Jiggle limits that are switched on by a ``use_<name>_constraint`` toggle, and the base spring's axes.
JIGGLE_ANGLE_LIMITS = ("angle", "yaw", "pitch")
JIGGLE_BASE_SIDES = ("left", "up", "forward")
_FLEXIBLE_FIELDS = ("yaw_stiffness", "yaw_damping", "pitch_stiffness", "pitch_damping", "along_stiffness",
                    "along_damping")
_BASE_SPRING_FIELDS = ("base_stiffness", "base_damping", "base_mass", "base_left_friction", "base_up_friction",
                       "base_forward_friction")


class SourceIOProceduralBoneSocket(PropSocket):
    """A procedural bone rule (helper, jiggle, axis interpolation or aim constraint) for the model output"""
    bl_idname = "SourceIOProceduralBoneSocket"
    bl_label = "Procedural bone"
    color = (0.85, 0.55, 0.85, 1.0)


class SourceIO_PG_HelperTrigger(PropertyGroup):
    """One pose of the control bone that a helper bone follows, with the helper pose to use for it"""
    tolerance: bpy.props.FloatProperty(
        name="Tolerance", default=DEFAULT_TOLERANCE, min=0.01, max=360.0, soft_max=180.0, precision=1,
        description="Degrees the control may turn away from this trigger's rotation before the trigger stops having "
                    "influence")
    control_rotation: bpy.props.FloatVectorProperty(
        name="Control rotation", size=3, subtype='EULER',
        description="Control bone rotation (XYZ Euler) relative to its rest pose")
    helper_rotation: bpy.props.FloatVectorProperty(
        name="Helper rotation", size=3, subtype='EULER',
        description="Helper bone rotation (XYZ Euler) relative to its rest pose while the control matches this trigger")
    helper_location: bpy.props.FloatVectorProperty(
        name="Helper location", size=3, subtype='TRANSLATION',
        description="Helper bone location relative to its rest pose, in its rest bone space, while the control matches "
                    "this trigger")

    def recipe(self):
        return HelperTriggerRecipe(
            self.tolerance, tuple(self.control_rotation), tuple(self.helper_rotation), tuple(self.helper_location))


def _preview_toggled(node):
    from SourceIO.blender_bindings.source1.export_graph.procedural_graph import preview_toggled
    preview_toggled(node)


class SourceIOHelperBoneNode(SourceIOModelTreeNode, Node):
    bl_idname = "SourceIOHelperBoneNode"
    bl_label = "Helper bone"
    bl_description = "Pose a bone from the rotation of a control bone using poses you capture (VRD <helper>)"

    armature: bpy.props.PointerProperty(
        name="Armature", type=bpy.types.Object, poll=lambda self, obj: obj.type == "ARMATURE",
        description="Used to pick bones and capture triggers; blank uses the rig of the connected model output")
    bone: bpy.props.StringProperty(
        name="Helper", description="Bone the engine poses from the triggers")
    control_bone: bpy.props.StringProperty(
        name="Control", description="Bone whose rotation, relative to its parent, selects the triggers")
    triggers: bpy.props.CollectionProperty(
        type=SourceIO_PG_HelperTrigger,
        description="Control and helper poses; the helper blends between the triggers the control is close to")
    live_preview: bpy.props.BoolProperty(
        name="Live preview", update=lambda self, context: _preview_toggled(self),
        description="Pose the helper from the control bone the way the game will, while you pose the armature. Shows "
                    "how much each trigger contributes")

    def init(self, context):
        self.width = 260
        self.outputs.new("SourceIOProceduralBoneSocket", "Helper bone")

    def _draw(self, layout, details):
        from SourceIO.blender_bindings.source1.export_graph.procedural_graph import helper_armature, preview_state
        armature = helper_armature(self)
        layout.prop(self, "armature")
        for name in ("bone", "control_bone"):
            draw_bone_prop(layout, self, name, armature)
        layout.prop(self, "live_preview", toggle=True, icon='HIDE_OFF' if self.live_preview else 'HIDE_ON')
        shares, error = preview_state.get(self.as_pointer(), ((), None))
        if self.live_preview and error:
            layout.label(text=error, icon='ERROR')
        elif self.live_preview and shares and not any(shares):
            layout.label(text="No trigger in range: game uses trigger 1", icon='INFO')
        for index, trigger in enumerate(self.triggers):
            self._draw_trigger(layout, index, trigger, details, shares)
        op = layout.operator("sourceio.edit_helper_triggers", text="Add trigger from pose", icon='ADD')
        op.action, op.node_name = "ADD", self.name

    def _draw_trigger(self, layout, index, trigger, details, shares):
        box = layout.box() if details else layout
        row = box.row(align=True)
        row.label(text=f"Trigger {index + 1}")
        if self.live_preview and index < len(shares):
            row.label(text=f"{shares[index]:4.0%}", icon='KEYFRAME_HLT' if shares[index] else 'KEYFRAME')
        row.prop(trigger, "tolerance", text="")
        for action, icon in (("POSE", 'ARMATURE_DATA'), ("UPDATE", 'FILE_REFRESH'), ("REMOVE", 'X')):
            op = row.operator("sourceio.edit_helper_triggers", text="", icon=icon)
            op.action, op.node_name, op.index = action, self.name, index
        if details:
            for prop in ("control_rotation", "helper_rotation", "helper_location"):
                box.prop(trigger, prop)

    def draw_buttons(self, context, layout):
        self._draw(layout, False)

    def draw_buttons_ext(self, context, layout):
        self._draw(layout, True)

    def recipe(self, resolve=None):
        try:
            return HelperBoneRecipe(
                self.bone.strip(), self.control_bone.strip(), tuple(trigger.recipe() for trigger in self.triggers))
        except ValueError as exc:
            raise ValueError(f"{self.name}: {exc}") from exc


def _jiggle_float(name, description, **options):
    default = options.pop("default", JIGGLE_DEFAULTS[name])
    return bpy.props.FloatProperty(name=name.replace("_", " ").capitalize(), default=default, description=description,
                                   **options)


def _jiggle_range(name, description, default=JIGGLE_BASE_RANGE):
    return bpy.props.FloatVectorProperty(name=name.replace("_", " ").capitalize(), size=2, default=default,
                                         description=description)


class SourceIOJiggleBoneNode(SourceIOModelTreeNode, Node):
    """A ``$jigglebone``: the engine springs the bone while the model plays. Source units and degrees, like the QC."""
    bl_idname = "SourceIOJiggleBoneNode"
    bl_label = "Jiggle bone"
    bl_description = "Make a bone spring while the model plays ($jigglebone); degrees and Source units, like the QC"

    armature: bpy.props.PointerProperty(
        name="Armature", type=bpy.types.Object, poll=lambda self, obj: obj.type == "ARMATURE",
        description="Used to pick the bone; blank uses the rig of the connected model output")
    bone: bpy.props.StringProperty(name="Bone", description="Bone the engine jiggles")
    flexible: bpy.props.BoolProperty(name="Flexible", description="is_flexible: the bone swings on springs")
    rigid: bpy.props.BoolProperty(name="Rigid", description="is_rigid: the bone keeps its length and stays stiff")
    base_spring: bpy.props.BoolProperty(
        name="Base spring", description="has_base_spring: the bone base moves on a spring")
    allow_length_flex: bpy.props.BoolProperty(
        name="Allow length flex", description="allow_length_flex: the flexible bone may stretch along its length")
    length: _jiggle_float("length", "Bone length in Source units", min=0.0)
    tip_mass: _jiggle_float("tip_mass", "Mass at the tip", min=0.0)
    yaw_friction: _jiggle_float("yaw_friction", "Friction at the yaw limits", min=0.0)
    yaw_bounce: _jiggle_float("yaw_bounce", "Bounce at the yaw limits", min=0.0)
    pitch_friction: _jiggle_float("pitch_friction", "Friction at the pitch limits", min=0.0)
    pitch_bounce: _jiggle_float("pitch_bounce", "Bounce at the pitch limits", min=0.0)
    use_angle_constraint: bpy.props.BoolProperty(
        name="Angle constraint", description="Write angle_constraint to limit how far the bone may bend")
    angle_constraint: bpy.props.FloatProperty(
        name="Angle constraint", default=0.0, min=0.0, description="angle_constraint: largest bend in degrees")
    use_yaw_constraint: bpy.props.BoolProperty(
        name="Yaw constraint", description="Write yaw_constraint to limit the yaw range of the bone")
    yaw_constraint: _jiggle_range("yaw_constraint", "yaw_constraint: minimum and maximum yaw in degrees", (0.0, 0.0))
    use_pitch_constraint: bpy.props.BoolProperty(
        name="Pitch constraint", description="Write pitch_constraint to limit the pitch range of the bone")
    pitch_constraint: _jiggle_range(
        "pitch_constraint", "pitch_constraint: minimum and maximum pitch in degrees", (0.0, 0.0))
    yaw_stiffness: _jiggle_float("yaw_stiffness", "Flexible yaw spring stiffness", min=0.0, max=1000.0)
    yaw_damping: _jiggle_float("yaw_damping", "Flexible yaw damping", default=5.0, min=0.0, max=1000.0)
    pitch_stiffness: _jiggle_float("pitch_stiffness", "Flexible pitch spring stiffness", min=0.0, max=1000.0)
    pitch_damping: _jiggle_float("pitch_damping", "Flexible pitch damping", default=5.0, min=0.0, max=1000.0)
    along_stiffness: _jiggle_float("along_stiffness", "Flexible spring stiffness along the bone", min=0.0, max=1000.0)
    along_damping: _jiggle_float("along_damping", "Flexible damping along the bone", default=5.0, min=0.0, max=1000.0)
    base_stiffness: _jiggle_float("base_stiffness", "Base spring stiffness", min=0.0, max=1000.0)
    base_damping: _jiggle_float("base_damping", "Base spring damping", default=5.0, min=0.0, max=1000.0)
    base_mass: _jiggle_float("base_mass", "Base mass", min=0.0)
    base_left_friction: _jiggle_float("base_left_friction", "Friction at the base left limits", min=0.0)
    base_up_friction: _jiggle_float("base_up_friction", "Friction at the base up limits", min=0.0)
    base_forward_friction: _jiggle_float("base_forward_friction", "Friction at the base forward limits", min=0.0)
    base_left_constraint: _jiggle_range("base_left_constraint", "left_constraint: base movement limits in Source units")
    base_up_constraint: _jiggle_range("base_up_constraint", "up_constraint: base movement limits in Source units")
    base_forward_constraint: _jiggle_range(
        "base_forward_constraint", "forward_constraint: base movement limits in Source units")

    def init(self, context):
        self.width = 260
        self.outputs.new("SourceIOProceduralBoneSocket", "Jiggle bone")

    def draw_buttons(self, context, layout):
        from SourceIO.blender_bindings.source1.export_graph.procedural_graph import helper_armature
        layout.prop(self, "armature")
        draw_bone_prop(layout, self, "bone", helper_armature(self))
        row = layout.row(align=True)
        for name in ("flexible", "rigid", "base_spring"):
            row.prop(self, name, toggle=True)
        if self.flexible:
            layout.prop(self, "allow_length_flex")
        for name in ("length", "tip_mass", "yaw_friction", "yaw_bounce", "pitch_friction", "pitch_bounce"):
            layout.prop(self, name)
        for name in JIGGLE_ANGLE_LIMITS:
            row = layout.row(align=True)
            row.prop(self, f"use_{name}_constraint", text="")
            sub = row.row(align=True)
            sub.enabled = getattr(self, f"use_{name}_constraint")
            sub.prop(self, f"{name}_constraint", text=f"{name.capitalize()} constraint")
        if self.flexible:
            for name in _FLEXIBLE_FIELDS:
                layout.prop(self, name)
        if self.base_spring:
            for name in ("base_stiffness", "base_damping", "base_mass"):
                layout.prop(self, name)
            for side in JIGGLE_BASE_SIDES:
                layout.prop(self, f"base_{side}_constraint")
                layout.prop(self, f"base_{side}_friction")

    def _settings(self):
        """The jiggle fields of the node that are part of the model: those of a disabled section or limit keep their
        stored values in the node but are left at the defaults."""
        settings = {name: getattr(self, name) for name in JIGGLE_DEFAULTS}
        for name in ("yaw", "pitch"):
            if getattr(self, f"use_{name}_constraint"):
                settings[f"{name}_constraint"] = tuple(getattr(self, f"{name}_constraint"))
        if self.use_angle_constraint:
            settings["angle_constraint"] = self.angle_constraint
        for names, enabled in ((_FLEXIBLE_FIELDS, self.flexible), (_BASE_SPRING_FIELDS, self.base_spring)):
            if not enabled:
                settings.update({name: JIGGLE_DEFAULTS[name] for name in names})
        if self.base_spring:
            for side in JIGGLE_BASE_SIDES:
                settings[f"base_{side}_constraint"] = tuple(getattr(self, f"base_{side}_constraint"))
        return settings

    def recipe(self, resolve=None):
        try:
            return JiggleBoneRecipe(
                self.bone.strip(), flexible=self.flexible, rigid=self.rigid, base_spring=self.base_spring,
                allow_length_flex=self.allow_length_flex and self.flexible, **self._settings())
        except ValueError as exc:
            raise ValueError(f"{self.name}: {exc}") from exc


sockets = (SourceIOProceduralBoneSocket,)
classes = (SourceIO_PG_HelperTrigger, SourceIOHelperBoneNode, SourceIOJiggleBoneNode)
