"""Nodes for studiomdl procedural bones ($proceduralbones VRD).

A Helper bone node is one VRD ``<helper>``: a bone posed by the engine from the rotation of a control bone. Its triggers
are poses captured from the armature: pose the control (and the helper the way it should follow) and add a trigger.
Values are stored relative to the rest pose, as pose bones show them, so they survive bone renames and model scale
changes.
"""

from math import degrees, radians, sqrt

import bpy
from bpy.types import Node, PropertyGroup

from SourceIO.blender_bindings.source1.model_export.procedural_bones import (
    DEFAULT_TOLERANCE, JIGGLE_BASE_RANGE, JIGGLE_DEFAULTS, HelperBoneRecipe, HelperTriggerRecipe, JiggleBoneRecipe,
    JiggleChainRecipe, wrist_twist_helper)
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


def _live_preview_property():
    return bpy.props.BoolProperty(
        name="Live preview", update=lambda self, context: _preview_toggled(self),
        description="Pose the helper from the control bone the way the game will, while you pose the armature")


def _draw_live_preview(node, layout):
    from SourceIO.blender_bindings.source1.export_graph.procedural_graph import preview_state

    layout.prop(node, "live_preview", toggle=True, icon='HIDE_OFF' if node.live_preview else 'HIDE_ON')
    shares, error = preview_state.get(node.as_pointer(), ((), None))
    if node.live_preview and error:
        layout.label(text=error, icon='ERROR')
    elif node.live_preview and shares and not any(shares):
        layout.label(text="No trigger in range: game uses trigger 1", icon='INFO')
    return shares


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
    live_preview: _live_preview_property()

    def init(self, context):
        self.width = 260
        self.outputs.new("SourceIOProceduralBoneSocket", "Helper bone")

    def _draw(self, layout, details):
        from SourceIO.blender_bindings.source1.export_graph.procedural_graph import helper_armature
        armature = helper_armature(self)
        layout.prop(self, "armature")
        for name in ("bone", "control_bone"):
            draw_bone_prop(layout, self, name, armature)
        shares = _draw_live_preview(self, layout)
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


_TWIST_AXES = tuple((axis, axis, f"Rotate about local {axis}") for axis in ("+X", "+Y", "+Z", "-X", "-Y", "-Z"))


def _twist_settings_changed(node, context):
    if node.live_preview:
        _preview_toggled(node)


class SourceIOWristTwistNode(SourceIOModelTreeNode, Node):
    bl_idname = "SourceIOWristTwistNode"
    bl_label = "Wrist twist helper"
    bl_description = "Generate quaternion-interpolation poses for a wrist helper from signed local twist axes"

    armature: bpy.props.PointerProperty(
        name="Armature", type=bpy.types.Object, poll=lambda self, obj: obj.type == "ARMATURE",
        description="Used to pick bones; blank uses the rig of the connected model output")
    bone: bpy.props.StringProperty(name="Helper bone")
    control_bone: bpy.props.StringProperty(name="Hand bone")
    live_preview: _live_preview_property()
    control_axis: bpy.props.EnumProperty(
        name="Hand twist axis", items=_TWIST_AXES, default="+Y", update=_twist_settings_changed)
    helper_axis: bpy.props.EnumProperty(
        name="Helper twist axis", items=_TWIST_AXES, default="+Y", update=_twist_settings_changed)
    dead_zone: bpy.props.FloatProperty(
        name="Dead zone", subtype='ANGLE', min=0, max=radians(179), default=radians(10), update=_twist_settings_changed,
        description="Twist away from rest the hand can make before the helper starts turning")
    max_bend: bpy.props.FloatProperty(
        name="Max bend", subtype='ANGLE', min=0, max=radians(120), default=radians(60),
        update=_twist_settings_changed,
        description="How far the hand can bend sideways or up/down and still twist the helper (0 only handles a "
                    "straight wrist)")
    strength: bpy.props.FloatProperty(
        name="Strength", subtype='PERCENTAGE', min=0, max=100, default=50, update=_twist_settings_changed,
        description="Percentage of the hand's twist beyond the dead zone applied to the helper")

    def init(self, context):
        self.width = 230
        self.outputs.new("SourceIOProceduralBoneSocket", "Helper bone")

    def draw_buttons(self, context, layout):
        from SourceIO.blender_bindings.source1.export_graph.procedural_graph import helper_armature

        armature = helper_armature(self)
        layout.prop(self, "armature")
        for name in ("bone", "control_bone"):
            draw_bone_prop(layout, self, name, armature)
        for name in ("control_axis", "helper_axis", "dead_zone", "strength", "max_bend"):
            layout.prop(self, name)
        _draw_live_preview(self, layout)

    def recipe(self, resolve=None):
        try:
            return wrist_twist_helper(self.bone.strip(), self.control_bone.strip(), self.control_axis,
                                      self.helper_axis, degrees(self.dead_zone), self.strength / 100,
                                      degrees(self.max_bend))
        except ValueError as exc:
            raise ValueError(f"{self.name}: {exc}") from exc


def _jiggle_float(name, description, **options):
    default = options.pop("default", JIGGLE_DEFAULTS[name])
    return bpy.props.FloatProperty(name=name.replace("_", " ").capitalize(), default=default, description=description,
                                   **options)


def _jiggle_range(name, description, default=JIGGLE_BASE_RANGE):
    return bpy.props.FloatVectorProperty(name=name.replace("_", " ").capitalize(), size=2, default=default,
                                         description=description)


# Flexible tip presets shared with HLMV: stiffness, damping, angle in degrees.
_JIGGLE_PRESETS = {
    "Soft tissue": (100, 5, 20),
    "Ears": (150, 7, 30),
    "Hair": (50, 5, 45),
    "Tail segments": (80, 6, 25),
    "Loose accessories": (40, 3, 60),
    "Stiff antenna": (400, 12, 15),
}


def _apply_jiggle_preset(node, context):
    if node.preset == "NONE":
        return
    stiffness, damping, angle = _JIGGLE_PRESETS[node.preset]
    node.property_unset("preset")
    node.rigid = False
    node.flexible = True
    node.yaw_stiffness = node.pitch_stiffness = stiffness
    node.yaw_damping = node.pitch_damping = damping
    node.yaw_friction = node.pitch_friction = node.yaw_bounce = node.pitch_bounce = 0
    node.use_angle_constraint = True
    node.angle_constraint = angle


class _JiggleMixin:

    armature: bpy.props.PointerProperty(
        name="Armature", type=bpy.types.Object, poll=lambda self, obj: obj.type == "ARMATURE",
        description="Used to pick the bone; blank uses the rig of the connected model output")
    y_forward: bpy.props.BoolProperty(
        name="Use +Y as tip", description="Simulate along the Blender bone from head to tail instead of local +Z "
                                          "and bake this orientation into the exported skeleton")
    preset: bpy.props.EnumProperty(
        name="Flexible tip preset", description="Set the tip springs and angle limit and clear tip friction and bounce",
        items=[("NONE", "Apply preset…", "")] + [
            (name, name, f"Stiffness {k}, damping {d}, angle {angle}°")
            for name, (k, d, angle) in _JIGGLE_PRESETS.items()],
        options={"SKIP_SAVE"}, update=_apply_jiggle_preset)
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
        self.outputs.new("SourceIOProceduralBoneSocket", self.bl_label)

    def draw_buttons(self, context, layout):
        from SourceIO.blender_bindings.source1.export_graph.procedural_graph import helper_armature
        layout.prop(self, "armature")
        self._draw_bones(layout, helper_armature(self))
        layout.prop(self, "y_forward")
        layout.prop(self, "preset", text="")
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

    def _rule(self, bone, settings):
        try:
            return JiggleBoneRecipe(
                bone, flexible=self.flexible, rigid=self.rigid, base_spring=self.base_spring,
                allow_length_flex=self.allow_length_flex and self.flexible, y_forward=self.y_forward, **settings)
        except ValueError as exc:
            raise ValueError(f"{self.name}: {exc}") from exc


class SourceIOJiggleBoneNode(_JiggleMixin, SourceIOModelTreeNode, Node):
    bl_idname = "SourceIOJiggleBoneNode"
    bl_label = "Jiggle bone"
    bl_description = "Make a bone spring while the model plays ($jigglebone); degrees and Source units, like the QC"

    bone: bpy.props.StringProperty(name="Bone", description="Bone the engine jiggles")

    def _draw_bones(self, layout, rig):
        draw_bone_prop(layout, self, "bone", rig)

    def recipe(self, resolve=None):
        return self._rule(self.bone.strip(), self._settings())


class SourceIOJiggleChainNode(_JiggleMixin, SourceIOModelTreeNode, Node):
    bl_idname = "SourceIOJiggleChainNode"
    bl_label = "Jiggle chain"
    bl_description = "Apply one jiggle rule to each bone from start to end, excluding side branches"

    start_bone: bpy.props.StringProperty(name="Start bone", description="First bone, with the original settings")
    end_bone: bpy.props.StringProperty(name="End bone", description="Last bone, a descendant of the start bone")
    decay: bpy.props.FloatProperty(
        name="Jiggle decay", subtype="FACTOR", min=0, max=1, default=0,
        description="Increase spring damping toward the end bone. At 1 the last spring reaches critical damping "
                    "unless already more damped. Does not affect rigid tips")

    def _draw_bones(self, layout, rig):
        draw_bone_prop(layout, self, "start_bone", rig)
        draw_bone_prop(layout, self, "end_bone", rig)
        if self.flexible or self.base_spring:
            layout.prop(self, "decay", slider=True)

    def recipe(self, resolve=None):
        from SourceIO.blender_bindings.source1.export_graph.procedural_graph import helper_armature

        rig = helper_armature(self)
        if rig is None:
            raise ValueError(f"{self.name}: select an armature or connect to a rigged model")
        start, end = self.start_bone.strip(), self.end_bone.strip()
        bones = rig.data.bones
        for name in (start, end):
            if not name or name not in bones:
                raise ValueError(f"{self.name}: bone {name!r} not found in {rig.name}")
        path = [end]
        for parent in bones[end].parent_recursive:
            path.append(parent.name)
            if parent.name == start:
                break
        else:
            raise ValueError(f"{self.name}: {end!r} must be a descendant of {start!r}")

        settings = self._settings()
        increments = {}
        if self.decay:
            # Source's spring acceleration is k * displacement - d * velocity (unit mass).
            axes = ["yaw", "pitch"] if self.flexible else []
            if self.flexible and self.allow_length_flex:
                axes.append("along")
            if self.base_spring:
                axes.append("base")
            for axis in axes:
                key = f"{axis}_damping"
                critical = 2 * sqrt(settings[f"{axis}_stiffness"])
                initial = settings[key]
                increments[key] = initial, max(0, critical - initial) * self.decay / (len(path) - 1)
        rules = []
        for index, name in enumerate(reversed(path)):
            for key, (initial, step) in increments.items():
                settings[key] = initial + index * step
            rules.append(self._rule(name, settings))
        return JiggleChainRecipe(tuple(rules))


for _node_type in (SourceIOJiggleBoneNode, SourceIOJiggleChainNode):
    _node_type.__annotations__ = {**_JiggleMixin.__annotations__, **_node_type.__annotations__}

sockets = (SourceIOProceduralBoneSocket,)
classes = (SourceIO_PG_HelperTrigger, SourceIOHelperBoneNode, SourceIOWristTwistNode, SourceIOJiggleBoneNode,
           SourceIOJiggleChainNode)
