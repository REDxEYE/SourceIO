"""Procedural bone recipes of a compiled Source 1 model, for rebuilding its export graph (no Blender needed).

The imported armature keeps the MDL's bone frames and is only scaled (``Blender = Source / model_scale``), so compiled
values are the same local transforms the exporter writes: quaternion helpers become ``HelperBoneRecipe`` through the VRD
import in ``procedural_bones``, jiggle bones become ``JiggleBoneRecipe``. Nothing is guessed: a rule that is malformed,
that the imported armature no longer matches, or that has no recipe type is left out with a warning.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections import Counter
from math import acos, degrees, isfinite

import numpy as np

from SourceIO.library.models.mdl.structs.bone import ProceduralBoneType
from SourceIO.library.models.mdl.structs.aim_at_rule import AimAtRule
from SourceIO.library.models.mdl.structs.axis_interp_rule import AxisInterpRule
from SourceIO.library.models.mdl.structs.jiggle_bone import JiggleRule, JiggleRuleFlags
from SourceIO.library.models.mdl.structs.quat_interp_bone import QuatInterpRule
from SourceIO.library.utils.math_utilities import quat_to_matrix
from .procedural_bones import (
    JIGGLE_BASE, JIGGLE_COMMON, JIGGLE_FLEXIBLE, HelperBoneRecipe, JiggleBoneRecipe, RestBones, VrdHelper, VrdTrigger,
    helper_rows, helpers_from_vrd, jiggle_rule_values, matrix_euler, rest_locals)
from .procedural_constraints import AimRecipe, AxisInterpRecipe

BLENDER_NAME_LENGTH = 63  # the importer truncates bone names to Blender's limit
TOLERANCE_RANGE = (0.01, 360.0)  # what a Helper bone node trigger can store
_ROTATION_TOLERANCE = 1e-3  # radians
_KNOWN_JIGGLE_FLAGS = 0x7F
_RULE_NAMES = {ProceduralBoneType.AXISINTERP: "axis interpolation", ProceduralBoneType.QUATINTERP: "quaternion helper",
               ProceduralBoneType.AIMATBONE: "aim-at-bone", ProceduralBoneType.AIMATATTACH: "aim-at-attachment",
               ProceduralBoneType.JIGGLE: "jiggle"}


def _blender_names(bones: Sequence, rest_bones: RestBones) -> list[str | None]:
    """Armature bone of every MDL bone (``None``: missing or ambiguous)."""
    names = [bone.name[:BLENDER_NAME_LENGTH] for bone in bones]
    counts = Counter(names)
    return [name if name in rest_bones and counts[name] == 1 else None for name in names]


def _rest_mismatch(bone, rest_local, scale: float) -> str | None:
    """Why the armature's rest frame of a bone is not the compiled one, or ``None``."""
    position = np.asarray(bone.position, dtype=np.float64)
    offset = float(np.linalg.norm(rest_local[:3, 3] * scale - position))
    if offset > 1e-3 + 1e-4 * float(np.linalg.norm(position)):
        return f"its rest position is {offset:.4g} units away from the compiled one at Model scale {scale:g}"
    rotation = quat_to_matrix(bone.quat)
    angle = acos(float(np.clip((np.trace(rest_local[:3, :3].T @ rotation) - 1) / 2, -1, 1)))
    if angle > _ROTATION_TOLERANCE:
        return f"its rest rotation is {degrees(angle):.3g} degrees away from the compiled one"
    return None


def _quat_helper(index, bones, names, rests, rest_bones, scale) -> HelperBoneRecipe:
    """Recipe of the quaternion helper rule of bone ``index``; ``ValueError`` says why it cannot be rebuilt."""
    bone, rule = bones[index], bones[index].procedural_rule
    control_index = rule.control_bone_index
    if not 0 <= control_index < len(bones):
        raise ValueError(f"control bone index {control_index} is out of range")
    if not 1 <= len(rule.triggers) <= 32:
        raise ValueError(f"it has {len(rule.triggers)} triggers; a helper needs 1 to 32")
    if control_index == index:
        raise ValueError("it is its own control bone")
    control = bones[control_index]
    for role, item, i in (("helper", bone, index), ("control", control, control_index)):
        if names[i] is None:
            raise ValueError(f"{role} bone {item.name!r} is not (uniquely) in the armature")
        if item.parent_id < 0 or item.parent_id >= len(bones):
            raise ValueError(f"{role} bone {item.name!r} has no parent bone")
        reason = _rest_mismatch(item, rests[names[i]], scale)
        if reason:
            raise ValueError(f"armature bone {names[i]!r}: {reason}")
    triggers = []
    for number, trigger in enumerate(rule.triggers, 1):
        inverse = trigger.inverse_tolerance_angle
        if not isfinite(inverse) or inverse <= 0:
            raise ValueError(f"trigger {number} has an invalid tolerance")
        tolerance = degrees(1 / inverse)
        if not TOLERANCE_RANGE[0] <= tolerance <= TOLERANCE_RANGE[1]:
            raise ValueError(f"trigger {number} tolerance of {tolerance:.4g} degrees is outside "
                             f"{TOLERANCE_RANGE[0]} to {TOLERANCE_RANGE[1]}")
        values = np.array((*trigger.trigger, *trigger.pos, *trigger.quat), dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"trigger {number} has non-finite values")
        for label, quaternion in (("control", trigger.trigger), ("target", trigger.quat)):
            if abs(np.linalg.norm(quaternion) - 1) > 1e-3:
                raise ValueError(f"trigger {number} {label} rotation is not a unit quaternion")
        triggers.append(VrdTrigger(
            tolerance, tuple(degrees(v) for v in matrix_euler(quat_to_matrix(trigger.trigger))),
            quat_to_matrix(trigger.quat), tuple(float(v) for v in trigger.pos),
            tuple(float(v) for v in bone.position)))
    parent_name = lambda item: bones[item.parent_id].name[:BLENDER_NAME_LENGTH]  # noqa: E731
    parsed = VrdHelper(names[index], parent_name(bone), parent_name(control), names[control_index], tuple(triggers))
    (recipe,) = helpers_from_vrd((parsed,), rest_bones, None, scale)
    return recipe


def _jiggle(index, bones, names, rule) -> JiggleBoneRecipe:
    """Recipe of the jiggle rule of bone ``index``; ``ValueError`` says why it cannot be rebuilt."""
    if names[index] is None:
        raise ValueError(f"bone {bones[index].name!r} is not (uniquely) in the armature")
    flags = rule.flags
    if flags & ~_KNOWN_JIGGLE_FLAGS:
        raise ValueError(f"unknown flags 0x{int(flags) & ~_KNOWN_JIGGLE_FLAGS:x}")
    flexible = bool(flags & JiggleRuleFlags.IS_FLEXIBLE)
    rigid = bool(flags & JiggleRuleFlags.IS_RIGID)
    base_spring = bool(flags & JiggleRuleFlags.HAS_BASE_SPRING)
    if not any((flexible, rigid, base_spring)):
        raise ValueError("it is neither flexible, rigid nor a base spring")
    settings = {"flexible": flexible, "rigid": rigid, "base_spring": base_spring,
                "allow_length_flex": flexible and not flags & JiggleRuleFlags.HAS_LENGTH_CONSTRAINT}
    for name in (*JIGGLE_COMMON, *(JIGGLE_FLEXIBLE if flexible else ()), *(JIGGLE_BASE if base_spring else ())):
        settings[name] = float(getattr(rule, name))
    for flag, name, low, high in (
            (JiggleRuleFlags.HAS_YAW_CONSTRAINT, "yaw_constraint", rule.min_yaw, rule.max_yaw),
            (JiggleRuleFlags.HAS_PITCH_CONSTRAINT, "pitch_constraint", rule.min_pitch, rule.max_pitch)):
        if flags & flag:
            settings[name] = (degrees(low), degrees(high))
    if flags & JiggleRuleFlags.HAS_ANGLE_CONSTRAINT:
        settings["angle_constraint"] = degrees(rule.angle_limit)
    if base_spring:
        for side in ("left", "up", "forward"):
            settings[f"base_{side}_constraint"] = (float(getattr(rule, f"base_min_{side}")),
                                                   float(getattr(rule, f"base_max_{side}")))
    recipe = JiggleBoneRecipe(names[index], **settings)
    expected = jiggle_rule_values(recipe)
    differing = [name for name, value in expected.items()
                 if not np.isclose(float(getattr(rule, name)), float(value), rtol=1e-5, atol=1e-6)]
    if differing:
        raise ValueError(f"$jigglebone cannot write {', '.join(differing)} as compiled")
    return recipe

def _axis(bone, names, rule, scale):
    poses = []
    for position, rotation in zip(rule.pos, rule.quat, strict=True):
        if not np.isclose(np.linalg.norm(rotation), 1, atol=1e-3):
            raise ValueError('axis pose quaternion is not a unit quaternion')
        roll, pitch, yaw = map(degrees, matrix_euler(quat_to_matrix(rotation)))
        poses.append((tuple(value / scale for value in position), (pitch, yaw, roll)))
    return AxisInterpRecipe(bone, _indexed_name(names, rule.control), rule.axis + 1, tuple(poses))


def _indexed_name(names, index):
    if not (0 <= index < len(names)) or names[index] is None:
        raise ValueError(f'missing or ambiguous target index {index}')
    return names[index]


def _aim(bone, names, rule, scale, attachments, is_attachment):
    targets = [attachment.name for attachment in attachments] if is_attachment else names
    return AimRecipe(bone, _indexed_name(names, rule.parent), _indexed_name(targets, rule.target), is_attachment,
                     tuple(rule.aim), tuple(rule.up), tuple(value / scale for value in rule.position))



def rebuild_procedural(bones: Sequence, rest_bones: RestBones, scale: float, bone_names: Mapping[str, str],
                       warnings: list[str], attachments=()):
    """Decode each procedural rule into an editable recipe using the imported armature's rest frame."""
    names = _blender_names(bones, rest_bones)
    rests = rest_locals(rest_bones) if any(bone.procedural_rule_type for bone in bones) else {}
    helpers, jiggles, axes, aims = [], [], [], []
    for index, bone in enumerate(bones):
        kind = int(bone.procedural_rule_type)
        if not kind:
            continue
        rule = bone.procedural_rule
        label = f"Procedural bone {bone.name!r}"
        try:
            if kind == ProceduralBoneType.QUATINTERP and isinstance(rule, QuatInterpRule):
                helper = _quat_helper(index, bones, names, rests, rest_bones, scale)
                try:
                    helper_rows((helper,), rest_bones, bone_names, scale)
                except ValueError as exc:
                    warnings.append(f"{label}: rebuilt, but exporting it will fail until fixed: {exc}")
                helpers.append(helper)
            elif kind == ProceduralBoneType.JIGGLE and isinstance(rule, JiggleRule):
                jiggles.append(_jiggle(index, bones, names, rule))
            elif kind == ProceduralBoneType.AXISINTERP and isinstance(rule, AxisInterpRule):
                axes.append(_axis(_indexed_name(names, index), names, rule, scale))
            elif kind in (ProceduralBoneType.AIMATBONE, ProceduralBoneType.AIMATATTACH) and isinstance(rule, AimAtRule):
                aims.append(_aim(_indexed_name(names, index), names, rule, scale, attachments,
                                 kind == ProceduralBoneType.AIMATATTACH))
                if kind == ProceduralBoneType.AIMATBONE:
                    warnings.append(f"{label}: rebuilt, but bundled StudioMDL cannot compile bone-target aims")
            elif kind in _RULE_NAMES:
                raise ValueError(f"the {_RULE_NAMES[kind]} rule data could not be read")
            else:
                raise ValueError(f"unsupported procedural type {kind}")
        except ValueError as exc:
            warnings.append(f"{label} skipped: {exc}")
    return tuple(helpers), tuple(jiggles), tuple(axes), tuple(aims)
