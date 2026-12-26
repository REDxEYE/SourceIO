"""Quaternion helper bones written as a studiomdl ``$proceduralbones`` VRD.

A ``<helper>`` bone is posed by the engine from the local rotation of a control bone (relative to the control's parent).
Each ``<trigger>`` pairs a control rotation with a helper rotation and offset; at runtime every trigger gets the weight
``1 - angle / tolerance`` (clamped at zero), where ``angle`` is the rotation between the trigger and the current control
rotation, and the helper takes the normalized weighted blend of the trigger targets. Source 1 allows at most 32 triggers
per helper.

VRD values are local transforms in the exported skeleton:

* trigger angles: the control's rotation relative to its parent;
* target angles: the helper's rotation relative to its parent;
* target position: the helper's position relative to its parent minus ``<basepos>`` (studiomdl adds ``<basepos>`` back).

Angles are degrees in Source's RadianEuler order: rotations about X, Y and Z applied in that order, which equals
Blender's ``XYZ`` Euler mode. Exported joints keep Blender's rest-bone frames, so the local frames here are
``parent.matrix_local^-1 @ bone.matrix_local``.

Recipes store each trigger as a pose relative to the rest pose, the same way Blender pose bones do: the rotation of the
control bone, and the rotation and location of the helper bone, all in the bone's own rest frame. Nothing here touches
Blender; the armature is a ``bone -> (parent, matrix_local)`` mapping.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import acos, atan2, ceil, degrees, isfinite, radians, sqrt

import numpy as np

MAX_TRIGGERS = 32
DEFAULT_TOLERANCE = 90.0

Vec3 = tuple[float, float, float]
RestBones = Mapping[str, tuple[str | None, object]]


def _finite(values, label: str, size: int = 3) -> tuple[float, ...]:
    if (not isinstance(values, tuple) or len(values) != size
            or not all(isinstance(value, (int, float)) and isfinite(value) for value in values)):
        raise ValueError(f"{label} must be {size} finite numbers")
    return values


def _name(value, label: str) -> str:
    # studiomdl reads VRD names with sscanf("%s"): no whitespace.
    if not isinstance(value, str) or not value or any(
            char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{label} must be a bone name without whitespace")
    return value


@dataclass(frozen=True)
class HelperTriggerRecipe:
    """One trigger pose relative to the rest pose.

    Rotations are Blender ``XYZ`` Euler angles in radians in the bone's rest frame (what a pose bone's rotation shows);
    ``helper_location`` is a pose location in the helper's rest frame, in Blender units.
    """
    tolerance: float = DEFAULT_TOLERANCE
    control_rotation: Vec3 = (0.0, 0.0, 0.0)
    helper_rotation: Vec3 = (0.0, 0.0, 0.0)
    helper_location: Vec3 = (0.0, 0.0, 0.0)

    def __post_init__(self):
        if (not isinstance(self.tolerance, (int, float)) or not isfinite(self.tolerance) or self.tolerance <= 0):
            raise ValueError("Trigger tolerance must be a positive angle")
        _finite(self.control_rotation, "Trigger control rotation")
        _finite(self.helper_rotation, "Trigger helper rotation")
        _finite(self.helper_location, "Trigger helper location")


@dataclass(frozen=True)
class HelperBoneRecipe:
    bone: str
    control: str
    triggers: tuple[HelperTriggerRecipe, ...]

    def __post_init__(self):
        _name(self.bone, "Helper bone")
        _name(self.control, f"Control bone of helper {self.bone!r}")
        if self.bone == self.control:
            raise ValueError(f"Helper bone {self.bone!r} cannot control itself")
        if (not isinstance(self.triggers, tuple) or not self.triggers
                or any(not isinstance(item, HelperTriggerRecipe) for item in self.triggers)):
            raise ValueError(f"Helper bone {self.bone!r} needs at least one trigger")
        if len(self.triggers) > MAX_TRIGGERS:
            raise ValueError(f"Helper bone {self.bone!r} has {len(self.triggers)} triggers; Source allows "
                             f"at most {MAX_TRIGGERS}")


def _axis_vector(axis: str) -> np.ndarray:
    vector = np.zeros(3)
    vector["XYZ".index(axis[1])] = -1.0 if axis[0] == '-' else 1.0
    return vector


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    cross = np.array(((0, -axis[2], axis[1]), (axis[2], 0, -axis[0]), (-axis[1], axis[0], 0)))
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def wrist_twist_helper(bone: str, control: str, control_axis: str, helper_axis: str,
                       dead_zone: float, strength: float, max_bend: float = 0.0) -> HelperBoneRecipe:
    """Sample a signed local-axis wrist twist into native helper triggers.

    ``dead_zone`` and ``max_bend`` are in degrees; ``strength`` applies to twist beyond the dead zone.
    Native quaternion distance also sees swing, so a bent wrist is covered by extra twist samples at the
    four bends of ``max_bend`` around the twist axis (within the 32-trigger limit); in between it is blended.
    """
    if not 0 <= dead_zone < 180 or not 0 <= strength <= 1 or not 0 <= max_bend <= 120:
        raise ValueError("Wrist twist needs a dead zone in [0, 180), strength in [0, 1] and bend in [0, 120]")

    def pose(axis, angle):
        return tuple(radians(angle) * (-1 if axis[0] == '-' else 1) if component == axis[1] else 0.0
                     for component in "XYZ")

    remaining = 180 - dead_zone
    segments = max(2, min(ceil(remaining / 30), 5 if max_bend else 99))
    step = remaining / segments
    # The fallback must be neutral. Each driven sample's radius is one step,
    # so its influence stops at the dead zone or the ±180° wrap boundary.
    triggers = [HelperTriggerRecipe(dead_zone or step)]
    if strength:
        first = 0 if dead_zone else 1  # Rest already supplies the zero-angle sample.
        for side in (-1, 1):
            for index in range(first, segments):
                twist = index * step
                triggers.append(HelperTriggerRecipe(
                    step, pose(control_axis, side * (dead_zone + twist)),
                    pose(helper_axis, side * twist * strength)))
        if max_bend:
            axis = _axis_vector(control_axis)
            bend_step = remaining / 2
            tolerance = max(max_bend, step)
            for direction in (_axis_vector(f"+{name}") for name in "XYZ" if name != control_axis[1]):
                for sign in (1, -1):
                    swing = _axis_rotation(direction * sign, radians(max_bend))

                    def control_pose(angle):
                        return tuple(float(v) for v in matrix_euler(swing @ _axis_rotation(axis, radians(angle))))

                    triggers.append(HelperTriggerRecipe(tolerance, control_pose(0)))
                    for side in (-1, 1):
                        for index in range(first, 2):
                            twist = index * bend_step
                            triggers.append(HelperTriggerRecipe(
                                tolerance, control_pose(side * (dead_zone + twist)),
                                pose(helper_axis, side * twist * strength)))
    return HelperBoneRecipe(bone, control, tuple(triggers))


def euler_matrix(angles) -> np.ndarray:
    """3x3 rotation of ``XYZ`` Euler angles in radians (Source RadianEuler)."""
    x, y, z = angles
    cx, sx = np.cos(x), np.sin(x)
    cy, sy = np.cos(y), np.sin(y)
    cz, sz = np.cos(z), np.sin(z)
    rx = np.array(((1, 0, 0), (0, cx, -sx), (0, sx, cx)))
    ry = np.array(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)))
    rz = np.array(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)))
    return rz @ ry @ rx


def matrix_euler(rotation) -> Vec3:
    """``XYZ`` Euler angles in radians of a 3x3 rotation, decomposed like Source's ``MatrixAngles``."""
    forward = rotation[:, 0]
    left = rotation[:, 1]
    xy = sqrt(forward[0] ** 2 + forward[1] ** 2)
    pitch = atan2(-forward[2], xy)
    if xy > 0.001:
        return atan2(left[2], rotation[2, 2]), pitch, atan2(forward[1], forward[0])
    return 0.0, pitch, atan2(-left[0], left[1])


def _transform(rotation, location) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = location
    return result


def _orthonormal(matrix) -> np.ndarray:
    """Rotation part of an affine matrix with scale removed."""
    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64)[:3, :3])
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        raise ValueError("Bone transform is mirrored")
    return rotation


def rest_locals(bones: RestBones) -> dict[str, np.ndarray]:
    """Parent-relative rest transforms of every bone (scale removed)."""
    result = {}
    for name, (parent, matrix) in bones.items():
        world = _transform(_orthonormal(matrix), np.asarray(matrix, dtype=np.float64)[:3, 3])
        if parent is not None:
            parent_matrix = bones[parent][1]
            parent_world = _transform(_orthonormal(parent_matrix), np.asarray(parent_matrix, dtype=np.float64)[:3, 3])
            world = np.linalg.inv(parent_world) @ world
        result[name] = world
    return result


def pose_delta(rest_local, pose_local) -> tuple[Vec3, Vec3]:
    """Rotation (XYZ Euler, radians) and location of a parent-relative pose relative to the rest transform, ignoring
    scale."""
    rest = np.asarray(rest_local, dtype=np.float64)
    pose = np.asarray(pose_local, dtype=np.float64)
    pose = _transform(_orthonormal(pose), pose[:3, 3])
    delta = np.linalg.inv(rest) @ pose
    return (tuple(float(v) for v in matrix_euler(delta[:3, :3])), tuple(float(v) for v in delta[:3, 3]))


def _quaternion(rotation) -> np.ndarray:
    """(w, x, y, z) of a 3x3 rotation."""
    m = rotation
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2 * sqrt(trace + 1)
        return np.array((s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s))
    axis = int(np.argmax(np.diag(m)))
    j, k = (axis + 1) % 3, (axis + 2) % 3
    s = 2 * sqrt(max(1 + m[axis, axis] - m[j, j] - m[k, k], 1e-300))
    result = np.zeros(4)
    result[0] = (m[k, j] - m[j, k]) / s
    result[1 + axis] = s / 4
    result[1 + j] = (m[axis, j] + m[j, axis]) / s
    result[1 + k] = (m[axis, k] + m[k, axis]) / s
    return result


def _quaternion_matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array((
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))))


@dataclass(frozen=True)
class HelperPose:
    """Engine result for one control rotation.

    ``matrix`` is the helper's parent-relative transform (Blender units);
    ``weights`` are each trigger's share of the blend, all zero when no
    trigger is in range and the engine falls back to the first trigger.
    """
    matrix: np.ndarray
    weights: tuple[float, ...]


def evaluate_helper(helper: HelperBoneRecipe, helper_rest, control_rest, control_local) -> HelperPose:
    """Pose a helper the way the engine's ``DoQuatInterpBone`` does.

    ``helper_rest`` and ``control_rest`` are the parent-relative rest transforms of the two bones and ``control_local``
    the control's current parent-relative transform.
    """
    current = _quaternion(_orthonormal(control_local))
    control_rest = np.asarray(control_rest, dtype=np.float64)
    helper_rest = np.asarray(helper_rest, dtype=np.float64)
    weights, targets = [], []
    for trigger in helper.triggers:
        rotation = control_rest[:3, :3] @ euler_matrix(trigger.control_rotation)
        dot = min(abs(float(_quaternion(rotation) @ current)), 1.0)
        weights.append(max(0.0, 1 - 2 * acos(dot) / radians(trigger.tolerance)))
        target = helper_rest @ _transform(euler_matrix(trigger.helper_rotation), trigger.helper_location)
        targets.append((_quaternion(target[:3, :3]), target[:3, 3]))
    total = sum(weights)
    if total <= 0.001:
        quaternion, position = targets[0]
        return HelperPose(_transform(_quaternion_matrix(quaternion), position), (0.0,) * len(weights))
    quaternion, position = np.zeros(4), np.zeros(3)
    for weight, (target_q, target_p) in zip(weights, targets):
        if not weight:
            continue
        share = weight / total
        # QuaternionAlign: flip the running sum onto the target's side.
        if np.sum((target_q - quaternion) ** 2) > np.sum((target_q + quaternion) ** 2):
            quaternion = -quaternion
        quaternion = quaternion + share * target_q
        position = position + share * target_p
    quaternion /= np.linalg.norm(quaternion)
    return HelperPose(_transform(_quaternion_matrix(quaternion), position), tuple(weight / total for weight in weights))


def _number(value: float) -> str:
    text = format(float(value), ".9g")
    return "0" if text in ("-0", "0") else text


def _numbers(values) -> str:
    return " ".join(_number(value) for value in values)


def _validate_helpers(helpers, bones: RestBones, exported) -> None:
    seen = set()
    for helper in helpers:
        if not isinstance(helper, HelperBoneRecipe):
            raise ValueError("Procedural bones need helper bone recipes")
        if helper.bone in seen:
            raise ValueError(f"Bone {helper.bone!r} has more than one helper definition")
        seen.add(helper.bone)
        for role, name in (("helper", helper.bone), ("control", helper.control)):
            if name not in bones:
                raise ValueError(f"Procedural {role} bone {name!r} is not in the exported armature")
            if bones[name][0] is None:
                raise ValueError(f"Procedural {role} bone {name!r} needs a parent bone")
            for bone in (name, bones[name][0]):
                target = _name(exported(bone), f"Exported name of bone {bone!r}")
                # studiomdl matches a dotted bone name only as an XSI "namespace.bone" suffix, so the helper is dropped
                # as unused or its parent is reported missing.
                if "." in target:
                    raise ValueError(
                        f"Exported bone name {target!r} contains '.', which studiomdl cannot match in procedural "
                        "bones; rename it with a Bone rename table")
        ancestor = helper.control
        while ancestor is not None:
            if ancestor == helper.bone:
                raise ValueError(f"Control bone {helper.control!r} cannot be a child of its helper {helper.bone!r}")
            ancestor = bones[ancestor][0]


@dataclass(frozen=True)
class HelperRow:
    """One ``<helper>`` in exported names: ``<basepos>`` and per trigger (tolerance, control angles, target angles,
    target position minus basepos); angles in degrees, positions in exported units."""
    bone: str
    parent: str
    control_parent: str
    control: str
    basepos: Vec3
    triggers: tuple[tuple[float, Vec3, Vec3, Vec3], ...]


def helper_rows(helpers, bones: RestBones, bone_names: Mapping[str, str] | None = None,
                scale: float = 1.0) -> tuple[HelperRow, ...]:
    """VRD values of ``helpers`` for an armature.

    ``bones`` maps each Blender bone name to its parent name (``None`` for roots) and its 4x4 armature-space rest matrix
    (Blender ``Bone.matrix_local``). Exported names come from ``bone_names``; positions are multiplied by the model
    ``scale``.
    """
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Model scale must be a positive number")
    names = dict(bone_names or {})

    def exported(name):
        return names.get(name, name)

    _validate_helpers(helpers, bones, exported)
    rests = rest_locals(bones)
    rows = []
    for helper in helpers:
        helper_rest = rests[helper.bone]
        control_rest = rests[helper.control]
        basepos = helper_rest[:3, 3] * scale
        triggers = []
        for trigger in helper.triggers:
            control = control_rest[:3, :3] @ euler_matrix(trigger.control_rotation)
            target = helper_rest @ _transform(euler_matrix(trigger.helper_rotation), trigger.helper_location)
            triggers.append((float(trigger.tolerance),
                             tuple(degrees(v) for v in matrix_euler(control)),
                             tuple(degrees(v) for v in matrix_euler(target[:3, :3])),
                             tuple(float(v) for v in target[:3, 3] * scale - basepos)))
        rows.append(HelperRow(exported(helper.bone), exported(bones[helper.bone][0]),
                              exported(bones[helper.control][0]), exported(helper.control),
                              tuple(float(v) for v in basepos), tuple(triggers)))
    return tuple(rows)


def render_vrd(helpers, bones: RestBones, bone_names: Mapping[str, str] | None = None, scale: float = 1.0) -> str:
    """VRD text of ``helpers`` for an armature (arguments as for ``helper_rows``)."""
    lines = []
    for row in helper_rows(helpers, bones, bone_names, scale):
        lines.append(" ".join(("<helper>", row.bone, row.parent, row.control_parent, row.control)))
        lines.append(f"<basepos> {_numbers(row.basepos)}")
        for tolerance, control, target, position in row.triggers:
            lines.append(" ".join(("<trigger>", _number(tolerance), _numbers(control), _numbers(target),
                                   _numbers(position))))
        lines.append("")
    return "\n".join(lines)


@dataclass(frozen=True)
class VrdTrigger:
    """A parsed trigger: degrees, target rotation with ``<rotateaxis>`` / ``<jointorient>`` applied, the full target
    position and the ``<basepos>`` it was read with."""
    tolerance: float
    trigger: Vec3
    rotation: np.ndarray
    position: Vec3
    basepos: Vec3 = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class VrdHelper:
    bone: str
    parent: str
    control_parent: str
    control: str
    triggers: tuple[VrdTrigger, ...]


def parse_vrd(text: str) -> tuple[VrdHelper, ...]:
    """Parse the quaternion helpers of a VRD file the way studiomdl does.

    ``<basepos>``, ``<rotateaxis>`` and ``<jointorient>`` keep their value until they are given again, also across
    helpers. Aim constraints and ``<display>`` lines with a non-zero distance are rejected because they have no helper
    bone node equivalent.
    """
    helpers: list[list] = []
    basepos = np.zeros(3)
    rotate_axis = np.eye(3)
    joint_orient = np.eye(3)
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        tokens = line.split()
        command = tokens[0].lower()

        def values(count):
            try:
                result = [float(value) for value in tokens[1:count + 1]]
            except ValueError:
                result = []
            if len(result) != count:
                raise ValueError(f"VRD line {number}: {tokens[0]} needs {count} numbers")
            return result

        if command == "<helper>":
            if len(tokens) != 5:
                raise ValueError(f"VRD line {number}: <helper> needs bone, parent, control parent and control names")
            helpers.append([*tokens[1:], []])
        elif command == "<aimconstraint>":
            raise ValueError(f"VRD line {number}: <aimconstraint> helpers are not supported")
        elif command in ("<aimvector>", "<upvector>"):
            raise ValueError(f"VRD line {number}: {tokens[0]} belongs to an unsupported <aimconstraint>")
        elif command == "<basepos>":
            basepos = np.array(values(3))
        elif command == "<rotateaxis>":
            rotate_axis = euler_matrix([radians(v) for v in values(3)])
        elif command == "<jointorient>":
            joint_orient = euler_matrix([radians(v) for v in values(3)])
        elif command == "<display>":
            if values(4)[3] != 0:
                raise ValueError(f"VRD line {number}: <display> distance offsets are not supported")
        elif command == "<trigger>":
            if not helpers:
                raise ValueError(f"VRD line {number}: <trigger> before any <helper>")
            numbers = values(10)
            rotation = rotate_axis @ euler_matrix([radians(v) for v in numbers[4:7]]) @ joint_orient
            helpers[-1][4].append(VrdTrigger(
                numbers[0], tuple(numbers[1:4]), rotation, tuple(float(v) for v in basepos + numbers[7:10]),
                tuple(float(v) for v in basepos)))
        else:
            raise ValueError(f"VRD line {number}: unknown command {tokens[0]!r}")
    result = []
    for bone, parent, control_parent, control, triggers in helpers:
        if not triggers:
            raise ValueError(f"VRD helper {bone!r} has no triggers")
        result.append(VrdHelper(bone, parent, control_parent, control, tuple(triggers)))
    return tuple(result)


def helpers_from_vrd(parsed, bones: RestBones, bone_names: Mapping[str, str] | None = None,
                     scale: float = 1.0) -> tuple[HelperBoneRecipe, ...]:
    """Recipes reproducing parsed VRD helpers on an armature.

    VRD names may be exported names (``bone_names`` maps Blender names to exported names) or Blender names, as in a VRD
    compiled together with ``$renamebone`` lines. The parents named in the VRD must match the armature, as studiomdl
    requires.
    """
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Model scale must be a positive number")
    exported = {name: name for name in bones}
    exported.update((source, target) for source, target in (bone_names or {}).items() if source in bones)
    blender = {}
    for source, target in exported.items():
        if blender.setdefault(target, source) != source:
            raise ValueError(f"Bones {blender[target]!r} and {source!r} are both exported as {target!r}")
    for source in bones:
        blender.setdefault(source, source)
    rests = rest_locals(bones)
    result = []
    ratios = []
    for helper in parsed:
        names = {}
        for role, name in (("helper", helper.bone), ("control", helper.control)):
            if name not in blender:
                raise ValueError(f"VRD {role} bone {name!r} is not in the armature")
            names[role] = blender[name]
        for role, bone, expected in (
                ("parent", names["helper"], helper.parent),
                ("control parent", names["control"], helper.control_parent)):
            parent = bones[bone][0]
            if parent is None or blender.get(expected) != parent:
                actual = exported[parent] if parent is not None else None
                raise ValueError(f"VRD helper {helper.bone!r}: {role} is {expected!r} but the armature has {actual!r}")
        helper_rest = rests[names["helper"]]
        control_rest = rests[names["control"]]
        offset = float(np.linalg.norm(helper_rest[:3, 3]))
        basepos = float(np.linalg.norm(helper.triggers[0].basepos))
        if offset > 1e-9 and basepos > 1e-9:
            ratios.append(basepos / offset)
        triggers = []
        for trigger in helper.triggers:
            control = euler_matrix([radians(v) for v in trigger.trigger])
            control_delta = control_rest[:3, :3].T @ control
            target = _transform(trigger.rotation, np.asarray(trigger.position) / scale)
            rotation, location = pose_delta(helper_rest, target)
            triggers.append(HelperTriggerRecipe(
                trigger.tolerance, tuple(float(v) for v in matrix_euler(control_delta)), rotation, location))
        result.append(HelperBoneRecipe(names["helper"], names["control"], tuple(triggers)))
    # <basepos> is the helper's rest offset in Source units. If it does not match the rig at this scale, every trigger
    # location would be off by the difference and the helpers fly away.
    if ratios:
        ratio = float(np.median(ratios))
        if abs(ratio / scale - 1) > 0.05:
            raise ValueError(
                f"VRD <basepos> values are {ratio:.4g}x the rig's bone offsets but Model scale is {scale:g}; set Model "
                f"scale to {ratio:.4g} and import again")
    return tuple(result)


# $jigglebone ---------------------------------------------------------------------------------------------------------
# Angles are degrees and values are in Source units (studiomdl does not apply $scale to them), like the QC command.

JIGGLE_DEFAULTS = {
    "length": 10.0, "tip_mass": 0.0, "yaw_friction": 0.0, "yaw_bounce": 0.0, "pitch_friction": 0.0,
    "pitch_bounce": 0.0, "yaw_stiffness": 100.0, "yaw_damping": 0.0, "pitch_stiffness": 100.0, "pitch_damping": 0.0,
    "along_stiffness": 100.0, "along_damping": 0.0, "base_stiffness": 100.0, "base_damping": 0.0, "base_mass": 0.0,
    "base_left_friction": 0.0, "base_up_friction": 0.0, "base_forward_friction": 0.0,
}
JIGGLE_BASE_RANGE = (-100.0, 100.0)
# Settings each section accepts; the common ones are valid in any of the three.
JIGGLE_COMMON = ("length", "tip_mass", "yaw_friction", "yaw_bounce", "pitch_friction", "pitch_bounce")
JIGGLE_FLEXIBLE = ("yaw_stiffness", "yaw_damping", "pitch_stiffness", "pitch_damping", "along_stiffness",
                   "along_damping")
JIGGLE_BASE = ("base_stiffness", "base_damping", "base_mass", "base_left_friction", "base_up_friction",
               "base_forward_friction")
JIGGLE_COMMON_OPTIONAL = ("angle_constraint", "yaw_constraint", "pitch_constraint")
JIGGLE_BASE_RANGES = ("base_left_constraint", "base_up_constraint", "base_forward_constraint")

# HLMV's +Y-forward correction: Source's local (X, Y, Z) becomes Blender's (X, -Z, Y).
JIGGLE_Y_FORWARD = ((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1))
_JIGGLE_LIMITED = JIGGLE_FLEXIBLE + ("base_stiffness", "base_damping")  # studiomdl clamps these to 0..1000


@dataclass(frozen=True)
class JiggleBoneRecipe:
    """One ``$jigglebone``: the enabled sections and every setting that differs from studiomdl's default."""
    bone: str
    flexible: bool = False
    rigid: bool = False
    base_spring: bool = False
    allow_length_flex: bool = False
    length: float = 10.0
    tip_mass: float = 0.0
    yaw_friction: float = 0.0
    yaw_bounce: float = 0.0
    pitch_friction: float = 0.0
    pitch_bounce: float = 0.0
    angle_constraint: float | None = None
    yaw_constraint: tuple[float, float] | None = None
    pitch_constraint: tuple[float, float] | None = None
    yaw_stiffness: float = 100.0
    yaw_damping: float = 0.0
    pitch_stiffness: float = 100.0
    pitch_damping: float = 0.0
    along_stiffness: float = 100.0
    along_damping: float = 0.0
    base_stiffness: float = 100.0
    base_damping: float = 0.0
    base_mass: float = 0.0
    base_left_friction: float = 0.0
    base_up_friction: float = 0.0
    base_forward_friction: float = 0.0
    base_left_constraint: tuple[float, float] = JIGGLE_BASE_RANGE
    base_up_constraint: tuple[float, float] = JIGGLE_BASE_RANGE
    base_forward_constraint: tuple[float, float] = JIGGLE_BASE_RANGE
    y_forward: bool = False

    def __post_init__(self):
        if not isinstance(self.bone, str) or not self.bone or '"' in self.bone or any(
                ord(char) < 32 or ord(char) == 127 for char in self.bone):
            raise ValueError("Jiggle bone must be a bone name without quotes or control characters")
        if not any((self.flexible, self.rigid, self.base_spring)):
            raise ValueError(f"Jiggle bone {self.bone!r} needs at least one of flexible, rigid or base spring")
        if self.allow_length_flex and not self.flexible:
            raise ValueError(f"Jiggle bone {self.bone!r}: allow length flex needs the flexible section")
        for name in (*JIGGLE_DEFAULTS, "angle_constraint"):
            value = getattr(self, name)
            if value is None and name == "angle_constraint":
                continue
            _finite((value,), f"Jiggle bone {self.bone!r} {name}", 1)
        for name in (*JIGGLE_COMMON_OPTIONAL[1:], *JIGGLE_BASE_RANGES):
            value = getattr(self, name)
            if value is None:
                continue
            _finite(value, f"Jiggle bone {self.bone!r} {name}", 2)
            if value[0] > value[1]:
                raise ValueError(f"Jiggle bone {self.bone!r}: {name} minimum is above its maximum")
        for name in _JIGGLE_LIMITED:
            if not 0 <= getattr(self, name) <= 1000:
                raise ValueError(f"Jiggle bone {self.bone!r}: {name} must be between 0 and 1000")
        for name, section, enabled in (
                ("flexible", JIGGLE_FLEXIBLE, self.flexible),
                ("base spring", JIGGLE_BASE + JIGGLE_BASE_RANGES, self.base_spring)):
            for setting in section:
                default = JIGGLE_BASE_RANGE if setting in JIGGLE_BASE_RANGES else JIGGLE_DEFAULTS[setting]
                if not enabled and getattr(self, setting) != default:
                    raise ValueError(f"Jiggle bone {self.bone!r}: {setting} needs the {name} section")


@dataclass(frozen=True)
class JiggleChainRecipe:
    rules: tuple[JiggleBoneRecipe, ...]


def expand_jiggle_chains(items):
    for item in items:
        if isinstance(item, JiggleChainRecipe):
            yield from item.rules
        else:
            yield item


def _jiggle_default(name: str):
    return JIGGLE_BASE_RANGE if name in JIGGLE_BASE_RANGES else JIGGLE_DEFAULTS.get(name)


def jiggle_settings(recipe: JiggleBoneRecipe) -> dict[str, object]:
    """The settings of a recipe that differ from studiomdl's defaults (unset optional constraints are skipped)."""
    names = (*JIGGLE_COMMON, *JIGGLE_COMMON_OPTIONAL, *JIGGLE_FLEXIBLE, *JIGGLE_BASE, *JIGGLE_BASE_RANGES)
    return {name: getattr(recipe, name) for name in names
            if getattr(recipe, name) is not None and getattr(recipe, name) != _jiggle_default(name)}


def jiggle_sections(recipe: JiggleBoneRecipe) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """``(section, settings)`` pairs; the common settings sit in the first enabled section."""
    settings = jiggle_settings(recipe)
    sections = [(name, [key for key in keys if key in settings]) for name, enabled, keys in (
        ("is_flexible", recipe.flexible, JIGGLE_FLEXIBLE),
        ("is_rigid", recipe.rigid, ()),
        ("has_base_spring", recipe.base_spring, JIGGLE_BASE + JIGGLE_BASE_RANGES)) if enabled]
    sections[0][1][:0] = [key for key in (*JIGGLE_COMMON, *JIGGLE_COMMON_OPTIONAL) if key in settings]
    if recipe.allow_length_flex:
        sections[0][1].append("allow_length_flex")
    return tuple((name, tuple(keys)) for name, keys in sections)


def _jiggle_value(recipe: JiggleBoneRecipe, key: str) -> str:
    if key == "allow_length_flex":
        return ""
    value = getattr(recipe, key)
    return _numbers(value) if isinstance(value, tuple) else _number(value)


def render_jiggle(recipe: JiggleBoneRecipe, bone: str) -> str:
    """The ``$jigglebone`` QC block of a recipe for the exported bone name ``bone``."""
    if '"' in bone or not bone.strip():
        raise ValueError(f"Exported jiggle bone name {bone!r} cannot be quoted in a QC")
    lines = [f'$jigglebone "{bone}"', "{"]
    for section, keys in jiggle_sections(recipe):
        lines += [f"\t{section}", "\t{"]
        for key in keys:
            token = key if key == "base_mass" else key.removeprefix("base_")
            lines.append(f"\t\t{token} {_jiggle_value(recipe, key)}".rstrip())
        lines.append("\t}")
    lines.append("}")
    return "\n".join(lines)


def add_jiggle(model, recipe: JiggleBoneRecipe, bone: str):
    """Add the recipe to a ``pylib.studiomdl.Model`` as ``bone``; the native API takes the same degrees as the QC."""
    if not hasattr(model, "add_jiggle_bone"):
        raise ValueError("The bundled studiomdl library cannot write $jigglebone; update pylib or use the QC compiler")
    native = model.add_jiggle_bone(bone)
    for section, enabled in (("flexible", recipe.flexible), ("rigid", recipe.rigid),
                             ("base_spring", recipe.base_spring)):
        if enabled:
            setattr(native, section, True)
    if recipe.allow_length_flex:
        native.allow_length_flex = True
    for key in jiggle_settings(recipe):
        setattr(native, key, getattr(recipe, key))
    return native


def jiggle_rule_values(recipe: JiggleBoneRecipe) -> dict[str, float]:
    """What studiomdl compiles a recipe to: ``JiggleRule`` field -> value (angles in radians) plus ``flags``."""
    flags = (recipe.flexible * 0x01 | recipe.rigid * 0x02 | (recipe.yaw_constraint is not None) * 0x04
             | (recipe.pitch_constraint is not None) * 0x08 | (recipe.angle_constraint is not None) * 0x10
             | (recipe.rigid or (recipe.flexible and not recipe.allow_length_flex)) * 0x20
             | recipe.base_spring * 0x40)
    result = {"flags": flags, **{name: getattr(recipe, name) for name in JIGGLE_DEFAULTS},
              "angle_limit": radians(recipe.angle_constraint or 0.0)}
    for axis in ("yaw", "pitch"):
        low, high = getattr(recipe, f"{axis}_constraint") or (0.0, 0.0)
        result[f"min_{axis}"], result[f"max_{axis}"] = radians(low), radians(high)
    for side in ("left", "up", "forward"):
        result[f"base_min_{side}"], result[f"base_max_{side}"] = getattr(recipe, f"base_{side}_constraint")
    return result
