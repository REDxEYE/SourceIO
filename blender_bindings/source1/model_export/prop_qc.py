"""Immutable Source 1 prop export descriptions and side-effect-free QC rendering.

The exporter owns filenames and writes: ``geometry_paths`` maps each geometry's
``key`` to its compiler-visible path (usually a DMX, optionally an SMD). Paths
are relative to the QC's directory, not filesystem destinations.
"""

from dataclasses import dataclass
from math import isfinite
from itertools import groupby
from pathlib import PurePosixPath
import re
from typing import Any, Mapping, Sequence
from .dmx_types import VertexAnimationRange
from .procedural_bones import HelperBoneRecipe, JiggleBoneRecipe, render_jiggle
from .procedural_constraints import AimRecipe, AxisInterpRecipe, aim_target_attachments


def _text(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"{label} must be a nonempty single-line string")
    return value


def _path(value: str, label: str) -> str:
    value = _text(value, label).replace("\\", "/")
    if (value.startswith("/") or ":" in value or
            any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError(f"{label} must be a relative path without empty, dot or parent segments")
    return value


def _quote(value: str, label: str) -> str:
    value = _text(value, label)
    if '"' in value:
        raise ValueError(f'{label} cannot contain double quotes')
    return f'"{value}"'


_FLEX_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
FLEX_REFERENCE = re.compile(r'"([^"\\\r\n]+)"|(?<![\w.])(' + _FLEX_IDENTIFIER + r')(?!\w|\s*\()')


def flex_reference(name):
    """Controller token for StudioMDL's expression grammar, not its display name."""
    _text(name, "flex controller name")
    if not re.match(r"[A-Za-z_]", name) or any(char in name for char in '"\\'):
        raise ValueError(f"Flex controller {name!r} cannot be referenced in an expression")
    return name if re.fullmatch(_FLEX_IDENTIFIER, name) else _quote(name, "flex controller name")


def flex_references(*expressions):
    return {match[1] or match[2] for expression in expressions
            for match in FLEX_REFERENCE.finditer(expression)}


def corrective_parts(shapes):
    """``{shape: parts}`` for Blender Source Tools style correctives.

    A shape named ``A_B`` (two or more ``_``-separated parts, all different)
    whose every part is another shape key in ``shapes`` is driven by the
    product of its parts' controllers.
    """
    names = set(shapes)
    result = {}
    for shape in names:
        parts = tuple(shape.split('_'))
        if (len(parts) > 1 and len(set(parts)) == len(parts)
                and all(part in names for part in parts)):
            result[shape] = parts
    return result


def _number(value: float, label: str, *, minimum: float | None = None) -> str:
    if not isinstance(value, (float, int)) or not isfinite(value) or (minimum is not None and value < minimum):
        raise ValueError(f"{label} must be a finite number" + (f" >= {minimum}" if minimum is not None else ""))
    return format(value, ".9g")


def _vector(values: tuple[float, float, float], label: str) -> str:
    if len(values) != 3:
        raise ValueError(f"{label} must contain three coordinates")
    return " ".join(_number(v, label) for v in values)


@dataclass(frozen=True, eq=False)
class GeometryRecipe:
    """Geometry export job: Blender Object/Collection plus stable relative stem."""

    source: Any
    basename: str
    subdir: str = ""
    rig: Any = None
    stereo_balance_groups: tuple[tuple[str, str], ...] = ()
    vertex_animations: tuple[VertexAnimationRange, ...] = ()
    auto_merge: bool = False

    def __post_init__(self):
        if self.source is None:
            raise ValueError("Geometry requires an Object or Collection")
        basename = _text(self.basename, "geometry basename")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", basename) or basename.lower().endswith((".dmx", ".smd")):
            raise ValueError("Geometry basename must be a path-safe filename stem without a mesh extension")
        if self.subdir:
            if "\\" in self.subdir or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", part)
                                          for part in _path(self.subdir, "geometry subdirectory").split("/")):
                raise ValueError("Geometry subdirectory must contain path-safe relative segments")
        if self.rig is not None and getattr(self.rig, "type", None) != "ARMATURE":
            raise ValueError("Geometry rig must be an Armature Object")
        if (not isinstance(self.stereo_balance_groups, tuple) or
                any(not isinstance(group, tuple) or len(group) != 2 or
                    any(not isinstance(name, str) for name in group)
                    for group in self.stereo_balance_groups)):
            raise ValueError("Stereo balance groups must be immutable pairs of names")
        for shape, balance in self.stereo_balance_groups:
            _text(shape, "stereo shape name")
            _text(balance, "stereo balance group name")
        if (not isinstance(self.vertex_animations, tuple) or
                any(not isinstance(item, VertexAnimationRange) for item in self.vertex_animations)):
            raise ValueError("Vertex animations must be an immutable tuple of ranges")
        for item in self.vertex_animations:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", _text(item.name, "vertex animation name")):
                raise ValueError("Vertex animation name must be a path-safe filename stem")
            if (type(item.start_frame) is not int or type(item.end_frame) is not int or
                    item.start_frame < 0 or item.end_frame <= item.start_frame):
                raise ValueError("Vertex animation frames must satisfy 0 <= start < end (exclusive)")
        if type(self.auto_merge) is not bool:
            raise ValueError("Collection auto-merge must be a boolean")

    @property
    def key(self) -> str:
        return f"{self.subdir}/{self.basename}" if self.subdir else self.basename


@dataclass(frozen=True)
class BlankRecipe:
    """An explicit selectable blank bodygroup entry."""


BLANK = BlankRecipe()


@dataclass(frozen=True)
class BodygroupRecipe:
    name: str
    entries: tuple[GeometryRecipe | BlankRecipe, ...]

    def __post_init__(self):
        _text(self.name, "bodygroup name")
        if not isinstance(self.entries, tuple) or not self.entries or any(
                not isinstance(entry, (GeometryRecipe, BlankRecipe)) for entry in self.entries):
            raise ValueError("Bodygroup needs an immutable tuple of geometry or explicit blank entries")


@dataclass(frozen=True)
class SkinFamilyRecipe:
    """Ordered replacement VMT names, not Blender Material pointers or paths."""

    materials: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.materials, tuple) or not self.materials:
            raise ValueError("Skin family needs an immutable tuple of material names")
        for material in self.materials:
            if "/" in _text(material, "skin material name") or "\\" in material or material.lower().endswith(".vmt"):
                raise ValueError("Skin material names must be bare VMT names without an extension")


@dataclass(frozen=True)
class FlexControllerRecipe:
    name: str
    raw_names: tuple[str, ...]
    stereo: bool = False
    eyelid: bool = False
    minimum: float = 0.0
    maximum: float = 1.0
    wrinkle_scales: tuple[float, ...] = (0.0,)

    def __post_init__(self):
        _text(self.name, "flex controller name")
        # No shape keys: the controller only feeds expressions. Graph nodes fill these in from the rules
        # that use the controller directly (see derive_controller_shapes).
        if not isinstance(self.raw_names, tuple) or len(self.raw_names) > 2:
            raise ValueError("Flex controller drives at most two shape keys directly")
        for name in self.raw_names:
            _text(name, "flex shape-key name")
        if len(self.wrinkle_scales) != len(self.raw_names):
            raise ValueError("Flex wrinkle scales must match shape-key names")
        for scale in self.wrinkle_scales:
            _number(scale, "flex wrinkle scale")
        _number(self.minimum, "flex minimum")
        _number(self.maximum, "flex maximum")
        if self.minimum >= self.maximum:
            raise ValueError("Flex controller minimum must be less than maximum")


@dataclass(frozen=True)
class VirtualControllerRecipe:
    name: str
    stereo: bool = False
    eyelid: bool = False
    minimum: float = 0.0
    maximum: float = 1.0

    def __post_init__(self):
        _text(self.name, "flex controller name")
        _number(self.minimum, "flex minimum")
        _number(self.maximum, "flex maximum")
        if self.minimum >= self.maximum:
            raise ValueError("Flex controller minimum must be less than maximum")


@dataclass(frozen=True)
class FlexRuleRecipe:
    object_name: str
    shape_name: str
    expression: str
    wrinkle_scale: float = 0.0
    # Blender shape-key slider range to give the directly connected controller (None: keep the controller's).
    weight_range: tuple[float, float] | None = None
    # Generated shape: ``shape_name`` is made at export from ``source_shape``'s deltas, keeping only the
    # ``side`` ('L' = Blender +X, 'R' = -X; '' = whole shape) part and multiplying them by ``delta_scale``.
    source_shape: str = ""
    side: str = ""
    delta_scale: float = 1.0
    range_factor: str = ""

    def __post_init__(self):
        _text(self.object_name, "flex rule object name")
        _text(self.shape_name, "flex rule shape name")
        _text(self.expression, "flex rule expression")
        _number(self.wrinkle_scale, "flex wrinkle scale")
        _weight_range(self.weight_range)
        if self.side not in ("", "L", "R") or (self.side and not self.source_shape):
            raise ValueError("Stereo half rules need a source shape and an L/R side")
        _number(self.delta_scale, "flex delta scale")
        if self.delta_scale == 0 or (self.delta_scale != 1.0 and not self.source_shape):
            raise ValueError("Scaled flex deltas need a non-zero scale and a source shape")


def _weight_range(value):
    if value is None:
        return
    if not isinstance(value, tuple) or len(value) != 2:
        raise ValueError("Flex weight range must be a (minimum, maximum) pair")
    _number(value[0], "flex weight minimum")
    _number(value[1], "flex weight maximum")
    if value[0] >= value[1]:
        raise ValueError("Flex weight range minimum must be less than maximum")


@dataclass(frozen=True)
class StereoFlexRuleRecipe:
    """One expression driving a left/right shape-key pair; expanded by the flex rule collector."""
    object_name: str
    left_shape: str
    right_shape: str
    expression: str
    wrinkle_scale: float = 0.0
    weight_range: tuple[float, float] | None = None
    range_factor: str = ""

    def __post_init__(self):
        _weight_range(self.weight_range)
        _text(self.object_name, "flex rule object name")
        _text(self.left_shape, "stereo flex left shape")
        _text(self.right_shape, "stereo flex right shape")
        _text(self.expression, "flex rule expression")
        _number(self.wrinkle_scale, "flex wrinkle scale")
        if self.left_shape == self.right_shape:
            raise ValueError("Stereo flex rule needs two different shape keys")


@dataclass(frozen=True)
class FlexRuleSetRecipe:
    # None: a shared set that is bound to model entries by the object names its rules target.
    geometry: GeometryRecipe | None
    controls: tuple[FlexControllerRecipe | VirtualControllerRecipe, ...]
    rules: tuple[FlexRuleRecipe, ...]

    def __post_init__(self):
        if self.geometry is not None and not isinstance(self.geometry, GeometryRecipe):
            raise ValueError("Flex rule geometry must be a geometry recipe or unset")
        if not isinstance(self.controls, tuple) or any(
                not isinstance(item, (FlexControllerRecipe, VirtualControllerRecipe)) for item in self.controls):
            raise ValueError("Flex rule controls must be an immutable tuple")
        if not isinstance(self.rules, tuple) or any(
                not isinstance(item, FlexRuleRecipe) for item in self.rules):
            raise ValueError("Flex rules must be an immutable tuple")
        names = [control.name for control in self.controls]
        if len(set(names)) != len(names):
            raise ValueError("Flex rule controller names must be unique")
        for name in names:
            flex_reference(name)
        targets = [(rule.object_name, rule.shape_name) for rule in self.rules]
        if len(set(targets)) != len(targets):
            raise ValueError("Flex rule targets must be unique per object and shape")


# studiomdl's limit per $model
MAX_EYEBALLS = 4
# Iris texture width over eyeball diameter when the node doesn't say; it depends on the texture (TF2's heavy: 0.33)
IRIS_RATIO = 0.63


@dataclass(frozen=True)
class EyeballRecipe:
    """An ``eyeball`` of a $model. ``position``: the eyeball center in Blender world space, before model scale and up
    axis (see ``eyeball_origin``); ``diameter`` in Blender units; ``material``: the eye's Blender material name in node
    recipes, its VMT name once the export plan resolved it. ``iris_size``: width the iris texture covers, in Blender
    units (the QC's "pupil scale", a length: studiorender projects the iris over that many units); None:
    ``IRIS_RATIO`` of the diameter."""
    name: str
    bone: str
    position: tuple[float, float, float]
    material: str
    diameter: float
    z_angle: float = 0.0
    iris_size: float | None = None

    def __post_init__(self):
        _text(self.name, "eyeball name")
        _text(self.bone, "eyeball bone")
        _vector(self.position, "eyeball position")
        _text(self.material, "eyeball material")
        _number(self.diameter, "eyeball diameter", minimum=0)
        if self.diameter == 0:
            raise ValueError("Eyeball diameter must be greater than zero")
        _number(self.z_angle, "eyeball iris angle")
        if self.iris_size is not None:
            _number(self.iris_size, "eyeball iris size", minimum=0)
            if self.iris_size == 0:
                raise ValueError("Eyeball iris size must be greater than zero")

    @property
    def iris_width(self) -> float:
        return self.diameter * IRIS_RATIO if self.iris_size is None else self.iris_size


def eye_flex_controllers(recipe: "ModelRecipe") -> tuple["ModelEntryRecipe | None", tuple[str, ...]]:
    """The eye controllers the engine reads (C_BaseFlex) that the model must declare, and the $model entry whose block
    declares them: the first one, as eyelid controls bind eyes_updown at the end of their $model (DMX eyeballs get
    them from studiomdl's LoadEyeballs, QC eyeballs don't). None, () without eyeballs."""
    entry = next((item for item in recipe.models if item.directive == "MODEL"), None)
    if entry is None or not any(item.eyeballs for item in recipe.models):
        return None, ()
    defined = {control.name.casefold() for item in (*recipe.models, *recipe.flex_entries)
               for control in item.flex_controllers}
    defined.update(control.name.casefold() for item in (*recipe.models, *recipe.flex_entries)
                   if item.flex_rule_set is not None for control in item.flex_rule_set.controls)
    return entry, tuple(name for name in EYE_FLEX_CONTROLLERS if name not in defined)


def eyeball_origin(position: tuple[float, float, float], scale: float, up_axis: str) -> tuple[float, float, float]:
    """Model-space eyeball center as the exported meshes see it: scaled, and turned like ``dmx_axis.orient_capture``."""
    x, y, z = (value * scale for value in position)
    return (x, y, z) if up_axis == "Z" else (x, z, -y)


def studiomdl_eye_position(position: tuple[float, float, float], scale: float,
                           up_axis: str) -> tuple[float, float, float]:
    """$eyeposition values that land on ``position`` in the compiled model. studiomdl (and pylib, which follows it)
    stores (-y, x, z) of what it reads, as if it had turned the model by its default 90 degree yaw, but the meshes,
    bones, eyeballs and attachments keep the frame they are given in; writing (y, -x, z) cancels the swap."""
    x, y, z = eyeball_origin(position, scale, up_axis)
    return y, -x + 0.0, z  # + 0.0: no "-0" in the QC


def eyes_attachment_aim(eyeballs: Sequence["EyeballRecipe"],
                        eye_position: tuple[float, float, float] | None) -> tuple[float, float, float] | None:
    """Unit direction from between ``eyeballs`` toward ``eye_position`` that the eyes attachment faces, in Blender
    world space; None to face the model's forward (Blender -Y) instead: no eye position, one within a hundredth of
    an eye's diameter of the eyes' midpoint (no direction), or one not in front of the eyes."""
    if eye_position is None or not eyeballs:
        return None
    between = [sum(eye.position[axis] for eye in eyeballs) / len(eyeballs) for axis in range(3)]
    offset = [eye_position[axis] - between[axis] for axis in range(3)]
    length = sum(value * value for value in offset) ** 0.5
    if length < 0.01 * eyeballs[0].diameter or offset[1] >= 0:
        return None
    return tuple(value / length for value in offset)


# Flex controllers the engine turns the eyes with (C_BaseFlex::SetViewTarget), degrees
EYE_FLEX_CONTROLLERS = ("eyes_updown", "eyes_rightleft")


@dataclass(frozen=True)
class ModelEntryRecipe:
    name: str
    geometry: GeometryRecipe
    directive: str = "MODEL"
    flex_controller_source: str | None = None
    flex_controllers: tuple[FlexControllerRecipe | VirtualControllerRecipe, ...] = ()
    flex_rule_set: FlexRuleSetRecipe | None = None
    eyeballs: tuple[EyeballRecipe, ...] = ()

    def __post_init__(self):
        _text(self.name, "model entry name")
        if not isinstance(self.geometry, GeometryRecipe):
            raise ValueError("Model entry needs geometry")
        if self.directive not in {"MODEL", "BODY"}:
            raise ValueError("Model entry directive must be $model or $body")
        if self.flex_controller_source is not None:
            _text(self.flex_controller_source, "flex controller Text name")
        if not isinstance(self.flex_controllers, tuple) or any(
                not isinstance(control, (FlexControllerRecipe, VirtualControllerRecipe)) for control in self.flex_controllers):
            raise ValueError("Flex controllers must be an immutable tuple")
        if self.flex_controller_source is not None and self.flex_controllers:
            raise ValueError("Use node flex controllers or an advanced Text, not both")
        if self.flex_rule_set is not None:
            if not isinstance(self.flex_rule_set, FlexRuleSetRecipe):
                raise ValueError("Model flex rules need a flex rule set")
            if self.flex_controller_source is not None or self.flex_controllers:
                raise ValueError("Use connected flex rules, direct controls, or advanced Text, not both")
        names = [control.name for control in self.flex_controllers]
        if len(set(names)) != len(names):
            raise ValueError("Flex controller names must be unique")
        if not isinstance(self.eyeballs, tuple) or any(not isinstance(eye, EyeballRecipe) for eye in self.eyeballs):
            raise ValueError("Eyeballs must be an immutable tuple")
        if self.eyeballs and self.directive != "MODEL":
            raise ValueError(f"Eyeballs of {self.name!r} need a $model entry, not $body")
        if len(self.eyeballs) > MAX_EYEBALLS:
            raise ValueError(f"{self.name!r} has {len(self.eyeballs)} eyeballs; studiomdl allows {MAX_EYEBALLS}")
        if len({eye.name.casefold() for eye in self.eyeballs}) != len(self.eyeballs):
            raise ValueError(f"Eyeball names of {self.name!r} must be unique")
        if len({eye.material.casefold() for eye in self.eyeballs}) != len(self.eyeballs):
            # studiomdl tags the material's mesh with one eyeball: a second eye on it takes the first's iris
            raise ValueError(f"Eyeballs of {self.name!r} need a material each (eyeball_l / eyeball_r)")


@dataclass(frozen=True)
class LODRecipe:
    source: GeometryRecipe
    geometry: GeometryRecipe
    distance: float = 0.0
    shadow: bool = False

    def __post_init__(self):
        if not isinstance(self.source, GeometryRecipe) or not isinstance(self.geometry, GeometryRecipe):
            raise ValueError("LOD needs source and replacement geometry")
        if not self.shadow:
            _number(self.distance, "LOD distance", minimum=0)


@dataclass(frozen=True)
class CollisionRecipe:
    geometry: GeometryRecipe
    mass: float = 1.0
    concave: bool = False
    mode: str = "MODEL"
    joint_qc: str = ""

    def __post_init__(self):
        if not isinstance(self.geometry, GeometryRecipe):
            raise ValueError("Collision needs geometry")
        _number(self.mass, "collision mass", minimum=0)
        if self.mode not in {"MODEL", "JOINTS"}:
            raise ValueError("Collision mode must be MODEL or JOINTS")
        if self.mode == "MODEL" and self.joint_qc.strip():
            raise ValueError("Joint QC directives require $collisionjoints mode")
        if "\x00" in self.joint_qc or any(
                line.strip() and (not line.strip().startswith("$") or "{" in line or "}" in line)
                for line in self.joint_qc.splitlines()):
            raise ValueError("Joint QC must contain only single-line $directives without braces")


@dataclass(frozen=True)
class AttachmentRecipe:
    name: str
    bone: str
    position: tuple[float, float, float]
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        _text(self.name, "attachment name")
        _text(self.bone, "attachment bone")
        _vector(self.position, "attachment position")
        _vector(self.rotation, "attachment rotation")


@dataclass(frozen=True)
class HitboxRecipe:
    group: int
    bone: str
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]

    def __post_init__(self):
        if not isinstance(self.group, int) or self.group < 0:
            raise ValueError("Hitbox group must be a nonnegative integer")
        _text(self.bone, "hitbox bone")
        _vector(self.minimum, "hitbox minimum")
        _vector(self.maximum, "hitbox maximum")
        if any(lo > hi for lo, hi in zip(self.minimum, self.maximum)):
            raise ValueError("Hitbox minimum must not exceed maximum")


@dataclass(frozen=True)
class IdleRecipe:
    name: str = "idle"
    geometry: GeometryRecipe | None = None
    fps: float = 1.0

    def __post_init__(self):
        _text(self.name, "sequence name")
        if self.geometry is not None and not isinstance(self.geometry, GeometryRecipe):
            raise ValueError("Idle sequence needs geometry")
        _number(self.fps, "idle fps", minimum=0.001)


@dataclass(frozen=True)
class RawQcRecipe:
    text: str

    def __post_init__(self):
        if not self.text.strip() or "\x00" in self.text:
            raise ValueError("Raw QC snippet must be nonempty and contain no NUL")


def validate_bone_names(pairs) -> None:
    if not isinstance(pairs, tuple) or any(not isinstance(pair, tuple) or len(pair) != 2 for pair in pairs):
        raise ValueError("Bone names must be an immutable tuple of (source, exported) pairs")
    sources = [_text(source, "bone name") for source, _ in pairs]
    if len(set(sources)) != len(sources):
        raise ValueError("Bone rename table lists a bone more than once")
    for _, target in pairs:
        if any(char in target for char in '"\r\n'):
            raise ValueError(f"Exported bone name {target!r} cannot contain quotes or line breaks")
        _text(target, "exported bone name")


def parse_bone_table(text: str) -> tuple[tuple[str, str], ...]:
    """Parse ``Blender name = exported name`` lines; blank lines and ``#`` / ``//`` comments are ignored."""
    pairs = []
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith(('#', '//')):
            continue
        if stripped.count('=') != 1:
            raise ValueError(f"Bone rename line {number}: expected 'Blender name = exported name'")
        source, target = (part.strip() for part in stripped.split('='))
        if not source or not target:
            raise ValueError(f"Bone rename line {number}: both names are required")
        pairs.append((source, target))
    result = tuple(pairs)
    validate_bone_names(result)
    return result


@dataclass(frozen=True)
class BoneRenameRecipe:
    names: tuple[tuple[str, str], ...]

    def __post_init__(self):
        validate_bone_names(self.names)


@dataclass(frozen=True)
class ModelRecipe:
    model_path: str
    models: tuple[ModelEntryRecipe, ...]
    mostlyopaque: bool = True
    ambientboost: bool = True
    material_dirs: tuple[str, ...] = ()
    bodygroups: tuple[BodygroupRecipe, ...] = ()
    skinfamilies: tuple[SkinFamilyRecipe, ...] = ()
    lods: tuple[LODRecipe, ...] = ()
    collision: CollisionRecipe | None = None
    attachments: tuple[AttachmentRecipe, ...] = ()
    hitboxes: tuple[HitboxRecipe, ...] = ()
    idle: IdleRecipe | None = None
    raw_snippets: tuple[RawQcRecipe, ...] = ()
    # Flex-only entries for bodygroup geometries that receive shared flex rules; never written to the QC.
    flex_entries: tuple[ModelEntryRecipe, ...] = ()
    # Multiplier from Blender units to Source units for every exported position (not QC $scale).
    scale: float = 1.0
    # Export-time bone renames (Blender name, exported name).
    bone_names: tuple[tuple[str, str], ...] = ()
    # Optional sfm_rig.IKRigRecipe; written as an SFM rig script, never to the QC.
    sfm_rig: Any = None
    # Quaternion helper bones; written to a VRD next to the QC.
    procedural_bones: tuple[HelperBoneRecipe, ...] = ()
    # $jigglebone blocks, written to the QC.
    jiggle_bones: tuple[JiggleBoneRecipe, ...] = ()
    # $eyeposition: Blender world space like EyeballRecipe.position (None: studiomdl's default)
    eye_position: tuple[float, float, float] | None = None
    # $maxeyedeflection in degrees (None: studiomdl's default)
    max_eye_deflection: float | None = None
    # Range of the eyes_updown / eyes_rightleft controllers, +- degrees
    eye_range: float = 45.0
    static_prop: bool = False
    axis_interps: tuple[AxisInterpRecipe, ...] = ()
    aim_constraints: tuple[AimRecipe, ...] = ()

    def __post_init__(self):
        _number(self.scale, "model scale")
        if self.scale <= 0:
            raise ValueError("Model scale must be greater than zero")
        validate_bone_names(self.bone_names)
        if self.eye_position is not None:
            _vector(self.eye_position, "eye position")
        if self.max_eye_deflection is not None:
            _number(self.max_eye_deflection, "max eye deflection", minimum=0)
            if self.max_eye_deflection > 180:
                raise ValueError("Max eye deflection must be at most 180 degrees")
        _number(self.eye_range, "eye range")
        if not 0 < self.eye_range <= 180:
            raise ValueError("Eye range must be more than 0 and at most 180 degrees")
        path = _path(self.model_path, "model path")
        if not path.startswith("models/") or not path.endswith(".mdl"):
            raise ValueError("Model path must be game-relative models/.../*.mdl")
        if not isinstance(self.models, tuple) or any(not isinstance(item, ModelEntryRecipe) for item in self.models):
            raise ValueError("Model entries must be an immutable tuple")
        for field, cls in (
                (self.models, ModelEntryRecipe), (self.material_dirs, str), (self.bodygroups, BodygroupRecipe),
                (self.skinfamilies, SkinFamilyRecipe), (self.lods, LODRecipe),
                (self.attachments, AttachmentRecipe), (self.hitboxes, HitboxRecipe),
                (self.raw_snippets, RawQcRecipe), (self.procedural_bones, HelperBoneRecipe),
                (self.jiggle_bones, JiggleBoneRecipe),
                (self.axis_interps, AxisInterpRecipe), (self.aim_constraints, AimRecipe),
        ):
            if not isinstance(field, tuple) or any(not isinstance(item, cls) for item in field):
                raise ValueError("Model recipe collections must be typed immutable tuples")
        procedural = (*self.procedural_bones, *self.jiggle_bones, *self.axis_interps, *self.aim_constraints)
        if len({item.bone.casefold() for item in procedural}) != len(procedural):
            raise ValueError("A bone can have only one procedural rule")
        if self.aim_constraints:
            attachment_names = {item.name for item in self.attachments}
            names = dict(self.bone_names)
            for rule in self.aim_constraints:
                target = rule.target if rule.attachment else names.get(rule.target, rule.target)
                if (target in attachment_names) != rule.attachment:
                    raise ValueError(f"Aim constraint on {rule.bone!r} has a missing or ambiguous attachment target")
        if not self.models and not any(isinstance(entry, GeometryRecipe)
                                       for group in self.bodygroups for entry in group.entries):
            raise ValueError("Model output requires geometry in Models or Bodygroups")
        if self.collision is not None and not isinstance(self.collision, CollisionRecipe):
            raise ValueError("Model collision must be a collision recipe")
        if self.idle is not None and not isinstance(self.idle, IdleRecipe):
            raise ValueError("Model idle must be an idle recipe")
        for directory in self.material_dirs:
            _path(directory, "material directory")
        names = [item.name for item in self.models] + [item.name for item in self.bodygroups]
        if len(set(names)) != len(names):
            raise ValueError("Model and bodygroup entry names must be unique")
        declared = {item.geometry.key for item in self.models}
        declared.update(entry.key for group in self.bodygroups for entry in group.entries
                        if isinstance(entry, GeometryRecipe))
        if any(lod.source.key not in declared for lod in self.lods):
            raise ValueError("LOD source must belong to a model or bodygroup entry")
        if self.skinfamilies and len({len(f.materials) for f in self.skinfamilies}) != 1:
            raise ValueError("Skin families must have equal material counts")
        # Link order is only a tie-breaker for replacements at the same
        # distance. Shadow geometry always follows distance-based levels.
        object.__setattr__(self, "lods", tuple(sorted(
            self.lods, key=lambda lod: (lod.shadow, lod.distance if not lod.shadow else 0))))
        keys = [(lod.shadow, lod.distance if not lod.shadow else None, lod.source.key) for lod in self.lods]
        if len(keys) != len(set(keys)):
            raise ValueError("Each LOD level may replace a source only once")
        if len({item.name for item in self.attachments}) != len(self.attachments):
            raise ValueError("Attachment names must be unique")

    @property
    def first_geometry(self) -> GeometryRecipe:
        if self.models:
            return self.models[0].geometry
        return next(entry for group in self.bodygroups for entry in group.entries if isinstance(entry, GeometryRecipe))

    def geometries(self) -> tuple[GeometryRecipe, ...]:
        """All distinct export jobs in first-use order; conflicting stems are errors."""
        candidates = [item.geometry for item in self.models]
        for bodygroup in self.bodygroups:
            candidates.extend(entry for entry in bodygroup.entries if isinstance(entry, GeometryRecipe))
        candidates.extend(lod.source for lod in self.lods)
        candidates.extend(lod.geometry for lod in self.lods)
        if self.collision:
            candidates.append(self.collision.geometry)
        if self.idle and self.idle.geometry:
            candidates.append(self.idle.geometry)
        found: dict[str, GeometryRecipe] = {}
        for item in candidates:
            previous = found.get(item.key)
            if previous is not None and (
                    previous.source != item.source or previous.rig != item.rig or
                    previous.stereo_balance_groups != item.stereo_balance_groups or
                    previous.vertex_animations != item.vertex_animations or
                    previous.auto_merge != item.auto_merge):
                raise ValueError(f"Conflicting geometry exports for {item.key!r}")
            found.setdefault(item.key, item)
        return tuple(found.values())


def vrd_name(model_path: str) -> str:
    """QC-relative VRD filename of a model; the VRD sits next to the QC."""
    return PurePosixPath(_path(model_path, "model path")).with_suffix(".vrd").name


def render_qc(recipe: ModelRecipe, material_dirs: tuple[str, ...] | list[str],
              geometry_paths: Mapping[str, str], *, vertex_animation_fps: float | None = None,
              up_axis: str = "Z") -> str:
    """Render QC without touching Blender or disk.

    ``geometry_paths`` keys are GeometryRecipe.key; values are exporter's
    QC-relative mesh paths including extension. All referenced jobs are required.
    """
    recipe.geometries()  # reject ambiguous filenames before rendering
    sequences: list[tuple[str, str]] = []
    sequence_names = {recipe.idle.name.casefold()} if recipe.idle else set()
    has_vca = False
    for entry in recipe.models:
        animations = entry.geometry.vertex_animations
        if not animations:
            continue
        has_vca = True
        path = geometry_paths.get(entry.geometry.key)
        if entry.directive != "MODEL" or path is None or PurePosixPath(
                _path(path, "exported geometry path")).suffix.lower() != ".dmx":
            raise ValueError("Vertex animations require $model DMX geometry")
        for item in animations:
            if not item.export_sequence:
                continue
            clip = item.name
            if clip.casefold() in sequence_names:
                raise ValueError(f"Duplicate QC sequence name {clip!r}")
            sequence_names.add(clip.casefold())
            sequences.append((clip, f"{entry.geometry.key}/vcaanim_{clip}.dmx"))
    if has_vca:
        fps = _number(vertex_animation_fps, "vertex animation fps")
        if vertex_animation_fps <= 0:
            raise ValueError("Vertex animation fps must be positive")

    def mesh(geometry: GeometryRecipe) -> str:
        try:
            path = geometry_paths[geometry.key]
        except KeyError as exc:
            raise ValueError(f"Missing exported path for geometry {geometry.key!r}") from exc
        if PurePosixPath(_path(path, "exported geometry path")).suffix.lower() not in (".dmx", ".smd"):
            raise ValueError("Exported geometry path must end in .dmx or .smd")
        return _quote(path.replace("\\", "/"), "exported geometry path")

    # studiomdl writes $modelname beneath the game's models/ directory.
    qc_model_path = recipe.model_path.split('/', 1)[1]
    lines = [f'$modelname {_quote(qc_model_path, "model path")}']
    if recipe.static_prop:
        lines.append("$staticprop")
    if recipe.mostlyopaque:
        lines.append("$mostlyopaque")
    if recipe.ambientboost:
        lines.append("$ambientboost")
    for directory in material_dirs:
        lines.append(f'$cdmaterials {_quote(_path(directory, "material directory"), "material directory")}')
    if recipe.eye_position is not None:
        lines.append(f'$eyeposition '
                     f'{_vector(studiomdl_eye_position(recipe.eye_position, recipe.scale, up_axis), "eye position")}')
    if recipe.max_eye_deflection is not None:
        lines.append(f'$maxeyedeflection {_number(recipe.max_eye_deflection, "max eye deflection")}')
    bones = dict(recipe.bone_names)
    eye_entry, eye_controllers = eye_flex_controllers(recipe)
    for entry in recipe.models:
        line = f'${entry.directive.lower()} {_quote(entry.name, "model entry name")} {mesh(entry.geometry)}'
        block_controllers = eye_controllers if entry is eye_entry else ()
        if not entry.eyeballs and not block_controllers:
            lines.append(line)
            continue
        lines.append(line + " {")
        for name in block_controllers:
            lines.append(f'    flexcontroller eyes range {_number(-recipe.eye_range, "eye range")} '
                         f'{_number(recipe.eye_range, "eye range")} {name}')
        for eye in entry.eyeballs:
            # The iris material token is read and ignored by studiomdl
            lines.append(f'    eyeball {_quote(eye.name, "eyeball name")} '
                         f'{_quote(bones.get(eye.bone, eye.bone), "eyeball bone")} '
                         f'{_vector(eyeball_origin(eye.position, recipe.scale, up_axis), "eyeball position")} '
                         f'{_quote(eye.material, "eyeball material")} '
                         f'{_number(eye.diameter * recipe.scale, "eyeball diameter")} '
                         f'{_number(eye.z_angle, "eyeball iris angle")} "iris_unused" '
                         f'{_number(eye.iris_width * recipe.scale, "eyeball iris size")}')
        lines.append("}")
    for bodygroup in recipe.bodygroups:
        lines.append(f'$bodygroup {_quote(bodygroup.name, "bodygroup name")} {{')
        for entry in bodygroup.entries:
            lines.append("    blank" if isinstance(entry, BlankRecipe) else f"    studio {mesh(entry)}")
        lines.append("}")
    if recipe.skinfamilies:
        lines.append('$texturegroup "skinfamilies" {')
        for family in recipe.skinfamilies:
            materials = " ".join(_quote(name, "skin material name") for name in family.materials)
            lines.append(f"    {{ {materials} }}")
        lines.append("}")
    for (shadow, distance), group in groupby(
            recipe.lods, key=lambda lod: (lod.shadow, None if lod.shadow else lod.distance)):
        if shadow:
            # Older studiomdl tokenizes the opening brace as a switch value
            # when it appears on the $shadowlod line.
            lines.extend(("$shadowlod", "{"))
        else:
            lines.append(f'$lod {_number(distance, "LOD distance")} {{')
        for lod in group:
            lines.append(f"    replacemodel {mesh(lod.source)} {mesh(lod.geometry)}")
        lines.append("}")
    if recipe.collision:
        collision = recipe.collision
        lines.append(f'${"collisionjoints" if collision.mode == "JOINTS" else "collisionmodel"} '
                     f'{mesh(collision.geometry)} {{')
        lines.append(f'    $mass {_number(collision.mass, "collision mass")}')
        if collision.mode == "MODEL" and collision.concave:
            lines.append("    $concave")
        if collision.mode == "JOINTS":
            lines.extend(f"    {line.strip()}" for line in collision.joint_qc.splitlines() if line.strip())
        lines.append("}")

    def scaled(vector):
        return tuple(value * recipe.scale for value in vector)

    for item in recipe.attachments:
        lines.append(f'$attachment {_quote(item.name, "attachment name")} '
                     f'{_quote(bones.get(item.bone, item.bone), "attachment bone")} '
                     f'{_vector(scaled(item.position), "attachment position")} '
                     f'rotate {_vector(item.rotation, "attachment rotation")}')
    for name, bone in aim_target_attachments(recipe.aim_constraints, bones):
        lines.append(f'$attachment {_quote(name, "attachment name")} {_quote(bone, "attachment bone")} 0 0 0')
    for item in recipe.hitboxes:
        lines.append(f'$hbox {item.group} {_quote(bones.get(item.bone, item.bone), "hitbox bone")} '
                     f'{_vector(scaled(item.minimum), "hitbox minimum")} {_vector(scaled(item.maximum), "hitbox maximum")}')
    if recipe.procedural_bones or recipe.aim_constraints:
        lines.append(f'$proceduralbones {_quote(vrd_name(recipe.model_path), "VRD path")}')
    if recipe.axis_interps:
        lines.append(f'$proceduralbones {_quote(PurePosixPath(recipe.model_path).with_suffix(".prc").name, "PRC path")}')
    for item in recipe.jiggle_bones:
        lines.append(render_jiggle(item, bones.get(item.bone, item.bone)))
    for clip, path in sequences:
        lines.append(f'$bonemerge {_quote(f"vcabone_{clip}", "vertex animation bone")}')
        lines.append(f'$sequence {_quote(clip, "sequence name")} {_quote(path, "vertex animation path")} fps {fps}')
    if recipe.idle:
        lines.append(f'$sequence {_quote(recipe.idle.name, "sequence name")} '
                     f'{mesh(recipe.idle.geometry or recipe.first_geometry)} fps {_number(recipe.idle.fps, "idle fps")}')
    for snippet in recipe.raw_snippets:
        lines.append(snippet.text.rstrip("\n"))
    return "\n".join(lines) + "\n"
