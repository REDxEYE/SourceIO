"""Compiled axis interpolation and aim constraints as editable export recipes."""
from dataclasses import dataclass
from math import hypot

from .procedural_bones import Vec3, _finite, _name, _numbers


@dataclass(frozen=True)
class AxisInterpRecipe:
    bone: str
    control: str
    axis: int
    poses: tuple[tuple[Vec3, Vec3], ...]  # Blender units; angles in degrees (pitch, yaw, roll)

    def __post_init__(self):
        for name in (self.bone, self.control):
            if not name or any(c in name for c in '"\r\n\0'):
                raise ValueError('Axis interpolation needs quotable bone and control names')
        if self.bone == self.control or self.axis not in (1, 2, 3) or len(self.poses) != 6:
            raise ValueError('Axis interpolation needs a distinct control, axis 1–3, and six poses')
        for position, rotation in self.poses:
            _finite(position, 'Axis interpolation position')
            _finite(rotation, 'Axis interpolation rotation')


@dataclass(frozen=True)
class AimRecipe:
    bone: str
    parent: str
    target: str
    attachment: bool
    aim: Vec3
    up: Vec3
    position: Vec3  # Blender units

    def __post_init__(self):
        for name in (self.bone, self.parent, self.target):
            _name(name, 'Aim constraint name')
        if not self.attachment and self.bone == self.target:
            raise ValueError('An aim bone cannot target itself')
        _finite(self.position, 'Aim constraint position')
        for values in (self.aim, self.up):
            if not hypot(*_finite(values, 'Aim direction')):
                raise ValueError('Aim and up directions cannot be zero')


def _scaled(position, scale):
    return tuple(value * scale for value in position)


def render_axis_interp(rules, names, scale):
    lines = ['version 1', 'proceduralbones']
    for rule in rules:
        bone, control = names.get(rule.bone, rule.bone), names.get(rule.control, rule.control)
        lines.append(f'bone "{bone}" "{bone}" "{control}" "{control}" {rule.axis}')
        for index, (position, (pitch, yaw, roll)) in enumerate(rule.poses):
            lines.append(f'axis {index} {_numbers(_scaled(position, scale))} {_numbers((roll, pitch, yaw))}')
    return '\n'.join((*lines, 'end', ''))


def render_aims(rules, names, scale):
    lines = []
    for rule in rules:
        target = rule.target if rule.attachment else names.get(rule.target, rule.target)
        bone, parent = names.get(rule.bone, rule.bone), names.get(rule.parent, rule.parent)
        for name in (bone, parent, target):
            _name(name, 'Exported aim constraint name')
        lines.extend((f'<aimconstraint> {bone} {parent} {target}', f'<aimvector> {_numbers(rule.aim)}',
                      f'<upvector> {_numbers(rule.up)}', f'<basepos> {_numbers(_scaled(rule.position, scale))}', ''))
    return '\n'.join(lines)


def add_axis_interp(model, rule, names, scale):
    interp = model.add_axis_interp(names.get(rule.bone, rule.bone), names.get(rule.control, rule.control), rule.axis)
    for index, (position, rotation) in enumerate(rule.poses):
        interp.set_orientation(index, _scaled(position, scale), rotation)


def add_aim(model, rule, names, scale):
    bone, parent = names.get(rule.bone, rule.bone), names.get(rule.parent, rule.parent)
    if rule.attachment:
        aim = model.add_aim_constraint(bone, parent, aim_attachment=rule.target)
    else:
        aim = model.add_aim_constraint(bone, parent, aim_bone=names.get(rule.target, rule.target))
    aim.aim_vector, aim.up_vector = rule.aim, rule.up
    aim.base_position = _scaled(rule.position, scale)
