"""Flex expression and rule-recipe construction behind the flex nodes: names, ranges, math, crossfades, sequences."""
from __future__ import annotations

import re

from SourceIO.blender_bindings.source1.model_export.prop_qc import FlexRuleRecipe, flex_reference


def identifier(name):
    """Name usable in DMX expressions: spaces/symbols become underscores."""
    name = re.sub(r"[^A-Za-z0-9_]", "_", name.strip())
    return "_" + name if name and name[0].isdigit() else name


def bounded(expression, minimum, maximum):
    return f"min(max({expression}, {minimum}), {maximum})"


def scale_extra_range(weight, peak, factor):
    """Scale a normalized weight from its ordinary peak to its baked peak."""
    if not factor or 0 < peak <= 1:
        return weight
    if peak < 0:
        return f"({weight}*{factor})"
    base = 1 / peak
    return f"({weight}*({base:.9g}+{1 - base:.9g}*{factor}))"


def stereo_split(shape):
    """``'smile.L' -> ('smile', 'L')``; None without a .L/.R suffix."""
    if len(shape) > 2 and shape[-2] == '.' and shape[-1] in 'LRlr':
        return shape[:-2], shape[-1].upper()
    return None


def stereo_pairs(shapes):
    """``{stem: {'L': left, 'R': right}}`` for the complete .L/.R pairs."""
    pairs = {}
    for shape in shapes:
        split = stereo_split(shape)
        if split is not None:
            pairs.setdefault(split[0], {})[split[1]] = shape
    return {stem: sides for stem, sides in pairs.items()
            if set(sides) == {'L', 'R'}}


def opposite_stereo_shape(selected, side, keys):
    """Name of the shape key paired with ``selected`` (a ``side`` half of a .L/.R pair), or None."""
    split = stereo_split(selected)
    if keys is None or split is None or split[1] != side:
        return None
    suffix = "R" if side == "L" else "L"
    if selected[-1].islower():
        suffix = suffix.lower()
    for letter in (suffix, suffix.swapcase()):
        key = keys.key_blocks.get(f"{split[0]}.{letter}")
        if key is not None and key != keys.reference_key and not key.mute:
            return key.name
    return None


# --- shape keys of rule nodes -----------------------------------------------------------------------------------------

def shape_keys(obj):
    """Shape-key datablock of a rule node's mesh object, if any."""
    if obj is None or obj.type != 'MESH':
        return None
    return obj.data.shape_keys


def shape_range(name, keys, shapes):
    """Union of the Blender slider ranges of ``shapes``; ``name`` is the node reported in the error."""
    blocks = [keys.key_blocks.get(shape) if keys else None for shape in shapes]
    if any(block is None for block in blocks):
        raise ValueError(f"{name}: 'Use shape key range' needs existing shape keys")
    return (float(min(block.slider_min for block in blocks)),
            float(max(block.slider_max for block in blocks)))


def _sequence_covered(rule):
    keys = shape_keys(rule.obj)
    basis = keys.reference_key.name if keys is not None else None
    return tuple(item.shape_name for item in rule.shapes if item.shape_name and item.shape_name != basis)


_COVERED = {
    'SourceIOFlexStereoRuleNode': lambda rule: (rule.left_shape, rule.right_shape),
    'SourceIOFlexSequenceRuleNode': _sequence_covered,
}


def covered_shapes(rule):
    """Shape keys a rule node drives."""
    return _COVERED.get(rule.bl_idname, lambda node: (node.shape_name,))(rule)


# --- arithmetic nodes -------------------------------------------------------------------------------------------------

_MATH = {
    'ADD': "({a} + {b})", 'SUBTRACT': "({a} - {b})", 'MULTIPLY': "({a} * {b})", 'DIVIDE': "({a} / {b})",
    'MIN': "min({a}, {b})", 'MAX': "max({a}, {b})",
}


def math_expression(operation, a, b):
    return _MATH[operation].format(a=a, b=b)


def clamp_expression(name, value, minimum, maximum):
    if minimum > maximum:
        raise ValueError(f"{name}: minimum must not exceed maximum")
    if minimum == maximum:
        return repr(float(minimum))
    return bounded(value, repr(float(minimum)), repr(float(maximum)))


def _affine(value, input_minimum, input_maximum, output_minimum, output_maximum):
    scale = (output_maximum - output_minimum) / (input_maximum - input_minimum)
    offset = output_minimum - input_minimum * scale
    if scale == 0.0:
        return repr(output_minimum)
    result = value if scale == 1.0 else f"({value} * {repr(scale)})"
    if offset:
        operator = '+' if offset > 0 else '-'
        result = f"({result} {operator} {repr(abs(offset))})"
    return result


def remap_expression(name, value, input_minimum, input_maximum, output_minimum, output_maximum,
                     clamp_input, clamp_output):
    input_minimum, input_maximum = float(input_minimum), float(input_maximum)
    output_minimum, output_maximum = float(output_minimum), float(output_maximum)
    if input_minimum >= input_maximum:
        raise ValueError(f"{name}: input minimum must be less than input maximum")
    if clamp_input:
        value = bounded(value, repr(input_minimum), repr(input_maximum))
    result = _affine(value, input_minimum, input_maximum, output_minimum, output_maximum)
    # Input clamping already bounds the affine output, even for a reversed output range.
    if clamp_output and not clamp_input and output_minimum != output_maximum:
        low, high = sorted((output_minimum, output_maximum))
        result = bounded(result, repr(low), repr(high))
    return result


def crossfade_expressions(name, value, minimum, maximum, interpolation):
    """``{"From": ..., "To": ...}``: complementary weights of a value moving from ``minimum`` to ``maximum``."""
    minimum, maximum = float(minimum), float(maximum)
    if minimum >= maximum:
        raise ValueError(f"{name}: input minimum must be less than input maximum")
    if minimum:
        operator = '-' if minimum > 0 else '+'
        value = f"({value} {operator} {repr(abs(minimum))})"
    scale = 1.0 / (maximum - minimum)
    if scale != 1.0:
        value = f"({value} * {repr(scale)})"
    position = bounded(value, "0.0", "1.0")
    if interpolation == 'SMOOTH':
        position = f"(({position} * {position}) * (3.0 - (2.0 * {position})))"
    return {"From": f"(1.0 - {position})", "To": position}


# --- sequence rule ----------------------------------------------------------------------------------------------------

def check_sequence_stops(name, keys, names):
    """Validate the shape key stops of a sequence rule node."""
    if len(names) < 2:
        raise ValueError(f"{name}: select at least two stops")
    for stop in names:
        if not stop or keys is None or stop not in keys.key_blocks:
            raise ValueError(f"{name}: select an existing shape key, got {stop!r}")
    shapes = [stop.casefold() for stop in names if stop != keys.reference_key.name]
    if not shapes or len(set(shapes)) != len(shapes):
        raise ValueError(f"{name}: select at least one non-Basis shape key; only Basis can repeat")


def check_sequence_controller(name, control):
    if control.stereo or (control.minimum, control.maximum) != (0.0, 1.0):
        raise ValueError(f"{name}: use one non-stereo controller with range 0 to 1")


def _sequence_poses(name, keys, names, cumulative, use_shape_range):
    """``(rule shape or None for Basis, source shape, delta scale)`` per pose along the controller."""
    poses = []
    for stop in names:
        key = keys.key_blocks[stop]
        if key == keys.reference_key:
            poses.append((None, "", 0))
            continue
        if key.mute:
            continue
        low, high = (key.slider_min, key.slider_max) if use_shape_range else (0.0, 1.0)
        if low < 0 and not cumulative:
            negative = f"{stop}.neg"
            if negative in keys.key_blocks:
                raise ValueError(f"{name}: generated range shape {negative!r} already exists")
            poses.append((negative, stop, low))
        if high > 0:
            poses.append((stop, stop if low < 0 or high != 1 else "", high))
    return poses


def _sequence_position(p, index, last, cumulative):
    """How far along pose ``index`` the controller expression ``p`` is, 0..1."""
    if cumulative:
        return bounded(f"{p}-{index}", "0", "1")
    if last == 0:
        return '1'
    if index == 0:
        return bounded(f"1-{p}", "0", "1")
    if index == last:
        return bounded(f"{p}-{index - 1}", "0", "1")
    return f"max(min({p}-{index - 1},{index + 1}-{p}),0)"


_SEQUENCE_BLENDS = {
    'LINEAR': lambda t: t,
    'CUMULATIVE': lambda t: t,
    'SMOOTH': lambda t: f"({t}*{t}*(3-2*{t}))",
    'THROUGH_BASIS': lambda t: f"max(2*({t})-1,0)",
}


def sequence_rules(name, object_name, keys, names, control_name, factor, interpolation, use_shape_range):
    """Flex rules of a validated sequence rule node (see ``check_sequence_stops``/``check_sequence_controller``)."""
    cumulative = interpolation == 'CUMULATIVE'
    poses = _sequence_poses(name, keys, names, cumulative, use_shape_range)
    last = len(poses) - 1
    p = flex_reference(control_name)
    steps = len(poses) if cumulative else last
    if steps > 1:
        p = f"({p}*{steps})"
    blend = _SEQUENCE_BLENDS[interpolation]
    rules = []
    for index, (shape, source, scale) in enumerate(poses):
        # Basis takes up time but contributes no flex.
        if shape is None:
            continue
        weight = scale_extra_range(blend(_sequence_position(p, index, last, cumulative)), scale, factor)
        rules.append(FlexRuleRecipe(object_name, shape, weight, source_shape=source, delta_scale=scale))
    return tuple(rules)
