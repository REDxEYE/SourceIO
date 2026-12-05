"""Rebuild compiled Source 1 flex rules as an editable export-graph collector.

The compiled RPN is decoded with the engine's own semantics (studio.cpp
``RunFlexRules``) into an expression tree, then emitted with the existing flex
nodes. Rules the graph cannot express faithfully are reported in ``warnings``
and left out; nothing is guessed.
"""
from __future__ import annotations

import math
from collections import defaultdict

import bpy

import numpy as np

from SourceIO.blender_bindings.source1.model_export.prop_qc import flex_reference
from SourceIO.library.models.mdl.structs.flex import FlexOpType as Op
from .flex_graph import _identifier, _stereo_split
from .model_tree_nodes import paused_updates

_ZERO, _ONE = ('c', 0.0), ('c', 1.0)
_BINARY = {Op.ADD: 'add', Op.SUB: 'sub', Op.MUL: 'mul', Op.DIV: 'div', Op.MAX: 'max', Op.MIN: 'min'}
_MATH = {'add': 'ADD', 'sub': 'SUBTRACT', 'mul': 'MULTIPLY', 'div': 'DIVIDE', 'min': 'MIN', 'max': 'MAX'}


def _f32(value):
    """Shortest decimal of a float32 constant: compiled constants are float32."""
    value = float(np.float32(value))
    if not math.isfinite(value):
        raise ValueError('non-finite constant')
    return float(str(np.float32(value)))


# --- decoding -------------------------------------------------------------------------------------------------------

def _index(tree, count, what):
    """Controller index pushed as a constant (NWAY/eyelid ops take indices from the stack)."""
    if tree[0] != 'c' or tree[1] != int(tree[1]) or not 0 <= tree[1] < count:
        raise ValueError(f'{what} is not a valid controller index')
    return int(tree[1])


def _remap(ranges, index, low, high):
    """Engine RemapValClamped(controller, its min, its max, low, high)."""
    if not _valid_controller(ranges, index):
        raise ValueError(f'controller {index} is missing or has an invalid range')
    minimum, maximum = ranges[index]
    return 'remap', ('ctrl', index), minimum, maximum, low, high


def _valid_controller(ranges, index):
    return (0 <= index < len(ranges) and all(map(math.isfinite, ranges[index]))
            and ranges[index][0] < ranges[index][1])


def _check_expression_size(tree):
    # FETCH2 can duplicate an earlier tree exponentially when flattened for the exporter.
    pending, size = [(tree, 0)], 0
    while pending:
        item, depth = pending.pop()
        size += 1
        if size > 2048 or depth > 96:
            raise ValueError('expression is too large to expand safely')
        pending.extend((child, depth + 1) for child in item[1:] if isinstance(child, tuple))

def decode_rule(ops, flexes, ranges, used, flex_count):
    """Expression tree of one compiled rule.

    ``flexes`` maps an earlier-assigned flex index to its tree (an unassigned one is 0, as in the engine),
    ``ranges`` lists each controller's (min, max), ``used`` collects the flex indices fetched. Raises
    ValueError for anything malformed or not expressible.
    """
    stack = []
    count = len(ranges)

    def pop(n=1):
        if len(stack) < n:
            raise ValueError('stack underflow')
        items = stack[-n:]
        del stack[-n:]
        return items

    def controller(index):
        if not _valid_controller(ranges, index):
            raise ValueError(f'controller {index} is missing or has an empty range')
        return 'ctrl', index

    for op in ops:
        kind, value = op.op, op.value
        if kind == Op.CONST:
            stack.append(('c', _f32(value)))
        elif kind == Op.FETCH1:
            stack.append(controller(value))
        elif kind == Op.FETCH2:
            used.add(value)
            if not 0 <= value < flex_count:
                raise ValueError('fetch targets a missing flex')
            if value in flexes and flexes[value] is None:
                raise ValueError('depends on a rule that could not be rebuilt')
            stack.append(flexes.get(value, _ZERO))
        elif kind in _BINARY:
            a, b = pop(2)
            stack.append((_BINARY[kind], a, b))
        elif kind == Op.NEG:
            stack.append(('neg', *pop()))
        elif kind == Op.COMBO:
            if value < 1:
                raise ValueError('combo of no values')
            tree, *rest = pop(value)
            for item in rest:
                tree = ('mul', tree, item)
            stack.append(tree)
        elif kind == Op.DOMINATE:
            if value < 1:
                raise ValueError('dominate without dominators')
            tree, product, *rest = pop(value + 1)
            for item in rest:
                product = ('mul', product, item)
            stack.append(('mul', tree, ('sub', _ONE, product)))
        elif kind == Op.TWO_WAY_0:
            controller(value)
            stack.append(('remap', ('ctrl', value), -1.0, 0.0, 1.0, 0.0))
        elif kind == Op.TWO_WAY_1:
            stack.append(('clamp', controller(value), 0.0, 1.0))
        elif kind == Op.NWAY:
            *ramp, source = pop(5)
            source = _index(source, count, 'nway multi control')
            if any(item[0] != 'c' for item in ramp):
                raise ValueError('nway ramp points must be constants')
            x, y, z, w = (item[1] for item in ramp)
            if not x < y <= z < w:
                raise ValueError('nway ramp is degenerate')
            controller(source), controller(value)
            stack.append(('mul', ('min', ('remap', ('ctrl', source), x, y, 0.0, 1.0),
                                  ('remap', ('ctrl', source), z, w, 1.0, 0.0)), ('ctrl', value)))
        elif kind in (Op.DME_LOWER_EYELID, Op.DME_UPPER_EYELID):
            up_down, _, close = pop(3)
            close = _index(close, count, 'eyelid close control')
            close_v = _remap(ranges, value, 0.0, 1.0)
            close = _remap(ranges, close, 0.0, 1.0)
            up_down = _ZERO if up_down == ('c', -1.0) else _remap(
                ranges, _index(up_down, count, 'eyelid gaze control'), -1.0, 1.0)
            if kind == Op.DME_LOWER_EYELID:
                weight = ('mul', ('sub', _ONE, ('max', up_down, _ZERO)), ('sub', _ONE, close_v))
            else:
                weight = ('mul', ('add', _ONE, ('min', up_down, _ZERO)), close_v)
            stack.append(('mul', weight, close))
        else:
            raise ValueError(f'opcode {kind.name} has no engine behaviour to rebuild')
    if len(stack) != 1:
        raise ValueError(f'rule leaves {len(stack)} values on the stack')
    return stack[0]


# --- pattern recognition --------------------------------------------------------------------------------------------

def _clamp(tree):
    """min(max(x, lo), hi) / max(min(x, hi), lo) with constant bounds, lo < hi."""
    kind, a, b = tree
    inner = 'max' if kind == 'min' else 'min'
    for x, outer in ((a, b), (b, a)):
        if outer[0] == 'c' and x[0] == inner:
            for y, bound in ((x[1], x[2]), (x[2], x[1])):
                if bound[0] == 'c':
                    low, high = (bound[1], outer[1]) if kind == 'min' else (outer[1], bound[1])
                    if low < high:
                        return 'clamp', y, low, high
    return None


def _ramp(clamp):
    """(x, minimum, maximum) when ``clamp(x, 0, 1)`` is exactly a Flex crossfade position, else None."""
    if clamp[0] != 'clamp' or clamp[2:] != (0.0, 1.0):
        return None
    value = clamp[1]
    scale, minimum = 1.0, 0.0
    if value[0] == 'mul' and value[2][0] == 'c' and value[2][1] != 1.0:
        scale, value = value[2][1], value[1]
    if value[0] in ('add', 'sub') and value[2][0] == 'c' and value[2][1] > 0:
        minimum = value[2][1] if value[0] == 'sub' else -value[2][1]
        value = value[1]
    if scale <= 0:
        return None
    maximum = minimum + 1.0 / scale
    if not math.isfinite(maximum) or abs(maximum) > np.finfo(np.float32).max:
        return None
    span = float(np.float32(maximum)) - float(np.float32(minimum))
    if not span:
        return None
    shown = 1.0 / span
    if abs(shown - scale) > 1e-6 * scale:
        return None
    return value, minimum, maximum


def _affine_remap(tree):
    """Recognize the affine transform of an input clamp emitted by Flex remap."""
    offset, factor = 0.0, 1.0
    value = tree
    if value[0] in ('add', 'sub') and value[2][0] == 'c':
        offset = value[2][1] if value[0] == 'add' else -value[2][1]
        value = value[1]
    if value[0] == 'mul' and value[2][0] == 'c':
        factor, value = value[2][1], value[1]
    if value is tree or not factor:
        return None
    if value[0] == 'ramp':
        child, lo, hi = value[1:]
        factor, offset = factor / (hi - lo), offset - lo * factor / (hi - lo)
    elif value[0] == 'clamp':
        child, lo, hi = value[1:]
    else:
        return None
    a, b = lo * factor + offset, hi * factor + offset
    if max(abs(a), abs(b)) > np.finfo(np.float32).max:
        return None
    a, b = _f32(a), _f32(b)
    fitted = (b - a) / (hi - lo)
    if not (math.isclose(fitted, factor, rel_tol=1e-6) and
            math.isclose(a - lo * fitted, offset, rel_tol=1e-6, abs_tol=1e-7)):
        return None
    return 'remap', value, lo, hi, a, b


def _pattern(tree):
    kind = tree[0]
    if kind in ('min', 'max'):
        tree = _clamp(tree) or tree
        kind = tree[0]
    if kind == 'clamp':
        ramp = _ramp(tree)
        if ramp:
            return 'ramp', *ramp
    elif kind == 'sub' and tree[1] == _ONE:
        child = tree[2]
        ramp = child[1:] if child[0] == 'ramp' else None
        if ramp:
            return 'xfade', *ramp, 'LINEAR', 'from'
        if child[0] == 'xfade' and child[5] == 'to':
            return (*child[:5], 'from')
        return 'inv', child
    elif kind == 'mul':
        a, b = tree[1:]
        if (a[0] == 'mul' and a[1] == a[2] and b[0] == 'sub' and b[1] == ('c', 3.0)
                and b[2][0] == 'mul' and b[2][1] == ('c', 2.0) and b[2][2] == a[1]):
            ramp = a[1][1:] if a[1][0] == 'ramp' else None
            if ramp:
                return 'xfade', *ramp, 'SMOOTH', 'to'
    if kind in ('add', 'sub', 'mul'):
        return _affine_remap(tree) or tree
    return tree


def simplify(tree, memo=None):
    """Bottom-up recognition of clamp, inverse and crossfade forms."""
    memo = {} if memo is None else memo
    if tree not in memo:
        kind = tree[0]
        if kind in ('c', 'ctrl'):
            result = tree
        elif kind in ('remap', 'clamp', 'neg', 'ramp'):
            result = _pattern((kind, simplify(tree[1], memo), *tree[2:]))
        else:
            result = _pattern((kind, simplify(tree[1], memo), simplify(tree[2], memo)))
        memo[tree] = result
    return memo[tree]


def _factors(tree):
    """Operands of a left-nested product of at least two non-constant factors, else None."""
    items = []
    while tree[0] == 'mul':
        items.append(tree[2])
        tree = tree[1]
    items.append(tree)
    items.reverse()
    return items if len(items) > 1 and all(item[0] != 'c' for item in items) else None


def _sequence_stop(tree):
    """(kind, position, stop) of a Flex sequence weight ``t*t*(3-2*t)``; position is the controller expression."""
    if tree[0] != 'mul' or tree[1][0] != 'mul' or tree[1][1] != tree[1][2]:
        return None
    t = tree[1][1]
    if tree[2] != ('sub', ('c', 3.0), ('mul', ('c', 2.0), t)):
        return None

    def stop(position):
        if position[0] == 'ctrl':
            return position[1], 1
        if position[0] == 'mul' and position[1][0] == 'ctrl' and position[2][0] == 'c':
            last = position[2][1]
            if last == int(last) and last >= 2:
                return position[1][1], int(last)
        return None

    if t[0] == 'min' and t[2] == _ONE and t[1][0] == 'max' and t[1][2] == _ZERO and t[1][1][0] == 'sub':
        _, a, b = t[1][1]
        if a == _ONE:                                  # first stop: 1 - p
            found = stop(b)
            return found and (*found, 0)
        if b[0] == 'c':                                # last stop: p - (last - 1)
            found = stop(a)
            return found and b[1] == found[1] - 1 and (*found, found[1])
    if t[0] == 'max' and t[2] == _ZERO and t[1][0] == 'min':
        low, high = t[1][1:]
        if low[0] == 'sub' and high[0] == 'sub' and low[2][0] == 'c' and high[1][0] == 'c' and low[1] == high[2]:
            found = stop(low[1])
            number = low[2][1] + 1
            if found and high[1][1] == number + 1 and number == int(number) and 1 <= number < found[1]:
                return (*found, int(number))
    return None


# --- node emission --------------------------------------------------------------------------------------------------

class _Emitter:
    def __init__(self, tree, controllers):
        self.tree, self.controllers = tree, controllers
        self.memo, self.xfades, self.linear_fades = {}, {}, set()

    def new(self, idname, **props):
        node = self.tree.nodes.new(idname)
        for name, value in props.items():
            setattr(node, name, value)
        return node

    def link(self, source, node, name):
        self.tree.links.new(source, node.inputs[name])

    def emit(self, tree):
        """Socket of the node computing ``tree``."""
        if tree in self.memo:
            return self.memo[tree]
        kind = tree[0]
        if kind == 'ctrl':
            result = self.controllers[tree[1]].outputs['Value']
        elif kind == 'c':
            result = self.new('SourceIOFlexConstantNode', value=tree[1]).outputs['Value']
        elif kind == 'ramp':
            source, low, high = tree[1:]
            if tree[1:] in self.linear_fades:
                return self.emit(('xfade', source, low, high, 'LINEAR', 'to'))
            operation = ('clamp', source, low, high) if (low, high) == (0, 1) else (
                'remap', source, low, high, 0.0, 1.0)
            result = self.emit(operation)
        elif kind == 'xfade':
            source, minimum, maximum, mode, side = tree[1:]
            key = tree[1:5]
            if key not in self.xfades:
                child = self.emit(source)
                node = self.new('SourceIOFlexCrossfadeNode', minimum=minimum, maximum=maximum,
                                interpolation=mode)
                self.link(child, node, 'Value')
                self.xfades[key] = node
            result = self.xfades[key].outputs['To' if side == 'to' else 'From']
        else:
            result = self._operation(tree)
        self.memo[tree] = result
        return result

    def _operation(self, tree):
        kind = tree[0]
        if kind == 'inv':
            child = self.emit(tree[1])
            node = self.new('SourceIOFlexInvertNode')
            self.link(child, node, 'Value')
        elif kind == 'neg':
            zero, child = self.emit(_ZERO), self.emit(tree[1])
            node = self.new('SourceIOFlexMathNode', operation='SUBTRACT')
            self.link(zero, node, 'A')
            self.link(child, node, 'B')
        elif kind == 'clamp':
            child = self.emit(tree[1])
            node = self.new('SourceIOFlexClampNode', minimum=tree[2], maximum=tree[3])
            self.link(child, node, 'Value')
        elif kind == 'remap':
            child = self.emit(tree[1])
            node = self.new('SourceIOFlexRemapNode', input_minimum=tree[2], input_maximum=tree[3],
                            output_minimum=tree[4], output_maximum=tree[5], clamp_input=True)
            self.link(child, node, 'Value')
        else:
            a, b = self.emit(tree[1]), self.emit(tree[2])
            node = self.new('SourceIOFlexMathNode', operation=_MATH[kind])
            self.link(a, node, 'A')
            self.link(b, node, 'B')
        return node.outputs['Value']


def _sequences(targets, controllers):
    """Group targets that form complete Flex sequences; returns (sequences, rest)."""
    groups = {}
    for target in targets:
        stop = _sequence_stop(target[2])
        if stop and stop[0] is not None:
            groups.setdefault((target[0], stop[0], stop[1]), []).append((stop[2], target))
    sequences, taken = [], set()
    for (obj, index, last), items in groups.items():
        stops = dict(items)
        keys = obj.data.shape_keys
        first = 0 if 0 in stops else 1
        if (len(stops) != len(items) or len(stops) != last + 1 - first or max(stops) != last
                or min(stops) != first or controllers[index] != (0.0, 1.0)):
            continue
        names = ([keys.reference_key.name] if first else []) + [stops[i][1] for i in range(first, last + 1)]
        if (len({name.casefold() for name in names}) != len(names) or any(
                name not in keys.key_blocks or (keys.key_blocks[name].mute and name != keys.reference_key.name)
                for name in names) or (first == 0 and stops[0][1] == keys.reference_key.name)):
            continue
        sequences.append((obj, index, names))
        taken.update(id(stops[i]) for i in stops)
    return sequences, [target for target in targets if id(target) not in taken]


def _stereo_targets(mdl, ruled):
    names = mdl.flex_names
    partners = {}
    for part in mdl.body_parts:
        for model in part.models:
            for mesh in model.meshes:
                for flex in mesh.flexes:
                    if flex.partner_index and 0 < flex.partner_index < len(names):
                        if not 0 <= flex.flex_desc_index < len(names):
                            continue
                        left, right = names[flex.flex_desc_index], names[flex.partner_index]
                        # Legacy flexpair writes R first; DMX may write L first.
                        if ((left.lower().endswith('r') and right.casefold() == left[:-1].casefold() + 'l')
                                or (left.lower().startswith('right_') and right.casefold() == 'left_' + left[6:].casefold())):
                            left, right = right, left
                        partners[left] = right
    used, pairs = set(), []
    for (obj, left), value in ruled.items():
        right = partners.get(left)
        if right is None:
            side = _stereo_split(left)
            if side is not None and side[1] == 'L':
                right = next((name for name in (side[0] + '.R', side[0] + '.r') if (obj, name) in ruled), None)
        if not right or left == right or (obj, right) not in ruled or (obj, left) in used or (obj, right) in used:
            continue
        used.update(((obj, left), (obj, right)))
        pairs.append((obj, left, right, value, ruled[obj, right]))
    return pairs, [(obj, name, value) for (obj, name), value in ruled.items() if (obj, name) not in used]


def _controller_refs(expr):
    if expr[0] == 'ctrl':
        yield expr[1]
    else:
        for child in expr[1:]:
            if isinstance(child, tuple):
                yield from _controller_refs(child)


def _match_stereo(left, right, available, matched):
    if left[0] != right[0] or len(left) != len(right):
        return False
    if left[0] == 'ctrl':
        if right[1] not in available or left[1] != right[1] + 1:
            return False
        matched.add(right[1])
        return True
    return all(_match_stereo(a, b, available, matched) if isinstance(a, tuple) and isinstance(b, tuple)
               else a == b for a, b in zip(left[1:], right[1:]))


def _controller_base(name):
    try:
        flex_reference(name)
    except ValueError:
        return _identifier(name)
    return name


def _shared_stereo_controllers(mdl, ranges, ruled, pairs):
    names = [control.name for control in mdl.flex_controllers]
    taken = {_controller_base(name).casefold() for name in names}
    available = {i: name[6:] for i, name in enumerate(names[:-1])
                 if name.startswith('right_') and names[i + 1] == f'left_{name[6:]}'
                 and name[6:] and _controller_base(name[6:]) == name[6:]
                 and name[6:].casefold() not in taken and ranges[i] == ranges[i + 1]}
    uses = defaultdict(set)
    for key, expr in ruled.items():
        for index in _controller_refs(expr):
            uses[index].add(key)
    shared, controllers = set(), {}
    for obj, left, right, lval, rval in pairs:
        matched = set()
        if (_match_stereo(lval, rval, available, matched) and matched
                and all(uses[i] == {(obj, right)} and uses[i + 1] == {(obj, left)} for i in matched)):
            shared.add((obj, left))
            controllers.update((i, available[i]) for i in matched)
    return shared, controllers


def add_flex_rules(tree, mdl, objects, warnings):
    """Create one shared collector for the imported meshes, preserving compiled flex dependencies."""
    objects = tuple(obj for obj in objects if obj.type == 'MESH' and obj.data.shape_keys)
    if not objects:
        return None
    names = mdl.flex_names
    shape_objects = defaultdict(list)
    for obj in objects:
        for key in obj.data.shape_keys.key_blocks[1:]:
            shape_objects[key.name].append(obj)
    ranges = [(float(item.min), float(item.max)) for item in mdl.flex_controllers]
    flexes, used, final = {}, set(), {}
    for rule in mdl.flex_rules:
        label = names[rule.flex_index] if 0 <= rule.flex_index < len(names) else f'#{rule.flex_index}'
        try:
            if not 0 <= rule.flex_index < len(names):
                raise ValueError('rule targets a missing flex')
            rule_tree = decode_rule(rule.flex_ops, flexes, ranges, used, len(names))
            _check_expression_size(rule_tree)
            flexes[rule.flex_index] = final[rule.flex_index] = rule_tree
        except ValueError as exc:
            flexes[rule.flex_index] = None
            final.pop(rule.flex_index, None)
            warnings.append(f'flex rule {label} not rebuilt: {exc}')
    ruled = {}
    for index, rule_tree in final.items():
        name = names[index]
        targets = shape_objects.get(name, ())
        if not targets and index not in used:
            warnings.append(f'flex rule {name} not rebuilt: no shape key of that name on the imported mesh')
        for item in targets:
            if (item, name) in ruled:
                warnings.append(f'flex {name} has several descriptors; the last rule wins')
            ruled[item, name] = rule_tree
    for name in set(names).intersection(shape_objects):
        if any((obj, name) not in ruled for obj in shape_objects[name]):
            warnings.append(f'shape key {name} has no flex rule; export will give it an automatic controller')
    if not ruled:
        return None

    group = tree.nodes.new('SourceIOFlexGroupNode')
    inner = group.node_tree
    try:
        with paused_updates(inner):
            collector = next(node for node in inner.nodes if node.bl_idname == 'SourceIOFlexRulesNode')
            _populate_rules(inner, collector, mdl, ranges, ruled, warnings)
    except Exception:
        tree.nodes.remove(group)
        bpy.data.node_groups.remove(inner)
        raise
    return group


def _populate_rules(tree, collector, mdl, ranges, ruled, warnings):
    group_id = collector.group_id
    pairs, targets = _stereo_targets(mdl, ruled)
    shared, stereo = _shared_stereo_controllers(mdl, ranges, ruled, pairs)
    controllers, taken = {}, set()
    emitter = _Emitter(tree, controllers)
    for index, item in enumerate(mdl.flex_controllers):
        if index - 1 in stereo:
            continue
        if not _valid_controller(ranges, index):
            warnings.append(f'flex controller {item.name} has an invalid range and was not rebuilt')
            continue
        base = stereo.get(index) or _controller_base(item.name) or f'controller_{index}'
        name, suffix = base, 1
        while name.casefold() in taken:
            name, suffix = f'{base}_{suffix}', suffix + 1
        taken.add(name.casefold())
        node = emitter.new('SourceIOFlexControllerNode', control_name=name, group_id=group_id,
                           minimum=ranges[index][0], maximum=ranges[index][1], stereo=index in stereo)
        if index not in stereo and name != item.name:
            warnings.append(f'flex controller {item.name!r} was renamed {name!r}')
        controllers[index] = node
    # Multi-input sockets list the newest link first: link in reverse to keep the compiled order.
    for node in reversed(list(controllers.values())):
        tree.links.new(node.outputs['Controller'], collector.inputs['Controllers'])

    sequences, targets = _sequences(targets, ranges)
    rule_nodes = []
    for item, index, shapes in sequences:
        node = emitter.new('SourceIOFlexSequenceRuleNode', obj=item, group_id=group_id)
        node.shapes.clear()
        for shape in shapes:
            node.shapes.add().shape_name = shape
        tree.links.new(controllers[index].outputs['Value'], node.inputs['Value'])
        rule_nodes.append(node)
    memo = {}
    trees = {rule_tree: simplify(rule_tree, memo) for _, _, rule_tree in targets}
    emitter.linear_fades = {tree[1:4] for tree in trees.values() if tree[0] == 'xfade' and tree[4:] == ('LINEAR', 'from')}
    for obj, left, right, lval, rval in pairs:
        node = emitter.new('SourceIOFlexStereoRuleNode', obj=obj, left_shape=left, right_shape=right,
                           group_id=group_id)
        if (obj, left) in shared:
            emitter.link(emitter.emit(simplify(rval, memo)), node, 'Value')
        else:
            node.inputs.new('SourceIOFlexValueSocket', 'Right Value')
            emitter.link(emitter.emit(simplify(lval, memo)), node, 'Value')
            emitter.link(emitter.emit(simplify(rval, memo)), node, 'Right Value')
        rule_nodes.append(node)
    for item, name, rule_tree in targets:
        factors = _factors(rule_tree) if trees[rule_tree][0] == 'mul' else None
        if factors:
            node = emitter.new('SourceIOFlexCorrectiveRuleNode', obj=item, shape_name=name, group_id=group_id)
            for factor in reversed(factors):  # newest link first
                tree.links.new(emitter.emit(simplify(factor, memo)), node.inputs['Drivers'])
        else:
            source = emitter.emit(trees[rule_tree])
            node = emitter.new('SourceIOFlexShapeRuleNode', obj=item, shape_name=name, group_id=group_id)
            tree.links.new(source, node.inputs['Value'])
        rule_nodes.append(node)
    for node in reversed(rule_nodes):
        tree.links.new(node.outputs['Rule'], collector.inputs['Rules'])
