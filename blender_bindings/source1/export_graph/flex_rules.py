"""Flex rule evaluation: ranges, stereo expansion, controller shapes and binding to the model."""
from __future__ import annotations

from dataclasses import replace

import bpy

from SourceIO.blender_bindings.source1.export_graph.flex_expressions import (
    bounded, identifier, scale_extra_range, stereo_pairs)
from SourceIO.blender_bindings.source1.model_export.geometry_capture import export_shape_keys
from SourceIO.blender_bindings.source1.model_export.prop_qc import (
    FLEX_REFERENCE, FlexControllerRecipe, FlexRuleRecipe, FlexRuleSetRecipe, GeometryRecipe, ModelEntryRecipe,
    StereoFlexRuleRecipe, corrective_parts, flex_reference, flex_references)


def _direct_controller(expression):
    """Controller name when ``expression`` is just one name, however parenthesised (a raw expression node), else None."""
    value = expression.strip()
    while value.startswith('(') and value.endswith(')'):
        value = value[1:-1].strip()
    match = FLEX_REFERENCE.fullmatch(value)
    return (match[1] or match[2]) if match else None


def apply_rule_ranges(controls, rules):
    """Set the range of controllers that directly drive rules.

    The range comes from the rules' shape-key slider ranges.
    """
    ranges = {}
    names = {control.name for control in controls}
    for rule in rules:
        if rule.weight_range is None:
            continue
        name = _direct_controller(rule.expression)
        if name not in names:
            raise ValueError(
                f"Flex rule {rule.object_name}:{rule.shape_name}: "
                f"'Use shape key range' needs a controller connected "
                f"directly, got expression {rule.expression!r}")
        low, high = ranges.get(name, rule.weight_range)
        ranges[name] = (min(low, rule.weight_range[0]),
                        max(high, rule.weight_range[1]))
    if not ranges:
        return tuple(controls)
    return tuple(
        replace(control, minimum=ranges[control.name][0],
                maximum=ranges[control.name][1])
        if control.name in ranges else control for control in controls)


def apply_range_scaling(rules):
    """Make shape-key ranges outside 0..1 work despite the engine's ramp.

    The engine maps each flex weight through its ramp (studiomdl targets 0,
    1, 10, 11): below 0 a flex does nothing and above 1 it stays at 1. For a
    rule using its shape key's range lo..hi the delta is therefore exported
    scaled by ``hi`` and driven by ``value / hi``, and a negative ``lo`` adds
    a generated ``shape.neg`` copy scaled by ``lo`` and driven by
    ``-value / -lo``. The sum reproduces the shape key at every controller
    value in lo..hi. Both parts are clamped to 0..1: the engine (HLMV, SFM)
    crashes on a negative flex weight, which the unclamped parts would
    produce on the other side of zero.
    """
    taken = {(rule.object_name, rule.shape_name) for rule in rules}
    result = []
    for rule in rules:
        if rule.weight_range is None or rule.weight_range == (0.0, 1.0):
            result.append(rule)
            continue
        low, high = rule.weight_range
        source = rule.source_shape or rule.shape_name
        expression = rule.expression
        if high > 0:
            # Once a shape is derived from, every rule on it is generated
            # from the source data. Clamped: a negative flex weight crashes
            # HLMV and SFM, and the other part covers the rest.
            positive = (expression if high == 1
                        else f'({expression}) / {high:.9g}')
            result.append(replace(
                rule, expression=scale_extra_range(bounded(positive, 0, 1), high, rule.range_factor),
                source_shape=source, delta_scale=rule.delta_scale * high))
        if low < 0:
            name = f'{rule.shape_name}.neg'
            if (rule.object_name, name) in taken:
                raise ValueError(
                    f'Negative range shape {rule.object_name}:{name} '
                    'collides with an existing rule')
            negative = f'-({expression}) / {-low:.9g}'
            result.append(replace(
                rule, shape_name=name,
                expression=scale_extra_range(bounded(negative, 0, 1), low, rule.range_factor),
                source_shape=source, delta_scale=rule.delta_scale * low))
    return tuple(result)


def _rule_references(rules):
    return flex_references(*(expression for rule in rules
                             for expression in (rule.expression, rule.range_factor)))


def _side_expression(expression, prefix, split):
    """``expression`` with every reference to a ``split`` controller replaced by its ``prefix`` half."""

    def replace_token(match):
        name = match[1] or match[2]
        return flex_reference(prefix + name) if name in split else match[0]

    return FLEX_REFERENCE.sub(replace_token, expression)


def _split_controls(controls, split):
    result = []
    for control in controls:
        if control.name not in split:
            result.append(control)
            continue
        halves = {'raw_names': (), 'wrinkle_scales': ()} if isinstance(control, FlexControllerRecipe) else {}
        # Right first: studiomdl pairs right_X followed by left_X.
        for prefix in ('right_', 'left_'):
            result.append(replace(control, name=prefix + control.name, stereo=False, **halves))
    return tuple(result)


def _expand_stereo_rule(rule, split, targets):
    """The rules ``rule`` becomes once the ``split`` controllers are halved."""
    if isinstance(rule, StereoFlexRuleRecipe):
        return [FlexRuleRecipe(
            rule.object_name, shape, _side_expression(rule.expression, prefix, split),
            rule.wrinkle_scale, rule.weight_range,
            range_factor=_side_expression(rule.range_factor, prefix, split))
            for shape, prefix in ((rule.left_shape, 'left_'), (rule.right_shape, 'right_'))]
    if not split.intersection(flex_references(rule.expression, rule.range_factor)):
        return [rule]
    halves = []
    for half, prefix in (('L', 'left_'), ('R', 'right_')):
        name = f'{rule.shape_name}.{half}'
        if (rule.object_name, name) in targets:
            raise ValueError(
                f'Stereo half {rule.object_name}:{name} collides '
                'with an existing shape rule')
        halves.append(replace(
            rule, shape_name=name,
            expression=_side_expression(rule.expression, prefix, split),
            source_shape=rule.source_shape or rule.shape_name, side=half,
            range_factor=_side_expression(rule.range_factor, prefix, split)))
    return halves


def expand_stereo_rules(controls, rules):
    """Turn stereo controllers into the form studiomdl's flex rules expect.

    In flex-rule mode studiomdl ignores the DMX ``stereo`` flag and per-vertex
    balance; instead adjacent ``right_X``/``left_X`` controllers become one
    stereo slider ``X`` (write.cpp). So every controller used by a stereo
    rule, or ticked Stereo, is split into ``right_X`` then ``left_X``:

    * a stereo rule drives its left key with ``left_X`` and its right key
      with ``right_X``;
    * a plain rule on one shape key that uses a split controller becomes two
      rules on generated halves ``shape.L``/``shape.R`` of that key (cut at
      export by the mesh's stereo balance, see dmx_stereo).
    """
    stereo_refs = flex_references(*(rule.expression for rule in rules
                                    if isinstance(rule, StereoFlexRuleRecipe)))
    refs = _rule_references(rules)
    names = {control.name for control in controls}
    split = {control.name for control in controls
             if control.name in stereo_refs or (control.stereo and control.name in refs)}
    if not split:
        return tuple(controls), tuple(rules)
    for name in split:
        for prefix in ('right_', 'left_'):
            if prefix + name in names:
                raise ValueError(
                    f'Stereo controller {name!r} collides with existing '
                    f'controller {prefix + name!r}')
    targets = {(rule.object_name, rule.shape_name) for rule in rules
               if isinstance(rule, FlexRuleRecipe)}
    result_rules = [expanded for rule in rules for expanded in _expand_stereo_rule(rule, split, targets)]
    return _split_controls(controls, split), tuple(result_rules)


def muted_shape(obj, name):
    keys = obj.data.shape_keys if obj is not None and obj.type == 'MESH' else None
    key = keys.key_blocks.get(name) if keys else None
    return key is not None and key != keys.reference_key and key.mute


def _split_muted(rule, obj):
    """``(kept, dropped)`` rules ``rule`` leaves behind once its muted shape keys are omitted."""
    if isinstance(rule, StereoFlexRuleRecipe):
        shapes = (rule.left_shape, rule.right_shape)
        active = tuple(shape for shape in shapes if not muted_shape(obj, shape))
        if active == shapes:
            return [rule], []
        return [FlexRuleRecipe(rule.object_name, shape, rule.expression, rule.wrinkle_scale, rule.weight_range,
                               range_factor=rule.range_factor) for shape in active], [rule]
    if muted_shape(obj, rule.source_shape or rule.shape_name):
        return [], [rule]
    return [rule], []


def omit_muted_rules(controls, rules):
    kept, dropped = [], []
    for rule in rules:
        rule_kept, rule_dropped = _split_muted(rule, bpy.data.objects.get(rule.object_name))
        kept += rule_kept
        dropped += rule_dropped
    if not dropped:
        return controls, rules
    active_refs = _rule_references(kept)
    dropped_refs = _rule_references(dropped)
    controls = tuple(control for control in controls
                     if control.name in active_refs or control.name not in dropped_refs)
    return controls, tuple(kept)


def derive_controller_shapes(controls, rules):
    """Give a flex controller the shape key of the single rule using it.

    A rule whose expression is exactly the controller name drives that shape
    from the slider. Only an unambiguous controller (exactly one directly
    driven shape) gets a raw name; any other controller (expressions, several
    shapes) stays expression-only, like a virtual controller. Every rule
    still evaluates through its own expression, so this only sets the
    slider's shape key and wrinkle scale.
    """
    result = []
    for control in controls:
        if isinstance(control, FlexControllerRecipe) and not control.raw_names:
            direct = {}
            for rule in rules:
                if _direct_controller(rule.expression) == control.name:
                    direct.setdefault(rule.shape_name, rule.wrinkle_scale)
            if len(direct) != 1:
                direct = {}
            control = replace(control, raw_names=tuple(direct),
                              wrinkle_scales=tuple(direct.values()))
        result.append(control)
    return tuple(result)


def flatten_rule_values(name, values):
    """Rule recipes of a collector's Rules inputs (single rules or tuples of them) as one list."""
    rules = []
    for value in values:
        if isinstance(value, tuple):
            if any(not isinstance(rule, FlexRuleRecipe) for rule in value):
                raise ValueError(f"{name}: Rules has the wrong recipe type")
            rules.extend(value)
        else:
            rules.append(value)
    return rules


def build_flex_rule_set(controls, rules):
    """Unbound flex rule set of a collector: the rule pipeline over its controllers and rules."""
    controls, rules = expand_stereo_rules(controls, rules)
    controls, rules = omit_muted_rules(controls, rules)
    controls = apply_rule_ranges(controls, rules)
    rules = apply_range_scaling(rules)
    controls = derive_controller_shapes(controls, rules)
    return FlexRuleSetRecipe(None, controls, rules)


def complete_flex_rules(entry):
    """Give every shape key without a rule the automatic behaviour.

    That is the behaviour it would have if no rules were authored: plain
    shapes get a controller named after the shape (``shape = shape``) and
    ``X.L``/``X.R`` pairs a ``right_X``/``left_X`` stereo slider. Existing
    controllers with the same name are reused. BST style correctives (``A_B``
    where ``A`` and ``B`` are shape keys of the mesh) are driven by the
    product of their parts' rule expressions instead of a slider of their own.
    """
    rule_set = entry.flex_rule_set
    if rule_set is None or entry.directive != 'MODEL':
        return entry
    controls = list(rule_set.controls)
    names = {control.name for control in controls}
    rules = list(rule_set.rules)
    # A shape split into stereo halves is covered by its half rules.
    covered = {(rule.object_name, rule.source_shape or rule.shape_name)
               for rule in rules}
    added = False

    def control(name):
        if name not in names:
            names.add(name)
            controls.append(FlexControllerRecipe(name, (), wrinkle_scales=()))

    def rule(obj, shape, expression):
        nonlocal added
        rules.append(FlexRuleRecipe(obj.name, shape, expression))
        covered.add((obj.name, shape))
        added = True

    for obj in geometry_objects(entry.geometry):
        if obj.type != 'MESH' or obj.data.shape_keys is None:
            continue
        shapes = [block.name for block in export_shape_keys(obj.data.shape_keys)]
        plain = [shape for shape in shapes if (obj.name, shape) not in covered]
        if not plain:
            continue
        paired = set()
        for stem, sides in stereo_pairs(plain).items():
            base = identifier(stem)
            # Right first: studiomdl pairs right_X followed by left_X.
            control('right_' + base)
            control('left_' + base)
            rule(obj, sides['L'], 'left_' + base)
            rule(obj, sides['R'], 'right_' + base)
            paired.update(sides.values())
        correctives = {shape: parts for shape, parts
                       in corrective_parts(shapes).items()
                       if shape in plain and shape not in paired}
        for shape in plain:
            if shape not in paired and shape not in correctives:
                control(identifier(shape))
                rule(obj, shape, identifier(shape))
        drivers = {item.shape_name: item.expression for item in rules
                   if item.object_name == obj.name and not item.source_shape}
        for shape, parts in sorted(correctives.items()):
            if all(part in drivers for part in parts):
                rule(obj, shape, ' * '.join(f'({drivers[part]})'
                                            for part in parts))
            else:
                # A part split into stereo halves: no single expression.
                control(identifier(shape))
                rule(obj, shape, identifier(shape))
    if not added:
        return entry
    controls = derive_controller_shapes(tuple(controls), tuple(rules))
    return replace(entry, flex_rule_set=replace(
        rule_set, controls=controls, rules=tuple(rules)))


def geometry_objects(geometry):
    source = geometry.source
    if isinstance(source, bpy.types.Collection):
        return tuple(source.all_objects)
    return (source,)


def _shared_controls(entry, shared, rules, owners):
    """The shared sets' controllers that ``rules`` reference, keeping only the shapes in ``owners``."""
    refs = flex_references(*(rule.expression for rule in rules))
    controls = {}
    for rule_set in shared:
        for control in rule_set.controls:
            if control.name not in refs:
                continue
            if isinstance(control, FlexControllerRecipe):
                keep = [(raw, scale) for raw, scale
                        in zip(control.raw_names, control.wrinkle_scales)
                        if raw in owners]
                control = replace(
                    control, raw_names=tuple(raw for raw, _ in keep),
                    wrinkle_scales=tuple(scale for _, scale in keep))
            if controls.setdefault(control.name, control) != control:
                raise ValueError(
                    f"{entry.name}: shared flex controller "
                    f"{control.name!r} is defined differently")
    return tuple(controls.values())


def bind_flex_rules(models, shared, bodygroups=()):
    """Bind unbound/shared flex rule sets to model entries.

    Sets are matched by the mesh objects their rules target. ``shared`` are
    the sets wired to the model output. A set linked straight to an entry
    without Geometry is bound to that entry as is. Each other entry that owns
    a targeted mesh gets the matching rules plus the controllers they need.
    Bodygroup geometries that no entry uses get a flex-only entry, so their
    DMX carries the flex data too. A rule that matches nothing is an error.
    Returns ``(models, flex_entries)``.
    """
    matched = set()

    def bind(entry):
        own = entry.flex_rule_set
        if own is not None and own.geometry is None:
            entry = replace(entry, flex_rule_set=replace(
                own, geometry=entry.geometry))
        if not shared or entry.directive != 'MODEL':
            return entry
        meshes = [obj for obj in geometry_objects(entry.geometry)
                  if obj.type == 'MESH']
        names = {obj.name for obj in meshes}
        rules = tuple(rule for rule_set in shared for rule in rule_set.rules
                      if rule.object_name in names)
        if not rules:
            return entry
        if (entry.flex_rule_set is not None or entry.flex_controllers
                or entry.flex_controller_source):
            raise ValueError(f"{entry.name}: has its own flex setup and also "
                             "receives shared flex rules")
        matched.update((rule.object_name, rule.shape_name) for rule in rules)
        owners = set().union(*map(mesh_shapes, meshes))
        owners.update(rule.shape_name for rule in rules if rule.source_shape)
        return replace(entry, flex_rule_set=FlexRuleSetRecipe(
            entry.geometry, _shared_controls(entry, shared, rules, owners), rules))

    result = tuple(complete_flex_rules(bind(entry)) for entry in models)
    used = {entry.geometry.key for entry in result}
    flex_entries = []
    for bodygroup in bodygroups:
        for choice in bodygroup.entries:
            if not isinstance(choice, GeometryRecipe) or choice.key in used:
                continue
            used.add(choice.key)
            entry = complete_flex_rules(
                bind(ModelEntryRecipe(choice.key, choice)))
            if entry.flex_rule_set is not None:
                flex_entries.append(entry)
    unmatched = sorted((rule.object_name, rule.shape_name)
                       for rule_set in shared for rule in rule_set.rules
                       if (rule.object_name, rule.shape_name) not in matched)
    if unmatched:
        raise ValueError(
            'Shared flex rules match no $model entry or bodygroup mesh: ' +
            ', '.join(f'{obj}:{shape}' for obj, shape in unmatched))
    return result, tuple(flex_entries)


def mesh_shapes(obj):
    keys = obj.data.shape_keys
    return {block.name for block in keys.key_blocks[1:]} if keys else set()
