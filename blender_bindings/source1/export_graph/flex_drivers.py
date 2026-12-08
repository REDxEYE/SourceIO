"""Blender drivers that preview a flex rule set on the shape keys it targets.

The drivers use the flex controller UI from model import (``Object.flex_controllers`` and the Flex Controllers
panel): every controller of the rule set becomes a custom property on one slider object's mesh data with a slider
in that panel, and every rule drives its shape key with its expression over those properties. Stereo controller
pairs (``right_X`` / ``left_X``) become one split slider with L/R balance.

Approximation: a rule on a generated stereo half (``shape.L`` / ``shape.R``, cut at export by the mesh's balance)
drives the whole source shape key with the average of its two halves, since Blender can't split a key by side.

What was created is recorded on the Flex rules node, so disabling removes exactly those drivers, properties and
sliders.
"""

import json

import bpy

from SourceIO.blender_bindings.source1.model_export.prop_qc import FLEX_REFERENCE, FlexRuleSetRecipe


# Blender stores driver expressions in a 256 byte buffer
_MAX_EXPRESSION = 255


_STATE_VERSION = 1


# Slider object type -> driver target ID type of its data, which holds the controller properties
_HOST_ID_TYPES = {'MESH': 'MESH', 'ARMATURE': 'ARMATURE'}


def driver_variables(expression, controls):
    """(expression with controllers replaced by short variable names, {variable: controller})."""
    variables = {}

    def replace(match):
        name = match[1] or match[2]
        return variables.setdefault(name, f'c{len(variables)}') if name in controls else match[0]

    return FLEX_REFERENCE.sub(replace, expression), {alias: name for name, alias in variables.items()}


def shape_targets(rules):
    """{(object, shape key): expression} for the shape keys that exist in Blender.

    Generated halves of one source key (range parts, stereo sides) are summed, each by its own delta scale; stereo
    sides are averaged, since the key covers the whole mesh.
    """
    halves = {}
    targets = {}
    for rule in rules:
        if rule.source_shape:
            halves.setdefault((rule.object_name, rule.source_shape), []).append(rule)
        else:
            targets[(rule.object_name, rule.shape_name)] = rule.expression
    for key, parts in halves.items():
        sides = len({part.side for part in parts})
        expression = " + ".join(f"({part.expression}) * {part.delta_scale / sides!r}" for part in parts)
        targets.setdefault(key, expression)
    return targets


def _slider_pairs(controls):
    """Slider layout: ("plain", control) or ("stereo", stem, right control, left control), in controller order."""
    by_name = {control.name: control for control in controls}
    layout = []
    seen = set()
    for control in controls:
        if control.name in seen:
            continue
        stem = control.name[len("right_"):] if control.name.startswith("right_") else None
        left = by_name.get(f"left_{stem}") if stem else None
        if left is not None:
            layout.append(("stereo", stem, control, left))
            seen.update((control.name, left.name))
        else:
            layout.append(("plain", control))
            seen.add(control.name)
    return layout


def _set_property(data, name, control):
    data[name] = 0.0 if control.minimum <= 0.0 <= control.maximum else control.minimum
    data.id_properties_ui(name).update(min=control.minimum, max=control.maximum, soft_min=control.minimum,
                                       soft_max=control.maximum, default=data[name])


def _target_objects(targets):
    """{object name: mesh object} of the shape keys in ``targets``; raises when one can't be driven."""
    objects = {}
    for object_name, shape in targets:
        obj = bpy.data.objects.get(object_name)
        if obj is None or obj.type != 'MESH':
            raise ValueError(f"Flex rules target {object_name!r}, which is not a mesh object")
        keys = obj.data.shape_keys
        if keys is None or keys.key_blocks.get(shape) is None:
            raise ValueError(f"{object_name!r} has no shape key {shape!r}")
        if keys.library is not None or obj.data.library is not None:
            raise ValueError(f"{object_name!r} is linked from a library; make it local first")
        objects[object_name] = obj
    return objects


def _slider_host(slider_object, targets, objects):
    """Object that gets the controller properties and sliders."""
    counts = {}
    for object_name, _ in targets:
        counts[object_name] = counts.get(object_name, 0) + 1
    host = slider_object or (objects[max(counts, key=counts.get)] if counts else None)
    if host is None:
        raise ValueError("The flex rules target no shape keys")
    if host.type not in _HOST_ID_TYPES:
        raise ValueError(f"Slider object {host.name!r} must be a mesh or armature object")
    return host


def _prepare_drivers(targets, objects, controls):
    """(mesh object, shape key, driver expression, {variable: controller}) per target."""
    prepared = []
    for (object_name, shape), expression in targets.items():
        text, variables = driver_variables(expression, controls)
        if len(text.encode()) > _MAX_EXPRESSION:
            raise ValueError(f"The driver expression of {object_name}:{shape} is {len(text.encode())} characters; "
                             f"Blender allows {_MAX_EXPRESSION}")
        prepared.append((objects[object_name], shape, text, variables))
    return prepared


def _add_stereo_slider(host, stem, right, left):
    slider = host.flex_controllers.add()
    for control in (right, left):
        _set_property(host.data, control.name, control)
    slider.name = stem
    slider.display_name = stem
    slider.split = True
    slider.R, slider.L = right.name, left.name
    slider.minimum, slider.maximum = right.minimum, right.maximum
    slider.realvalue = False
    return [right.name, left.name]


def _add_plain_slider(host, control):
    slider = host.flex_controllers.add()
    _set_property(host.data, control.name, control)
    slider.name = control.name
    slider.display_name = control.name
    slider.minimum, slider.maximum = control.minimum, control.maximum
    slider.realvalue = True
    return [control.name]


def _add_sliders(host, controls):
    """Controller properties and sliders on the slider object; returns the property names."""
    properties = []
    for item in _slider_pairs(controls):
        if item[0] == "stereo":
            properties += _add_stereo_slider(host, *item[1:])
        else:
            properties += _add_plain_slider(host, item[1])
    host["sourceio_flex_preview"] = True
    return properties


def _add_driver(host, obj, shape, text, variables):
    block = obj.data.shape_keys.key_blocks[shape]
    block.driver_remove("value")
    curve = block.driver_add("value")
    for modifier in list(curve.modifiers):
        curve.modifiers.remove(modifier)
    driver = curve.driver
    driver.type = 'SCRIPTED'
    for variable, controller in variables.items():
        var = driver.variables.new()
        var.name = variable
        var.type = 'SINGLE_PROP'
        var.targets[0].id_type = _HOST_ID_TYPES[host.type]
        var.targets[0].id = host.data
        var.targets[0].data_path = f'["{controller}"]'
    driver.expression = text


def build_flex_drivers(rule_set: FlexRuleSetRecipe, slider_object=None) -> dict:
    """Create controller properties, sliders and shape key drivers; returns the state record.

    slider_object: mesh or armature object (the model's skeleton) holding the controller properties and sliders (default: the mesh with the most rules).
    Raises ValueError, before changing anything, when an object, shape key or expression can't be used.
    """
    if not hasattr(bpy.types.Object, "flex_controllers"):
        raise ValueError("SourceIO's flex controller properties are not registered")
    targets = shape_targets(rule_set.rules)
    objects = _target_objects(targets)
    host = _slider_host(slider_object, targets, objects)
    prepared = _prepare_drivers(targets, objects, {control.name: control for control in rule_set.controls})
    if host.get("sourceio_flex_preview") is not None or len(host.flex_controllers):
        raise ValueError(f"{host.name!r} already has flex controller sliders; pick another slider object")
    properties = _add_sliders(host, rule_set.controls)
    driven = {}
    for obj, shape, text, variables in prepared:
        _add_driver(host, obj, shape, text, variables)
        driven.setdefault(obj.name, []).append(shape)
    # Python-set ID properties don't reach the evaluated copy until the ID is tagged; drivers reading them stay invalid
    host.data.update_tag()
    return {"version": _STATE_VERSION, "slider_object": host.name, "properties": properties, "driven": driven}


def remove_flex_drivers(state: dict) -> None:
    """Remove what build_flex_drivers recorded in state; objects or keys renamed or deleted since are skipped."""
    for object_name, shapes in state.get("driven", {}).items():
        obj = bpy.data.objects.get(object_name)
        keys = obj.data.shape_keys if obj is not None and obj.type == 'MESH' else None
        if keys is None:
            continue
        for shape in shapes:
            block = keys.key_blocks.get(shape)
            if block is not None:
                block.driver_remove("value")
                block.value = 0.0
    host = bpy.data.objects.get(state.get("slider_object", ""))
    if host is not None and host.get("sourceio_flex_preview") is not None:
        for name in state.get("properties", ()):
            if name in host.data:
                del host.data[name]
        if hasattr(host, "flex_controllers"):
            host.flex_controllers.clear()
        del host["sourceio_flex_preview"]


def load_state(text: str) -> dict:
    try:
        state = json.loads(text) if text else {}
    except ValueError:
        return {}
    return state if isinstance(state, dict) else {}


def dump_state(state: dict) -> str:
    return json.dumps(state, separators=(",", ":"))


# ---------------------------------------------------------------------------------------------------------------------
# Flex rules node glue

_toggling = False


def apply_node_drivers(node) -> None:
    """(Re)build the drivers of a Flex rules node; errors are shown on the node and turn the toggle off."""
    from SourceIO.blender_bindings.source1.export_graph.resolver import GraphResolver
    global _toggling
    remove_flex_drivers(load_state(node.driver_state))
    node.driver_state = ""
    try:
        rule_set = GraphResolver()(node.outputs["Flex Rules"])
        state = build_flex_drivers(rule_set, node.driver_object)
    except (ValueError, RuntimeError) as exc:
        node.driver_error = str(exc)
        _toggling = True
        try:
            node.use_drivers = False
        finally:
            _toggling = False
        return
    node.driver_error = ""
    node.driver_state = dump_state(state)


def clear_node_drivers(node) -> None:
    remove_flex_drivers(load_state(node.driver_state))
    node.driver_state = ""


def drivers_toggled(node) -> None:
    """Update callback of the node's ``use_drivers``: install or remove its drivers (not while ``apply_node_drivers``
    turns the toggle off itself)."""
    if _toggling:
        return
    if node.use_drivers:
        apply_node_drivers(node)
    else:
        node.driver_error = ""
        clear_node_drivers(node)
