"""Editable DMX flex expression, rule and group nodes with their sockets."""
from __future__ import annotations

import bpy
from bpy.types import Node, NodeCustomGroup, PropertyGroup

from SourceIO.blender_bindings.source1.export_graph.flex_drivers import clear_node_drivers, drivers_toggled
from SourceIO.blender_bindings.source1.export_graph.flex_expressions import (
    bounded, check_sequence_controller, check_sequence_stops, clamp_expression, covered_shapes,
    crossfade_expressions, math_expression, opposite_stereo_shape, remap_expression, sequence_rules, shape_keys,
    shape_range)
from SourceIO.blender_bindings.source1.export_graph.flex_rules import build_flex_rule_set, flatten_rule_values
from SourceIO.blender_bindings.source1.export_graph.flex_sync import create_inner_tree
from SourceIO.blender_bindings.source1.export_graph.resolver import GraphResolver, many_inputs, one_input
from SourceIO.blender_bindings.source1.model_export.prop_qc import (
    FlexControllerRecipe, FlexRuleRecipe, StereoFlexRuleRecipe, VirtualControllerRecipe, flex_reference)
from SourceIO.blender_bindings.ui.export_nodes.nodes.base_node import SourceIOModelTreeNode as _PropNode
from SourceIO.blender_bindings.ui.export_nodes.nodes.prop_nodes import PropSocket


_CONTROLLER_TYPES = (FlexControllerRecipe, VirtualControllerRecipe)


# What a Flex Value socket carries: an expression or a controller.
_VALUE_TYPES = (str, *_CONTROLLER_TYPES)


class SourceIOFlexValueSocket(PropSocket):
    """Carries a flex value (a controller or a DMX expression) between flex nodes"""

    bl_idname = "SourceIOFlexValueSocket"
    bl_label = "Flex expression"
    color = (0.72, 0.45, 0.28, 1.0)


class SourceIOFlexControlSocket(PropSocket):
    """Links a flex controller into a Flex rules node"""

    bl_idname = "SourceIOFlexControlSocket"
    bl_label = "Flex controller"
    color = (0.25, 0.72, 0.43, 1.0)


class SourceIOFlexRuleSocket(PropSocket):
    """Carries one flex rule (shape key driven by a value) into a Flex rules node"""

    bl_idname = "SourceIOFlexRuleSocket"
    bl_label = "Flex rule"
    color = (0.78, 0.56, 0.21, 1.0)


class SourceIOFlexRulesSocket(PropSocket):
    """Carries the finished flex rule set (controllers and rules) to the model"""

    bl_idname = "SourceIOFlexRulesSocket"
    bl_label = "Flex rules"
    color = (0.78, 0.56, 0.21, 1.0)


def _draw_controller(node, layout):
    for name in ("control_name", "stereo", "eyelid", "minimum", "maximum"):
        layout.prop(node, name)


def _controller_name(node):
    """Exported name of a controller node, after validating its wiring."""
    name = node.control_name.strip()
    flex_reference(name)
    # GraphResolver calls recipe per output socket. The two output types are
    # deliberately distinct: only the Controller link registers it.
    if (node.outputs["Value"].is_linked
            and not node.outputs["Controller"].is_linked):
        raise ValueError(f"{node.name}: connect Controller to the Flex Rules "
                         "collector")
    return name


class SourceIOFlexControllerNode(_PropNode, Node):
    bl_idname = "SourceIOFlexControllerNode"
    bl_label = "Flex controller"
    bl_description = "Slider that drives flex rules; its shape keys come from the Shape flex rules it feeds"

    control_name: bpy.props.StringProperty(
        name="Controller name",
        description="Name of the flex controller (slider) in the DMX and QC; expressions and rules refer to it by this")
    group_id: bpy.props.StringProperty(
        options={'HIDDEN'}, description="Internal id tying this node to its flex rule group")
    stereo: bpy.props.BoolProperty(
        name="Stereo", description="Make the slider stereo, with separate left and right values (DMX stereo flag)")
    eyelid: bpy.props.BoolProperty(
        name="Eyelid", description="Mark as an eyelid controller (DMX eyelid flag; studiomdl binds it to eyes_updown)")
    minimum: bpy.props.FloatProperty(
        name="Minimum", default=0.0, description="Lowest value of the controller slider (DMX flexMin)")
    maximum: bpy.props.FloatProperty(
        name="Maximum", default=1.0, description="Highest value of the controller slider (DMX flexMax)")

    def init(self, context):
        self.outputs.new("SourceIOFlexValueSocket", "Value")
        self.outputs.new("SourceIOFlexControlSocket", "Controller")

    def draw_buttons(self, context, layout):
        _draw_controller(self, layout)

    def recipe(self, resolve=None):
        # Shape keys come from the Shape flex rules this controller drives
        # directly (see derive_controller_shapes).
        return FlexControllerRecipe(_controller_name(self), (), self.stereo,
                                    self.eyelid, self.minimum, self.maximum,
                                    ())


class SourceIOVirtualControllerNode(_PropNode, Node):
    bl_idname = "SourceIOVirtualControllerNode"
    bl_label = "Virtual controller"
    bl_description = "Slider with no shape keys of its own, used as a driver value in other flex rules"

    control_name: bpy.props.StringProperty(
        name="Controller name",
        description="Name of the virtual controller in the DMX and QC; expressions and rules refer to it by this")
    group_id: bpy.props.StringProperty(
        options={'HIDDEN'}, description="Internal id tying this node to its flex rule group")
    stereo: bpy.props.BoolProperty(
        name="Stereo", description="Make the slider stereo, with separate left and right values (DMX stereo flag)")
    eyelid: bpy.props.BoolProperty(
        name="Eyelid", description="Mark as an eyelid controller (DMX eyelid flag; studiomdl binds it to eyes_updown)")
    minimum: bpy.props.FloatProperty(
        name="Minimum", default=0.0, description="Lowest value of the controller slider (DMX flexMin)")
    maximum: bpy.props.FloatProperty(
        name="Maximum", default=1.0, description="Highest value of the controller slider (DMX flexMax)")

    def init(self, context):
        self.outputs.new("SourceIOFlexValueSocket", "Value")
        self.outputs.new("SourceIOFlexControlSocket", "Controller")

    def draw_buttons(self, context, layout):
        _draw_controller(self, layout)

    def recipe(self, resolve=None):
        return VirtualControllerRecipe(_controller_name(self), self.stereo,
                                       self.eyelid, self.minimum,
                                       self.maximum)


class SourceIOFlexConstantNode(_PropNode, Node):
    bl_idname = "SourceIOFlexConstantNode"
    bl_label = "Flex constant"
    bl_description = "Outputs a fixed number for use in flex expressions"
    value: bpy.props.FloatProperty(name="Value", default=0.0, description="Fixed number used as the flex value")

    def init(self, context):
        self.outputs.new("SourceIOFlexValueSocket", "Value")

    def draw_buttons(self, context, layout):
        layout.prop(self, "value")

    def recipe(self, resolve=None):
        return repr(float(self.value))


def _expression(value):
    if isinstance(value, _CONTROLLER_TYPES):
        return flex_reference(value.name)
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError("Flex Value requires a controller or expression")


def _input_expression(node, name, resolve):
    """Expression of the single required Flex Value input ``name``."""
    return _expression(one_input(node, name, resolve, _VALUE_TYPES, required=True))


class SourceIOFlexMathNode(_PropNode, Node):
    bl_idname = "SourceIOFlexMathNode"
    bl_label = "Flex arithmetic"
    bl_description = "Combine two flex values with add, subtract, multiply, divide, min or max"
    operation: bpy.props.EnumProperty(name="Operation", description="Arithmetic applied to inputs A and B", items=(
        ("ADD", "Add", "A + B"), ("SUBTRACT", "Subtract", "A - B"),
        ("MULTIPLY", "Multiply", "A * B"), ("DIVIDE", "Divide", "A / B"),
        ("MIN", "Minimum", "min(A, B)"), ("MAX", "Maximum", "max(A, B)")))

    def init(self, context):
        self.inputs.new("SourceIOFlexValueSocket", "A")
        self.inputs.new("SourceIOFlexValueSocket", "B")
        self.outputs.new("SourceIOFlexValueSocket", "Value")

    def draw_buttons(self, context, layout):
        layout.prop(self, "operation")

    def recipe(self, resolve=None):
        a = _input_expression(self, "A", resolve)
        b = _input_expression(self, "B", resolve)
        return math_expression(self.operation, a, b)


class SourceIOFlexClampNode(_PropNode, Node):
    bl_idname = "SourceIOFlexClampNode"
    bl_label = "Flex clamp"
    bl_description = "Limit a flex value to a minimum and maximum"
    minimum: bpy.props.FloatProperty(
        name="Minimum", default=0.0, description="Lower limit the value is clamped to")
    maximum: bpy.props.FloatProperty(
        name="Maximum", default=1.0, description="Upper limit the value is clamped to")

    def init(self, context):
        self.inputs.new("SourceIOFlexValueSocket", "Value")
        self.outputs.new("SourceIOFlexValueSocket", "Value")

    def draw_buttons(self, context, layout):
        layout.prop(self, "minimum")
        layout.prop(self, "maximum")

    def recipe(self, resolve=None):
        value = _input_expression(self, "Value", resolve)
        return clamp_expression(self.name, value, self.minimum, self.maximum)


class SourceIOFlexRemapNode(_PropNode, Node):
    bl_idname = "SourceIOFlexRemapNode"
    bl_label = "Flex remap"
    bl_description = "Linearly remap a flex value from an input range to an output range"
    input_minimum: bpy.props.FloatProperty(
        name="Input minimum", default=0.0, description="Input value that maps to the output minimum")
    input_maximum: bpy.props.FloatProperty(
        name="Input maximum", default=1.0, description="Input value that maps to the output maximum")
    output_minimum: bpy.props.FloatProperty(
        name="Output minimum", default=0.0, description="Result when the input is at the input minimum")
    output_maximum: bpy.props.FloatProperty(
        name="Output maximum", default=1.0, description="Result when the input is at the input maximum")
    clamp_input: bpy.props.BoolProperty(
        name="Clamp input", description="Limit the input to the input range before remapping")
    clamp_output: bpy.props.BoolProperty(
        name="Clamp output", description="Limit the result to the output range")

    def init(self, context):
        self.width = 200
        self.inputs.new("SourceIOFlexValueSocket", "Value")
        self.outputs.new("SourceIOFlexValueSocket", "Value")

    def draw_buttons(self, context, layout):
        for name in ("input_minimum", "input_maximum", "output_minimum",
                     "output_maximum", "clamp_input", "clamp_output"):
            layout.prop(self, name)

    def recipe(self, resolve=None):
        value = _input_expression(self, "Value", resolve)
        return remap_expression(self.name, value, self.input_minimum, self.input_maximum, self.output_minimum,
                                self.output_maximum, self.clamp_input, self.clamp_output)


class SourceIOFlexInvertNode(_PropNode, Node):
    bl_idname = "SourceIOFlexInvertNode"
    bl_label = "Flex invert"
    bl_description = "Flip a flex value to 1 - value"

    def init(self, context):
        self.inputs.new("SourceIOFlexValueSocket", "Value")
        self.outputs.new("SourceIOFlexValueSocket", "Value")

    def draw_buttons(self, context, layout):
        layout.label(text="1 - Value")

    def recipe(self, resolve=None):
        value = _input_expression(self, "Value", resolve)
        return f"(1.0 - {value})"


class SourceIOFlexCrossfadeNode(_PropNode, Node):
    bl_idname = "SourceIOFlexCrossfadeNode"
    bl_label = "Flex crossfade"
    bl_description = "Split a flex value into two complementary weights, From and To, that always sum to 1"
    minimum: bpy.props.FloatProperty(
        name="Input minimum", default=0.0, description="Input value where the crossfade starts (From = 1, To = 0)")
    maximum: bpy.props.FloatProperty(
        name="Input maximum", default=1.0, description="Input value where the crossfade ends (From = 0, To = 1)")
    interpolation: bpy.props.EnumProperty(
        name="Interpolation", description="How the weights change between the input minimum and maximum", items=(
            ("LINEAR", "Linear", "Blend at a constant rate"),
            ("SMOOTH", "Ease in/out",
             "Smoothstep with zero slope at both endpoints")))

    def init(self, context):
        self.width = 190
        self.inputs.new("SourceIOFlexValueSocket", "Value")
        self.outputs.new("SourceIOFlexValueSocket", "From")
        self.outputs.new("SourceIOFlexValueSocket", "To")

    def draw_buttons(self, context, layout):
        layout.prop(self, "minimum")
        layout.prop(self, "maximum")
        layout.prop(self, "interpolation", text="Mode")
        layout.label(text="From + To = 1")

    def process(self, inputs):
        value = _expression(inputs.get("Value"))
        return crossfade_expressions(self.name, value, self.minimum, self.maximum, self.interpolation)


class SourceIOFlexRawExpressionNode(_PropNode, Node):
    bl_idname = "SourceIOFlexRawExpressionNode"
    bl_label = "Flex raw expression"
    bl_description = "Flex value from hand-written DMX expression text"
    expression: bpy.props.StringProperty(
        name="DMX expression",
        description="Advanced Source Tools expression written as-is into the flex rule (wrapped in parentheses)")

    def init(self, context):
        self.outputs.new("SourceIOFlexValueSocket", "Value")

    def draw_buttons(self, context, layout):
        layout.prop(self, "expression")

    def recipe(self, resolve=None):
        return f"({_expression(self.expression)})"


def _mesh_object(node):
    """A rule node's mesh object; raises when none is selected."""
    if node.obj is None or node.obj.type != 'MESH':
        raise ValueError(f"{node.name}: select a mesh Object")
    return node.obj


def _draw_shape_key(layout, node, prop, text):
    """Shape key field, searchable when the node's mesh has shape keys."""
    keys = shape_keys(node.obj)
    if keys is not None:
        layout.prop_search(node, prop, keys, "key_blocks", text=text)
    else:
        layout.prop(node, prop, text=text)


_EXTRA_RANGE = "Extra range"


def _sync_extra_range(node):
    socket = node.inputs.get(_EXTRA_RANGE)
    if socket is None:
        socket = node.inputs.new("SourceIOFlexValueSocket", _EXTRA_RANGE)
    socket.hide = not (node.use_shape_range or socket.is_linked)


def _extra_range(node, resolve):
    socket = node.inputs.get(_EXTRA_RANGE)
    if node.use_shape_range and socket is not None and socket.is_linked:
        return bounded(_input_expression(node, _EXTRA_RANGE, resolve), 0, 1)
    return ""


class SourceIO_PG_FlexSequenceShape(PropertyGroup):
    """One shape key stop of a flex sequence rule"""
    shape_name: bpy.props.StringProperty(name="Shape key", description="Shape key used at this stop of the sequence")


class SourceIOFlexSequenceRuleNode(_PropNode, Node):
    bl_idname = "SourceIOFlexSequenceRuleNode"
    bl_label = "Flex sequence rule"
    bl_description = "Step a controller from 0 to 1 through an ordered list of shape keys with one blend mode"

    obj: bpy.props.PointerProperty(name="Mesh object", type=bpy.types.Object,
                                   poll=lambda self, obj: obj.type == 'MESH',
                                   description="Mesh object that owns the shape keys")
    shapes: bpy.props.CollectionProperty(
        type=SourceIO_PG_FlexSequenceShape,
        description="Shape key stops in order, from the controller's 0 end to its 1 end")
    interpolation: bpy.props.EnumProperty(
        name="Blend", default='SMOOTH', description="How adjacent shape keys blend as the controller moves 0 to 1",
        items=(
            ("LINEAR", "Linear", "Crossfade adjacent stops at a constant rate"),
            ("SMOOTH", "Smooth crossfade", "Ease into and out of each stop while both shapes overlap"),
            ("THROUGH_BASIS", "Fade through Basis", "Fade out fully before fading in the next shape"),
            ("CUMULATIVE", "Cumulative", "Ramp each shape in and keep earlier shapes active")))
    use_shape_range: bpy.props.BoolProperty(
        name="Use shape key range",
        update=lambda self, context: self.sync_extra_range(),
        description="Use each key's slider maximum for its forward pose and add "
                    "a reversed pose before it if its slider minimum is negative (except in Cumulative mode)")
    group_id: bpy.props.StringProperty(
        options={'HIDDEN'}, description="Internal id tying this node to its flex rule group")
    orphaned: bpy.props.BoolProperty(
        options={'HIDDEN'}, description="A shape key of this rule no longer exists; the node is kept for editing")
    needs_review: bpy.props.BoolProperty(
        options={'HIDDEN'}, description="A shape key change was ambiguous; retarget the node and sync")

    sync_extra_range = _sync_extra_range

    def init(self, context):
        self.width = 245
        self.inputs.new("SourceIOFlexValueSocket", "Value")
        self.outputs.new("SourceIOFlexRuleSocket", "Rule")
        for _ in range(2):
            self.shapes.add()
        self.sync_extra_range()

    def draw_buttons(self, context, layout):
        layout.prop(self, "obj")
        layout.prop(self, "interpolation")
        layout.prop(self, "use_shape_range")
        if self.interpolation == 'CUMULATIVE':
            layout.label(text="None at 0 → all at 1")
            layout.label(text="Basis holds the current blend")
        else:
            layout.label(text="First key at 0 → last key at 1")
            layout.label(text="Basis can repeat as a neutral stop")
        keys = shape_keys(self.obj)
        count = len(self.shapes)
        from SourceIO.blender_bindings.ui.export_nodes.flex_ui import SourceIO_OP_EditFlexSequence
        edit = SourceIO_OP_EditFlexSequence.bl_idname
        for index, item in enumerate(self.shapes):
            row = layout.row(align=True)
            if keys is None:
                row.prop(item, "shape_name", text="")
            else:
                row.prop_search(item, "shape_name", keys, "key_blocks", text="")
            for action, icon, enabled in (
                    ('UP', 'TRIA_UP', index > 0),
                    ('DOWN', 'TRIA_DOWN', index + 1 < count),
                    ('REMOVE', 'X', count > 2)):
                button = row.row(align=True)
                button.enabled = enabled
                op = button.operator(edit, text="", icon=icon)
                op.node_name, op.action, op.index = self.name, action, index
        op = layout.operator(edit, text="Add shape key", icon='ADD')
        op.node_name, op.action = self.name, 'ADD'
        _draw_status(layout, self)

    def recipe(self, resolve=None):
        obj = _mesh_object(self)
        keys = shape_keys(obj)
        names = tuple(item.shape_name for item in self.shapes)
        check_sequence_stops(self.name, keys, names)
        control = one_input(self, "Value", resolve, _CONTROLLER_TYPES, required=True)
        check_sequence_controller(self.name, control)
        factor = _extra_range(self, resolve)
        return sequence_rules(self.name, obj.name, keys, names, control.name, factor, self.interpolation,
                              self.use_shape_range)


def _draw_status(layout, node):
    if node.needs_review:
        layout.label(text="Ambiguous change: retarget and sync", icon='ERROR')
    elif node.orphaned:
        layout.label(text="Orphaned: retained for editing", icon='ERROR')


class SourceIOFlexShapeRuleNode(_PropNode, Node):
    bl_idname = "SourceIOFlexShapeRuleNode"
    bl_label = "Shape flex rule"
    bl_description = "Drive one shape key from a flex value; the basic flex rule"
    obj: bpy.props.PointerProperty(
        name="Mesh object", type=bpy.types.Object, description="Mesh object that owns the shape key")
    shape_name: bpy.props.StringProperty(name="Shape key", description="Shape key (flex) this rule drives")
    wrinkle_scale: bpy.props.FloatProperty(
        name="Wrinkle scale", description="Scale of the wrinkle map written for this flex in the DMX (0 = none)")
    use_shape_range: bpy.props.BoolProperty(
        name="Use shape key range",
        update=lambda self, context: self.sync_extra_range(),
        description="Give the directly connected controller the shape key's "
                    "slider min/max (e.g. -1..1 to also apply the shape "
                    "reversed)")
    group_id: bpy.props.StringProperty(
        options={'HIDDEN'}, description="Internal id tying this node to its flex rule group")
    orphaned: bpy.props.BoolProperty(
        name="Orphaned shape", options={'HIDDEN'},
        description="The shape key no longer exists; the node is kept for editing")
    needs_review: bpy.props.BoolProperty(
        name="Ambiguous change", options={'HIDDEN'},
        description="A shape key change was ambiguous; retarget the node and sync")

    sync_extra_range = _sync_extra_range

    def init(self, context):
        self.inputs.new("SourceIOFlexValueSocket", "Value")
        self.outputs.new("SourceIOFlexRuleSocket", "Rule")
        self.sync_extra_range()

    def draw_buttons(self, context, layout):
        layout.prop(self, "obj")
        _draw_shape_key(layout, self, "shape_name", "Shape key")
        layout.prop(self, "wrinkle_scale")
        _draw_range(layout, self, covered_shapes(self))
        _draw_status(layout, self)

    def recipe(self, resolve=None):
        obj = _mesh_object(self)
        expression = _input_expression(self, "Value", resolve)
        shape = self.shape_name.strip()
        return FlexRuleRecipe(obj.name, shape, expression, self.wrinkle_scale,
                              _shape_range(self, (shape,)),
                              range_factor=_extra_range(self, resolve))


def _draw_missing(layout, missing):
    shapes = [line for line in missing.splitlines() if line]
    if not shapes:
        return
    box = layout.box()
    box.label(text=f'{len(shapes)} shape keys have no rule', icon='INFO')
    box.label(text='They get automatic controllers on export')
    for shape in shapes[:4]:
        box.label(text=shape)
    if len(shapes) > 4:
        box.label(text=f'... and {len(shapes) - 4} more')
    box.operator("sourceio.sync_flex_rules", text="Add rules for them",
                 icon='ADD').create = True


class SourceIOFlexCorrectiveRuleNode(_PropNode, Node):
    """Corrective shape driven by the product of its inputs.

    Each linked value (a controller or any flex expression) is one driver;
    the shape's weight is their product. A stereo controller among the inputs
    makes the corrective stereo too: its halves read the left/right sides of
    that controller.
    """
    bl_description = "Corrective shape weighted by the product of two or more driver values"
    bl_idname = "SourceIOFlexCorrectiveRuleNode"
    bl_label = "Corrective flex rule"
    obj: bpy.props.PointerProperty(
        name="Mesh object", type=bpy.types.Object, description="Mesh object that owns the corrective shape key")
    shape_name: bpy.props.StringProperty(name="Shape key", description="Corrective shape key this rule drives")
    wrinkle_scale: bpy.props.FloatProperty(
        name="Wrinkle scale", description="Scale of the wrinkle map written for this flex in the DMX (0 = none)")
    group_id: bpy.props.StringProperty(
        options={'HIDDEN'}, description="Internal id tying this node to its flex rule group")
    orphaned: bpy.props.BoolProperty(
        name="Orphaned shape", options={'HIDDEN'},
        description="The shape key no longer exists; the node is kept for editing")
    needs_review: bpy.props.BoolProperty(
        name="Ambiguous change", options={'HIDDEN'},
        description="A shape key change was ambiguous; retarget the node and sync")

    def init(self, context):
        self.width = 200
        self.inputs.new("SourceIOFlexValueSocket", "Drivers",
                        use_multi_input=True)
        self.outputs.new("SourceIOFlexRuleSocket", "Rule")

    def draw_buttons(self, context, layout):
        layout.prop(self, "obj")
        _draw_shape_key(layout, self, "shape_name", "Shape key")
        layout.prop(self, "wrinkle_scale")
        count = len(self.inputs['Drivers'].links)
        layout.label(text=f"Weight = product of {count} drivers")
        _draw_status(layout, self)

    def recipe(self, resolve=None):
        obj = _mesh_object(self)
        drivers = [_expression(value) for value in
                   many_inputs(self, "Drivers", resolve, _VALUE_TYPES)]
        if len(drivers) < 2:
            raise ValueError(
                f"{self.name}: a corrective needs at least two drivers")
        return FlexRuleRecipe(obj.name, self.shape_name.strip(),
                              ' * '.join(f'({driver})' for driver in drivers),
                              self.wrinkle_scale)


def _shape_range(node, shapes):
    """Union of the Blender slider ranges of ``shapes``.

    None unless the node's 'Use shape key range' toggle is on.
    """
    if not node.use_shape_range:
        return None
    return shape_range(node.name, shape_keys(node.obj), shapes)


def _draw_range(layout, node, shapes):
    layout.prop(node, "use_shape_range")
    if node.use_shape_range:
        try:
            weight_range = _shape_range(node, shapes)
        except ValueError:
            return
        layout.label(text=f"Controller range {weight_range[0]:g} .. "
                          f"{weight_range[1]:g}")


class SourceIOFlexStereoRuleNode(_PropNode, Node):
    """Drives a left/right shape-key pair from shared or independent values.

    In shared mode, controllers used in the expression become stereo sliders.
    """
    bl_description = "Drive a left and right shape key pair from one shared value or from separate values"
    bl_idname = "SourceIOFlexStereoRuleNode"
    bl_label = "Stereo flex rule"
    obj: bpy.props.PointerProperty(
        name="Mesh object", type=bpy.types.Object, description="Mesh object that owns the left and right shape keys")
    left_shape: bpy.props.StringProperty(
        name="Left shape key", description="Shape key driven for the left side",
        update=lambda self, context: self._fill_opposite("L"))
    right_shape: bpy.props.StringProperty(
        name="Right shape key", description="Shape key driven for the right side",
        update=lambda self, context: self._fill_opposite("R"))
    wrinkle_scale: bpy.props.FloatProperty(
        name="Wrinkle scale", description="Scale of the wrinkle map written for these flexes in the DMX (0 = none)")
    use_shape_range: bpy.props.BoolProperty(
        name="Use shape key range",
        update=lambda self, context: self.sync_extra_range(),
        description="Give the directly connected controller the shape key's "
                    "slider min/max (e.g. -1..1 to also apply the shape "
                    "reversed)")
    group_id: bpy.props.StringProperty(
        options={'HIDDEN'}, description="Internal id tying this node to its flex rule group")
    orphaned: bpy.props.BoolProperty(
        name="Orphaned shape", options={'HIDDEN'},
        description="A shape key no longer exists; the node is kept for editing")
    needs_review: bpy.props.BoolProperty(
        name="Ambiguous change", options={'HIDDEN'},
        description="A shape key change was ambiguous; retarget the node and sync")

    sync_extra_range = _sync_extra_range

    def _fill_opposite(self, side):
        selected, opposite = ((self.left_shape, "right_shape") if side == "L"
                              else (self.right_shape, "left_shape"))
        if getattr(self, opposite):
            return
        name = opposite_stereo_shape(selected, side, shape_keys(self.obj))
        if name is not None:
            setattr(self, opposite, name)

    def init(self, context):
        self.width = 200
        self.inputs.new("SourceIOFlexValueSocket", "Value")
        self.outputs.new("SourceIOFlexRuleSocket", "Rule")
        self.sync_extra_range()

    def draw_buttons(self, context, layout):
        layout.prop(self, "obj")
        for name, label in (("left_shape", "Left"), ("right_shape", "Right")):
            _draw_shape_key(layout, self, name, label)
        layout.prop(self, "wrinkle_scale")
        _draw_range(layout, self, covered_shapes(self))
        _draw_status(layout, self)

    def recipe(self, resolve=None):
        obj = _mesh_object(self)
        expression = _input_expression(self, "Value", resolve)
        shapes = (self.left_shape.strip(), self.right_shape.strip())
        if self.inputs.get("Right Value") is not None:
            right = _input_expression(self, "Right Value", resolve)
            weight_range = _shape_range(self, shapes)
            factor = _extra_range(self, resolve)
            return tuple(FlexRuleRecipe(obj.name, shape, value, self.wrinkle_scale,
                                        weight_range, range_factor=factor)
                         for shape, value in zip(shapes, (expression, right)))
        return StereoFlexRuleRecipe(obj.name, *shapes, expression,
                                    self.wrinkle_scale,
                                    _shape_range(self, shapes),
                                    range_factor=_extra_range(self, resolve))


class SourceIOFlexRulesNode(_PropNode, Node):
    bl_idname = "SourceIOFlexRulesNode"
    bl_label = "Flex rules"
    bl_description = "Collect flex controllers and rules into the flex rule set written to the model"
    group_id: bpy.props.StringProperty(
        options={'HIDDEN'}, description="Internal id tying this node to its flex rule group")
    sync_warning: bpy.props.StringProperty(
        name="Sync warning", options={'HIDDEN'}, description="Problem found by the last shape key sync")
    known_shapes: bpy.props.StringProperty(
        options={'HIDDEN'}, description="Shape keys seen by the last sync, used to detect renames and deletions")
    missing_shapes: bpy.props.StringProperty(
        options={'HIDDEN'}, description="Shape keys that have no flex rule yet, one per line")
    use_drivers: bpy.props.BoolProperty(
        name="Blender drivers",
        description="Drive the shape keys from these flex rules in Blender, with a slider per controller in the "
                    "Flex Controllers panel (SourceIO utilities) of the slider object. Turning it off removes the "
                    "drivers, sliders and controller properties again",
        # Only `self` in the lambda: this module's annotations are strings that Blender evaluates without its globals
        update=lambda self, context: self.drivers_toggled(context))
    driver_object: bpy.props.PointerProperty(
        name="Slider object", type=bpy.types.Object, poll=lambda self, obj: obj.type in {'MESH', 'ARMATURE'},
        description="Mesh or armature (e.g. the model's skeleton) that gets the controller sliders (blank: the mesh "
                    "with the most rules)")
    driver_state: bpy.props.StringProperty(
        options={'HIDDEN'}, description="Record of the Blender drivers and sliders this node installed")
    driver_error: bpy.props.StringProperty(
        options={'HIDDEN'}, description="Error from the last driver rebuild")

    def init(self, context):
        self.inputs.new("SourceIOFlexControlSocket", "Controllers",
                        use_multi_input=True)
        self.inputs.new("SourceIOFlexRuleSocket", "Rules",
                        use_multi_input=True)
        self.outputs.new("SourceIOFlexRulesSocket", "Flex Rules")

    def copy(self, node):
        # The copy must not inherit the original's installed drivers; turning
        # use_drivers off on a node without state removes nothing.
        self.driver_state = ""
        self.use_drivers = False

    def free(self):
        clear_node_drivers(self)

    def drivers_toggled(self, context):
        drivers_toggled(self)

    def draw_buttons(self, context, layout):
        if self.sync_warning:
            layout.label(text=self.sync_warning, icon='ERROR')
        _draw_missing(layout, self.missing_shapes)
        layout.operator("sourceio.sync_flex_rules", text="Sync shape keys",
                        icon='FILE_REFRESH')
        from SourceIO.blender_bindings.ui.export_nodes.flex_ui import draw_driver_toggle
        draw_driver_toggle(self, layout)

    def recipe(self, resolve=None):
        # Unbound: bind_flex_rules attaches the set to model entries by the
        # mesh objects its rules target.
        rules = flatten_rule_values(self.name, many_inputs(self, "Rules", resolve, (FlexRuleRecipe, StereoFlexRuleRecipe, tuple)))
        return build_flex_rule_set(many_inputs(self, "Controllers", resolve, _CONTROLLER_TYPES), rules)


class SourceIOFlexGroupNode(_PropNode, NodeCustomGroup):
    bl_idname = "SourceIOFlexGroupNode"
    bl_label = "Flex rule group"
    bl_description = "Reusable group of flex controllers and rules that outputs one flex rule set"

    def init(self, context):
        create_inner_tree(self)
        # Custom NodeTree interfaces do not propagate to NodeCustomGroup
        # sockets.
        self.outputs.new("SourceIOFlexRulesSocket", "Flex Rules")

    def copy(self, node):
        if node.node_tree is not None:
            self.node_tree = node.node_tree.copy()

    def draw_buttons(self, context, layout):
        layout.operator("sourceio.edit_flex_group", text="Edit flex rules",
                        icon='NODETREE').action = 'ENTER'
        from SourceIO.blender_bindings.ui.export_nodes.flex_ui import draw_driver_toggle
        if self.node_tree is not None:
            for node in self.node_tree.nodes:
                if node.bl_idname == 'SourceIOFlexRulesNode':
                    _draw_missing(layout, node.missing_shapes)
                    draw_driver_toggle(node, layout)

    def recipe(self, resolve=None):
        if self.node_tree is None:
            raise ValueError(f"{self.name}: the inner flex tree was deleted; "
                             "open Edit flex rules to recreate it")
        sink = next((node for node in self.node_tree.nodes
                     if node.bl_idname == 'NodeGroupOutput'), None)
        if sink is None or not sink.inputs['Flex Rules'].is_linked:
            raise ValueError(f"{self.name}: flex rule group needs a "
                             "connected Group Output")
        return GraphResolver()(sink.inputs['Flex Rules'])


classes = (
    SourceIOFlexValueSocket, SourceIOFlexControlSocket, SourceIOFlexRuleSocket,
    SourceIOFlexRulesSocket, SourceIOFlexControllerNode,
    SourceIOVirtualControllerNode, SourceIOFlexConstantNode,
    SourceIOFlexMathNode, SourceIOFlexClampNode, SourceIOFlexRemapNode,
    SourceIOFlexInvertNode, SourceIOFlexCrossfadeNode,
    SourceIOFlexRawExpressionNode, SourceIOFlexShapeRuleNode,
    SourceIOFlexStereoRuleNode, SourceIOFlexCorrectiveRuleNode,
    SourceIO_PG_FlexSequenceShape, SourceIOFlexSequenceRuleNode,
    SourceIOFlexRulesNode, SourceIOFlexGroupNode,
)
