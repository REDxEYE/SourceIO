"""Operators and panels of the flex rule graphs, and the driver toggle of the Flex rules node."""
from __future__ import annotations

import bpy
from bpy.types import Operator, Panel

from SourceIO.blender_bindings.source1.export_graph.flex_drivers import apply_node_drivers
from SourceIO.blender_bindings.source1.export_graph.flex_sync import (
    create_inner_tree, entry_group, generate_flex_group, groups_for_tree, read_direct_flex, sync_flex_graph)
from SourceIO.blender_bindings.ui.export_nodes.nodes.flex_nodes import SourceIOFlexSequenceRuleNode


class SourceIO_OP_EditFlexSequence(Operator):
    bl_idname = "sourceio.edit_flex_sequence"
    bl_label = "Edit flex sequence"
    bl_options = {'UNDO', 'INTERNAL'}
    bl_description = 'Add, remove or reorder a shape key of the flex sequence rule'
    node_name: bpy.props.StringProperty(description='Name of the flex sequence rule node to edit')
    index: bpy.props.IntProperty(description='Position of the shape key in the sequence', default=-1)
    action: bpy.props.EnumProperty(
        description='How to change the sequence of shape keys',
        items=(
            ('ADD', "Add", "Append a shape key"),
            ('REMOVE', "Remove", "Remove this shape key"),
            ('UP', "Move up", "Move this shape key earlier"),
            ('DOWN', "Move down", "Move this shape key later")))

    def execute(self, context):
        tree = getattr(context.space_data, 'edit_tree', None)
        node = tree.nodes.get(self.node_name) if tree else None
        if not isinstance(node, SourceIOFlexSequenceRuleNode):
            return {'CANCELLED'}
        shapes = node.shapes
        index = self.index
        if self.action == 'ADD':
            shapes.add()
        elif not 0 <= index < len(shapes):
            return {'CANCELLED'}
        elif self.action == 'REMOVE':
            if len(shapes) <= 2:
                return {'CANCELLED'}
            shapes.remove(index)
        else:
            target = index - 1 if self.action == 'UP' else index + 1
            if not 0 <= target < len(shapes):
                return {'CANCELLED'}
            shapes.move(index, target)
        return {'FINISHED'}


def _edit_tree(context):
    """Node tree edited in the context's node editor, if any."""
    space = context.space_data
    if not space or space.type != 'NODE_EDITOR':
        return None
    return space.edit_tree


class SourceIO_OP_GenerateFlexRules(bpy.types.Operator):
    bl_idname = 'sourceio.generate_flex_rules'
    bl_label = 'Generate flex rule graph'
    bl_description = 'Create a flex rule graph from the shape keys and DMX flex controllers of this model entry'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        tree = _edit_tree(context)
        return bool(tree and tree.bl_idname == 'sourceio.model_definition'
                    and getattr(context.active_node, 'bl_idname', '')
                    == 'SourceIOModelEntryNode')

    def execute(self, context):
        entry = context.active_node
        if not entry.inputs.get('Flex Rules'):
            entry.inputs.new('SourceIOFlexRulesSocket', 'Flex Rules')
        if (entry.inputs['Flex Rules'].is_linked
                or entry.flex_controller_text):
            self.report({'ERROR'}, 'Disconnect Flex Rules or remove advanced '
                                   'flex Text first')
            return {'CANCELLED'}
        try:
            shapes, controllers, direct_shapes = read_direct_flex(entry)
        except (ValueError, RuntimeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        count = generate_flex_group(entry, shapes, controllers, direct_shapes)
        self.report({'INFO'}, f'Generated {count} shape flex rules')
        return {'FINISHED'}


class SourceIO_OP_SyncFlexRules(bpy.types.Operator):
    bl_idname = 'sourceio.sync_flex_rules'
    bl_label = 'Sync flex shape keys'
    bl_description = ('Follow shape-key renames and deletions; with Create, '
                      'add rule nodes for unruled shapes')
    bl_options = {'REGISTER', 'UNDO'}
    create: bpy.props.BoolProperty(
        name='Create missing rules', default=False,
        description='Add rule nodes for shape keys that have no flex rule yet')

    @classmethod
    def poll(cls, context):
        tree = _edit_tree(context)
        return bool(tree and tree.bl_idname == 'sourceio.model_definition'
                    and getattr(context.active_node, 'bl_idname', '') in {
                        'SourceIOModelEntryNode', 'SourceIOFlexRulesNode',
                        'SourceIOFlexGroupNode'})

    def execute(self, context):
        warnings = sync_flex_graph(context.active_node.id_data, create=self.create)
        if warnings:
            self.report({'WARNING'}, '; '.join(warnings))
        return {'FINISHED'}


class SourceIO_OP_EditFlexGroup(bpy.types.Operator):
    bl_idname = 'sourceio.edit_flex_group'
    bl_label = 'Edit flex rule group'
    bl_description = 'Enter the flex rule group of this node, or go back to the model graph (Tab)'
    action: bpy.props.EnumProperty(
        description='Enter the flex rule group or go back to the model graph',
        items=(('ENTER', 'Enter', 'Open the flex rule group of this node'),
               ('BACK', 'Back', 'Return to the model graph that contains the group'),
               ('TOGGLE', 'Toggle', "Enter the active node's flex rule group, else go back to the model graph")))

    @classmethod
    def poll(cls, context):
        tree = _edit_tree(context)
        if not tree:
            return False
        node = context.active_node
        kind = getattr(node, 'bl_idname', '')
        return (kind == 'SourceIOFlexGroupNode'
                or (kind == 'SourceIOModelEntryNode'
                    and entry_group(node) is not None)
                or any(groups_for_tree(tree)))

    def execute(self, context):
        space = context.space_data
        # Poll also passes inside a group's tree, where no node may be active.
        group = context.active_node
        if getattr(group, 'bl_idname', '') == 'SourceIOModelEntryNode':
            group = entry_group(group)
        if getattr(group, 'bl_idname', '') != 'SourceIOFlexGroupNode':
            group = None
        if self.action == 'BACK' or (self.action == 'TOGGLE' and group is None):
            owner = next(groups_for_tree(space.edit_tree), None)
            if owner is None:
                return {'CANCELLED'}
            space.node_tree = owner[0]
            owner[0].nodes.active = owner[1]
            return {'FINISHED'}
        if group is None:
            return {'CANCELLED'}
        if group.node_tree is None:
            create_inner_tree(group)
            self.report({'WARNING'}, 'Inner flex tree was deleted: created an '
                                     'empty one, use Sync shape keys')
        space.node_tree = group.node_tree
        return {'FINISHED'}


class NODE_PT_sourceio_flex_rule_graph(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Group'
    bl_label = 'Flex rules'
    bl_description = 'Generate, sync or open the flex rules of the selected node'

    @classmethod
    def poll(cls, context):
        return SourceIO_OP_SyncFlexRules.poll(context)

    def draw(self, context):
        layout = self.layout
        node = context.active_node
        if node.bl_idname == 'SourceIOModelEntryNode':
            socket = node.inputs.get('Flex Rules')
            if socket is not None and socket.is_linked:
                layout.label(text='Connected flex rule group')
                if entry_group(node) is not None:
                    layout.operator('sourceio.edit_flex_group',
                                    text='Edit group',
                                    icon='NODETREE').action = 'ENTER'
                layout.operator('sourceio.sync_flex_rules',
                                icon='FILE_REFRESH')
            else:
                layout.operator('sourceio.generate_flex_rules',
                                icon='NODETREE')
        elif node.bl_idname == 'SourceIOFlexGroupNode':
            layout.operator('sourceio.edit_flex_group', text='Edit group',
                            icon='NODETREE').action = 'ENTER'
            layout.operator('sourceio.sync_flex_rules', icon='FILE_REFRESH')
        else:
            layout.operator('sourceio.sync_flex_rules', icon='FILE_REFRESH')
            if node.sync_warning:
                layout.label(text=node.sync_warning, icon='ERROR')


class NODE_PT_sourceio_flex_group_navigation(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Group'
    bl_label = 'Flex group navigation'
    bl_description = 'Return from a flex rule group to the model graph'

    @classmethod
    def poll(cls, context):
        tree = _edit_tree(context)
        return bool(tree and any(groups_for_tree(tree)))

    def draw(self, context):
        self.layout.operator('sourceio.edit_flex_group',
                             text='Back to model graph',
                             icon='BACK').action = 'BACK'


def draw_driver_toggle(node, layout) -> None:
    row = layout.row(align=True)
    row.prop(node, "use_drivers", toggle=True, icon='DRIVER')
    if node.use_drivers:
        op = row.operator(SOURCEIO_OT_refresh_flex_drivers.bl_idname, text="", icon='FILE_REFRESH')
        op.tree_name, op.node_name = node.id_data.name, node.name
    layout.prop(node, "driver_object")
    if node.driver_error:
        layout.label(text=node.driver_error, icon='ERROR')
    if hasattr(bpy.types, 'SOURCEIO_KINORA_OT_generate_drivers'):
        op = layout.operator('sourceio_kinora.generate_drivers', icon='DRIVER')
        op.tree_name, op.flex_rules_node = node.id_data.name, node.name


class SOURCEIO_OT_refresh_flex_drivers(bpy.types.Operator):
    bl_idname = "sourceio.refresh_flex_drivers"
    bl_label = "Refresh flex drivers"
    bl_description = "Rebuild the shape key drivers and sliders from the current flex rules"
    bl_options = {'REGISTER', 'UNDO'}

    tree_name: bpy.props.StringProperty(description='Name of the node tree that holds the Flex rules node',
                                        options={'HIDDEN'})
    node_name: bpy.props.StringProperty(description='Name of the Flex rules node to refresh', options={'HIDDEN'})

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != "SourceIOFlexRulesNode":
            self.report({'ERROR'}, "Flex rules node not found")
            return {'CANCELLED'}
        apply_node_drivers(node)
        if node.driver_error:
            self.report({'ERROR'}, node.driver_error)
            return {'CANCELLED'}
        return {'FINISHED'}


classes = (
    SourceIO_OP_EditFlexSequence, SOURCEIO_OT_refresh_flex_drivers,
    SourceIO_OP_GenerateFlexRules, SourceIO_OP_SyncFlexRules,
    SourceIO_OP_EditFlexGroup, NODE_PT_sourceio_flex_rule_graph,
    NODE_PT_sourceio_flex_group_navigation,
)

_keymap_items = []


def register_keymaps():
    # Blender's Tab (node.group_edit) only handles its built-in tree types; this one takes over in model graphs.
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig is None:  # background mode has no add-on key configuration
        return
    keymap = keyconfig.keymaps.new(name='Node Editor', space_type='NODE_EDITOR')
    item = keymap.keymap_items.new(SourceIO_OP_EditFlexGroup.bl_idname, 'TAB', 'PRESS')
    item.properties.action = 'TOGGLE'
    _keymap_items.append((keymap, item))


def unregister_keymaps():
    for keymap, item in _keymap_items:
        keymap.keymap_items.remove(item)
    _keymap_items.clear()
