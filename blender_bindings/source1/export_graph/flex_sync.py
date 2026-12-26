"""Rebuild the flex rule graphs from the shape keys of their geometry, non-destructively."""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from uuid import uuid4

import bpy
from bpy.app.handlers import persistent

from SourceIO.blender_bindings.source1.export_graph.flex_expressions import (
    covered_shapes, stereo_pairs, stereo_split)
from SourceIO.blender_bindings.source1.export_graph.flex_rules import geometry_objects, mesh_shapes, muted_shape
from SourceIO.blender_bindings.source1.export_graph.resolver import GraphResolver
from SourceIO.blender_bindings.source1.model_export.prop_qc import GeometryRecipe, corrective_parts, flex_reference


# --- consumers and geometry -------------------------------------------------------------------------------------------

def _feeding_nodes(socket, bl_idname):
    """Nodes of one type feeding an input socket, looking through reroutes."""
    for link in socket.links:
        node = link.from_node
        while node.type == 'REROUTE' and node.inputs[0].links:
            node = node.inputs[0].links[0].from_node
        if node.bl_idname == bl_idname:
            yield node


def _bodygroup_geometries(socket):
    """Geometry of every bodygroup choice feeding the Bodygroups input."""
    resolver = GraphResolver()
    for bodygroup in _feeding_nodes(socket, 'SourceIOPropBodygroupNode'):
        for choice in bodygroup.inputs['Choices'].links:
            try:
                geometry = resolver(choice.from_socket)
            except (ValueError, RuntimeError):
                continue
            if isinstance(geometry, GeometryRecipe):
                yield geometry


def _consumer_geometries(node):
    """Geometry of every model entry and bodygroup mesh fed by ``node``.

    ``node``'s Flex Rules linked straight to a Model entry: that entry.
    Linked to a model output (any node with a Models input, so other add-ons'
    outputs too): all its entries and bodygroup choices (SFM can carry flexes
    on bodygroup meshes).
    """
    entries = []
    geometries = []
    output = node.outputs.get('Flex Rules')
    if output is None:
        # Blender 4.5 updates the tree while a node's init is still adding
        # its sockets.
        return []
    pending = list(output.links)
    while pending:
        target = pending.pop().to_node
        if target.type == 'REROUTE':
            pending.extend(target.outputs[0].links)
        elif target.bl_idname == 'SourceIOModelEntryNode':
            entries.append(target)
        elif (models := target.inputs.get('Models')) is not None:
            entries.extend(_feeding_nodes(models, 'SourceIOModelEntryNode'))
            if (bodygroups := target.inputs.get('Bodygroups')) is not None:
                geometries.extend(_bodygroup_geometries(bodygroups))
    for entry in dict.fromkeys(entries):
        try:
            geometries.append(linked_geometry(entry.inputs['Geometry']))
        except (ValueError, RuntimeError):
            continue
    return geometries


def geometry_shapes(geometry):
    """``{mesh object: shape key names}`` of a geometry."""
    return {obj: mesh_shapes(obj) for obj in geometry_objects(geometry) if obj.type == 'MESH'}


def _merged_shapes(geometries):
    shapes = {}
    for geometry in geometries:
        for obj, names in geometry_shapes(geometry).items():
            shapes.setdefault(obj, set()).update(names)
    return shapes


def linked_geometry(socket):
    geometry = GraphResolver()(socket)
    if not isinstance(geometry, GeometryRecipe):
        raise ValueError("Connect a valid Geometry node first")
    return geometry


def _touches(shapes, geometries, changed_keys):
    if any(obj.data in changed_keys or obj.data.shape_keys in changed_keys
           for obj in shapes):
        return True
    for geometry in geometries:
        source = geometry.source
        if source in changed_keys or (isinstance(source, tuple) and any(obj in changed_keys for obj in source)):
            return True
        if isinstance(source, bpy.types.Collection) and any(
                child in changed_keys for child in source.children_recursive):
            return True
    return False


# --- flex group nodes -------------------------------------------------------------------------------------------------

def create_inner_tree(group):
    """Create the empty inner collector tree of a flex rule group node.

    Also used to re-create it after the datablock was deleted.
    """
    inner = bpy.data.node_groups.new(f"Flex rules - {group.name}", 'sourceio.model_definition')
    inner.interface.new_socket(name="Flex Rules", in_out='OUTPUT', socket_type='SourceIOFlexRulesSocket')
    group.node_tree = inner
    sink = inner.nodes.new('NodeGroupOutput')
    sink.location = (930, 0)
    collector = inner.nodes.new('SourceIOFlexRulesNode')
    collector.location = (660, 0)
    collector.group_id = uuid4().hex
    inner.links.new(collector.outputs['Flex Rules'], sink.inputs['Flex Rules'])
    return inner


_repairing = False


def repair_flex_groups(tree):
    """Recreate the inner tree of groups whose datablock was deleted.

    The rules that were in the deleted tree are lost.
    """
    global _repairing
    if _repairing:  # creating the tree updates this tree again before node_tree is assigned
        return
    _repairing = True
    try:
        for node in tuple(tree.nodes):
            # Only nodes that already have their output: the update that fires
            # while init() is still running must not add a second output/tree.
            if (node.bl_idname == 'SourceIOFlexGroupNode'
                    and node.node_tree is None
                    and node.outputs.get('Flex Rules') is not None):
                create_inner_tree(node)
    finally:
        _repairing = False


def migrate_flex_geometry(tree):
    """Drop the Geometry inputs that old flex collectors/groups carried.

    The geometry is now derived from the consumers.
    """
    for node in tuple(tree.nodes):
        if node.bl_idname not in {'SourceIOFlexRulesNode',
                                  'SourceIOFlexGroupNode'}:
            continue
        socket = node.inputs.get('Geometry')
        if socket is not None:
            node.inputs.remove(socket)
        if node.bl_idname != 'SourceIOFlexGroupNode' or node.node_tree is None:
            continue
        inner = node.node_tree
        for item in tuple(inner.interface.items_tree):
            if (getattr(item, 'in_out', '') == 'INPUT'
                    and item.name == 'Geometry'):
                inner.interface.remove(item)
        migrate_flex_geometry(inner)


def groups_for_tree(inner):
    """``(outer tree, group node)`` for every flex group node using ``inner``."""
    for outer in bpy.data.node_groups:
        if outer.bl_idname != 'sourceio.model_definition':
            continue
        for node in outer.nodes:
            if (node.bl_idname == 'SourceIOFlexGroupNode'
                    and node.node_tree == inner):
                yield outer, node


def entry_group(entry):
    socket = entry.inputs.get('Flex Rules')
    while socket is not None and socket.is_linked:
        node = socket.links[0].from_node
        if node.type != 'REROUTE':
            return node if node.bl_idname == 'SourceIOFlexGroupNode' else None
        socket = node.inputs[0]
    return None


# --- rule and controller nodes ----------------------------------------------------------------------------------------

def _name(shape, used):
    base = re.sub(r'[^A-Za-z0-9_]', '_', shape)
    if not base or base[0].isdigit():
        base = '_' + base
    name = base
    suffix = 1
    while name in used:
        name = f'{base}_{suffix}'
        suffix += 1
    used.add(name)
    return name


def new_controller(tree, collector, name, offset, stereo=False):
    controller = tree.nodes.new("SourceIOFlexControllerNode")
    controller.location = (70, -offset * 170)
    controller.control_name = name
    controller.stereo = stereo
    controller.group_id = collector.group_id
    tree.links.new(controller.outputs['Controller'], collector.inputs['Controllers'])
    return controller


def _new_rule(tree, collector, idname, obj, offset, **props):
    """Rule node ``idname`` on ``obj`` with ``props``, linked to the collector (but not yet to its inputs)."""
    rule = tree.nodes.new(idname)
    rule.location = (360, -offset * 170)
    rule.obj = obj
    for name, value in props.items():
        setattr(rule, name, value)
    rule.group_id = collector.group_id
    return rule


def _finish_rule(tree, collector, rule):
    tree.links.new(rule.outputs['Rule'], collector.inputs['Rules'])
    return rule


def make_shape_rule(tree, collector, obj, shape, controller, offset):
    rule = _new_rule(tree, collector, "SourceIOFlexShapeRuleNode", obj, offset, shape_name=shape)
    tree.links.new(controller.outputs['Value'], rule.inputs['Value'])
    return _finish_rule(tree, collector, rule)


def _make_stereo_rule(tree, collector, obj, left, right, controller, offset):
    rule = _new_rule(tree, collector, "SourceIOFlexStereoRuleNode", obj, offset, left_shape=left, right_shape=right)
    tree.links.new(controller.outputs['Value'], rule.inputs['Value'])
    return _finish_rule(tree, collector, rule)


def _make_corrective(tree, collector, obj, shape, controllers, offset):
    rule = _new_rule(tree, collector, "SourceIOFlexCorrectiveRuleNode", obj, offset, shape_name=shape)
    # Multi-input sockets list the newest link first: link in reverse so the
    # product reads in name order.
    for controller in reversed(controllers):
        tree.links.new(controller.outputs['Value'], rule.inputs['Drivers'])
    return _finish_rule(tree, collector, rule)


def _mono_rule(tree, collector, obj, shape, controllers, used, offset):
    """Plain rule on ``shape`` driven by the (shared) controller named after it."""
    key = ('mono', shape)
    controller = controllers.get(key)
    if controller is None:
        controller = controllers[key] = new_controller(tree, collector, _name(shape, used), offset)
    return make_shape_rule(tree, collector, obj, shape, controller, offset)


def create_rules(tree, collector, obj, shapes, controllers, used, offset, all_shapes=()):
    """Create rules (and missing controllers) for new shape keys.

    .L/.R pairs get a stereo rule. ``controllers`` maps ``_controller_key``
    values to existing controller nodes, so the same shape (or stereo pair)
    on several meshes shares one controller. Shapes named after other shape
    keys of the mesh (``all_shapes``), BST style ``A_B``, get a corrective
    rule driven by their parts' controllers. Returns the created rule nodes.
    """
    created = []
    paired = set()
    for stem, sides in sorted(stereo_pairs(shapes).items()):
        key = ('stereo', stem)
        controller = controllers.get(key)
        if controller is None:
            controller = controllers[key] = new_controller(
                tree, collector, _name(stem, used), offset, stereo=True)
        created.append(_make_stereo_rule(tree, collector, obj, sides['L'], sides['R'], controller, offset))
        paired.update(sides.values())
        offset += 1
    correctives = {shape: parts for shape, parts
                   in corrective_parts(set(all_shapes) | set(shapes)).items()
                   if shape in shapes and shape not in paired}
    for shape in sorted(set(shapes) - paired - set(correctives)):
        created.append(_mono_rule(tree, collector, obj, shape, controllers, used, offset))
        offset += 1
    for shape, parts in sorted(correctives.items()):
        drivers = [controllers.get(('mono', part)) for part in parts]
        if any(driver is None for driver in drivers):
            # A part without a controller of its own: leave it a plain shape.
            created.append(_mono_rule(tree, collector, obj, shape, controllers, used, offset))
        else:
            created.append(_make_corrective(tree, collector, obj, shape, drivers, offset))
        offset += 1
    return created


def _controller_key(rule):
    if rule.bl_idname == 'SourceIOFlexStereoRuleNode':
        return 'stereo', (stereo_split(rule.left_shape) or (rule.left_shape,))[0]
    return 'mono', rule.shape_name


def _retarget_sequence(rule, former, replacement):
    for item in rule.shapes:
        if item.shape_name == former:
            item.shape_name = replacement


def _retarget_stereo(rule, former, replacement):
    if rule.left_shape == former:
        rule.left_shape = replacement
    else:
        rule.right_shape = replacement


def _retarget_shape(rule, former, replacement):
    rule.shape_name = replacement


_RETARGETS = {'SourceIOFlexSequenceRuleNode': _retarget_sequence, 'SourceIOFlexStereoRuleNode': _retarget_stereo}


def _retarget(rule, former, replacement):
    _RETARGETS.get(rule.bl_idname, _retarget_shape)(rule, former, replacement)


# --- sync -------------------------------------------------------------------------------------------------------------

_RULE_TYPES = frozenset(('SourceIOFlexShapeRuleNode',
                         'SourceIOFlexStereoRuleNode',
                         'SourceIOFlexCorrectiveRuleNode',
                         'SourceIOFlexSequenceRuleNode'))


class _LinkIndex:
    """``NodeSocket.links`` scans every link of the tree; a sync asks thousands of times, so index them once and
    rebuild only after the sync edits links (``changed``)."""

    def __init__(self, tree):
        self.tree = tree
        self._index = None

    def of(self, socket):
        if self._index is None:
            self._index = {}
            for link in self.tree.links:
                self._index.setdefault(link.from_socket.as_pointer(), []).append(link)
                self._index.setdefault(link.to_socket.as_pointer(), []).append(link)
        return self._index.get(socket.as_pointer(), ())

    def changed(self):
        self._index = None


_syncing = set()


@contextmanager
def sync_paused(tree):
    """Keep ``sync_flex_tree`` from syncing ``tree`` while the block creates its nodes."""
    key = tree.as_pointer()
    _syncing.add(key)
    try:
        yield
    finally:
        _syncing.discard(key)


def _known_shapes(collector):
    """Shapes seen at the previous sync per object name."""
    try:
        return json.loads(collector.known_shapes or '{}')
    except ValueError:
        return {}


class _CollectorSync:
    """One reconciliation of a flex rules collector against the shape keys of its consumers."""

    def __init__(self, tree, collector, links, create):
        self.tree, self.collector, self.links, self.create = tree, collector, links, create
        self.rules = []

    # -- rule bookkeeping

    def _feeds(self, rule):
        """Whether the rule node's Rule output is linked to the collector."""
        return any(link.to_node == self.collector for link in self.links.of(rule.outputs['Rule']))

    def _detach(self, rule):
        """Remove the links from the rule node's Rule output to the collector."""
        for link in tuple(self.links.of(rule.outputs['Rule'])):
            if link.to_node == self.collector:
                self.tree.links.remove(link)
        self.links.changed()

    def _of(self, obj):
        return [rule for rule in self.rules if rule.obj == obj]

    def _needs_review(self, obj):
        return any(rule.needs_review for rule in self._of(obj))

    def _ruled_shapes(self, obj):
        return {shape for rule in self._of(obj) if not rule.orphaned and self._feeds(rule)
                for shape in covered_shapes(rule)}

    # -- steps

    def _adopt_rules(self):
        """Collect the collector's rule nodes, adopting the ones linked to it into its group."""
        collector = self.collector
        for link in self.links.of(collector.inputs['Rules']):
            if link.from_node.bl_idname in _RULE_TYPES:
                link.from_node.group_id = collector.group_id
        self.rules = [node for node in self.tree.nodes
                      if node.bl_idname in _RULE_TYPES and node.group_id == collector.group_id]

    def _current_shapes(self, geometries):
        if geometries:
            return _merged_shapes(geometries)
        return {rule.obj: mesh_shapes(rule.obj) for rule in self.rules
                if rule.obj is not None and rule.obj.type == 'MESH'}

    def _shared_controllers(self):
        """One controller per shape name (or stereo pair): the same shape on several meshes gets one controller,
        one rule each."""
        controllers = {}
        for rule in self.rules:
            if rule.bl_idname == 'SourceIOFlexSequenceRuleNode':
                continue
            value_links = self.links.of(rule.inputs['Value']) if rule.inputs.get('Value') else ()
            if value_links and value_links[0].from_node.bl_idname == 'SourceIOFlexControllerNode':
                controllers.setdefault(_controller_key(rule), value_links[0].from_node)
        return controllers

    def _orphan_objectless(self):
        for rule in self.rules:
            if rule.obj is None:
                self._detach(rule)
                rule.orphaned = True

    def _clear_resolved(self, shapes):
        """Rules whose shapes exist again and that are wired in are neither orphaned nor in need of review."""
        for rule in self.rules:
            if (rule.obj in shapes
                    and set(covered_shapes(rule)) <= shapes[rule.obj]
                    and self._feeds(rule)):
                rule.orphaned = False
                rule.needs_review = False

    def _follow_changes(self, obj, current, old, known):
        """Retarget a renamed shape's rule and orphan the rules of deleted shapes; returns whether the change on
        ``obj`` is ambiguous."""
        ambiguous = self._needs_review(obj)
        removed = set(old) - current
        new = current - set(known[obj.name]) - set(old) if obj.name in known else set()
        # A unique one-for-one change within the same Object is a rename.
        if len(removed) == len(new) == 1 and not ambiguous:
            former, replacement = next(iter(removed)), next(iter(new))
            rule = old[former]
            _retarget(rule, former, replacement)
            self.links.changed()
            rule.orphaned = False
            removed.clear()
        if removed and new:
            ambiguous = True
        for former in removed:
            rule = old[former]
            self._detach(rule)
            rule.orphaned = True
            rule.needs_review = ambiguous
        return ambiguous

    def _reattach_orphans(self, obj, missing):
        """An orphan whose shapes are back (and unruled) retains its authored Value link."""
        for orphan in [rule for rule in self._of(obj) if rule.orphaned]:
            if set(covered_shapes(orphan)) <= missing:
                self.tree.links.new(orphan.outputs['Rule'], self.collector.inputs['Rules'])
                self.links.changed()
                orphan.orphaned = False
                orphan.needs_review = False
                missing.difference_update(covered_shapes(orphan))

    def _sync_object(self, obj, current, old, known, shape_controllers, used):
        """Reconcile the rules of ``obj``; returns its shapes that still have no rule."""
        ambiguous = self._follow_changes(obj, current, old, known)
        missing = current - self._ruled_shapes(obj)
        self._reattach_orphans(obj, missing)
        missing = {shape for shape in missing if not muted_shape(obj, shape)}
        if self.create and missing and not ambiguous:
            enabled = {shape for shape in current if not muted_shape(obj, shape)}
            self.rules.extend(create_rules(self.tree, self.collector, obj, missing, shape_controllers, used,
                                           len(self.rules), enabled))
            self.links.changed()
            missing = set()
        return missing

    def _adopt_controllers(self):
        for link in self.links.of(self.collector.inputs['Controllers']):
            if link.from_node.bl_idname == 'SourceIOFlexControllerNode':
                link.from_node.group_id = self.collector.group_id

    def _link_live_controllers(self):
        """A controller whose directly driven shape rules are all orphaned (shape key deleted) leaves the
        collector; it comes back when one of them is live again. Controllers without rules are untouched."""
        collector, links = self.collector, self.links
        for node in self.tree.nodes:
            if node.bl_idname != 'SourceIOFlexControllerNode' or node.group_id != collector.group_id:
                continue
            sinks = [link.to_node for link in links.of(node.outputs['Value']) if link.to_node.bl_idname in _RULE_TYPES]
            if not sinks:
                continue
            live = any(self._feeds(rule) for rule in sinks)
            controller_links = tuple(link for link in links.of(node.outputs['Controller'])
                                     if link.to_node == collector)
            if live and not controller_links:
                self.tree.links.new(node.outputs['Controller'], collector.inputs['Controllers'])
                links.changed()
            elif not live:
                for link in controller_links:
                    self.tree.links.remove(link)
                links.changed()

    def run(self, changed_keys, geometries):
        collector = self.collector
        geometries = geometries if geometries is not None else _consumer_geometries(collector)
        self._adopt_rules()
        shapes = self._current_shapes(geometries)
        if changed_keys is not None and not _touches(shapes, geometries, changed_keys):
            return
        shape_controllers = self._shared_controllers()
        self._orphan_objectless()
        current_by_obj = dict(shapes)
        for rule in self.rules:
            if rule.obj is not None:
                current_by_obj.setdefault(rule.obj, set())
        self._clear_resolved(shapes)
        active = {obj: {shape: rule for rule in self._of(obj) if self._feeds(rule) for shape in covered_shapes(rule)}
                  for obj in current_by_obj}
        # Shapes seen at the previous sync tell renamed/new keys apart from keys that simply have no rule (those get
        # automatic controllers on export and are only counted here).
        known = _known_shapes(collector)
        known_now, missing_total, warnings = {}, [], []
        used = {node.control_name for node in self.tree.nodes if node.bl_idname == 'SourceIOFlexControllerNode'}
        for obj, current in current_by_obj.items():
            missing = self._sync_object(obj, current, active[obj], known, shape_controllers, used)
            missing_total.extend(f'{obj.name}:{shape}' for shape in sorted(missing))
            if self._needs_review(obj):
                warnings.append(f'{obj.name}: ambiguous shape changes; inspect orphaned rules')
            if obj.type == 'MESH':
                known_now[obj.name] = sorted(current)
        collector.known_shapes = json.dumps(known_now, sort_keys=True)
        collector.missing_shapes = '\n'.join(missing_total)
        self._adopt_controllers()
        self._link_live_controllers()
        collector.sync_warning = '; '.join(dict.fromkeys(warnings))


def sync_flex_tree(tree, changed_keys=None, geometries=None, create=False):
    """Reconcile collectors without altering mesh data or authored wiring.

    The shape keys come from the Model entries that consume the collector's
    Flex Rules (an entry, or every entry of the model output). Unconsumed
    collectors fall back to the objects their rules already target.
    ``geometries`` overrides the lookup (used for collectors inside a group
    node, see below).

    Shape-key renames retarget rules and deleted keys orphan them, but rule
    nodes are only created when ``create`` is set: shapes without a rule are
    listed on the collector and get automatic controllers on export (see
    ``complete_flex_rules``), so deleting a generated rule node sticks.
    """
    if tree.as_pointer() in _syncing:
        return
    if geometries is None:
        owners = tuple(groups_for_tree(tree))
        if owners:
            # A collector inside a group has no consumer of its own: use the
            # group node's consumers.
            for _, group in owners:
                sync_flex_tree(tree, changed_keys, _consumer_geometries(group), create)
            return
    with sync_paused(tree):
        links = _LinkIndex(tree)
        for collector in tuple(tree.nodes):
            if collector.bl_idname == 'SourceIOFlexRulesNode' and collector.group_id:
                _CollectorSync(tree, collector, links, create).run(changed_keys, geometries)


def sync_connected_flex_groups(tree, changed_keys=None, create=False):
    for node in tuple(tree.nodes):
        if (node.bl_idname == 'SourceIOFlexGroupNode'
                and node.node_tree is not None):
            sync_flex_tree(node.node_tree, changed_keys, _consumer_geometries(node), create)


def sync_flex_graph(tree, create=False):
    """Sync ``tree``, its flex groups and the trees containing it; returns the collectors' sync warnings."""
    sync_flex_tree(tree, create=create)
    sync_connected_flex_groups(tree, create=create)
    for outer, _ in groups_for_tree(tree):
        sync_connected_flex_groups(outer, create=create)
    trees = (tree,) + tuple(node.node_tree for node in tree.nodes
                            if node.bl_idname == 'SourceIOFlexGroupNode' and node.node_tree is not None)
    return [node.sync_warning for inner in trees for node in inner.nodes
            if node.bl_idname == 'SourceIOFlexRulesNode' and node.sync_warning]


# --- generating a rule graph from an entry's direct flex controllers ---------------------------------------------------

def read_direct_flex(entry):
    """Validate the direct flex controllers of a Model entry against its geometry's shape keys.

    Returns ``(shapes, controllers, direct_shapes)``; raises ValueError/RuntimeError when the entry can't be
    converted.
    """
    shapes = geometry_shapes(linked_geometry(entry.inputs['Geometry']))
    if not any(shapes.values()):
        raise ValueError('Linked geometry has no shape keys')
    names = [name for obj_shapes in shapes.values() for name in obj_shapes]
    ambiguous = {name for name in names if names.count(name) > 1}
    controllers = list(entry.flex_controllers)
    seen = set()
    for control in controllers:
        if not control.raw_name.strip():
            raise ValueError(f'Controller {control.name!r} has no shape key')
        for raw in (control.raw_name.strip(), control.second_raw_name.strip()):
            if not raw:
                continue
            if raw not in names or raw in seen or raw in ambiguous:
                raise ValueError(f'Invalid or duplicate direct flex shape {raw!r}')
            seen.add(raw)
        flex_reference(control.name.strip())
    if len({control.name.strip() for control in controllers}) != len(controllers):
        raise ValueError('Duplicate direct flex controller names')
    return shapes, controllers, seen


def _add_direct_rules(tree, collector, shapes, controllers):
    """Controllers and shape rules of the direct flex controllers; returns ``(rule count, used names, shared)``."""
    used = set()
    shared = {}
    index = 0
    for old_control in controllers:
        controller = new_controller(tree, collector, old_control.name.strip(), index, old_control.stereo)
        for field in ('eyelid', 'minimum', 'maximum'):
            setattr(controller, field, getattr(old_control, field))
        used.add(controller.control_name)
        for raw, scale in ((old_control.raw_name.strip(), old_control.wrinkle_scale),
                           (old_control.second_raw_name.strip(), old_control.second_wrinkle_scale)):
            if not raw:
                continue
            obj = next(obj for obj, obj_shapes in shapes.items() if raw in obj_shapes)
            make_shape_rule(tree, collector, obj, raw, controller, index).wrinkle_scale = scale
            if not old_control.stereo:
                shared.setdefault(('mono', raw), controller)
            index += 1
    return index, used, shared


def generate_flex_group(entry, shapes, controllers, direct_shapes):
    """Replace the direct flex controllers of ``entry`` by a flex rule group with automatic rules for the other
    shapes (see ``read_direct_flex``); returns the number of generated rules."""
    tree = entry.id_data
    with sync_paused(tree):
        group = tree.nodes.new('SourceIOFlexGroupNode')
        group.location = (entry.location.x - 330, entry.location.y - 100)
        inner = group.node_tree
        with sync_paused(inner):
            collector = next(node for node in inner.nodes if node.bl_idname == 'SourceIOFlexRulesNode')
            tree.links.new(group.outputs['Flex Rules'], entry.inputs['Flex Rules'])
            index, used, shared = _add_direct_rules(inner, collector, shapes, controllers)
            for obj, obj_shapes in shapes.items():
                index += len(create_rules(inner, collector, obj, obj_shapes - direct_shapes, shared, used, index,
                                          obj_shapes))
            entry.flex_controllers.clear()
    return index


# --- depsgraph handlers -----------------------------------------------------------------------------------------------

# Shape key layout (names, mute) or collection members per ID last seen by _shape_key_update
_shape_signatures = {}


def _shape_signature(id_data):
    if isinstance(id_data, bpy.types.Collection):
        return frozenset(obj.name for obj in id_data.all_objects)
    keys = id_data.shape_keys if isinstance(id_data, bpy.types.Mesh) else id_data
    return keys and tuple((block.name, block.mute) for block in keys.key_blocks)


@persistent
def _shape_key_update(scene, depsgraph):
    # Mesh edits (edit mode, sculpting, key values) arrive here many times a second: sync only when what the
    # collectors read changed
    keys = set()
    for update in depsgraph.updates:
        id_data = getattr(update.id, 'original', update.id)
        if not isinstance(id_data, (bpy.types.Key, bpy.types.Mesh, bpy.types.Collection)):
            continue
        signature = _shape_signature(id_data)
        pointer = id_data.as_pointer()
        if _shape_signatures.get(pointer, ...) != signature:
            _shape_signatures[pointer] = signature
            keys.add(id_data)
    if not keys:
        return
    for tree in bpy.data.node_groups:
        if tree.bl_idname == 'sourceio.model_definition':
            sync_flex_tree(tree, keys)


_EXTRA_RANGE_NODES = frozenset(('SourceIOFlexShapeRuleNode', 'SourceIOFlexStereoRuleNode',
                                'SourceIOFlexSequenceRuleNode'))


@persistent
def restore_graph_nodes(_=None):
    """Load handler: migrate sockets and recipe identities on older graphs."""
    _shape_signatures.clear()
    for tree in bpy.data.node_groups:
        if tree.bl_idname == 'sourceio.model_definition':
            # Export graphs are often in no editor; keep them from being dropped on save
            tree.use_fake_user = True
            from SourceIO.blender_bindings.ui.export_nodes.nodes.base_node import PersistentRecipeNode
            for node in tree.nodes:
                if isinstance(node, PersistentRecipeNode):
                    node.ensure_node_id()
                if node.bl_idname in _EXTRA_RANGE_NODES:
                    node.sync_extra_range()
                elif callable(getattr(node, 'ensure_texture_sockets', None)):
                    # VMT nodes saved by an older SourceIO lack newer texture inputs
                    node.ensure_texture_sockets()
                elif callable(getattr(node, 'merge_kind_sockets', None)):
                    # Texture ops saved with separate texture and channel sockets
                    node.merge_kind_sockets()


def register_flex_sync():
    handlers = bpy.app.handlers.depsgraph_update_post
    if _shape_key_update not in handlers:
        handlers.append(_shape_key_update)
    handlers = bpy.app.handlers.load_post
    if restore_graph_nodes not in handlers:
        handlers.append(restore_graph_nodes)
    # Add-on registration runs with restricted bpy.data.
    if not bpy.app.timers.is_registered(restore_graph_nodes):
        bpy.app.timers.register(restore_graph_nodes, first_interval=0)


def unregister_flex_sync():
    handlers = bpy.app.handlers.depsgraph_update_post
    if _shape_key_update in handlers:
        handlers.remove(_shape_key_update)
    handlers = bpy.app.handlers.load_post
    if restore_graph_nodes in handlers:
        handlers.remove(restore_graph_nodes)
    if bpy.app.timers.is_registered(restore_graph_nodes):
        bpy.app.timers.unregister(restore_graph_nodes)
