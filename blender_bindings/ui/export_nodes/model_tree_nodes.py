from contextlib import contextmanager

from bpy.types import NodeTree

# Trees whose update() is paused (as_pointer), see paused_updates.
_paused = set()


@contextmanager
def paused_updates(*trees):
    """Skip the update of ``trees`` while the block builds or edits them, then run it once.

    Blender runs a tree's update after every node, link and property change, and each one checks
    the whole tree, so building a large graph node by node is quadratic. Blocks may nest; a tree
    paused by an outer block updates when that block ends.
    """
    keys = [(tree, tree.as_pointer()) for tree in trees]
    started = [(tree, key) for tree, key in keys if key not in _paused]
    _paused.update(key for _, key in started)
    try:
        yield
    finally:
        _paused.difference_update(key for _, key in started)
        for tree, _ in started:
            tree.update()


class SourceIO_NT_ModelTree(NodeTree):
    bl_idname = 'sourceio.model_definition'
    bl_label = "SourceIO model definition"
    bl_icon = 'NODETREE'

    def update(self):
        if self.as_pointer() in _paused:
            return
        if not self.use_fake_user:
            # Export graphs are often in no editor; keep them from being dropped on save
            self.use_fake_user = True
        from SourceIO.blender_bindings.source1.export_graph.flex_sync import (
            migrate_flex_geometry, repair_flex_groups,
            sync_connected_flex_groups, sync_flex_tree)
        from SourceIO.blender_bindings.source1.export_graph.tree_migrations import add_missing_inputs, fix_links
        from SourceIO.blender_bindings.source1.export_graph.rig_graph import migrate_rig_nodes
        repair_flex_groups(self)
        migrate_flex_geometry(self)
        migrate_rig_nodes(self)
        add_missing_inputs(self)
        fix_links(self)
        # Topology changes may add/remove a geometry or rule link without a
        # Key update.
        sync_flex_tree(self)
        sync_connected_flex_groups(self)
