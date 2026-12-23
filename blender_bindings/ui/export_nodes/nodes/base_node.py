from uuid import uuid4

import bpy
from bpy.types import Node


def draw_bone_prop(layout, node, name, armature, text=None):
    """A bone name field: a picker over the armature's bones, or a plain text field without an armature."""
    if armature is not None:
        layout.prop_search(node, name, armature.data, "bones", text=text)
    else:
        layout.prop(node, name, text=text)


def tag_redraw(area_type):
    """Redraw every area of a type (``'NODE_EDITOR'``, ``'VIEW_3D'``) in all windows."""
    for window in getattr(bpy.context.window_manager, "windows", ()):
        for area in window.screen.areas:
            if area.type == area_type:
                area.tag_redraw()


class SourceIOModelTreeNode:
    @classmethod
    def poll(cls, ntree):
        return ntree.bl_idname == 'sourceio.model_definition'


class PersistentRecipeNode:
    """Save recipe provenance on the producer, not in a graph traversal."""

    def ensure_node_id(self):
        node_id = self.get('sourceio_node_id', '')
        if not node_id and self.id_data.is_editable:
            node_id = self['sourceio_node_id'] = str(uuid4())
        return node_id

    def copy(self, source):
        self['sourceio_node_id'] = str(uuid4())


class SourceIOTextureTreeNode(Node, SourceIOModelTreeNode):
    pass
