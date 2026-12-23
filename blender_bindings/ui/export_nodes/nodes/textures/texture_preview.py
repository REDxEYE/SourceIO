import bpy
import numpy as np

from SourceIO.blender_bindings.source1.model_export.material_assets import ClampedTexture, bake_procedural
from SourceIO.blender_bindings.source1.export_graph.resolver import GraphResolver
from SourceIO.blender_bindings.ui.export_nodes.nodes.base_node import (
    SourceIOTextureTreeNode)


class SourceIO_OP_EvaluatePreview(bpy.types.Operator):
    bl_idname = "sourceio.evaluate_texture_preview"
    bl_label = "Evaluate texture preview"
    bl_description = "Evaluate the connected texture and write it into the preview node's image"

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return bool(space and space.type == 'NODE_EDITOR'
                    and space.edit_tree
                    and space.edit_tree.bl_idname
                    == 'sourceio.model_definition')

    def execute(self, context: bpy.types.Context):
        tree = context.space_data.edit_tree
        active = context.active_node
        if active and active.bl_idname == "SourceIOTexturePreviewNode":
            previews = [active]
        else:
            previews = [node for node in tree.nodes
                        if node.bl_idname == "SourceIOTexturePreviewNode"]
        resolver = GraphResolver()
        try:
            for node in previews:
                inputs = {}
                for socket in node.inputs:
                    if not socket.is_linked:
                        continue
                    value = resolver(socket)
                    if isinstance(value, ClampedTexture):
                        value = value.value
                    inputs[socket.name] = resolver.pixels_for(value)
                node.process(bake_procedural(inputs))
        except (ValueError, OSError, RuntimeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {"FINISHED"}


# Preview pixels by display mode: (rgb, alpha) -> RGBA. Alpha is opaque unless shown.
_DISPLAY_PIXELS = {
    "ALPHA": lambda rgb, alpha: np.stack((alpha, alpha, alpha, np.ones_like(alpha)), axis=-1),
    "RGB": lambda rgb, alpha: np.concatenate((rgb, np.ones_like(alpha)[..., None]), axis=-1),
    "RGBA": lambda rgb, alpha: np.concatenate((rgb, alpha[..., None]), axis=-1),
}


def _texture_pixels(texture, display):
    alpha = texture[..., 3] if texture.shape[-1] == 4 else np.ones(texture.shape[:2], np.float32)
    # Exported VTFs clamp to 0..1; show the same values.
    return np.clip(_DISPLAY_PIXELS[display](texture[..., :3], alpha), 0.0, 1.0).astype(np.float32)


def _channel_pixels(channel):
    """Grayscale RGBA of a row or image of values; None when ``channel`` is neither."""
    if not isinstance(channel, np.ndarray) or channel.ndim not in (1, 2):
        return None
    if channel.ndim == 1:
        channel = channel[np.newaxis, :]
    return np.stack((channel, channel, channel, np.ones_like(channel)), axis=-1)


class SourceIOTexturePreviewNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIOTexturePreviewNode"
    bl_label = "Texture Preview"
    bl_description = "Show the connected texture or channel as an image in Blender"
    bl_icon = "TEXTURE"

    display: bpy.props.EnumProperty(name="Show", description="Which channels the preview image shows", items=(
        ("RGB", "RGB", "Color channels at full opacity, like VTF viewers and "
                       "the engine sample them"),
        ("ALPHA", "Alpha", "Alpha channel as grayscale"),
        ("RGBA", "RGBA", "Color with alpha as transparency"),
    ), default="RGB")

    preview_image: bpy.props.PointerProperty(type=bpy.types.Image, options={'HIDDEN'},
                                             description="Image the preview is written to")

    def copy(self, node):
        self.preview_image = None

    def init(self, context):
        self.inputs.new("SourceIOTextureSocket", "texture")
        self.inputs.new("SourceIOTextureChannelSocket", "channel")

    def draw_buttons(self, context, layout):
        layout.label(text="Preview the texture connected to the input.")
        layout.prop(self, "display", expand=True)
        layout.operator(SourceIO_OP_EvaluatePreview.bl_idname,
                        text="Update Preview")

    def process(self, inputs: dict) -> None:
        """Write the input into this node's preview Image."""
        texture = inputs.get("texture")
        if isinstance(texture, np.ndarray) and texture.ndim == 3 and texture.shape[-1] in (3, 4):
            img_data = _texture_pixels(texture, self.display)
        else:
            img_data = _channel_pixels(inputs.get("channel"))
            if img_data is None:
                return None

        image = self.preview_image
        height, width = img_data.shape[:2]
        if image is None:
            name = f"SOURCE_NODES__Texture Preview {self.id_data.name} {self.name}"
            image = bpy.data.images.new(name, width=width, height=height,
                                        alpha=True)
            self.preview_image = image
        elif tuple(image.size) != (width, height):
            image.scale(width, height)
        image.pixels.foreach_set(img_data.ravel())
        image.update()
        return None
