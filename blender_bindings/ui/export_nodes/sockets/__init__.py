"""Socket types for the Source 1 model-definition node tree."""

import bpy
from bpy.types import NodeSocket


class _LabelSocket:
    """Draws the socket name in the colour ``circle_color``; sockets with a value override ``draw``."""
    circle_color = (1.0, 1.0, 1.0, 1.0)

    def draw(self, context, layout, node, text):
        layout.label(text=text)

    def draw_color(self, context, node):
        return self.circle_color


class _ValueSocket(_LabelSocket):
    """An unlinked input socket edits the property ``value_prop`` on its node."""
    value_prop = 'default_value'
    slider = False

    def draw(self, context, layout, node, text):
        if self.is_output or self.is_linked:
            layout.label(text=text)
        else:
            layout.prop(self, self.value_prop, text=text, slider=self.slider)


class SourceIOObjectSocket(_LabelSocket, NodeSocket):
    """A mesh object that goes into the model"""
    bl_idname = 'SourceIOObjectSocket'
    bl_label = 'Object socket'
    type = 'OBJECT'
    circle_color = (0.2, 0.2, 0.2, 1.0)


class SourceIOBodygroupSocket(_LabelSocket, NodeSocket):
    """A bodygroup: a set of alternative meshes, one of which is shown at a time ($bodygroup)"""
    bl_idname = 'SourceIOBodygroupSocket'
    bl_label = 'Bodygroup socket'
    type = 'BODYGROUP'
    circle_color = (0.5, 0.2, 0.2, 1.0)


class SourceIOMaterialSocket(_ValueSocket, NodeSocket):
    """A material for the model; unlinked, pick one here"""
    bl_idname = 'SourceIOMaterialSocket'
    bl_label = 'Material socket'
    type = 'MATERIAL'
    material: bpy.props.PointerProperty(name='Material', type=bpy.types.Material,
                                        description='Blender material used when nothing is connected')
    value_prop = 'material'
    circle_color = (1.0, 0.2, 1.0, 1.0)


class SourceIOSkinGroupSocket(_LabelSocket, NodeSocket):
    """A skin group: a set of material replacements the model can switch between ($texturegroup)"""
    bl_idname = 'SourceIOSkinGroupSocket'
    bl_label = 'Skin group socket'
    type = 'SKINGROUP'
    circle_color = (1, 0.8, 0.2, 1.0)


class SourceIOTextureSocket(_LabelSocket, NodeSocket):
    """Texture pixels (RGB or RGBA) passed between texture nodes"""
    bl_idname = 'SourceIOTextureSocket'
    bl_label = 'Texture socket'
    type = 'TEXTURE'
    circle_color = (1.0, 0.2, 1.0, 1.0)


class SourceIOTextureChannelSocket(_ValueSocket, NodeSocket):
    """A single greyscale channel passed between texture nodes; unlinked, a constant value"""
    bl_idname = 'SourceIOTextureChannelSocket'
    bl_label = 'Texture Channel socket'
    type = 'TEXTURE_CHANNEL'
    default_value: bpy.props.FloatProperty(
        name='Default Value',
        description='Default channel value when no texture is connected',
        default=0.0, soft_min=0.0, soft_max=1.0, subtype='FACTOR', precision=3,
    )
    circle_color = (0.5, 0.5, 0.5, 1.0)


class SourceIOTextureOrChannelSocket(_ValueSocket, NodeSocket):
    """A texture or a channel; the node works on whichever kind is connected"""
    bl_idname = 'SourceIOTextureOrChannelSocket'
    bl_label = 'Texture or Channel socket'
    type = 'TEXTURE_OR_CHANNEL'
    default_value: bpy.props.FloatProperty(
        name='Default Value',
        description='Constant channel value when nothing is connected',
        default=0.0,
    )
    circle_color = (0.75, 0.35, 0.75, 1.0)
    _KIND_COLORS = {'TEXTURE': SourceIOTextureSocket.circle_color,
                    'CHANNEL': SourceIOTextureChannelSocket.circle_color}

    def _kind(self):
        from SourceIO.blender_bindings.source1.export_graph.resolver import socket_kind
        return socket_kind(self)

    def draw(self, context, layout, node, text):
        if self.is_output or self.is_linked:
            kind = self._kind()
            layout.label(text=f'{text} ({kind.title()})' if kind else text)
        else:
            layout.prop(self, 'default_value', text=text)

    def draw_color(self, context, node):
        return self._KIND_COLORS.get(self._kind(), self.circle_color)


class SourceIOFactorSocket(_ValueSocket, NodeSocket):
    """A number from 0 to 1 typed on the node"""
    # A custom socket gets no slider range from NodeSocketFloatFactor, hence its own property
    bl_idname = 'SourceIOFactorSocket'
    bl_label = 'Factor socket'
    default_value: bpy.props.FloatProperty(name='Value', default=0.0, min=0.0, max=1.0, subtype='FACTOR',
                                           description='Value from 0 to 1 used when nothing is connected')
    slider = True
    circle_color = (0.63, 0.63, 0.63, 1.0)


class SourceIOTextureVtfSocket(_LabelSocket, NodeSocket):
    """A finished VTF texture, ready to be written and used by a material ($basetexture and similar)"""
    bl_idname = 'SourceIOTextureVtfSocket'
    bl_label = 'VTF Texture socket'
    type = 'TEXTURE_VTF'
    circle_color = (0.3, 0.2, 1.0, 1.0)
