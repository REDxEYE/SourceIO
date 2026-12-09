"""Source 1 prop VMT/VTF graph nodes. All effects are returned as recipes."""

from dataclasses import dataclass
from typing import Any, Callable

import bpy
from bpy.types import Node

from SourceIO.blender_bindings.source1.export_graph.vmt_recipe import (
    DETAIL_PARAMS, ENVMAP_PARAMS, NORMAL_ALPHA_MASK, PHONG_TINT_PARAMS, RNA_DEFAULT, UNLIT_PARAMS, UV_SLOTS,
    VERTEX_LIT_PARAMS, Param, autofill_vmt_path, fresnel_enabled, linked_recipe, material_recipe, phong_enabled,
    phong_exponent_linked, rim_mask_available, rimlight_enabled, uv_params, vector)
from SourceIO.blender_bindings.source1.model_export.material_assets import (
    BinaryArtifact, ExternalTextureSourceRecipe, ImageSourceRecipe, VTFRecipe, material_asset_path, render_vtf)
from .base_node import SourceIOModelTreeNode


_FORMAT_ITEMS = [(name, name, '') for name in (
    'DXT1', 'DXT3', 'DXT5', 'RGBA8888', 'RGB888', 'BGR888',
    'RGB565', 'BGR565', 'ABGR8888', 'ARGB8888', 'BGRA4444',
    'BGRA5551', 'BGRX5551', 'BGRX8888', 'I8', 'IA88', 'A8')]
_FILTER_ITEMS = [(name, name, '') for name in (
    'POINT', 'BOX', 'TRIANGLE', 'QUADRATIC', 'CUBIC', 'CATROM',
    'MITCHELL', 'GAUSSIAN', 'SINC', 'BESSEL', 'HANNING',
    'HAMMING', 'BLACKMAN', 'KAISER')]


class SourceIOImageSourceNode(Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOImageSourceNode'
    bl_label = 'Image Source'

    image: bpy.props.PointerProperty(name='Image', type=bpy.types.Image)

    def init(self, context):
        self.outputs.new('SourceIOTextureSocket', 'Texture')

    def draw_buttons(self, context, layout):
        layout.prop(self, 'image')

    def recipe(self, resolve=None) -> ImageSourceRecipe:
        if self.image is None:
            raise ValueError('Image Source requires a Blender Image')
        return ImageSourceRecipe(self.image)


class SourceIOExternalTextureNode(Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOExternalTextureNode'
    bl_label = 'External Texture Source'

    source_path: bpy.props.StringProperty(name='Image / VTF file',
                                          subtype='FILE_PATH')

    def init(self, context):
        self.outputs.new('SourceIOTextureSocket', 'Texture')

    def draw_buttons(self, context, layout):
        layout.prop(self, 'source_path')

    def recipe(self, resolve=None) -> ExternalTextureSourceRecipe:
        if not self.source_path.strip():
            raise ValueError('External Texture Source requires an image or '
                             'VTF file path')
        return ExternalTextureSourceRecipe(self.source_path)


class SourceIOExternalVTFNode(Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOExternalVTFNode'
    bl_label = 'External VTF'

    vtf_name: bpy.props.StringProperty(
        name='VTF path under materials',
        description='Reference an existing game texture without copying or exporting it')

    def init(self, context):
        self.outputs.new('SourceIOTextureVtfSocket', 'VTF')

    def draw_buttons(self, context, layout):
        layout.prop(self, 'vtf_name')

    def recipe(self, resolve=None) -> VTFRecipe:
        path = material_asset_path(self.vtf_name, '.vtf')
        return VTFRecipe(BinaryArtifact(path, b''), external=True)


class SourceIOVTFOutputNode(Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOVTFOutputNode'
    bl_label = 'VTF Output'

    vtf_name: bpy.props.StringProperty(name='VTF path under materials',
                                       default='models/props/texture.vtf')
    img_format: bpy.props.EnumProperty(name='Format', items=_FORMAT_ITEMS,
                                       default='DXT5')
    generate_mipmaps: bpy.props.BoolProperty(name='Generate mipmaps',
                                             default=True)
    mip_filter: bpy.props.EnumProperty(name='Mipmap filter',
                                       items=_FILTER_ITEMS, default='CATROM')
    is_normal: bpy.props.BoolProperty(name='Normal map (linear)',
                                      default=False)
    clamp_s: bpy.props.BoolProperty(
        name='Clamp S (U)', description='Clamp horizontal texture coordinates instead of wrapping')
    clamp_t: bpy.props.BoolProperty(
        name='Clamp T (V)', description='Clamp vertical texture coordinates instead of wrapping')
    linear_space: bpy.props.BoolProperty(
        name='Linear space', default=True,
        description='Write the image values unchanged without the SRGB '
                    'flag, as vtex does. Off converts colours from linear '
                    'to sRGB and flags the VTF SRGB, which looks washed out '
                    'for ordinary 8-bit images')
    resize_warning: bpy.props.StringProperty()

    def init(self, context):
        self.width = 220
        self.inputs.new('SourceIOTextureSocket', 'Texture')
        self.outputs.new('SourceIOTextureVtfSocket', 'VTF')

    def draw_buttons(self, context, layout):
        layout.prop(self, 'vtf_name')
        layout.prop(self, 'img_format')
        layout.prop(self, 'generate_mipmaps')
        if self.generate_mipmaps:
            layout.prop(self, 'mip_filter')
        layout.prop(self, 'is_normal')
        if not self.is_normal:
            layout.prop(self, 'linear_space')
        row = layout.row(align=True)
        row.prop(self, 'clamp_s')
        row.prop(self, 'clamp_t')

    def recipe(self, resolve) -> VTFRecipe:
        source = linked_recipe(self.inputs['Texture'], resolve)
        if source is None:
            raise ValueError('VTF Output requires a linked Image, external '
                             'file, or pixel array')
        warnings = []
        result = render_vtf(source, self.vtf_name, self.img_format,
                            self.mip_filter, self.generate_mipmaps,
                            self.is_normal, self.linear_space,
                            on_resize=warnings.append,
                            clamp_s=self.clamp_s, clamp_t=self.clamp_t)
        self.resize_warning = warnings[0] if warnings else ''
        return result


@dataclass(frozen=True)
class Show:
    """Draw ``prop`` in a shader box, optionally only while ``when(node)`` holds."""
    prop: str
    when: Callable[[Any], bool] | None = None

    def draw(self, node, box):
        if self.when is None or self.when(node):
            box.prop(node, self.prop)


@dataclass(frozen=True)
class Note(Show):
    """Draw a label instead of a property (``prop`` holds the text)."""

    def draw(self, node, box):
        if self.when is None or self.when(node):
            box.label(text=self.prop)


def shows(*props) -> tuple[Show, ...]:
    return tuple(Show(prop) for prop in props)


def shown(params) -> tuple[Show, ...]:
    return shows(*(param.prop for param in params))


def uv_ui(slots) -> tuple[Show, ...]:
    rows = []
    for slot in slots:
        enabled = lambda node, slot=slot: getattr(node, slot + '_uv_enabled')
        rows.append(Show(slot + '_uv_enabled'))
        rows.extend(Show(f'{slot}_uv_{suffix}', enabled) for suffix in ('scale', 'rotation', 'offset'))
    return tuple(rows)


def _update_socket_visibility(node, context):
    node._sync_socket_visibility()


_DEFAULT_VMT_PATH = 'models/props/material.vmt'


class _VMTNodeMixin:
    """Shared Blender controls for Source 1 shaders; the recipe is built in ``export_graph.vmt_recipe``.

    Blender registers annotated RNA properties on concrete Node classes. Their
    annotations are copied to each concrete class below, not registered here.
    """
    mat: bpy.props.PointerProperty(name='Blender material',
                                   type=bpy.types.Material,
                                   update=lambda self, context: self.autofill_vmt_path())
    vmt_path: bpy.props.StringProperty(name='VMT path under materials',
                                       default=_DEFAULT_VMT_PATH)

    def autofill_vmt_path(self):
        if self.mat is None or self.vmt_path != _DEFAULT_VMT_PATH:
            return
        path = autofill_vmt_path(self)
        if path is not None:
            self.vmt_path = path

    model: bpy.props.BoolProperty(name='$model', default=True)
    translucent: bpy.props.BoolProperty(name='$translucent')
    alphatest: bpy.props.BoolProperty(name='$alphatest')
    alphatest_reference: bpy.props.FloatProperty(name='$alphatestreference',
                                                 default=0.5, min=0, max=1)
    nocull: bpy.props.BoolProperty(name='$nocull')
    selfillum: bpy.props.BoolProperty(name='$selfillum')
    additive: bpy.props.BoolProperty(name='$additive')
    vertex_color: bpy.props.BoolProperty(name='$vertexcolor')
    vertex_alpha: bpy.props.BoolProperty(name='$vertexalpha')
    alpha: bpy.props.FloatProperty(name='$alpha', default=1.0, min=0, max=1)
    halflambert: bpy.props.BoolProperty(name='$halflambert')
    rimlight: bpy.props.BoolProperty(name='$rimlight')
    rimlight_boost: bpy.props.FloatProperty(name='$rimlightboost',
                                            default=1.0, min=0)
    rimlight_exponent: bpy.props.FloatProperty(name='$rimlightexponent',
                                               default=4.0, min=0)
    phong_fresnel_enabled: bpy.props.BoolProperty(name='$phongfresnelranges')
    phong_fresnel_ranges: bpy.props.FloatVectorProperty(
        name='Phong Fresnel ranges', size=3, default=(0.0, 0.5, 1.0), min=0)
    phong: bpy.props.BoolProperty(name='$phong')
    phong_boost: bpy.props.FloatProperty(name='$phongboost', default=1.0,
                                         min=0)
    phong_exponent: bpy.props.FloatProperty(name='$phongexponent',
                                            default=5.0, min=0)
    phong_tint: bpy.props.FloatVectorProperty(
        name='$phongtint', size=3, default=(1, 1, 1), min=0, subtype='COLOR')
    phong_albedo_tint: bpy.props.BoolProperty(
        name='$phongalbedotint',
        description='Tint phong by the base texture, masked by exponent '
                    'texture G. Ignored by the engine when $phongtint is set')
    rim_mask: bpy.props.BoolProperty(
        name='$rimmask',
        description='Mask the rim light by the exponent texture alpha')
    blend_tint_by_base_alpha: bpy.props.BoolProperty(
        name='$blendtintbybasealpha',
        description='Apply $color2 only where the base texture alpha is '
                    'white; the phong albedo tint still reads the untinted '
                    'base')

    def _normal_alpha_envmap_mask(self):
        if 'normal_alpha_envmap_mask' in self:
            return bool(self['normal_alpha_envmap_mask'])
        shader = self.shader_name.strip() if self.shader_editable else self.vmt_shader
        normal = self.inputs.get('Normal texture')
        env_mask = self.inputs.get('Environment mask')
        return (shader.casefold() == 'vertexlitgeneric' and self.phong
                and normal is not None and normal.is_linked and not (env_mask and env_mask.is_linked))

    normal_alpha_envmap_mask: bpy.props.BoolProperty(
        name='$normalmapalphaenvmapmask',
        description='Use bumpmap alpha as the environment mask. Automatically enabled for '
                    'VertexLitGeneric Phong with a linked normal and no separate environment mask',
        get=_normal_alpha_envmap_mask,
        set=lambda self, value: self.__setitem__('normal_alpha_envmap_mask', value))
    envmap: bpy.props.StringProperty(name='$envmap')
    envmap_tint: bpy.props.FloatVectorProperty(
        name='$envmaptint', size=3, default=(1, 1, 1), min=0,
        subtype='COLOR')
    envmap_contrast: bpy.props.FloatProperty(name='$envmapcontrast',
                                             default=0.0)
    envmap_saturation: bpy.props.FloatProperty(name='$envmapsaturation',
                                               default=1.0, min=0)
    color: bpy.props.FloatVectorProperty(name='$color2', size=3,
                                         default=(1, 1, 1), min=0, max=1,
                                         subtype='COLOR')
    detail_blend_factor: bpy.props.FloatProperty(name='$detailblendfactor',
                                                 default=1.0)
    detail_blend_mode: bpy.props.IntProperty(name='$detailblendmode',
                                             default=0, min=0)
    detail_scale: bpy.props.FloatProperty(name='$detailscale', default=4.0)
    eyeball_radius: bpy.props.FloatProperty(name='$eyeballradius',
                                            default=0.5, min=0)
    dilation: bpy.props.FloatProperty(name='$dilation', default=0.5, min=0)
    parallax_strength: bpy.props.FloatProperty(name='$parallaxstrength',
                                               default=0.25)
    pupil: bpy.props.FloatProperty(name='$pupil', default=0.0, min=0)
    refract_amount: bpy.props.FloatProperty(name='$refractamount',
                                            default=0.0)
    refract_tint: bpy.props.FloatVectorProperty(
        name='$refracttint', size=3, default=(1, 1, 1), min=0,
        subtype='COLOR')
    blur_amount: bpy.props.FloatProperty(name='$bluramount', default=0.0,
                                         min=0)
    raw_parameters: bpy.props.PointerProperty(
        name='Ordered raw VMT KV entries', type=bpy.types.Text)
    proxy_parameters: bpy.props.PointerProperty(name='Proxy KV entries',
                                                type=bpy.types.Text)

    show_textures: bpy.props.BoolProperty(
        name='Textures', default=True, update=_update_socket_visibility)
    show_surface: bpy.props.BoolProperty(
        name='Surface / Alpha', default=True,
        update=_update_socket_visibility)
    show_normal: bpy.props.BoolProperty(
        name='Normal', default=True, update=_update_socket_visibility)
    show_phong: bpy.props.BoolProperty(
        name='Phong', default=False, update=_update_socket_visibility)
    show_uv: bpy.props.BoolProperty(
        name='UV transforms', default=False,
        update=_update_socket_visibility)
    show_environment: bpy.props.BoolProperty(
        name='Environment / Mask', default=False,
        update=_update_socket_visibility)
    show_specific: bpy.props.BoolProperty(
        name='Shader-specific', default=True,
        update=_update_socket_visibility)
    show_raw: bpy.props.BoolProperty(
        name='Raw / Proxies', default=False,
        update=_update_socket_visibility)

    base_uv_enabled: bpy.props.BoolProperty(name='$basetexturetransform')
    base_uv_scale: bpy.props.FloatVectorProperty(name='Base UV scale',
                                                 size=2, default=(1, 1))
    base_uv_rotation: bpy.props.FloatProperty(name='Base UV rotation',
                                              default=0)
    base_uv_offset: bpy.props.FloatVectorProperty(name='Base UV translation',
                                                  size=2)
    normal_uv_enabled: bpy.props.BoolProperty(name='$bumptransform')
    normal_uv_scale: bpy.props.FloatVectorProperty(name='Normal UV scale',
                                                   size=2, default=(1, 1))
    normal_uv_rotation: bpy.props.FloatProperty(name='Normal UV rotation',
                                                default=0)
    normal_uv_offset: bpy.props.FloatVectorProperty(
        name='Normal UV translation', size=2)
    detail_uv_enabled: bpy.props.BoolProperty(name='$detailtexturetransform')
    detail_uv_scale: bpy.props.FloatVectorProperty(name='Detail UV scale',
                                                   size=2, default=(1, 1))
    detail_uv_rotation: bpy.props.FloatProperty(name='Detail UV rotation',
                                                default=0)
    detail_uv_offset: bpy.props.FloatVectorProperty(
        name='Detail UV translation', size=2)

    # What a shader declares: texture inputs (group, visible socket label, VMT texture parameter), the boxes it
    # draws with their rows (a box's rows are in draw order), and the typed VMT parameters in output order.
    texture_slots = ()
    vmt_ui = {}
    vmt_params = ()
    vmt_shader = ''
    shader_editable = False

    def init(self, context):
        self.width = 250
        for _, label, _ in self.texture_slots:
            self.inputs.new('SourceIOTextureVtfSocket', label)
        self.outputs.new('SourceIOMaterialSocket', 'Material')
        self._sync_socket_visibility()

    def _sync_socket_visibility(self):
        for group, label, _ in self.texture_slots:
            socket = self.inputs.get(label)
            if socket is not None:
                hidden = (not getattr(self, 'show_' + group)
                          and not socket.is_linked)
                if socket.hide != hidden:
                    socket.hide = hidden

    def ensure_texture_sockets(self):
        """Add the texture inputs this shader gained since the node was saved, each in its place."""
        for index, (_, label, _) in enumerate(self.texture_slots):
            if self.inputs.get(label) is None:
                self.inputs.new('SourceIOTextureVtfSocket', label)
                self.inputs.move(len(self.inputs) - 1, index)
        self._sync_socket_visibility()

    def update(self):
        self._sync_socket_visibility()

    def draw_buttons(self, context, layout):
        layout.prop(self, 'mat')
        layout.prop(self, 'vmt_path')
        layout.operator('sourceio.sync_vmt',
                        icon='FILE_REFRESH').material_node = self.name
        if self.shader_editable:
            layout.prop(self, 'shader_name')
        for group, rows in self.vmt_ui.items():
            expanded = getattr(self, 'show_' + group)
            box = layout.box()
            row = box.row()
            row.prop(self, 'show_' + group, emboss=False,
                     icon='TRIA_DOWN' if expanded else 'TRIA_RIGHT')
            if not expanded:
                continue
            for socket_group, label, _ in self.texture_slots:
                socket = self.inputs.get(label)
                if socket_group == group and socket is not None:
                    state = 'linked' if socket.is_linked else 'unlinked'
                    box.label(text=f'{label}: {state}')
            for item in rows:
                item.draw(self, box)

    def recipe(self, resolve):
        return material_recipe(self, resolve)


_BASE_DETAIL = (('textures', 'Base texture', '$basetexture'),
                ('textures', 'Detail texture', '$detail'))
_NORMAL = (('normal', 'Normal texture', '$bumpmap'),)
_ENV_MASK = (('environment', 'Environment mask', '$envmapmask'),)
_SELFILLUM_MASK = (('surface', 'Self-illumination mask', '$selfillummask'),)
_UV_BASE_DETAIL = ('base', 'detail')
_UV_BASE = ('base',)

_DETAIL_UI = shown(DETAIL_PARAMS)
_SURFACE_UI = (shows('model', 'translucent', 'alphatest')
               + (Show('alphatest_reference', lambda node: node.alphatest),)
               + shows('nocull', 'selfillum', 'color'))
_UNLIT_SURFACE_UI = shows('additive', 'vertex_color', 'vertex_alpha', 'alpha')
_VERTEX_LIT_SURFACE_UI = shows('halflambert', 'blend_tint_by_base_alpha')
_PHONG_UI = (Show('phong'),) + tuple(Show(prop, phong_enabled)
                                     for prop in ('phong_boost', 'phong_exponent', 'phong_tint'))
_VERTEX_LIT_PHONG_UI = _PHONG_UI + (
    Note('$phongexponent omitted: exponent texture linked', phong_exponent_linked),
    Show('phong_albedo_tint', phong_exponent_linked),
    Show('phong_fresnel_enabled', phong_enabled),
    Show('phong_fresnel_ranges', fresnel_enabled),
    Show('rimlight', phong_enabled),
    Show('rimlight_boost', rimlight_enabled),
    Show('rimlight_exponent', rimlight_enabled),
    Show('rim_mask', rim_mask_available))
_ENV_UI = shows('envmap') + shown(ENVMAP_PARAMS)
_RAW_UI = shows('raw_parameters', 'proxy_parameters')

_EYE_REFRACT_PARAMS = (Param('$eyeballradius', 'eyeball_radius', default=RNA_DEFAULT),
                       Param('$dilation', 'dilation', default=RNA_DEFAULT),
                       Param('$parallaxstrength', 'parallax_strength', default=RNA_DEFAULT))
_EYES_PARAMS = (Param('$eyeballradius', 'eyeball_radius', default=RNA_DEFAULT),
                Param('$pupil', 'pupil', default=RNA_DEFAULT))
_REFRACT_PARAMS = (Param('$refractamount', 'refract_amount', default=RNA_DEFAULT),
                   Param('$bluramount', 'blur_amount', default=RNA_DEFAULT),
                   Param('$refracttint', 'refract_tint', vector, (1, 1, 1)))


class SourceIOVertexLitGenericVMTNode(_VMTNodeMixin, Node,
                                      SourceIOModelTreeNode):
    bl_idname = 'SourceIOVertexLitGenericVMTNode'
    bl_label = 'VMT VertexLitGeneric'
    vmt_shader = 'VertexLitGeneric'
    texture_slots = (_BASE_DETAIL + _NORMAL
                     + (('phong', 'Phong exponent texture',
                         '$phongexponenttexture'),
                        ('phong', 'Ambient occlusion texture',
                         '$ambientocclusiontexture'),
                        ('phong', 'Light warp texture', '$lightwarptexture'),
                        ('phong', 'Phong warp texture', '$phongwarptexture'))
                     + _ENV_MASK + _SELFILLUM_MASK)
    vmt_ui = {'textures': _DETAIL_UI, 'surface': _SURFACE_UI + _VERTEX_LIT_SURFACE_UI,
              'normal': shows('normal_alpha_envmap_mask'), 'phong': _VERTEX_LIT_PHONG_UI, 'uv': uv_ui(UV_SLOTS),
              'environment': _ENV_UI, 'raw': _RAW_UI}
    vmt_params = (DETAIL_PARAMS + PHONG_TINT_PARAMS + VERTEX_LIT_PARAMS + (NORMAL_ALPHA_MASK,)
                  + ENVMAP_PARAMS + uv_params(UV_SLOTS))


class SourceIOUnlitGenericVMTNode(_VMTNodeMixin, Node,
                                  SourceIOModelTreeNode):
    bl_idname = 'SourceIOUnlitGenericVMTNode'
    bl_label = 'VMT UnlitGeneric'
    vmt_shader = 'UnlitGeneric'
    texture_slots = _BASE_DETAIL + _ENV_MASK + _SELFILLUM_MASK
    vmt_ui = {'textures': _DETAIL_UI, 'surface': _SURFACE_UI + _UNLIT_SURFACE_UI, 'uv': uv_ui(_UV_BASE_DETAIL),
              'environment': _ENV_UI, 'raw': _RAW_UI}
    vmt_params = DETAIL_PARAMS + UNLIT_PARAMS + ENVMAP_PARAMS + uv_params(_UV_BASE_DETAIL)


class SourceIOEyeRefractVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOEyeRefractVMTNode'
    bl_label = 'VMT EyeRefract'
    vmt_shader = 'EyeRefract'
    texture_slots = (('textures', 'Iris texture', '$iris'),
                     ('textures', 'Cornea texture', '$corneatexture'),
                     ('textures', 'Ambient occlusion texture',
                      '$ambientoccltexture'))
    vmt_ui = {'textures': (), 'surface': _SURFACE_UI, 'specific': shown(_EYE_REFRACT_PARAMS), 'raw': _RAW_UI}
    vmt_params = _EYE_REFRACT_PARAMS


class SourceIOEyesVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOEyesVMTNode'
    bl_label = 'VMT Eyes'
    vmt_shader = 'Eyes'
    texture_slots = (('textures', 'Base texture', '$basetexture'),
                     ('textures', 'Iris texture', '$iris'))
    vmt_ui = {'textures': (), 'surface': _SURFACE_UI, 'specific': shown(_EYES_PARAMS), 'raw': _RAW_UI}
    vmt_params = _EYES_PARAMS


class SourceIORefractVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIORefractVMTNode'
    bl_label = 'VMT Refract'
    vmt_shader = 'Refract'
    texture_slots = (('textures', 'Base texture', '$basetexture'),
                     ('normal', 'Normal texture', '$normalmap'),
                     ('normal', 'DuDv texture', '$dudvmap'))
    vmt_ui = {'textures': (), 'surface': _SURFACE_UI, 'normal': (), 'uv': uv_ui(_UV_BASE),
              'specific': shown(_REFRACT_PARAMS), 'raw': _RAW_UI}
    vmt_params = uv_params(_UV_BASE) + _REFRACT_PARAMS


class SourceIOTeethVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOTeethVMTNode'
    bl_label = 'VMT Teeth'
    vmt_shader = 'Teeth'
    texture_slots = _BASE_DETAIL + _NORMAL
    vmt_ui = {'textures': _DETAIL_UI, 'surface': _SURFACE_UI, 'normal': (), 'phong': _PHONG_UI,
              'uv': uv_ui(UV_SLOTS), 'raw': _RAW_UI}
    vmt_params = DETAIL_PARAMS + PHONG_TINT_PARAMS + uv_params(UV_SLOTS)


class SourceIOHairVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOHairVMTNode'
    bl_label = 'VMT Hair'
    shader_name: bpy.props.StringProperty(name='Shader identifier',
                                          default='Hair')
    shader_editable = True
    texture_slots = _BASE_DETAIL + _NORMAL
    vmt_ui = {'textures': _DETAIL_UI, 'surface': _SURFACE_UI, 'normal': (), 'uv': uv_ui(UV_SLOTS),
              'raw': _RAW_UI}
    vmt_params = DETAIL_PARAMS + uv_params(UV_SLOTS)


class SourceIOSkinVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOSkinVMTNode'
    bl_label = 'VMT Skin'
    shader_name: bpy.props.StringProperty(name='Shader identifier',
                                          default='Skin')
    shader_editable = True
    texture_slots = _BASE_DETAIL + _NORMAL
    vmt_ui = {'textures': _DETAIL_UI, 'surface': _SURFACE_UI, 'normal': (), 'uv': uv_ui(UV_SLOTS),
              'raw': _RAW_UI}
    vmt_params = DETAIL_PARAMS + uv_params(UV_SLOTS)


class SourceIOGenericVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOGenericVMTNode'
    bl_label = 'VMT Generic shader'
    shader_name: bpy.props.StringProperty(name='Shader identifier',
                                          default='VertexLitGeneric')
    shader_editable = True
    texture_slots = _BASE_DETAIL + _NORMAL + _ENV_MASK
    vmt_ui = {'textures': _DETAIL_UI, 'surface': _SURFACE_UI, 'normal': shows('normal_alpha_envmap_mask'),
              'phong': _PHONG_UI, 'uv': uv_ui(UV_SLOTS), 'environment': _ENV_UI, 'raw': _RAW_UI}
    vmt_params = DETAIL_PARAMS + PHONG_TINT_PARAMS + (NORMAL_ALPHA_MASK,) + ENVMAP_PARAMS + uv_params(UV_SLOTS)


VMT_NODE_TYPES = (SourceIOVertexLitGenericVMTNode, SourceIOUnlitGenericVMTNode,
                  SourceIOEyeRefractVMTNode, SourceIOEyesVMTNode,
                  SourceIORefractVMTNode, SourceIOTeethVMTNode,
                  SourceIOHairVMTNode, SourceIOSkinVMTNode,
                  SourceIOGenericVMTNode)
# Blender collects bpy.props annotations from registered concrete classes, not
# from an unregistered Python mixin.
for _node_type in VMT_NODE_TYPES:
    _node_type.__annotations__ = {**_VMTNodeMixin.__annotations__,
                                  **_node_type.__annotations__}

classes = (SourceIOImageSourceNode, SourceIOExternalTextureNode,
           SourceIOExternalVTFNode, SourceIOVTFOutputNode) + VMT_NODE_TYPES
