"""Source 1 prop VMT/VTF graph nodes. All effects are returned as recipes."""

from dataclasses import dataclass
from typing import Any, Callable

import bpy
from bpy.types import Node

from SourceIO.blender_bindings.source1.export_graph.vmt_recipe import (
    COLOR_PARAMS, DETAIL_PARAMS, ENVMAP_PARAMS, NORMAL_ALPHA_MASK, PHONG_TINT_PARAMS, RNA_DEFAULT, UNLIT_PARAMS,
    UV_SLOTS, VERTEX_LIT_PARAMS, Param, autofill_vmt_path, fresnel_enabled, linked_recipe, material_recipe,
    phong_enabled, phong_exponent_linked, rim_mask_available, rimlight_enabled, uv_params, vector)
from SourceIO.blender_bindings.source1.model_export.material_assets import (
    BinaryArtifact, ClampedTexture, ExternalTextureSourceRecipe, ImageSourceRecipe, VTFRecipe, material_asset_path,
    render_vtf)
from .base_node import PersistentRecipeNode, SourceIOModelTreeNode


_FORMAT_ITEMS = [(name, name, '') for name in (
    'DXT1', 'DXT3', 'DXT5', 'RGBA8888', 'RGB888', 'BGR888',
    'RGB565', 'BGR565', 'ABGR8888', 'ARGB8888', 'BGRA4444',
    'BGRA5551', 'BGRX5551', 'BGRX8888', 'I8', 'IA88', 'A8')]
_FILTER_ITEMS = [(name, name, '') for name in (
    'POINT', 'BOX', 'TRIANGLE', 'QUADRATIC', 'CUBIC', 'CATROM',
    'MITCHELL', 'GAUSSIAN', 'SINC', 'BESSEL', 'HANNING',
    'HAMMING', 'BLACKMAN', 'KAISER')]


class SourceIOImageSourceNode(PersistentRecipeNode, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOImageSourceNode'
    bl_label = 'Image Source'
    bl_description = 'Use a Blender image as the pixel source for a VTF texture'

    image: bpy.props.PointerProperty(name='Image', type=bpy.types.Image,
                                     description='Blender image whose pixels become the texture')

    def init(self, context):
        self.ensure_node_id()
        self.outputs.new('SourceIOTextureSocket', 'Texture')

    def draw_buttons(self, context, layout):
        layout.prop(self, 'image')

    def recipe(self, resolve=None) -> ImageSourceRecipe:
        if self.image is None:
            raise ValueError('Image Source requires a Blender Image')
        return ImageSourceRecipe(self.image, node_id=self.ensure_node_id())


class SourceIOExternalTextureNode(PersistentRecipeNode, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOExternalTextureNode'
    bl_label = 'External Texture Source'
    bl_description = 'Use an image or VTF file on disk as the pixel source for a VTF texture'

    source_path: bpy.props.StringProperty(name='Image / VTF file',
                                          subtype='FILE_PATH',
                                          description='Path to the image or VTF file to read the texture from')

    def init(self, context):
        self.ensure_node_id()
        self.outputs.new('SourceIOTextureSocket', 'Texture')

    def draw_buttons(self, context, layout):
        layout.prop(self, 'source_path')

    def recipe(self, resolve=None) -> ExternalTextureSourceRecipe:
        if not self.source_path.strip():
            raise ValueError('External Texture Source requires an image or '
                             'VTF file path')
        return ExternalTextureSourceRecipe(self.source_path, node_id=self.ensure_node_id())


class SourceIOExternalVTFNode(Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOExternalVTFNode'
    bl_label = 'External VTF'
    bl_description = 'Reference a texture that already exists in the game files instead of exporting one'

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
    bl_description = 'Convert the linked texture to a VTF file written under the materials folder'

    vtf_name: bpy.props.StringProperty(name='VTF path under materials',
                                       default='models/props/texture.vtf',
                                       description='Where the VTF is written, relative to the materials folder')
    img_format: bpy.props.EnumProperty(name='Format', items=_FORMAT_ITEMS,
                                       default='DXT5',
                                       description='Pixel format of the VTF; DXT1/DXT5 are compressed, '
                                                   'DXT5 keeps full alpha')
    generate_mipmaps: bpy.props.BoolProperty(name='Generate mipmaps',
                                             default=True,
                                             description='Store smaller copies of the texture for distant viewing')
    mip_filter: bpy.props.EnumProperty(name='Mipmap filter',
                                       items=_FILTER_ITEMS, default='CATROM',
                                       description='Resampling filter used to build the mipmaps')
    is_normal: bpy.props.BoolProperty(name='Normal map (linear)',
                                      default=False,
                                      description='Flag the VTF as a normal map and keep its values linear')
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
    resize_warning: bpy.props.StringProperty(
        description='Set on export when the image was resized to a power-of-two size')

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
        clamp_s, clamp_t = self.clamp_s, self.clamp_t
        if isinstance(source, ClampedTexture):
            clamp_s, clamp_t = clamp_s or source.clamp_u, clamp_t or source.clamp_v
            source = source.value
        warnings = []
        result = render_vtf(source, self.vtf_name, self.img_format,
                            self.mip_filter, self.generate_mipmaps,
                            self.is_normal, self.linear_space,
                            on_resize=warnings.append,
                            clamp_s=clamp_s, clamp_t=clamp_t)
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
# $detailblendmode values (stdshaders' DETAIL_BLEND_MODE_*): (identifier, name, tooltip, value)
_DETAIL_BLEND_MODES = [(str(mode), name, tip, mode) for mode, (name, tip) in enumerate((
    ('Mod2x', 'Base times detail times 2: grey detail leaves the base unchanged'),
    ('Additive', 'Add the detail colour, scaled by $detailblendfactor'),
    ('Detail over base', 'Blend the detail over the base by the detail alpha'),
    ('Fade', 'Fade from the base to the detail by $detailblendfactor'),
    ('Base over detail', 'Blend the base over the detail by the base alpha'),
    ('Additive self-illum', 'Add the detail colour after lighting, so it glows'),
    ('Additive self-illum threshold fade', 'Glowing additive detail faded in by a threshold on the detail alpha'),
    ('Two-pattern Mod2x', 'Base alpha selects between two Mod2x patterns in the detail red and alpha'),
    ('Multiply', 'Multiply the base by the detail colour'),
    ('Mask base by detail alpha', 'Detail alpha masks the base'),
    ('Self-shadowed bump', 'Detail is an SSBump that modulates lighting'),
    ('SSBump as albedo', 'Detail is an SSBump used as colour (the shader sets this, rarely set by hand)'),
))]


class _VMTNodeMixin:
    """Shared Blender controls for Source 1 shaders; the recipe is built in ``export_graph.vmt_recipe``.

    Blender registers annotated RNA properties on concrete Node classes. Their
    annotations are copied to each concrete class below, not registered here.
    """
    mat: bpy.props.PointerProperty(name='Blender material',
                                   type=bpy.types.Material,
                                   description='Blender material this VMT is written for',
                                   update=lambda self, context: self.autofill_vmt_path())
    vmt_path: bpy.props.StringProperty(name='VMT path under materials',
                                       default=_DEFAULT_VMT_PATH,
                                       description='Where the VMT is written, relative to the materials folder')

    def autofill_vmt_path(self):
        if self.mat is None or self.vmt_path != _DEFAULT_VMT_PATH:
            return
        path = autofill_vmt_path(self)
        if path is not None:
            self.vmt_path = path

    model: bpy.props.BoolProperty(name='$model', default=True,
                                  description='Allow the material to be used on models ($model)')
    translucent: bpy.props.BoolProperty(name='$translucent',
                                        description='Blend the material using the base texture alpha')
    alphatest: bpy.props.BoolProperty(name='$alphatest',
                                      description='Cut out pixels whose base texture alpha is below the '
                                                  'reference value')
    alphatest_reference: bpy.props.FloatProperty(name='$alphatestreference',
                                                 default=0.5, min=0, max=1,
                                                 description='Alpha threshold used by $alphatest')
    nocull: bpy.props.BoolProperty(name='$nocull',
                                   description='Draw both sides of each polygon')
    selfillum: bpy.props.BoolProperty(name='$selfillum',
                                      description='Make the material glow regardless of lighting, masked by '
                                                  'the self-illumination mask or base texture alpha')
    additive: bpy.props.BoolProperty(name='$additive',
                                     description='Add the material colour to what is behind it instead of '
                                                 'blending')
    vertex_color: bpy.props.BoolProperty(name='$vertexcolor',
                                         description='Multiply the material by the mesh vertex colours')
    vertex_alpha: bpy.props.BoolProperty(name='$vertexalpha',
                                         description='Multiply the material alpha by the mesh vertex alpha')
    alpha: bpy.props.FloatProperty(name='$alpha', default=1.0, min=0, max=1,
                                   description='Overall opacity of the material; 1 is fully opaque')
    halflambert: bpy.props.BoolProperty(name='$halflambert',
                                        description='Soften lighting so shaded sides of the model stay brighter')
    rimlight: bpy.props.BoolProperty(name='$rimlight',
                                     description='Add a bright rim along model edges facing away from the '
                                                 'viewer; needs $phong')
    rimlight_boost: bpy.props.FloatProperty(name='$rimlightboost',
                                            default=1.0, min=0,
                                            description='Brightness multiplier of the rim light')
    rimlight_exponent: bpy.props.FloatProperty(name='$rimlightexponent',
                                               default=4.0, min=0,
                                               description='Tightness of the rim light; higher is a thinner rim')
    phong_fresnel_enabled: bpy.props.BoolProperty(
        name='$phongfresnelranges',
        description='Vary the phong strength with viewing angle using the Fresnel ranges')
    phong_fresnel_ranges: bpy.props.FloatVectorProperty(
        name='Phong Fresnel ranges', size=3, default=(0.0, 0.5, 1.0), min=0,
        description='Phong strength when facing the viewer, at mid angles and at glancing angles '
                    '($phongfresnelranges)')
    phong: bpy.props.BoolProperty(name='$phong',
                                  description='Enable specular phong highlights on the model')
    phong_boost: bpy.props.FloatProperty(name='$phongboost', default=1.0,
                                         min=0,
                                         description='Brightness multiplier of the phong highlight')
    phong_exponent: bpy.props.FloatProperty(name='$phongexponent',
                                            default=5.0, min=0,
                                            description='Sharpness of the phong highlight; omitted when a '
                                                        'phong exponent texture is linked')
    phong_tint: bpy.props.FloatVectorProperty(
        name='$phongtint', size=3, default=(1, 1, 1), min=0, subtype='COLOR',
        description='Tint the phong highlight by this colour')
    phong_albedo_tint: bpy.props.BoolProperty(
        name='$phongalbedotint',
        description='Tint phong by the base texture, masked by exponent '
                    'texture G. Ignored by the engine when $phongtint is set')
    rim_mask: bpy.props.BoolProperty(
        name='$rimmask',
        description='Mask the rim light by the exponent texture alpha')
    ambient_occlusion: bpy.props.FloatProperty(
        name='$ambientocclusion', default=1.0, min=0, max=1,
        description="How much of SFM's screen space ambient occlusion the material takes")
    ambient_occlusion_tint: bpy.props.FloatVectorProperty(
        name='$ambientocclusiontint', size=3, default=(0, 0, 0), min=0, max=1, subtype='COLOR',
        description="Color SFM's screen space ambient occlusion darkens the material towards")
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
    envmap: bpy.props.StringProperty(name='$envmap',
                                     description='Cubemap used for reflections, or env_cubemap for the '
                                                 'nearest map cubemap')
    envmap_tint: bpy.props.FloatVectorProperty(
        name='$envmaptint', size=3, default=(1, 1, 1), min=0,
        subtype='COLOR', description='Tint the environment map reflection by this colour')
    envmap_contrast: bpy.props.FloatProperty(name='$envmapcontrast',
                                             default=0.0,
                                             description='Blend the reflection towards a higher-contrast '
                                                         'version; 0 leaves it unchanged')
    envmap_saturation: bpy.props.FloatProperty(name='$envmapsaturation',
                                               default=1.0, min=0,
                                               description='Saturation of the reflection; 0 is greyscale, '
                                                           '1 leaves it unchanged')
    color: bpy.props.FloatVectorProperty(name='$color2', size=3,
                                         default=(1, 1, 1), min=0, max=1,
                                         subtype='COLOR',
                                         description='Tint the model by this colour, multiplied with the '
                                                     'base texture ($color2)')
    base_color: bpy.props.FloatVectorProperty(name='$color', size=3, default=(1, 1, 1), min=0, max=1,
                                              subtype='COLOR',
                                              description='Base tint applied to the whole material, on brushes '
                                                          'and models ($color)')
    detail_blend_factor: bpy.props.FloatProperty(name='$detailblendfactor',
                                                 default=1.0,
                                                 description='Strength of the detail texture')
    detail_blend_mode: bpy.props.EnumProperty(name='$detailblendmode', items=_DETAIL_BLEND_MODES, default='0',
                                              description='How the detail texture combines with the base texture')
    detail_scale: bpy.props.FloatProperty(name='$detailscale', default=4.0,
                                          description='How many times the detail texture tiles across the '
                                                      'base texture')
    eyeball_radius: bpy.props.FloatProperty(name='$eyeballradius',
                                            default=0.5, min=0,
                                            description='Radius of the eyeball in model units')
    dilation: bpy.props.FloatProperty(name='$dilation', default=0.5, min=0,
                                      description='Pupil dilation; 0 is contracted, 1 fully dilated')
    parallax_strength: bpy.props.FloatProperty(name='$parallaxstrength',
                                               default=0.25,
                                               description='Depth of the parallax effect that shifts the iris '
                                                           'behind the cornea')
    pupil: bpy.props.FloatProperty(name='$pupil', default=0.0, min=0,
                                   description='Pupil value written to $pupil for the Eyes shader')
    refract_amount: bpy.props.FloatProperty(name='$refractamount',
                                            default=0.0,
                                            description='Strength of the distortion of the view behind the '
                                                        'material')
    refract_tint: bpy.props.FloatVectorProperty(
        name='$refracttint', size=3, default=(1, 1, 1), min=0,
        subtype='COLOR', description='Tint the refracted view behind the material by this colour')
    blur_amount: bpy.props.FloatProperty(name='$bluramount', default=0.0,
                                         min=0,
                                         description='Blur applied to the refracted view')
    raw_parameters: bpy.props.PointerProperty(
        name='Ordered raw VMT KV entries', type=bpy.types.Text,
        description='Text whose KeyValues entries are written into the VMT as-is, in order')
    proxy_parameters: bpy.props.PointerProperty(
        name='Proxy KV entries', type=bpy.types.Text,
        description='Text of named KeyValues blocks written into the VMT Proxies section')

    show_textures: bpy.props.BoolProperty(
        name='Textures', default=True, update=_update_socket_visibility,
        description='Show the texture settings and texture inputs')
    show_surface: bpy.props.BoolProperty(
        name='Surface / Alpha', default=True,
        update=_update_socket_visibility,
        description='Show the surface and alpha settings and texture inputs')
    show_normal: bpy.props.BoolProperty(
        name='Normal', default=True, update=_update_socket_visibility,
        description='Show the normal map settings and texture inputs')
    show_phong: bpy.props.BoolProperty(
        name='Phong', default=False, update=_update_socket_visibility,
        description='Show the phong and rim light settings and texture inputs')
    show_uv: bpy.props.BoolProperty(
        name='UV transforms', default=False,
        update=_update_socket_visibility,
        description='Show the UV transform settings')
    show_environment: bpy.props.BoolProperty(
        name='Environment / Mask', default=False,
        update=_update_socket_visibility,
        description='Show the environment map settings and texture inputs')
    show_specific: bpy.props.BoolProperty(
        name='Shader-specific', default=True,
        update=_update_socket_visibility,
        description='Show the settings specific to this shader')
    show_raw: bpy.props.BoolProperty(
        name='Raw / Proxies', default=False,
        update=_update_socket_visibility,
        description='Show the raw VMT entries and proxies settings')

    base_uv_enabled: bpy.props.BoolProperty(name='$basetexturetransform',
                                            description='Write a UV transform for the base texture')
    base_uv_scale: bpy.props.FloatVectorProperty(name='Base UV scale',
                                                 size=2, default=(1, 1),
                                                 description='Scale of the base texture UVs around the centre')
    base_uv_rotation: bpy.props.FloatProperty(name='Base UV rotation',
                                              default=0,
                                              description='Rotation of the base texture UVs in degrees')
    base_uv_offset: bpy.props.FloatVectorProperty(name='Base UV translation',
                                                  size=2,
                                                  description='Shift of the base texture UVs')
    normal_uv_enabled: bpy.props.BoolProperty(name='$bumptransform',
                                              description='Write a UV transform for the normal texture')
    normal_uv_scale: bpy.props.FloatVectorProperty(name='Normal UV scale',
                                                   size=2, default=(1, 1),
                                                   description='Scale of the normal texture UVs around the '
                                                               'centre')
    normal_uv_rotation: bpy.props.FloatProperty(name='Normal UV rotation',
                                                default=0,
                                                description='Rotation of the normal texture UVs in degrees')
    normal_uv_offset: bpy.props.FloatVectorProperty(
        name='Normal UV translation', size=2,
        description='Shift of the normal texture UVs')
    detail_uv_enabled: bpy.props.BoolProperty(name='$detailtexturetransform',
                                              description='Write a UV transform for the detail texture')
    detail_uv_scale: bpy.props.FloatVectorProperty(name='Detail UV scale',
                                                   size=2, default=(1, 1),
                                                   description='Scale of the detail texture UVs around the '
                                                               'centre')
    detail_uv_rotation: bpy.props.FloatProperty(name='Detail UV rotation',
                                                default=0,
                                                description='Rotation of the detail texture UVs in degrees')
    detail_uv_offset: bpy.props.FloatVectorProperty(
        name='Detail UV translation', size=2,
        description='Shift of the detail texture UVs')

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
        # A group without a drawn section has nothing to collapse: its inputs stay visible
        for group, label, _ in self.texture_slots:
            socket = self.inputs.get(label)
            if socket is not None:
                hidden = (group in self.vmt_ui and not getattr(self, 'show_' + group)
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
        layout.prop(self, 'mat', text='')
        row = layout.row(align=True)
        row.prop(self, 'vmt_path', text='')
        row.operator('sourceio.sync_vmt', text='', icon='FILE_REFRESH').material_node = self.name
        if self.shader_editable:
            layout.prop(self, 'shader_name')
        properties = self.bl_rna.properties
        for group, rows in self.vmt_ui.items():
            expanded = getattr(self, 'show_' + group)
            box = layout.box()
            box.prop(self, 'show_' + group, emboss=False, icon='TRIA_DOWN' if expanded else 'TRIA_RIGHT')
            if not expanded:
                continue
            visible = [item for item in rows if item.when is None or item.when(self)]
            # Flags in a two-column grid, then the values (shown in their declared order)
            flags = [item for item in visible
                     if type(item) is Show and properties[item.prop].type == 'BOOLEAN']
            if flags:
                grid = box.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
                for item in flags:
                    grid.prop(self, item.prop)
            for item in visible:
                if item in flags:
                    continue
                prop = properties[item.prop] if type(item) is Show else None
                if prop is not None and (prop.subtype == 'COLOR' or getattr(prop, 'is_array', False)):
                    # Label beside a swatch or a vector's fields, not above them
                    split = box.split(factor=0.4)
                    # Not prop.name: RNA lookup returns the built-in Node.color for 'color' ($color2)
                    split.label(text=type(self).__annotations__[item.prop].keywords['name'])
                    split.row(align=True).prop(self, item.prop, text='')
                else:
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
_COLOR_UI = shows('base_color')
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
    Show('rim_mask', rim_mask_available),
    Show('ambient_occlusion'),
    Show('ambient_occlusion_tint'))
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
    bl_description = 'Write a VertexLitGeneric VMT, the standard shader for lit models and props'
    vmt_shader = 'VertexLitGeneric'
    texture_slots = (_BASE_DETAIL + _NORMAL
                     + (('phong', 'Phong exponent texture',
                         '$phongexponenttexture'),
                        ('phong', 'Ambient occlusion texture',
                         '$ambientocclusiontexture'),
                        ('phong', 'Light warp texture', '$lightwarptexture'),
                        ('phong', 'Phong warp texture', '$phongwarptexture'))
                     + _ENV_MASK + _SELFILLUM_MASK)
    vmt_ui = {'textures': _DETAIL_UI, 'surface': _SURFACE_UI + _COLOR_UI + _VERTEX_LIT_SURFACE_UI,
              'normal': shows('normal_alpha_envmap_mask'), 'phong': _VERTEX_LIT_PHONG_UI, 'uv': uv_ui(UV_SLOTS),
              'environment': _ENV_UI, 'raw': _RAW_UI}
    vmt_params = (DETAIL_PARAMS + COLOR_PARAMS + PHONG_TINT_PARAMS + VERTEX_LIT_PARAMS + (NORMAL_ALPHA_MASK,)
                  + ENVMAP_PARAMS + uv_params(UV_SLOTS))


class SourceIOUnlitGenericVMTNode(_VMTNodeMixin, Node,
                                  SourceIOModelTreeNode):
    bl_idname = 'SourceIOUnlitGenericVMTNode'
    bl_label = 'VMT UnlitGeneric'
    bl_description = 'Write an UnlitGeneric VMT, a shader that ignores lighting'
    vmt_shader = 'UnlitGeneric'
    texture_slots = _BASE_DETAIL + _ENV_MASK + _SELFILLUM_MASK
    vmt_ui = {'textures': _DETAIL_UI, 'surface': _SURFACE_UI + _COLOR_UI + _UNLIT_SURFACE_UI,
              'uv': uv_ui(_UV_BASE_DETAIL),
              'environment': _ENV_UI, 'raw': _RAW_UI}
    vmt_params = DETAIL_PARAMS + COLOR_PARAMS + UNLIT_PARAMS + ENVMAP_PARAMS + uv_params(_UV_BASE_DETAIL)


class SourceIOEyeRefractVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOEyeRefractVMTNode'
    bl_label = 'VMT EyeRefract'
    bl_description = 'Write an EyeRefract VMT, the refracting eye shader with iris and cornea textures'
    vmt_shader = 'EyeRefract'
    texture_slots = (('textures', 'Iris texture', '$iris'),
                     ('textures', 'Cornea texture', '$corneatexture'),
                     ('textures', 'Ambient occlusion texture',
                      '$ambientoccltexture'))
    vmt_ui = {'surface': _SURFACE_UI, 'specific': shown(_EYE_REFRACT_PARAMS), 'raw': _RAW_UI}
    vmt_params = _EYE_REFRACT_PARAMS


class SourceIOEyesVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOEyesVMTNode'
    bl_label = 'VMT Eyes'
    bl_description = 'Write an Eyes VMT, the older eye shader with base and iris textures'
    vmt_shader = 'Eyes'
    texture_slots = (('textures', 'Base texture', '$basetexture'),
                     ('textures', 'Iris texture', '$iris'))
    vmt_ui = {'surface': _SURFACE_UI, 'specific': shown(_EYES_PARAMS), 'raw': _RAW_UI}
    vmt_params = _EYES_PARAMS


class SourceIORefractVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIORefractVMTNode'
    bl_label = 'VMT Refract'
    bl_description = 'Write a Refract VMT that distorts the view behind the surface'
    vmt_shader = 'Refract'
    texture_slots = (('textures', 'Base texture', '$basetexture'),
                     ('normal', 'Normal texture', '$normalmap'),
                     ('normal', 'DuDv texture', '$dudvmap'))
    vmt_ui = {'surface': _SURFACE_UI, 'uv': uv_ui(_UV_BASE), 'specific': shown(_REFRACT_PARAMS), 'raw': _RAW_UI}
    vmt_params = uv_params(_UV_BASE) + _REFRACT_PARAMS


class SourceIOTeethVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOTeethVMTNode'
    bl_label = 'VMT Teeth'
    bl_description = 'Write a Teeth VMT, the shader used for teeth and gums'
    vmt_shader = 'Teeth'
    texture_slots = _BASE_DETAIL + _NORMAL
    vmt_ui = {'textures': _DETAIL_UI, 'surface': _SURFACE_UI, 'phong': _PHONG_UI, 'uv': uv_ui(UV_SLOTS),
              'raw': _RAW_UI}
    vmt_params = DETAIL_PARAMS + PHONG_TINT_PARAMS + uv_params(UV_SLOTS)


class SourceIOHairVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOHairVMTNode'
    bl_label = 'VMT Hair'
    bl_description = 'Write a VMT for a hair shader whose name you can set'
    shader_name: bpy.props.StringProperty(name='Shader identifier',
                                          default='Hair',
                                          description='Shader name written at the top of the VMT')
    shader_editable = True
    texture_slots = _BASE_DETAIL + _NORMAL
    vmt_ui = {'textures': _DETAIL_UI, 'surface': _SURFACE_UI, 'uv': uv_ui(UV_SLOTS), 'raw': _RAW_UI}
    vmt_params = DETAIL_PARAMS + uv_params(UV_SLOTS)


class SourceIOSkinVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOSkinVMTNode'
    bl_label = 'VMT Skin'
    bl_description = 'Write a VMT for a skin shader whose name you can set'
    shader_name: bpy.props.StringProperty(name='Shader identifier',
                                          default='Skin',
                                          description='Shader name written at the top of the VMT')
    shader_editable = True
    texture_slots = _BASE_DETAIL + _NORMAL
    vmt_ui = {'textures': _DETAIL_UI, 'surface': _SURFACE_UI, 'uv': uv_ui(UV_SLOTS), 'raw': _RAW_UI}
    vmt_params = DETAIL_PARAMS + uv_params(UV_SLOTS)


class SourceIOGenericVMTNode(_VMTNodeMixin, Node, SourceIOModelTreeNode):
    bl_idname = 'SourceIOGenericVMTNode'
    bl_label = 'VMT Generic shader'
    bl_description = 'Write a VMT for any shader whose name you can set'
    shader_name: bpy.props.StringProperty(name='Shader identifier',
                                          default='VertexLitGeneric',
                                          description='Shader name written at the top of the VMT')
    shader_editable = True
    texture_slots = _BASE_DETAIL + _NORMAL + _ENV_MASK
    vmt_ui = {'textures': _DETAIL_UI, 'surface': _SURFACE_UI + _COLOR_UI,
              'normal': shows('normal_alpha_envmap_mask'),
              'phong': _PHONG_UI, 'uv': uv_ui(UV_SLOTS), 'environment': _ENV_UI, 'raw': _RAW_UI}
    vmt_params = (DETAIL_PARAMS + COLOR_PARAMS + PHONG_TINT_PARAMS + (NORMAL_ALPHA_MASK,) + ENVMAP_PARAMS
                  + uv_params(UV_SLOTS))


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
