import bpy

from SourceIO.blender_bindings.material_loader.shader_base import Nodes
from SourceIO.blender_bindings.material_loader.shaders.source1_shader_base import Source1ShaderBase
from SourceIO.logger import SourceLogMan

log_manager = SourceLogMan()
logger = log_manager.get_logger('MaterialLoader')

#: ``$detailblendmode`` values (``TCOMBINE_*`` in ``common_ps_fxc.h``).
TCOMBINE_RGB_EQUALS_BASE_x_DETAILx2 = 0
TCOMBINE_RGB_ADDITIVE = 1
TCOMBINE_DETAIL_OVER_BASE = 2
TCOMBINE_FADE = 3
TCOMBINE_BASE_OVER_DETAIL = 4
TCOMBINE_RGB_ADDITIVE_SELFILLUM = 5
TCOMBINE_RGB_ADDITIVE_SELFILLUM_THRESHOLD_FADE = 6
TCOMBINE_MOD2X_SELECT_TWO_PATTERNS = 7
TCOMBINE_MULTIPLY = 8
TCOMBINE_MASK_BASE_BY_DETAIL_ALPHA = 9
TCOMBINE_SSBUMP_BUMP = 10
TCOMBINE_SSBUMP_NOBUMP = 11

#: Modes added to the colour after lighting (``TextureCombinePostLighting``).
POST_LIGHTING_MODES = (TCOMBINE_RGB_ADDITIVE_SELFILLUM, TCOMBINE_RGB_ADDITIVE_SELFILLUM_THRESHOLD_FADE)
#: Modes that read the detail texture as sRGB colour (``IsSRGBDetailTexture``); the rest read raw values.
SRGB_DETAIL_MODES = (TCOMBINE_DETAIL_OVER_BASE, TCOMBINE_FADE, TCOMBINE_BASE_OVER_DETAIL)


class DetailSupportMixin(Source1ShaderBase):
    #: Alpha after a detail mode that changes it, else None; post-lighting detail colours (``apply_post_lighting``)
    detail_alpha = None
    post_lighting = ()

    def _detail_texture(self, key):
        texture_path = self._vmt.get_string(key, None)
        if texture_path is None:
            return None
        image = self.load_texture_or_default(texture_path, (1.0, 1.0, 1.0, 0.5))
        srgb = self.detailmode in SRGB_DETAIL_MODES
        image.colorspace_settings.is_data = not srgb
        image.colorspace_settings.name = 'sRGB' if srgb else 'Non-Color'
        return image

    @property
    def detail(self):
        return self._detail_texture('$detail')

    @property
    def detail2(self):
        return self._detail_texture('$detail2')

    @property
    def detailfactor(self):
        return self._vmt.get_float('$detailblendfactor', 1)
    
    @property
    def detailfactor2(self):
        return self._vmt.get_float('$detailblendfactor2', 1)

    @property
    def detailmode(self):
        return self._vmt.get_int('$detailblendmode', 0)

    @property
    def detailscale(self):
        value, value_type = self._vmt.get_vector('$detailscale', [4, 4])
        if value is None:
            return None
        divider = 255 if value_type is int else 1
        value = list(map(lambda a: a / divider, value))
        if len(value) == 1:
            value = [value[0], value[0]]
        value += (1,)
        return self.ensure_length(value, 3, 1.0)
    
    @property
    def detailscale2(self):
        value, value_type = self._vmt.get_vector('$detailscale2', [4, 4])
        if value is None:
            return None
        divider = 255 if value_type is int else 1
        value = list(map(lambda a: a / divider, value))
        if len(value) == 1:
            value = [value[0], value[0]]
        value += (1,)
        return self.ensure_length(value, 3, 1.0)

    @property
    def detailtint(self):
        color_value, value_type = self._vmt.get_vector('$detailtint', [1, 1, 1])

        divider = 255 if value_type is int else 1
        color_value = list(map(lambda a: a / divider, color_value))
        if len(color_value) == 1:
            color_value = [color_value[0], color_value[0], color_value[0]]

        return self.ensure_length(color_value, 4, 1.0)

    @property
    def detailtexturetransform(self):
        return self._vmt.get_transform_matrix('$detailtexturetransform',
                                              {'center': (0.5, 0.5, 0), 'scale': (1.0, 1.0, 1), 'rotate': (0, 0, 0),
                                               'translate': (0, 0, 0)})
    
    @property
    def detailtexturetransform2(self):
        return self._vmt.get_transform_matrix('$basetexturetransform2',
                                              {'center': (0.5, 0.5, 0), 'scale': (1.0, 1.0, 1), 'rotate': (0, 0, 0),
                                               'translate': (0, 0, 0)})

    def _build_detail_uv(self, detail_node, detail_scale, transform, uv_node):
        """Feed ``detail_node`` from a $detailscale-multiplied UV chain."""
        scale = self.create_node(Nodes.ShaderNodeVectorMath)
        scale.location = [-1250, -150]
        scale.operation = "MULTIPLY"
        scale.inputs[1].default_value = detail_scale
        if transform and uv_node is not None:
            self.handle_transform(transform, scale.inputs[0], uv_node=uv_node)
        else:
            uv = uv_node if uv_node is not None else self.create_node(Nodes.ShaderNodeUVMap)
            uv.location = [-1400, -150]
            self.connect_nodes(uv.outputs[0], scale.inputs[0])
        self.connect_nodes(scale.outputs[0], detail_node.inputs[0])

    # ---------------------------------------------------------------- node helpers
    def _feed(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.connect_nodes(value, socket)
        else:
            socket.default_value = value

    def _vector_op(self, operation, a, b=None, *, scale=None):
        node = self.create_node(Nodes.ShaderNodeVectorMath)
        node.operation = operation
        self._feed(node.inputs[0], a)
        if b is not None:
            self._feed(node.inputs[1], b)
        if scale is not None:
            self._feed(node.inputs['Scale'], scale)
        return node.outputs['Value' if operation == 'DOT_PRODUCT' else 'Vector']

    def _scalar_op(self, operation, a, b):
        node = self.create_node(Nodes.ShaderNodeMath)
        node.operation = operation
        self._feed(node.inputs[0], a)
        self._feed(node.inputs[1], b)
        return node.outputs[0]

    def _lerp(self, a, b, factor, data_type='RGBA'):
        """``lerp(a, b, factor)`` without clamping, on colours or floats."""
        node = self.create_node(Nodes.ShaderNodeMix)
        node.data_type = data_type
        node.clamp_factor = False
        offset = {'FLOAT': 2, 'RGBA': 6}[data_type]  # A/B sockets of the data type (all named A and B)
        self._feed(node.inputs[0], factor)
        self._feed(node.inputs[offset], a)
        self._feed(node.inputs[offset + 1], b)
        return node.outputs[0 if data_type == 'FLOAT' else 2]

    # -------------------------------------------------------------- detail combine
    def _combine_detail(self, mode, base, base_alpha, detail, detail_alpha, factor):
        """``TextureCombine`` of ``common_ps_fxc.h``: (colour, alpha or None when unchanged, post-lighting colour)."""
        one = (1.0, 1.0, 1.0, 1.0)
        alpha = None
        if mode == TCOMBINE_RGB_EQUALS_BASE_x_DETAILx2:
            base = self._vector_op('MULTIPLY', base, self._lerp(one, self._vector_op('SCALE', detail, scale=2.0), factor))
        elif mode == TCOMBINE_MOD2X_SELECT_TWO_PATTERNS:
            red = self.create_node(Nodes.ShaderNodeSeparateColor, 'detail split')
            self.connect_nodes(detail, red.inputs[0])
            pattern = self._lerp(red.outputs[0], detail_alpha, base_alpha, 'FLOAT')
            scale = self._lerp(1.0, self._scalar_op('MULTIPLY', pattern, 2.0), factor, 'FLOAT')
            base = self._vector_op('SCALE', base, scale=scale)
        elif mode == TCOMBINE_RGB_ADDITIVE:
            base = self._vector_op('ADD', base, self._vector_op('SCALE', detail, scale=factor))
        elif mode == TCOMBINE_DETAIL_OVER_BASE:
            base = self._lerp(base, detail, self._scalar_op('MULTIPLY', factor, detail_alpha))
        elif mode == TCOMBINE_FADE:
            base = self._lerp(base, detail, factor)
            alpha = self._lerp(base_alpha, detail_alpha, factor, 'FLOAT')
        elif mode == TCOMBINE_BASE_OVER_DETAIL:
            base = self._lerp(base, detail, self._scalar_op('MULTIPLY', factor, self._scalar_op('SUBTRACT', 1.0,
                                                                                                base_alpha)))
            alpha = detail_alpha
        elif mode == TCOMBINE_MULTIPLY:
            base = self._lerp(base, self._vector_op('MULTIPLY', base, detail), factor)
            alpha = self._lerp(base_alpha, self._scalar_op('MULTIPLY', base_alpha, detail_alpha), factor, 'FLOAT')
        elif mode == TCOMBINE_MASK_BASE_BY_DETAIL_ALPHA:
            alpha = self._lerp(base_alpha, self._scalar_op('MULTIPLY', base_alpha, detail_alpha), factor, 'FLOAT')
        elif mode in (TCOMBINE_SSBUMP_BUMP, TCOMBINE_SSBUMP_NOBUMP):
            # shortcut: mode 10 shades the lighting with the self-shadowed bump; both modulate the albedo by
            # its average brightness, as mode 11 does. Upgrade by feeding the SSBump into the normal input.
            base = self._vector_op('SCALE', base, scale=self._vector_op('DOT_PRODUCT', detail, (2 / 3, 2 / 3, 2 / 3)))
        elif mode == TCOMBINE_RGB_ADDITIVE_SELFILLUM:
            return base, None, self._vector_op('SCALE', detail, scale=factor)
        elif mode == TCOMBINE_RGB_ADDITIVE_SELFILLUM_THRESHOLD_FADE:
            # The blend factor is a constant, so the shader's branch is resolved here
            if factor > 0.5:
                band = self._vector_op('MAXIMUM', self._vector_op('SUBTRACT', detail, (1 - factor,) * 3), (0, 0, 0))
                glow = self._vector_op('MINIMUM', self._vector_op('SCALE', band, scale=1.0 / factor), (1, 1, 1))
            else:
                band = self._vector_op('MAXIMUM', self._vector_op('SUBTRACT', detail, (0.5,) * 3), (0, 0, 0))
                glow = self._vector_op('SCALE', band, scale=4.0 * factor)
            return base, None, glow
        else:
            raise ValueError(f'unknown $detailblendmode {mode}')
        return base, alpha, None

    def _handle_detail(self, next_socket, albedo_socket, detail_image, factor, detail_scale, transform, uv_node):
        detail = self.create_texture_node(detail_image, '$detail')
        detail.location = [-1100, -130]
        self._build_detail_uv(detail, detail_scale, transform, uv_node)
        detail_color = detail.outputs['Color']
        tint = self.detailtint
        if tuple(tint[:3]) != (1.0, 1.0, 1.0):
            detail_color = self._vector_op('MULTIPLY', detail_color, tint[:3])
        base_node = albedo_socket.node
        base_alpha = base_node.outputs['Alpha'] if base_node.bl_idname == Nodes.ShaderNodeTexImage else 1.0
        try:
            color, alpha, post = self._combine_detail(self.detailmode, albedo_socket, base_alpha, detail_color,
                                                      detail.outputs['Alpha'], factor)
        except ValueError as exc:
            logger.error(f'Failed to load detail: {exc}')
            return albedo_socket, detail
        self.connect_nodes(color, next_socket)
        if alpha is not None:
            self.detail_alpha = alpha
        if post is not None:
            self.post_lighting = (*self.post_lighting, post)
        return color, detail

    def handle_detail(self, next_socket: bpy.types.NodeSocket, albedo_socket: bpy.types.NodeSocket, *, uv_node=None):
        """Blend ``$detail`` into ``albedo_socket`` and feed ``next_socket``; returns (colour, detail node).

        Modes that change alpha leave it in ``detail_alpha``; post-lighting modes add to ``post_lighting``, which
        the shader turns into emission with :meth:`apply_post_lighting`."""
        return self._handle_detail(next_socket, albedo_socket, self.detail, self.detailfactor, self.detailscale,
                                   self.detailtexturetransform, uv_node)

    def handle_detail2(self, next_socket: bpy.types.NodeSocket, albedo_socket: bpy.types.NodeSocket, *, uv_node=None):
        return self._handle_detail(next_socket, albedo_socket, self.detail2, self.detailfactor2, self.detailscale2,
                                   self.detailtexturetransform2, uv_node)

    def apply_post_lighting(self, shader_socket):
        """Add the post-lighting detail colours to a lit result as emission; returns the shader to output."""
        if not self.post_lighting:
            return shader_socket
        color = self.post_lighting[0]
        for extra in self.post_lighting[1:]:
            color = self._vector_op('ADD', color, extra)
        emission = self.create_node(Nodes.ShaderNodeEmission, 'detail post lighting')
        self.connect_nodes(color, emission.inputs['Color'])
        add = self.create_node(Nodes.ShaderNodeAddShader)
        self.connect_nodes(shader_socket, add.inputs[0])
        self.connect_nodes(emission.outputs[0], add.inputs[1])
        return add.outputs[0]
