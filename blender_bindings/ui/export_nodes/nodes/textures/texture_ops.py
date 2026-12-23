import math

import bpy
import numpy as np

from SourceIO.blender_bindings.source1.model_export.material_assets import ClampedTexture, ProceduralTexture
from SourceIO.blender_bindings.ui.export_nodes.nodes.base_node import (
    SourceIOTextureTreeNode)
from SourceIO.blender_bindings.source1.export_graph.resolver import ANY_KIND_SOCKET, CHANNEL, TEXTURE, GraphBuildError
from SourceIO.library.utils.math_utilities import (
    by_rows as _by_rows, ensure_f32, linear_to_srgb, srgb_to_linear)


def _is_texture(a):
    """Return True if array looks like HxWx3/4."""
    return isinstance(a, np.ndarray) and a.ndim == 3 and a.shape[-1] in (3, 4)


def _is_channel(a):
    """Return True if array looks like HxW."""
    return isinstance(a, np.ndarray) and a.ndim == 2


def _clamp01(a):
    """Clamp to [0,1]."""
    return np.clip(a, 0.0, 1.0)


def _apply_bc(x, brightness, contrast):
    """Brightness/Contrast in [0,1] domain."""
    return (x - 0.5) * (contrast + 1.0) + 0.5 + brightness


def _smoothstep(x: np.ndarray) -> np.ndarray:
    """Return smoothstep(x) with x in 0..1."""
    return x * x * (3.0 - 2.0 * x)


def _smootherstep(x: np.ndarray) -> np.ndarray:
    """Return smootherstep(x) with x in 0..1."""
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def _normalized(v):
    """Scale vectors along the last axis to unit length."""
    n = np.sqrt(np.einsum('...i,...i->...', v, v))  # half the time of np.linalg.norm on a 4K normal map
    return v / np.maximum(n, 1e-8)[..., None]


def _rgb_to_unit_vec(tex):
    """Map RGB 0..1 to unit-length XYZ in [-1,1]."""
    return _normalized(ensure_f32(tex[..., :3]) * 2.0 - 1.0)


def _unit_vec_to_rgb(v, alpha=None):
    """Map unit-length XYZ [-1,1] to RGB(A) 0..1."""
    rgb = (v + 1.0) * 0.5
    if alpha is None:
        a = np.ones_like(rgb[..., :1], dtype=np.float32)
    else:
        a = alpha[..., None] if alpha.ndim == 2 else alpha[..., 3:4]
    return np.concatenate((rgb, a), axis=-1)


def _with_alpha(texture):
    """An RGBA copy of an RGB texture; RGBA textures are returned as is."""
    if texture.shape[-1] == 4:
        return texture
    alpha = np.ones(texture.shape[:2] + (1,), dtype=texture.dtype)
    return np.concatenate((texture, alpha), axis=-1)


def _vec_to_latlong(v):
    """Return (lat, lon) from XYZ where lat=asin(z), lon=atan2(y,x)."""
    lon = np.arctan2(v[..., 1], v[..., 0])
    lat = np.arcsin(np.clip(v[..., 2], -1.0, 1.0))
    return lat, lon


def _latlong_to_vec(lat, lon):
    """Return XYZ from (lat, lon)."""
    cl = np.cos(lat)
    x = np.cos(lon) * cl
    y = np.sin(lon) * cl
    z = np.sin(lat)
    return _normalized(np.stack((x, y, z), axis=-1))


def _blend_angle(a0, a1, t):
    """Weighted circular blend of angles using vector sum."""
    c = (1.0 - t) * np.cos(a0) + t * np.cos(a1)
    s = (1.0 - t) * np.sin(a0) + t * np.sin(a1)
    return np.arctan2(s, c)


def _blend_whiteout(a, b, t):
    out = np.empty_like(a)
    out[..., 0] = a[..., 0] + b[..., 0]
    out[..., 1] = a[..., 1] + b[..., 1]
    out[..., 2] = a[..., 2] * b[..., 2]
    return a * (1.0 - t) + out * t


def _blend_overlay(a, b, t):
    return a * (1.0 - t) + (a + b - a * b) * t


def _blend_latlong(a, b, t):
    lat_a, lon_a = _vec_to_latlong(a)
    lat_b, lon_b = _vec_to_latlong(b)
    return _latlong_to_vec(_blend_angle(lat_a, lat_b, t), _blend_angle(lon_a, lon_b, t))


# Unit-vector blends by the Blend Normals method: (base, detail, factor) -> vectors.
_NORMAL_BLENDS = {'WHITEOUT': _blend_whiteout, 'OVERLAY': _blend_overlay, 'LATLONG': _blend_latlong}
# Remap curves by the Remap node's curve; None leaves the normalized value as is.
_REMAP_CURVES = {'LINEAR': None, 'SMOOTHSTEP': _smoothstep, 'SMOOTHER': _smootherstep}
# Math node operations: (a, b, lerp factor) -> result; the unary ones ignore b.
_MATH_OPERATIONS = {
    'ADD': lambda a, b, t: a + b,
    'SUB': lambda a, b, t: a - b,
    'MUL': lambda a, b, t: a * b,
    'DIV': lambda a, b, t: a / np.where(np.abs(b) < 1e-6, np.copysign(1e-6, b), b),
    'POW': lambda a, b, t: np.power(np.maximum(a, 0.0), b),
    'MIN': lambda a, b, t: np.minimum(a, b),
    'MAX': lambda a, b, t: np.maximum(a, b),
    'ABS': lambda a, b, t: np.abs(a),
    'NEG': lambda a, b, t: -a,
    'INV': lambda a, b, t: 1.0 - a,
    'LERP': lambda a, b, t: a * (1.0 - t) + b * t,
}
_UNARY_MATH_OPERATIONS = frozenset({'ABS', 'NEG', 'INV'})


def _clear_size_error(node):
    """Forget the last size error; written only when set to keep the node clean."""
    if node.size_error:
        node.size_error = ""


def _check_size(node, label, value, ref_label, ref):
    """Raise ValueError (and remember it on ``node``) unless ``value`` and
    ``ref`` share height and width.
    """
    if value.shape[:2] == ref.shape[:2]:
        return
    (h, w), (rh, rw) = value.shape[:2], ref.shape[:2]
    node.size_error = (
        f"{label} is {w}×{h}, {ref_label} is {rw}×{rh}. Add Resize "
        f"(Texture/Channel) between {label} and {node.name}, set "
        f"Width={rw} Height={rh}.")
    raise ValueError(node.size_error)


def _draw_size_error(node, layout):
    if node.size_error:
        # Problem and fix on separate lines; one long label gets elided mid-text.
        problem, _, fix = node.size_error.partition(". ")
        col = layout.column(align=True)
        col.label(text=problem, icon='ERROR')
        col.label(text=fix)


# Largest resampled or tiled output (float32 bytes); 8192×8192 RGBA fits.
_MAX_RESIZE_BYTES = 1 << 30


def _source_coords(src_size, dst_size):
    """Source coordinate of each destination pixel centre."""
    return (np.arange(dst_size) + 0.5) * (src_size / dst_size) - 0.5


def _resize(src, width, height, nearest, *, repeats=(1, 1)):
    """Resample a virtually tiled source without allocating the tiled image.

    Clamp at the outer edges of the tiled extent; rows keep their order.
    """
    src = ensure_f32(src)
    src_h, src_w = src.shape[:2]
    extra = src.shape[2:]
    tiles_x, tiles_y = repeats
    out = np.empty((height, width, *extra), np.float32)
    row_elements = max(src_w, width) * (extra[0] if extra else 1)
    if nearest:
        def nearest_axis(src_size, dst_size, tiles):
            extent = src_size * tiles
            indices = np.clip(np.floor(_source_coords(extent, dst_size) + 0.5),
                              0, extent - 1).astype(np.intp)
            return indices % src_size if tiles != 1 else indices

        ys = nearest_axis(src_h, height, tiles_y)
        xs = nearest_axis(src_w, width, tiles_x)

        def work(rows):
            out[rows] = src[ys[rows]][:, xs]

        _by_rows(height, row_elements, work)
        return out

    def axis(src_size, dst_size, tiles):
        extent = src_size * tiles
        x = np.clip(_source_coords(extent, dst_size), 0, extent - 1)
        i0 = np.floor(x).astype(np.intp)
        i1 = np.minimum(i0 + 1, extent - 1)
        weight = (x - i0).astype(np.float32)
        if tiles != 1:
            i0 %= src_size
            i1 %= src_size
        return i0, i1, weight

    y0, y1, ty = axis(src_h, height, tiles_y)
    x0, x1, tx = axis(src_w, width, tiles_x)
    ones = (1,) * len(extra)
    tx = tx.reshape(1, width, *ones)

    def work(rows):
        # top + (bottom - top) * t, in place: the same values with fewer temporaries
        top = src[y0[rows]]
        mixed = src[y1[rows]]
        mixed -= top
        mixed *= ty[rows].reshape(-1, 1, *ones)
        mixed += top
        left = mixed[:, x0]
        right = mixed[:, x1]
        right -= left
        right *= tx
        right += left
        out[rows] = right

    _by_rows(height, row_elements, work)
    return out


def _map_kind(value, on_texture, on_channel):
    """``{'Result': ...}`` of a float copy of a texture or channel value through the matching function; None for
    anything else (nothing linked)."""
    if _is_texture(value):
        return {"Result": on_texture(ensure_f32(value.copy()))}
    if _is_channel(value):
        return {"Result": on_channel(ensure_f32(value.copy()))}
    return None


class _AutoKindNode:
    """A node whose Texture or Channel inputs take either kind; its Result is the kind linked in.

    ``_merged_inputs``: (input, (texture input, channel input)) a node saved before the two kinds shared one socket
    had instead."""
    _merged_inputs = (("Input", ("texture", "channel")),)

    def _add_kind_sockets(self):
        for name, _ in self._merged_inputs:
            self.inputs.new(ANY_KIND_SOCKET, name)
        self.outputs.new(ANY_KIND_SOCKET, "Result")

    def result_kind(self, kind_of):
        """The kind of the Result given ``kind_of(input socket)``: here the input's."""
        return kind_of(self.inputs[self._merged_inputs[0][0]])

    def merge_kind_sockets(self):
        """Give a node saved with separate texture and channel sockets its Texture or Channel sockets, keeping its
        links and the channel value; fold the second Result nodes made by an earlier SourceIO got into the first."""
        legacy = {name for _, names in self._merged_inputs for name in names}
        old_inputs = any(socket.name in legacy for socket in self.inputs)
        old_outputs = [socket for socket in self.outputs if socket.name in ("texture", "channel")]
        results = [socket for socket in self.outputs if socket.name == "Result"]
        # A node being made has no Result yet: its init adds it (the tree's update runs between its socket edits)
        if not old_inputs and not old_outputs and len(results) < 2:
            return
        from SourceIO.blender_bindings.ui.export_nodes.model_tree_nodes import paused_updates
        tree = self.id_data
        with paused_updates(tree):  # each socket edit would run the tree's update, migrating mid-way
            for name, names in self._merged_inputs:
                old = [socket for socket in self.inputs if socket.name in names]
                if not old:
                    continue
                index = list(self.inputs).index(old[0])
                source = next((socket.links[0].from_socket for socket in old if socket.is_linked), None)
                value = next((socket.default_value for socket in old if hasattr(socket, 'default_value')), 0.0)
                for socket in old:
                    self.inputs.remove(socket)
                socket = self.inputs.new(ANY_KIND_SOCKET, name)
                socket.default_value = value
                self.inputs.move(len(self.inputs) - 1, index)
                if source is not None:
                    tree.links.new(source, socket)
            old = old_outputs + results[1:]
            targets = [link.to_socket for socket in old for link in socket.links]
            for socket in old:
                self.outputs.remove(socket)
            result = results[0] if results else self.outputs.new(ANY_KIND_SOCKET, "Result")
            for target in targets:
                tree.links.new(result, target)
            if callable(getattr(self, 'update_operands', None)):
                self.update_operands()  # the merged B of a single-operand operation stays hidden


class SourceIOTextureInvertChannelsNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIOTextureInvertChannelsNode"
    bl_label = "Invert Channels"
    bl_description = "Invert (1 - value) the ticked channels of a texture"

    invert_r: bpy.props.BoolProperty(name="Invert R", default=False, description="Invert the red channel")
    invert_b: bpy.props.BoolProperty(name="Invert B", default=False, description="Invert the blue channel")
    invert_g: bpy.props.BoolProperty(name="Invert G", default=False, description="Invert the green channel")
    invert_a: bpy.props.BoolProperty(name="Invert A", default=False,
                                     description="Invert the alpha channel (an RGB texture counts as fully opaque)")

    def draw_buttons(self, context, layout):
        layout.prop(self, "invert_r")
        layout.prop(self, "invert_g")
        layout.prop(self, "invert_b")
        layout.prop(self, "invert_a")

    def init(self, context):
        self.inputs.new('SourceIOTextureSocket', "texture")
        self.outputs.new('SourceIOTextureSocket', "texture")

    def process(self, inputs: dict) -> dict | None:
        img_data = inputs.get("texture")
        if not _is_texture(img_data):
            return None
        has_alpha = img_data.shape[-1] == 4
        if self.invert_a and not has_alpha:
            result = np.empty((*img_data.shape[:2], 4), dtype=img_data.dtype)
            result[..., :3] = img_data
            # Invert the implicit opaque alpha of RGB inputs.
            result[..., 3] = 0.0
            img_data = result
        else:
            img_data = img_data.copy()
        inverted = (self.invert_r, self.invert_g, self.invert_b, self.invert_a)
        for index, invert in enumerate(inverted):
            if invert and (index < 3 or has_alpha):
                img_data[..., index] = 1.0 - img_data[..., index]
        return {"texture": img_data}


class SourceIOTextureSplitChannelsNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIOTextureSplitChannelsNode"
    bl_label = "Split Channels"
    bl_description = "Split a texture into separate R, G, B and A channels"

    def init(self, context):
        self.inputs.new('SourceIOTextureSocket', "texture")
        self.outputs.new('SourceIOTextureChannelSocket', "R")
        self.outputs.new('SourceIOTextureChannelSocket', "G")
        self.outputs.new('SourceIOTextureChannelSocket', "B")
        self.outputs.new('SourceIOTextureChannelSocket', "A")

    def process(self, inputs: dict) -> dict | None:
        img_data = inputs.get("texture")
        if not _is_texture(img_data):
            return None
        if img_data.shape[-1] == 4:
            alpha = img_data[..., 3].copy()
        else:
            alpha = np.ones(img_data.shape[:2], dtype=img_data.dtype)
        return {
            "R": img_data[..., 0].copy(),
            "G": img_data[..., 1].copy(),
            "B": img_data[..., 2].copy(),
            "A": alpha,
        }


class SourceIOTextureCombineChannelsNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIOTextureCombineChannelsNode"
    bl_label = "Combine Channels"
    bl_description = "Build a texture from separate R, G, B and A channels; an unlinked channel uses its own value"

    size_error: bpy.props.StringProperty(options={'HIDDEN'},
                                         description="Last channel size mismatch, shown on the node")

    def init(self, context):
        for channel in "RGBA":
            socket = self.inputs.new('SourceIOTextureChannelSocket', channel)
            if channel == 'A':
                socket.default_value = 1.0

        self.outputs.new('SourceIOTextureSocket', "texture")

    def draw_buttons(self, context, layout):
        _draw_size_error(self, layout)

    def process(self, inputs: dict[str, np.ndarray]) -> dict | None:
        _clear_size_error(self)
        arrays = [(name, value) for name, value in inputs.items()
                  if isinstance(value, np.ndarray)]
        if not arrays or not all(_is_channel(value) for _, value in arrays):
            return None
        ref_name, ref = arrays[0]
        for name, value in arrays[1:]:
            _check_size(self, name, value, ref_name, ref)
        height, width = ref.shape

        rgba = np.zeros((height, width, 4), np.float32)
        for index, name in enumerate("RGBA"):
            if name in inputs:
                rgba[..., index] = inputs[name]
        return {"texture": rgba}


class SourceIOTextureBrightnessContrastNode(_AutoKindNode, SourceIOTextureTreeNode):
    bl_idname = "SourceIOTextureBrightnessContrastNode"
    bl_label = "Brightness/Contrast"
    bl_description = "Change the brightness and contrast of a texture or channel"

    brightness: bpy.props.FloatProperty(name="Brightness", default=0.0, soft_min=-1.0, soft_max=1.0,
                                        description="Value added to every pixel after the contrast step")
    contrast: bpy.props.FloatProperty(name="Contrast", default=0.0, soft_min=-1.0, soft_max=1.0,
                                      description="Stretch values away from mid-grey: 0 leaves them as is, "
                                                  "-1 flattens to grey")
    affect_alpha: bpy.props.BoolProperty(name="Affect Alpha", default=False,
                                         description="Also change the alpha channel of a texture; otherwise only RGB")
    clamp_result: bpy.props.BoolProperty(name="Clamp 0..1", default=True,
                                         description="Limit the result to the 0..1 range")

    def draw_buttons(self, context, layout):
        """Draw UI."""
        layout.prop(self, "brightness")
        layout.prop(self, "contrast")
        layout.prop(self, "affect_alpha")
        layout.prop(self, "clamp_result")

    def init(self, context):
        self._add_kind_sockets()

    def process(self, inputs: dict) -> dict | None:
        """Apply brightness/contrast to the linked texture or channel."""
        return _map_kind(inputs.get("Input"), self._texture, self._channel)

    def _texture(self, img):
        if self.affect_alpha:
            img = _apply_bc(img, self.brightness, self.contrast)
        else:
            img[..., :3] = _apply_bc(img[..., :3], self.brightness, self.contrast)
        return _clamp01(img) if self.clamp_result else img

    def _channel(self, values):
        values = _apply_bc(values, self.brightness, self.contrast)
        return _clamp01(values) if self.clamp_result else values


class SourceIOTextureMathNode(_AutoKindNode, SourceIOTextureTreeNode):
    bl_idname = "SourceIOTextureMathNode"
    bl_label = "Math"
    bl_description = "Combine two textures or channels per pixel with a math operation"

    operation: bpy.props.EnumProperty(
        name="Operation",
        description="Math operation applied per pixel; Abs, Negate and Invert use only A",
        items=[
            ('ADD', 'Add', 'A + B'), ('SUB', 'Subtract', 'A - B'),
            ('MUL', 'Multiply', 'A × B'), ('DIV', 'Divide', 'A / B; a divisor near zero is nudged away from zero'),
            ('POW', 'Power', 'A raised to B; negative A counts as 0'),
            ('MIN', 'Min', 'The smaller of A and B'), ('MAX', 'Max', 'The larger of A and B'),
            ('ABS', 'Abs', 'Absolute value of A'), ('NEG', 'Negate', '-A'), ('INV', 'Invert', '1 - A'),
            ('LERP', 'Lerp', 'Blend from A to B by Factor'),
        ],
        default='ADD',
        update=lambda self, context: self.update_operands()
    )
    factor: bpy.props.FloatProperty(name="Factor", default=0.5, min=0.0, max=1.0,
                                    description="Lerp blend amount: 0 gives A, 1 gives B")
    clamp_result: bpy.props.BoolProperty(name="Clamp 0..1", default=False,
                                         description="Limit the result to the 0..1 range")
    size_error: bpy.props.StringProperty(options={'HIDDEN'}, description="Last size mismatch, shown on the node")

    _merged_inputs = (("A", ("A texture", "A channel")), ("B", ("B texture", "B channel")))

    def result_kind(self, kind_of):
        """A texture when an operand it uses is one; nothing without A."""
        a = kind_of(self.inputs["A"])
        if a is None:
            return None
        b = None if self.operation in _UNARY_MATH_OPERATIONS else kind_of(self.inputs["B"])
        return TEXTURE if TEXTURE in (a, b) else CHANNEL

    def draw_buttons(self, context, layout):
        """Draw UI."""
        layout.prop(self, "operation")
        if self.operation == 'LERP':
            layout.prop(self, "factor")
        layout.prop(self, "clamp_result")
        _draw_size_error(self, layout)

    def init(self, context):
        self._add_kind_sockets()

    def update_operands(self):
        """Show B only for the operations that use it."""
        if len(self.inputs) == 2:  # by position: Blender's name lookup skips a disabled socket
            self.inputs[1].enabled = self.operation not in _UNARY_MATH_OPERATIONS

    @staticmethod
    def _pick(value) -> tuple[str | None, np.ndarray | None]:
        """An operand as (kind, array)."""
        if _is_texture(value):
            return "texture", value
        if _is_channel(value):
            return "channel", value
        return None, None

    def process(self, inputs: dict) -> dict | None:
        """Combine A and B per pixel; a channel applies to every component.

        An unlinked B uses its socket value; the single-operand operations ignore B.
        """
        _clear_size_error(self)
        kind_a, a = self._pick(inputs.get("A"))
        if a is None:
            return None
        kind_b, b = (None, None) if self.operation in _UNARY_MATH_OPERATIONS else self._pick(inputs.get("B"))
        if b is None:
            b = float(self.inputs[1].default_value)
        else:
            _check_size(self, f"B {kind_b}", b, f"A {kind_a}", a)
        a = ensure_f32(a)
        if isinstance(b, np.ndarray):
            b = ensure_f32(b)
        if "texture" in (kind_a, kind_b):
            a, b = self._match_components(kind_a, a, kind_b, b)
        r = _MATH_OPERATIONS[self.operation](a, b, float(self.factor))
        return {"Result": _clamp01(r) if self.clamp_result else r}

    @staticmethod
    def _match_components(kind_a, a, kind_b, b):
        """Give a texture operation operands that broadcast: channels gain a component axis."""
        if kind_a == "channel":
            a = a[..., None]
        if kind_b == "channel":
            b = b[..., None]
        elif kind_a == kind_b == "texture" and a.shape[-1] != b.shape[-1]:
            # RGB with RGBA: the RGB side gets an opaque alpha.
            a, b = (_with_alpha(item) for item in (a, b))
        return a, b


class SourceIOTextureMixNode(SourceIOTextureTreeNode):
    """Blend A into B with a constant or per-pixel factor."""
    bl_idname = "SourceIOTextureMixNode"
    bl_label = "Mix Textures"

    size_error: bpy.props.StringProperty(options={'HIDDEN'}, description="Last size mismatch, shown on the node")

    def init(self, context):
        for name in ("A", "B"):
            self.inputs.new('SourceIOTextureSocket', name)
        self.inputs.new('SourceIOTextureChannelSocket', "Factor").default_value = 0.5
        self.outputs.new('SourceIOTextureSocket', "texture")

    def draw_buttons(self, context, layout):
        _draw_size_error(self, layout)

    def process(self, inputs: dict) -> dict | None:
        _clear_size_error(self)
        a, b = inputs.get("A"), inputs.get("B")
        if not (_is_texture(a) and _is_texture(b)):
            return None
        _check_size(self, "B", b, "A", a)
        factor = inputs.get("Factor")
        if _is_channel(factor):
            _check_size(self, "Factor", factor, "A", a)
            factor = _clamp01(ensure_f32(factor))[..., None]
        elif isinstance(factor, (float, int)):
            factor = max(0.0, min(1.0, factor))
        else:
            raise ValueError("Factor needs a channel or a numeric value")

        a, b = ensure_f32(a), ensure_f32(b)
        if a.shape[-1] != b.shape[-1]:
            a, b = _with_alpha(a), _with_alpha(b)
        mixed = np.empty(a.shape, np.float32)

        def work(rows):
            weight = factor[rows] if isinstance(factor, np.ndarray) else factor
            band = mixed[rows]
            np.multiply(a[rows], 1.0 - weight, out=band)
            band += b[rows] * weight

        _by_rows(a.shape[0], a.shape[1] * a.shape[2], work)
        return {"texture": mixed}


class SourceIOChannelRemapNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIOChannelRemapNode"
    bl_label = "Remap (Channel)"
    bl_description = "Map a channel from an input range to an output range, with gamma and an optional smooth curve"

    in_min: bpy.props.FloatProperty(name="In Min", default=0.0, soft_min=-10.0, soft_max=10.0,
                                    description="Input value that maps to Out Min; above In Max reverses the channel")
    in_max: bpy.props.FloatProperty(name="In Max", default=1.0, soft_min=-10.0, soft_max=10.0,
                                    description="Input value that maps to Out Max")
    out_min: bpy.props.FloatProperty(name="Out Min", default=0.0, soft_min=-10.0, soft_max=10.0,
                                     description="Output value for an input at In Min")
    out_max: bpy.props.FloatProperty(name="Out Max", default=1.0, soft_min=-10.0, soft_max=10.0,
                                     description="Output value for an input at In Max")
    gamma: bpy.props.FloatProperty(name="Gamma", default=1.0, min=1e-6, soft_min=0.1, soft_max=4.0,
                                   description="Gamma of the value between the ranges; above 1 brightens the "
                                               "midtones")
    curve: bpy.props.EnumProperty(
        name="Curve",
        description="Shape of the transition from the output minimum to the maximum",
        items=[('LINEAR', 'Linear', 'Straight line'),
               ('SMOOTHSTEP', 'Smoothstep', 'Ease in and out'),
               ('SMOOTHER', 'Smootherstep', 'Ease in and out more gently')],
        default='LINEAR'
    )
    clamp_input: bpy.props.BoolProperty(name="Clamp Input 0..1", default=True,
                                        description="Limit the input to the In Min to In Max range before remapping")
    clamp_result: bpy.props.BoolProperty(name="Clamp Result 0..1", default=False,
                                         description="Limit the result to the 0..1 range")

    def draw_buttons(self, context, layout):
        """Draw the node UI."""
        col = layout.column(align=True)
        row = col.row(align=True)
        row.prop(self, "in_min")
        row.prop(self, "in_max")
        row = col.row(align=True)
        row.prop(self, "out_min")
        row.prop(self, "out_max")
        col.prop(self, "gamma")
        col.prop(self, "curve", text="")
        row = col.row(align=True)
        row.prop(self, "clamp_input")
        row.prop(self, "clamp_result")

    def init(self, context):
        """Create sockets."""
        self.inputs.new('SourceIOTextureChannelSocket', "channel")
        self.outputs.new('SourceIOTextureChannelSocket', "channel")

    def process(self, inputs: dict) -> dict | None:
        """Remap a channel from [In Min, In Max] to [Out Min, Out Max].

        Gamma and the curve shape the normalized value in between.
        """
        ch = inputs.get("channel")
        if not _is_channel(ch):
            return None
        x = ensure_f32(ch.copy())
        # A reversed input range (In Min > In Max) inverts the channel.
        denom = self.in_max - self.in_min
        if abs(denom) < 1e-6:
            denom = math.copysign(1e-6, denom)
        x = (x - self.in_min) / denom
        if self.clamp_input:
            x = np.clip(x, 0.0, 1.0)
        if self.gamma != 1.0:
            x = np.power(np.clip(x, 0.0, 1.0), 1.0 / float(self.gamma))
        curve = _REMAP_CURVES[self.curve]
        if curve is not None:
            x = curve(np.clip(x, 0.0, 1.0))
        y = self.out_min + x * (self.out_max - self.out_min)
        if self.clamp_result:
            y = np.clip(y, 0.0, 1.0)
        return {"channel": y}


class SourceIONormalOpsNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIONormalOpsNode"
    bl_label = "Normal Map Ops"
    bl_description = "Fix up a normal map: flip green, swap red and green, rebuild Z and renormalize"

    flip_green: bpy.props.BoolProperty(name="Flip Green (DX/GL)", default=False,
                                       description="Invert the green channel to convert between DirectX and OpenGL "
                                                   "normal maps")
    swap_rg: bpy.props.BoolProperty(name="Swap R/G", default=False,
                                    description="Swap the red and green channels")
    renormalize: bpy.props.BoolProperty(name="Renormalize", default=True,
                                        description="Rescale every normal to unit length")
    rebuild_z: bpy.props.BoolProperty(name="Rebuild Z", default=False,
                                      description="Recompute blue (Z) from red and green, for two-channel normal maps")

    def draw_buttons(self, context, layout):
        layout.prop(self, "flip_green")
        layout.prop(self, "swap_rg")
        layout.prop(self, "renormalize")
        layout.prop(self, "rebuild_z")

    def init(self, context):
        self.inputs.new('SourceIOTextureSocket', "texture")
        self.outputs.new('SourceIOTextureSocket', "texture")

    def process(self, inputs: dict) -> dict | None:
        tex = inputs.get("texture")
        if not _is_texture(tex):
            return None
        result = np.empty(tex.shape, np.float32)
        # Node settings read here: the row workers must not touch Blender data
        flip_green, swap_rg, renormalize, rebuild_z = self.flip_green, self.swap_rg, self.renormalize, self.rebuild_z

        def work(rows):
            img = result[rows]
            img[...] = tex[rows]
            rgb = img[..., :3]
            if flip_green:
                rgb[..., 1] = 1.0 - rgb[..., 1]
            if swap_rg:
                r = rgb[..., 0].copy()
                rgb[..., 0] = rgb[..., 1]
                rgb[..., 1] = r
            if renormalize or rebuild_z:
                v = rgb * 2.0 - 1.0
                if rebuild_z:
                    x = v[..., 0]
                    y = v[..., 1]
                    z = np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0))
                    v = np.stack((x, y, z), axis=-1)
                img[..., :3] = (_normalized(v) + 1.0) * 0.5
            np.clip(img, 0.0, 1.0, out=img)

        _by_rows(tex.shape[0], tex.shape[1] * tex.shape[2], work)
        return {"texture": result}


class SourceIOHeightToNormalNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIOHeightToNormalNode"
    bl_label = "Height → Normal"
    bl_description = "Generate a normal map from a height channel"

    strength: bpy.props.FloatProperty(name="Strength", default=1.0, soft_min=0.0, soft_max=10.0,
                                      description="Slope multiplier; higher values give a steeper normal map")
    invert_y: bpy.props.BoolProperty(name="Invert Y", default=False,
                                     description="Invert the green (Y) channel of the result")
    preserve_scale: bpy.props.BoolProperty(name="Preserve Scale", default=True,
                                           description="Normalize the normals to unit length; off keeps the raw "
                                                       "slope vectors")

    def draw_buttons(self, context, layout):
        layout.prop(self, "strength")
        layout.prop(self, "preserve_scale")
        layout.prop(self, "invert_y")

    def init(self, context):
        self.inputs.new('SourceIOTextureChannelSocket', "height")
        self.outputs.new('SourceIOTextureSocket', "texture")

    def process(self, inputs: dict) -> dict | None:
        h = inputs.get("height")
        if not _is_channel(h):
            return None
        height = ensure_f32(h)
        dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
        dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5
        s = float(self.strength)
        normal = np.stack((-dx * s, -dy * s, np.ones_like(height)), axis=-1)
        if self.preserve_scale:
            normal = _normalized(normal)
        out = _unit_vec_to_rgb(normal)
        if self.invert_y:
            out[..., 1] = 1.0 - out[..., 1]
        return {"texture": _clamp01(out)}


class SourceIONormalBlendNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIONormalBlendNode"
    bl_label = "Blend Normals"
    bl_description = "Combine a detail normal map into a base normal map"

    method: bpy.props.EnumProperty(
        name="Method",
        description="How the base and detail normals are combined",
        items=[
            ('WHITEOUT', 'Whiteout', 'Add the X and Y of both normals and multiply their Z'),
            ('OVERLAY', 'Overlay', 'Overlay-style blend of the two normals'),
            ('LATLONG', 'Lat/Long', 'Blend the latitude and longitude angles of the two normals')
        ],
        default='WHITEOUT'
    )

    factor: bpy.props.FloatProperty(name="Factor", default=1.0, min=0.0, max=1.0,
                                    description="How much of the detail normal map is applied; 0 keeps the base")
    renormalize: bpy.props.BoolProperty(name="Renormalize", default=True,
                                        description="Rescale every blended normal to unit length")
    size_error: bpy.props.StringProperty(options={'HIDDEN'}, description="Last size mismatch, shown on the node")

    def draw_buttons(self, context, layout):
        layout.prop(self, "method", text="")
        layout.prop(self, "factor")
        layout.prop(self, "renormalize")
        _draw_size_error(self, layout)

    def init(self, context):
        self.inputs.new('SourceIOTextureSocket', "Base")
        self.inputs.new('SourceIOTextureSocket', "Detail")
        self.outputs.new('SourceIOTextureSocket', "texture")

    def process(self, inputs: dict) -> dict | None:
        _clear_size_error(self)
        base = inputs.get("Base")
        detail = inputs.get("Detail")
        if not (_is_texture(base) and _is_texture(detail)):
            return None
        _check_size(self, "Detail", detail, "Base", base)
        blend, factor, has_alpha = _NORMAL_BLENDS[self.method], self.factor, base.shape[-1] == 4
        renormalize = self.renormalize  # read here: the row workers must not touch Blender data
        res = np.empty((*base.shape[:2], 4), np.float32)

        def work(rows):
            out = blend(_rgb_to_unit_vec(base[rows]), _rgb_to_unit_vec(detail[rows]), factor)
            if renormalize:
                out = _normalized(out)
            band = res[rows]
            band[..., :3] = (out + 1.0) * 0.5
            band[..., 3] = base[rows, :, 3] if has_alpha else 1.0
            np.clip(band, 0.0, 1.0, out=band)

        _by_rows(res.shape[0], res.shape[1] * 4, work)
        return {"texture": res}


class SourceIOColorSpaceNode(_AutoKindNode, SourceIOTextureTreeNode):
    bl_idname = "SourceIOColorSpaceNode"
    bl_label = "Color Space"
    bl_description = "Convert a texture or channel between sRGB and linear colour"

    direction: bpy.props.EnumProperty(
        name="Direction",
        description="Conversion direction; the alpha of a texture is left unchanged",
        items=[('SRGB2LIN', 'sRGB → Linear', 'Decode sRGB values to linear'),
               ('LIN2SRGB', 'Linear → sRGB', 'Encode linear values as sRGB')],
        default='SRGB2LIN'
    )
    clamp_result: bpy.props.BoolProperty(name="Clamp 0..1", default=True,
                                         description="Limit the result to the 0..1 range")

    def draw_buttons(self, context, layout):
        layout.prop(self, "direction", text="")
        layout.prop(self, "clamp_result")

    def init(self, context):
        self._add_kind_sockets()

    def _convert(self, values):
        if self.direction == 'SRGB2LIN':
            return srgb_to_linear(values, 1)
        return linear_to_srgb(values, 1)

    def process(self, inputs: dict) -> dict | None:
        return _map_kind(inputs.get("Input"), self._texture, self._channel)

    def _texture(self, img):
        img[..., :3] = self._convert(img[..., :3])
        return _clamp01(img) if self.clamp_result else img

    def _channel(self, values):
        values = self._convert(values)
        return _clamp01(values) if self.clamp_result else values


def _dimension(value, label):
    """A linked or inline Width/Height as a positive int."""
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))):
        raise ValueError(f"{label} needs a positive integer, got "
                         f"{type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{label} must be greater than 0, got {value}")
    return int(value)


def _check_output_size(src, width, height):
    size = width * height * (src.shape[2] if src.ndim == 3 else 1) * 4
    if size > _MAX_RESIZE_BYTES:
        raise ValueError(f"{width}×{height} output needs "
                         f"{size / (1 << 30):.1f} GiB, more than the "
                         f"{_MAX_RESIZE_BYTES >> 30} GiB limit")


class SourceIOTextureResizeNode(_AutoKindNode, SourceIOTextureTreeNode):
    """Resample a texture or channel to exact pixel dimensions."""
    bl_idname = "SourceIOTextureResizeNode"
    bl_label = "Resize (Texture/Channel)"

    filter: bpy.props.EnumProperty(
        name="Filter",
        description="Resampling method used to reach the new size",
        items=[('NEAREST', 'Nearest', 'Copy the nearest source pixel'),
               ('BILINEAR', 'Bilinear',
                'Interpolate the four nearest source pixels')],
        default='BILINEAR'
    )

    # Generated textures render at the requested size instead of being resampled
    accepts_procedural = True

    def draw_buttons(self, context, layout):
        layout.prop(self, "filter", text="")

    def init(self, context):
        self._add_kind_sockets()
        for name in ("Width", "Height"):
            self.inputs.new('NodeSocketInt', name).default_value = 1024

    def process(self, inputs: dict) -> dict | None:
        src = inputs.get("Input")
        width = _dimension(inputs.get("Width"), "Width")
        height = _dimension(inputs.get("Height"), "Height")
        if isinstance(src, ProceduralTexture):
            # A generated texture renders at the exact size, without resampling
            return {"Result": src.bake((width, height))}
        if not (_is_texture(src) or _is_channel(src)):
            return None
        if src.shape[:2] == (height, width):
            return {"Result": ensure_f32(src)}
        _check_output_size(src, width, height)
        return {"Result": _resize(src, width, height, self.filter == 'NEAREST')}


class SourceIOTextureClampNode(_AutoKindNode, SourceIOTextureTreeNode):
    """Pass a texture or channel on unchanged, marked to clamp at its edges."""
    bl_idname = "SourceIOTextureClampNode"
    bl_label = "Texture Clamp"
    bl_description = ("Stop the texture from repeating outside 0 to 1. "
                      "Connect it last, right before the material or VTF Output")

    clamp_u: bpy.props.BoolProperty(
        name="Clamp U", default=True, description="Clamp horizontal texture coordinates instead of repeating")
    clamp_v: bpy.props.BoolProperty(
        name="Clamp V", default=True, description="Clamp vertical texture coordinates instead of repeating")

    def init(self, context):
        self._add_kind_sockets()

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        row.prop(self, "clamp_u")
        row.prop(self, "clamp_v")

    def recipe(self, resolve):
        socket = self.inputs["Input"]
        if not socket.is_linked:
            raise GraphBuildError(f'{self.name}: connect a texture or channel')
        value = resolve(socket)
        clamp_u, clamp_v = self.clamp_u, self.clamp_v
        if not (clamp_u or clamp_v):
            return value
        if isinstance(value, ClampedTexture):
            clamp_u, clamp_v = clamp_u or value.clamp_u, clamp_v or value.clamp_v
            value = value.value
        return ClampedTexture(value, clamp_u, clamp_v, self.name)


class SourceIOTextureTileNode(SourceIOTextureTreeNode):
    """Bake repeated copies of the input into the output texture."""
    bl_idname = "SourceIOTextureTileNode"
    bl_label = "Tile Texture"

    tiles_x: bpy.props.IntProperty(name="Tiles X", default=1, min=1, description="Copies across the width")
    tiles_y: bpy.props.IntProperty(name="Tiles Y", default=1, min=1, description="Copies down the height")
    resample: bpy.props.BoolProperty(
        name="Resize Output", description="Bilinearly resample to an exact resolution")
    output_width: bpy.props.IntProperty(name="Width", default=1024, min=1,
                                        description="Width in pixels of the resampled output")
    output_height: bpy.props.IntProperty(name="Height", default=1024, min=1,
                                         description="Height in pixels of the resampled output")

    def init(self, context):
        self.inputs.new('SourceIOTextureSocket', "texture")
        self.outputs.new('SourceIOTextureSocket', "texture")

    def draw_buttons(self, context, layout):
        layout.prop(self, "tiles_x")
        layout.prop(self, "tiles_y")
        layout.prop(self, "resample")
        if self.resample:
            layout.prop(self, "output_width")
            layout.prop(self, "output_height")

    def process(self, inputs: dict) -> dict | None:
        src = inputs.get("texture")
        if not _is_texture(src):
            return None
        src_h, src_w, channels = src.shape
        tiles_x, tiles_y = self.tiles_x, self.tiles_y
        tiled_size = (src_w * tiles_x, src_h * tiles_y)
        width, height = ((self.output_width, self.output_height)
                         if self.resample else tiled_size)
        if (tiles_x, tiles_y) == (1, 1) and (width, height) == tiled_size:
            return {"texture": ensure_f32(src)}
        _check_output_size(src, width, height)
        if (width, height) == tiled_size:
            tiled = np.empty((tiles_y, src_h, tiles_x, src_w, channels), np.float32)
            tiled[...] = src[:, None, :, :]
            return {"texture": tiled.reshape(height, width, channels)}
        return {"texture": _resize(src, width, height, False, repeats=(tiles_x, tiles_y))}


def _channel_like(node, value, normal, label):
    """Broadcast an unlinked channel default (float) to the normal map size
    or validate a linked HxW channel.
    """
    if isinstance(value, np.ndarray):
        if not _is_channel(value):
            raise ValueError(f"{label} needs a channel (H×W), got an array "
                             f"of shape {value.shape}")
        _check_size(node, label, value, "Normal", normal)
        return ensure_f32(value)
    return np.full(normal.shape[:2],
                   float(value if value is not None else 0.0), np.float32)


def phong_exponent(roughness, mode="PHYSICAL", max_exponent=150.0):
    """Source Phong exponent (1..150) for a roughness array, as PBR to Phong writes it.

    PHYSICAL: the Blinn-Phong exponent matching GGX (2 / roughness^4 - 2) divided
    by 4, because Source raises R.L, not N.H, and R.L spans twice the angle.
    LINEAR: the exponent channel is 1 - roughness.
    """
    roughness = np.asarray(roughness, np.float32)
    if mode == "PHYSICAL":
        alpha = np.maximum(roughness * roughness, 1e-4)
        return np.clip((2.0 / (alpha * alpha) - 2.0) / 4.0, 1.0, max_exponent)
    return 1.0 + 149.0 * (1.0 - roughness)


class SourceIOPBRToPhongNode(SourceIOTextureTreeNode):
    """Roughness/metalness + normal map -> VertexLitGeneric
    $phongexponenttexture and $bumpmap.

    Phong exponent texture: R = exponent ((n - 1) / 149, Source maps R to
    1..150), G = albedo tint mask (metalness, used with $phongalbedotint),
    B = 0, A = rim light mask.
    Normal output: the normal map RGB with the specular mask in alpha (VLG
    reads the phong mask from the bumpmap alpha; $normalmapalphaenvmapmask
    also uses it as the envmap mask). Mask = specular ×
    ((1 - roughness) / gloss reference) ^ gloss power, clamped to 0..1.
    Energy peak: Source's pow(R.L, n) peaks at 1 whatever n is, so sharp
    highlights lose energy; a conserving Phong lobe is (n + 2) / 2 times
    brighter. With a peak P > 0 the mask is multiplied by (n + 2) / P; set
    $phongboost to P times your scale so the largest (mask × (n + 2)) in the
    material lands on mask 1.
    Exponent scale: the written exponent is n × scale (at least 1), a wider
    lobe for a $phongwarptexture that narrows it back; the energy peak still
    uses n.
    """
    bl_idname = "SourceIOPBRToPhongNode"
    bl_label = "PBR to Phong"
    bl_description = ("Turn roughness, metalness and a normal map into a $phongexponenttexture and a $bumpmap "
                      "carrying the specular mask")

    exponent_mode: bpy.props.EnumProperty(name="Exponent", items=(
        ("PHYSICAL", "GGX matched",
         "Phong exponent matching GGX: n = (2 / roughness^4 - 2) / 4 "
         "(Source raises R.L, not N.H, so the Blinn exponent is divided by 4)"),
        ("LINEAR", "Linear gloss", "Exponent channel = 1 - roughness"),
    ), default="PHYSICAL", description="How roughness becomes the Phong exponent in the red channel")
    max_exponent: bpy.props.FloatProperty(
        name="Max exponent", default=150.0, min=1.0, max=150.0,
        description="Exponent written for perfectly smooth texels")
    energy_peak: bpy.props.FloatProperty(
        name="Energy peak", default=0.0, min=0.0,
        description="0: off. Otherwise the mask is multiplied by "
                    "(exponent + 2) / this, so sharp highlights keep their "
                    "energy; put this value (times a scale) in $phongboost")
    exponent_scale: bpy.props.FloatProperty(
        name="Exponent scale", default=1.0, min=0.001, max=1.0,
        description="Written exponent = exponent × this (at least 1). Below 1 "
                    "widens the highlight, for a $phongwarptexture that "
                    "shapes it back")
    dielectric_mask: bpy.props.FloatProperty(
        name="Dielectric specular", default=0.25, min=0.0, max=1.0,
        description="Specular mask of non-metals (metals use 1)")
    mask_gloss_power: bpy.props.FloatProperty(
        name="Mask gloss power", default=1.0, min=0.0,
        description="Mask is multiplied by ((1 - roughness) / reference) ^ power")
    mask_gloss_reference: bpy.props.FloatProperty(
        name="Mask gloss reference", default=1.0, min=0.001, max=1.0,
        description="Gloss (1 - roughness) at which that factor reaches 1; glossier "
                    "texels clamp at 1")
    size_error: bpy.props.StringProperty(options={'HIDDEN'}, description="Last size mismatch, shown on the node")

    def init(self, context):
        self.width = 200
        self.inputs.new('SourceIOTextureChannelSocket',
                        "Roughness").default_value = 0.5
        self.inputs.new('SourceIOTextureChannelSocket',
                        "Metalness").default_value = 0.0
        self.inputs.new('SourceIOTextureSocket', "Normal")
        self.inputs.new('SourceIOTextureChannelSocket',
                        "Rim mask").default_value = 1.0
        self.outputs.new('SourceIOTextureSocket', "Phong exponent")
        self.outputs.new('SourceIOTextureSocket', "Normal")
        self.outputs.new('SourceIOTextureChannelSocket', "Specular mask")

    def draw_buttons(self, context, layout):
        layout.prop(self, "exponent_mode")
        if self.exponent_mode == "PHYSICAL":
            layout.prop(self, "max_exponent")
        layout.prop(self, "dielectric_mask")
        layout.prop(self, "mask_gloss_power")
        layout.prop(self, "mask_gloss_reference")
        layout.prop(self, "energy_peak")
        layout.prop(self, "exponent_scale")
        _draw_size_error(self, layout)

    def process(self, inputs: dict) -> dict | None:
        _clear_size_error(self)
        normal = inputs.get("Normal")
        if not _is_texture(normal):
            return None
        shape = normal.shape[:2]
        channels = [_channel_like(self, inputs.get(label), normal, label)
                    for label in ("Roughness", "Metalness", "Rim mask")]
        phong = np.zeros((*shape, 4), np.float32)
        bump = np.empty((*shape, 4), np.float32)
        specular_mask = np.empty(shape, np.float32)
        # Node settings read here: the row workers must not touch Blender data
        mode, max_exponent, scale = self.exponent_mode, self.max_exponent, self.exponent_scale
        dielectric, reference, power = self.dielectric_mask, self.mask_gloss_reference, self.mask_gloss_power
        peak = self.energy_peak

        def work(rows):
            roughness, metalness, rim = (_clamp01(channel[rows]) for channel in channels)
            gloss = 1.0 - roughness
            exponent = phong_exponent(roughness, mode, max_exponent)
            phong[rows, :, 0] = (np.maximum(exponent * scale, 1.0) - 1.0) / 149.0
            phong[rows, :, 1] = metalness
            phong[rows, :, 3] = rim
            specular = dielectric + (1.0 - dielectric) * metalness
            mask = specular * (gloss / reference) ** power
            if peak > 0.0:
                mask = mask * (exponent + 2.0) / peak
            mask = _clamp01(mask).astype(np.float32)
            bump[rows, :, :3] = normal[rows, :, :3]
            bump[rows, :, 3] = mask
            specular_mask[rows] = mask

        _by_rows(shape[0], shape[1] * 4, work)
        return {"Phong exponent": phong, "Normal": bump, "Specular mask": specular_mask}


class SourceIOSolidColorNode(SourceIOTextureTreeNode):
    """One colour without a size: it takes the size of the textures it meets in the node it feeds, or 8×8
    straight into VTF Output. The colour is stored as shown (like an 8-bit image)."""
    bl_idname = "SourceIOSolidColorNode"
    bl_label = "Solid Color"
    bl_description = "A single-colour texture that takes the size of the textures it is combined with"

    color: bpy.props.FloatVectorProperty(name="Color", subtype='COLOR_GAMMA', size=4, min=0.0, max=1.0,
                                         default=(1.0, 1.0, 1.0, 1.0),
                                         description="Colour and alpha, stored as shown like an 8-bit image")

    def init(self, context):
        self.outputs.new('SourceIOTextureSocket', "texture")

    def draw_buttons(self, context, layout):
        layout.prop(self, "color", text="")

    def process(self, inputs: dict) -> dict:
        color = np.array(self.color, np.float32)
        return {"texture": ProceduralTexture(None, lambda width, height: np.tile(color, (height, width, 1)))}


def _new_ramp() -> bpy.types.Texture:
    """A hidden Blend texture holding a node's colour ramp, opaque black to white (Blender's starts transparent)."""
    texture = bpy.data.textures.new(".SourceIO color ramp", 'BLEND')
    texture.use_color_ramp = True
    texture.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    return texture


class SourceIOColorRampNode(SourceIOTextureTreeNode):
    """The colour ramp across the texture (left = U 0), every row the same: a $lightwarptexture (U = the
    lighting term, dark to lit; Source doubles its texels, so set Scale 0.5 for white = full light) or any
    gradient. Generated at Width × Height straight into VTF Output, at the size of the textures it meets
    elsewhere. Sampled at texel centres; set Clamp S/T on the VTF Output of a lookup texture."""
    bl_idname = "SourceIOColorRampNode"
    bl_label = "Color Ramp"
    bl_description = "Generate a horizontal colour-ramp texture, such as a $lightwarptexture"

    ramp: bpy.props.PointerProperty(type=bpy.types.Texture, options={'HIDDEN'},
                                    description="Hidden texture that stores this node's colour ramp")
    texture_width: bpy.props.IntProperty(name="Width", default=256, min=1, max=8192,
                                         description="Width of the generated texture in pixels")
    texture_height: bpy.props.IntProperty(name="Height", default=16, min=1, max=8192,
                                          description="Height of the generated texture in pixels; every row is "
                                                      "the same")
    color_space: bpy.props.EnumProperty(name="Store", description="How the ramp values are written", items=(
        ('LINEAR', "Linear values",
         "Write the ramp's values unchanged: Source reads warp textures without sRGB decoding"),
        ('SRGB', "As shown", "Encode the ramp to sRGB like the widget shows it, for colour textures"),
    ), default='LINEAR')
    scale: bpy.props.FloatProperty(name="Scale", default=1.0, min=0.0,
                                   description="RGB multiplier; 0.5 for a $lightwarptexture, which Source doubles")

    def init(self, context):
        self.width = 260
        self.ramp = _new_ramp()
        self.outputs.new('SourceIOTextureSocket', "texture")

    def copy(self, node):
        # A copied node edits its own ramp
        self.ramp = node.ramp.copy() if node.ramp else _new_ramp()

    def draw_buttons(self, context, layout):
        if self.ramp is not None:
            layout.template_color_ramp(self.ramp, "color_ramp", expand=True)
        row = layout.row(align=True)
        row.prop(self, "texture_width")
        row.prop(self, "texture_height")
        layout.prop(self, "color_space", text="")
        layout.prop(self, "scale")

    def row(self, width: int) -> np.ndarray:
        """The ramp sampled at ``width`` texel centres, (width, 4)."""
        if self.ramp is None:
            raise ValueError("the node has lost its colour ramp; add a new Color Ramp node")
        evaluate = self.ramp.color_ramp.evaluate
        row = np.array([evaluate((index + 0.5) / width) for index in range(width)], np.float32)
        row[:, :3] *= self.scale
        if self.color_space == 'SRGB':
            row[:, :3] = linear_to_srgb(np.clip(row[:, :3], 0.0, None), 1)
        return row

    def process(self, inputs: dict) -> dict:
        return {"texture": ProceduralTexture((self.texture_width, self.texture_height),
                                             lambda width, height: np.tile(self.row(width), (height, 1, 1)))}


def _ramp_row(texture, width: int) -> np.ndarray:
    """A texture as one row of ``width`` texels: generated ones rendered at that width, others' middle row
    resampled."""
    if isinstance(texture, ProceduralTexture):
        return texture.bake((width, 1))[0]
    return _resize(_with_alpha(ensure_f32(texture)), width, 1, False)[0]


def blend_rows(positions, rows, height: int) -> np.ndarray:
    """Rows (k, width, 4) at ``positions`` (k,) blended down a texture ``height`` tall, top row V 0, as bottom-up
    texels: linear between the rows around each texel centre's V, the first/last row past the ends."""
    order = np.argsort(positions, kind='stable')
    positions, rows = np.asarray(positions, np.float32)[order], np.asarray(rows, np.float32)[order]
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    if len(rows) == 1:
        top_down = np.repeat(rows[:1], height, axis=0)
    else:
        # The row past v: with equal positions searchsorted's 'right' takes the later one
        after = np.clip(np.searchsorted(positions, v, side='right'), 1, len(rows) - 1)
        before = after - 1
        span = positions[after] - positions[before]
        t = np.clip(np.where(span > 0, (v - positions[before]) / np.where(span > 0, span, 1),
                             (v >= positions[after]).astype(np.float32)), 0.0, 1.0)
        top_down = rows[before] + (rows[after] - rows[before]) * t[:, None, None]
    return np.ascontiguousarray(top_down[::-1])


def _sync_ramp_inputs(node, context=None):
    """Keep a Ramp/Fresnel input pair per ramp; added ones start evenly spaced."""
    count = node.ramp_count
    while len(node.inputs) > 2 * count:
        node.inputs.remove(node.inputs[-1])
    for index in range(len(node.inputs) // 2, count):
        node.inputs.new('SourceIOTextureSocket', f"Ramp {index + 1}")
        node.inputs.new('SourceIOFactorSocket', f"Fresnel {index + 1}").default_value = (
            index / (count - 1) if count > 1 else 0.0)


class SourceIOPhongWarpNode(SourceIOTextureTreeNode):
    """A $phongwarptexture from colour ramps: across, the highlight (U = pow(R·L, n), faint edge to centre);
    down, the $phongfresnelranges value (V, top row 0 = facing the camera). Each ramp lies at its Fresnel
    value, rows between blend linearly and rows past the first/last ramp copy it. With a warp Source skips its
    own Fresnel multiply: the rows carry it. Works for any vertical blend of ramps. Connect Color Ramp nodes
    (or any texture: its middle row); set Clamp S/T on the VTF Output."""
    bl_idname = "SourceIOPhongWarpNode"
    bl_label = "Phong Warp"
    bl_description = "Build a $phongwarptexture from colour ramps placed at $phongfresnelranges values"
    # Ramps render at this node's width instead of their own size
    accepts_procedural = True

    ramp_count: bpy.props.IntProperty(name="Ramps", default=2, min=1, max=16, update=_sync_ramp_inputs,
                                      description="Number of Ramp and Fresnel input pairs blended down the texture")
    texture_width: bpy.props.IntProperty(name="Width", default=256, min=1, max=8192,
                                         description="Width of the generated texture in pixels (the highlight axis)")
    texture_height: bpy.props.IntProperty(name="Height", default=256, min=1, max=8192,
                                          description="Height of the generated texture in pixels (the Fresnel axis)")

    def init(self, context):
        self.width = 200
        self.outputs.new('SourceIOTextureSocket', "texture")
        _sync_ramp_inputs(self)

    def draw_buttons(self, context, layout):
        layout.prop(self, "ramp_count")
        row = layout.row(align=True)
        row.prop(self, "texture_width")
        row.prop(self, "texture_height")

    def process(self, inputs: dict) -> dict:
        ramps, positions = [], []
        for index in range(1, self.ramp_count + 1):
            ramp = inputs.get(f"Ramp {index}")
            if not (isinstance(ramp, ProceduralTexture) or _is_texture(ramp)):
                raise ValueError(f"connect a texture to Ramp {index}")
            position = inputs.get(f"Fresnel {index}")
            if not isinstance(position, (int, float)):
                raise ValueError(f"Fresnel {index} needs a number")
            ramps.append(ramp)
            positions.append(float(position))

        def render(width, height):
            return blend_rows(positions, [_ramp_row(ramp, width) for ramp in ramps], height)

        return {"texture": ProceduralTexture((self.texture_width, self.texture_height), render)}
