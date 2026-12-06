import math

import bpy
import numpy as np

from SourceIO.blender_bindings.source1.model_export.material_assets import ProceduralTexture
from SourceIO.blender_bindings.ui.export_nodes.nodes.base_node import (
    SourceIOTextureTreeNode)
from SourceIO.library.utils.math_utilities import (
    ensure_f32, linear_to_srgb, srgb_to_linear)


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
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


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
# Elements per temporary array while resampling a band of output rows.
_RESIZE_BAND_ELEMENTS = 1 << 22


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
    band = max(1, _RESIZE_BAND_ELEMENTS
               // (max(src_w, width) * (extra[0] if extra else 1)))
    if nearest:
        def nearest_axis(src_size, dst_size, tiles):
            extent = src_size * tiles
            indices = np.clip(np.floor(_source_coords(extent, dst_size) + 0.5),
                              0, extent - 1).astype(np.intp)
            return indices % src_size if tiles != 1 else indices

        ys = nearest_axis(src_h, height, tiles_y)
        xs = nearest_axis(src_w, width, tiles_x)
        for start in range(0, height, band):
            out[start:start + band] = src[ys[start:start + band]][:, xs]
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
    for start in range(0, height, band):
        rows = slice(start, start + band)
        t = ty[rows].reshape(-1, 1, *ones)
        top = src[y0[rows]]
        mixed = top + (src[y1[rows]] - top) * t
        left = mixed[:, x0]
        out[rows] = left + (mixed[:, x1] - left) * tx
    return out


class SourceIOTextureInvertChannelsNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIOTextureInvertChannelsNode"
    bl_label = "Invert Channels"

    invert_r: bpy.props.BoolProperty(name="Invert R", default=False)
    invert_b: bpy.props.BoolProperty(name="Invert B", default=False)
    invert_g: bpy.props.BoolProperty(name="Invert G", default=False)
    invert_a: bpy.props.BoolProperty(name="Invert A", default=False)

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
        if self.invert_r:
            img_data[..., 0] = 1.0 - img_data[..., 0]
        if self.invert_g:
            img_data[..., 1] = 1.0 - img_data[..., 1]
        if self.invert_b:
            img_data[..., 2] = 1.0 - img_data[..., 2]
        if self.invert_a and has_alpha:
            img_data[..., 3] = 1.0 - img_data[..., 3]

        return {"texture": img_data}


class SourceIOTextureSplitChannelsNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIOTextureSplitChannelsNode"
    bl_label = "Split Channels"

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

    size_error: bpy.props.StringProperty(options={'HIDDEN'})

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

        if "R" in inputs:
            rgba[..., 0] = inputs["R"]
        if "G" in inputs:
            rgba[..., 1] = inputs["G"]
        if "B" in inputs:
            rgba[..., 2] = inputs["B"]
        if "A" in inputs:
            rgba[..., 3] = inputs["A"]

        return {"texture": rgba}


class SourceIOTextureBrightnessContrastNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIOTextureBrightnessContrastNode"
    bl_label = "Brightness/Contrast"

    input_mode: bpy.props.EnumProperty(
        name="Input",
        items=[('AUTO', 'Auto', ''), ('TEXTURE', 'Texture', ''),
               ('CHANNEL', 'Channel', '')],
        default='AUTO',
        update=lambda self, ctx: self._sync_io_visibility()
    )
    brightness: bpy.props.FloatProperty(name="Brightness", default=0.0,
                                        soft_min=-1.0, soft_max=1.0)
    contrast: bpy.props.FloatProperty(name="Contrast", default=0.0,
                                      soft_min=-1.0, soft_max=1.0)
    affect_alpha: bpy.props.BoolProperty(name="Affect Alpha", default=False)
    clamp_result: bpy.props.BoolProperty(name="Clamp 0..1", default=True)

    def _resolve_kind(self):
        """Return 'TEXTURE', 'CHANNEL', or None based on mode and links."""
        tex = self.inputs.get("texture")
        ch = self.inputs.get("channel")
        if self.input_mode == 'TEXTURE':
            return 'TEXTURE'
        if self.input_mode == 'CHANNEL':
            return 'CHANNEL'
        if tex and tex.is_linked:
            return 'TEXTURE'
        if ch and ch.is_linked:
            return 'CHANNEL'
        return None

    def _sync_io_visibility(self):
        """Hide/show inputs and outputs according to resolved kind."""
        tex = self.inputs.get("texture")
        ch = self.inputs.get("channel")
        otex = self.outputs.get("texture")
        och = self.outputs.get("channel")
        kind = self._resolve_kind()
        if tex and ch:
            if self.input_mode == 'TEXTURE':
                tex.hide, ch.hide = False, not ch.is_linked
            elif self.input_mode == 'CHANNEL':
                tex.hide, ch.hide = not tex.is_linked, False
            else:
                tex.hide, ch.hide = False, False
        if otex and och:
            if kind == 'TEXTURE':
                otex.hide, och.hide = False, True
            elif kind == 'CHANNEL':
                otex.hide, och.hide = True, False
            else:
                otex.hide, och.hide = False, False

    def draw_buttons(self, context, layout):
        """Draw UI."""
        layout.prop(self, "input_mode", text="")
        layout.prop(self, "brightness")
        layout.prop(self, "contrast")
        layout.prop(self, "affect_alpha")
        layout.prop(self, "clamp_result")

    def init(self, context):
        """Create sockets."""
        self.inputs.new('SourceIOTextureSocket', "texture")
        self.inputs.new('SourceIOTextureChannelSocket', "channel")
        self.outputs.new('SourceIOTextureSocket', "texture")
        self.outputs.new('SourceIOTextureChannelSocket', "channel")
        self._sync_io_visibility()

    def process(self, inputs: dict) -> dict | None:
        """Apply brightness/contrast to the selected input and output type."""
        kind = self._resolve_kind()
        if kind == 'TEXTURE':
            tex = inputs.get("texture")
            if not _is_texture(tex):
                return None
            img = ensure_f32(tex.copy())
            if self.affect_alpha:
                img = _apply_bc(img, self.brightness, self.contrast)
            else:
                img[..., :3] = _apply_bc(img[..., :3], self.brightness,
                                         self.contrast)
            if self.clamp_result:
                img = _clamp01(img)
            return {"texture": img}
        if kind == 'CHANNEL':
            ch = inputs.get("channel")
            if not _is_channel(ch):
                return None
            value = _apply_bc(ensure_f32(ch.copy()), self.brightness,
                              self.contrast)
            if self.clamp_result:
                value = _clamp01(value)
            return {"channel": value}
        return None


class SourceIOTextureMathNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIOTextureMathNode"
    bl_label = "Math"

    operation: bpy.props.EnumProperty(
        name="Operation",
        items=[
            ('ADD', 'Add', ''), ('SUB', 'Subtract', ''),
            ('MUL', 'Multiply', ''), ('DIV', 'Divide', ''),
            ('POW', 'Power', ''), ('MIN', 'Min', ''), ('MAX', 'Max', ''),
            ('ABS', 'Abs', ''), ('NEG', 'Negate', ''), ('INV', 'Invert', ''),
            ('LERP', 'Lerp', ''),
        ],
        default='ADD'
    )
    factor: bpy.props.FloatProperty(name="Factor", default=0.5,
                                    min=0.0, max=1.0)
    clamp_result: bpy.props.BoolProperty(name="Clamp 0..1", default=False)
    size_error: bpy.props.StringProperty(options={'HIDDEN'})

    def _sync_io_visibility(self):
        """Show the result type selected by the linked input shapes."""
        at = self.inputs.get("A texture")
        ac = self.inputs.get("A channel")
        bt = self.inputs.get("B texture")
        bc = self.inputs.get("B channel")
        otex = self.outputs.get("texture")
        och = self.outputs.get("channel")
        if any(socket is None for socket in (at, ac, bt, bc, otex, och)):
            return

        at.hide = ac.is_linked and not at.is_linked
        ac.hide = at.is_linked and not ac.is_linked
        bt.hide = bc.is_linked and not bt.is_linked
        bc.hide = bt.is_linked and not bc.is_linked
        has_texture = at.is_linked or bt.is_linked
        has_channel = ac.is_linked or bc.is_linked
        otex.hide = has_channel and not has_texture
        och.hide = has_texture

    def draw_buttons(self, context, layout):
        """Draw UI."""
        layout.prop(self, "operation")
        if self.operation == 'LERP':
            layout.prop(self, "factor")
        layout.prop(self, "clamp_result")
        _draw_size_error(self, layout)

    def init(self, context):
        """Create sockets."""
        self.inputs.new('SourceIOTextureSocket', "A texture")
        self.inputs.new('SourceIOTextureChannelSocket', "A channel")
        self.inputs.new('SourceIOTextureSocket', "B texture")
        self.inputs.new('SourceIOTextureChannelSocket', "B channel")
        self.outputs.new('SourceIOTextureSocket', "texture")
        self.outputs.new('SourceIOTextureChannelSocket', "channel")
        self._sync_io_visibility()

    @staticmethod
    def _pick(inputs: dict,
              operand: str) -> tuple[str | None, np.ndarray | None]:
        """Return the ``A``/``B`` operand as (kind, array), texture first."""
        texture = inputs.get(f"{operand} texture")
        if _is_texture(texture):
            return "texture", texture
        channel = inputs.get(f"{operand} channel")
        if _is_channel(channel):
            return "channel", channel
        return None, None

    def process(self, inputs: dict) -> dict | None:
        """Combine A and B per pixel; a channel applies to every component.

        An unlinked B uses the B channel socket value.
        """
        _clear_size_error(self)
        kind_a, a = self._pick(inputs, "A")
        if a is None:
            return None
        kind_b, b = self._pick(inputs, "B")
        if b is None:
            b = float(self.inputs["B channel"].default_value)
        else:
            _check_size(self, f"B {kind_b}", b, f"A {kind_a}", a)
        kind = "texture" if "texture" in (kind_a, kind_b) else "channel"
        a = ensure_f32(a)
        if isinstance(b, np.ndarray):
            b = ensure_f32(b)
        if kind == "texture":
            if kind_a == "channel":
                a = a[..., None]
                if self.operation in {'ABS', 'NEG', 'INV'}:
                    a = np.broadcast_to(a, b.shape)
            if kind_b == "channel":
                b = b[..., None]
            elif (kind_a == kind_b == "texture"
                  and a.shape[-1] != b.shape[-1]):
                # RGB with RGBA: the RGB side gets an opaque alpha.
                a, b = (_with_alpha(item) for item in (a, b))

        if self.operation == 'ADD':
            r = a + b
        elif self.operation == 'SUB':
            r = a - b
        elif self.operation == 'MUL':
            r = a * b
        elif self.operation == 'DIV':
            r = a / np.where(np.abs(b) < 1e-6,
                             np.copysign(1e-6, b), b)
        elif self.operation == 'POW':
            r = np.power(np.maximum(a, 0.0), b)
        elif self.operation == 'MIN':
            r = np.minimum(a, b)
        elif self.operation == 'MAX':
            r = np.maximum(a, b)
        elif self.operation == 'ABS':
            r = np.abs(a)
        elif self.operation == 'NEG':
            r = -a
        elif self.operation == 'INV':
            r = 1.0 - a
        elif self.operation == 'LERP':
            t = float(self.factor)
            r = a * (1.0 - t) + b * t
        else:
            return None
        if self.clamp_result:
            r = _clamp01(r)
        return {kind: r}


class SourceIOTextureMixNode(SourceIOTextureTreeNode):
    """Blend A into B with a constant or per-pixel factor."""
    bl_idname = "SourceIOTextureMixNode"
    bl_label = "Mix Textures"

    size_error: bpy.props.StringProperty(options={'HIDDEN'})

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
        mixed = a * (1.0 - factor)
        mixed += b * factor
        return {"texture": mixed}


class SourceIOChannelRemapNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIOChannelRemapNode"
    bl_label = "Remap (Channel)"

    in_min: bpy.props.FloatProperty(name="In Min", default=0.0,
                                    soft_min=-10.0, soft_max=10.0)
    in_max: bpy.props.FloatProperty(name="In Max", default=1.0,
                                    soft_min=-10.0, soft_max=10.0)
    out_min: bpy.props.FloatProperty(name="Out Min", default=0.0,
                                     soft_min=-10.0, soft_max=10.0)
    out_max: bpy.props.FloatProperty(name="Out Max", default=1.0,
                                     soft_min=-10.0, soft_max=10.0)
    gamma: bpy.props.FloatProperty(name="Gamma", default=1.0, min=1e-6,
                                   soft_min=0.1, soft_max=4.0)
    curve: bpy.props.EnumProperty(
        name="Curve",
        items=[('LINEAR', 'Linear', ''), ('SMOOTHSTEP', 'Smoothstep', ''),
               ('SMOOTHER', 'Smootherstep', '')],
        default='LINEAR'
    )
    clamp_input: bpy.props.BoolProperty(name="Clamp Input 0..1",
                                        default=True)
    clamp_result: bpy.props.BoolProperty(name="Clamp Result 0..1",
                                         default=False)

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
        if self.curve == 'SMOOTHSTEP':
            x = _smoothstep(np.clip(x, 0.0, 1.0))
        elif self.curve == 'SMOOTHER':
            x = _smootherstep(np.clip(x, 0.0, 1.0))
        y = self.out_min + x * (self.out_max - self.out_min)
        if self.clamp_result:
            y = np.clip(y, 0.0, 1.0)
        return {"channel": y}


class SourceIONormalOpsNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIONormalOpsNode"
    bl_label = "Normal Map Ops"

    flip_green: bpy.props.BoolProperty(name="Flip Green (DX/GL)",
                                       default=False)
    swap_rg: bpy.props.BoolProperty(name="Swap R/G", default=False)
    renormalize: bpy.props.BoolProperty(name="Renormalize", default=True)
    rebuild_z: bpy.props.BoolProperty(name="Rebuild Z", default=False)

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
        img = ensure_f32(tex.copy())
        rgb = img[..., :3]
        if self.flip_green:
            rgb[..., 1] = 1.0 - rgb[..., 1]
        if self.swap_rg:
            r = rgb[..., 0].copy()
            rgb[..., 0] = rgb[..., 1]
            rgb[..., 1] = r
        if self.renormalize or self.rebuild_z:
            v = rgb * 2.0 - 1.0
            if self.rebuild_z:
                x = v[..., 0]
                y = v[..., 1]
                z = np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0))
                v = np.stack((x, y, z), axis=-1)
            img[..., :3] = (_normalized(v) + 1.0) * 0.5
        return {"texture": _clamp01(img)}


class SourceIOHeightToNormalNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIOHeightToNormalNode"
    bl_label = "Height → Normal"

    strength: bpy.props.FloatProperty(name="Strength", default=1.0,
                                      soft_min=0.0, soft_max=10.0)
    invert_y: bpy.props.BoolProperty(name="Invert Y", default=False)
    preserve_scale: bpy.props.BoolProperty(name="Preserve Scale",
                                           default=True)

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

    method: bpy.props.EnumProperty(
        name="Method",
        items=[
            ('WHITEOUT', 'Whiteout', ''),
            ('OVERLAY', 'Overlay', ''),
            ('LATLONG', 'Lat/Long', '')
        ],
        default='WHITEOUT'
    )

    factor: bpy.props.FloatProperty(name="Factor", default=1.0,
                                    min=0.0, max=1.0)
    renormalize: bpy.props.BoolProperty(name="Renormalize", default=True)
    size_error: bpy.props.StringProperty(options={'HIDDEN'})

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

        a = _rgb_to_unit_vec(base)
        b = _rgb_to_unit_vec(detail)
        t = self.factor

        if self.method == 'WHITEOUT':
            out = np.empty_like(a)
            out[..., 0] = a[..., 0] + b[..., 0]
            out[..., 1] = a[..., 1] + b[..., 1]
            out[..., 2] = a[..., 2] * b[..., 2]
            out = a * (1.0 - t) + out * t
        elif self.method == 'OVERLAY':
            out = a + b - a * b
            out = a * (1.0 - t) + out * t
        else:  # LATLONG
            lat_a, lon_a = _vec_to_latlong(a)
            lat_b, lon_b = _vec_to_latlong(b)
            lon = _blend_angle(lon_a, lon_b, t)
            lat = _blend_angle(lat_a, lat_b, t)
            out = _latlong_to_vec(lat, lon)

        if self.renormalize:
            out = _normalized(out)

        alpha = ensure_f32(base[..., 3]) if base.shape[-1] == 4 else None
        res = _unit_vec_to_rgb(out, alpha=alpha)
        return {"texture": _clamp01(res)}


class SourceIOColorSpaceNode(SourceIOTextureTreeNode):
    bl_idname = "SourceIOColorSpaceNode"
    bl_label = "Color Space"

    direction: bpy.props.EnumProperty(
        name="Direction",
        items=[('SRGB2LIN', 'sRGB → Linear', ''),
               ('LIN2SRGB', 'Linear → sRGB', '')],
        default='SRGB2LIN'
    )
    clamp_result: bpy.props.BoolProperty(name="Clamp 0..1", default=True)

    def _sync_io_visibility(self):
        t = self.inputs.get("texture")
        c = self.inputs.get("channel")
        ot = self.outputs.get("texture")
        oc = self.outputs.get("channel")
        if any(socket is None for socket in (t, c, ot, oc)):
            return
        t.hide = c.is_linked and not t.is_linked
        c.hide = t.is_linked and not c.is_linked
        kind = self._resolve_kind()
        ot.hide = kind == 'CHANNEL'
        oc.hide = kind == 'TEXTURE'

    def _resolve_kind(self):
        t = self.inputs.get("texture")
        c = self.inputs.get("channel")
        if t and t.is_linked:
            return 'TEXTURE'
        if c and c.is_linked:
            return 'CHANNEL'
        return None

    def draw_buttons(self, context, layout):
        layout.prop(self, "direction", text="")
        layout.prop(self, "clamp_result")

    def init(self, context):
        self.inputs.new('SourceIOTextureSocket', "texture")
        self.inputs.new('SourceIOTextureChannelSocket', "channel")
        self.outputs.new('SourceIOTextureSocket', "texture")
        self.outputs.new('SourceIOTextureChannelSocket', "channel")
        self._sync_io_visibility()

    def _convert(self, values):
        if self.direction == 'SRGB2LIN':
            return srgb_to_linear(values, 1)
        return linear_to_srgb(values, 1)

    def process(self, inputs: dict) -> dict | None:
        kind = self._resolve_kind()
        if kind == 'TEXTURE':
            tex = inputs.get("texture")
            if not _is_texture(tex):
                return None
            img = ensure_f32(tex.copy())
            img[..., :3] = self._convert(img[..., :3])
            if self.clamp_result:
                img = _clamp01(img)
            return {"texture": img}
        if kind == 'CHANNEL':
            ch = inputs.get("channel")
            if not _is_channel(ch):
                return None
            v = self._convert(ensure_f32(ch.copy()))
            if self.clamp_result:
                v = _clamp01(v)
            return {"channel": v}
        return None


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


class SourceIOTextureResizeNode(SourceIOTextureTreeNode):
    """Resample a texture or channel to exact pixel dimensions."""
    bl_idname = "SourceIOTextureResizeNode"
    bl_label = "Resize (Texture/Channel)"

    filter: bpy.props.EnumProperty(
        name="Filter",
        items=[('NEAREST', 'Nearest', 'Copy the nearest source pixel'),
               ('BILINEAR', 'Bilinear',
                'Interpolate the four nearest source pixels')],
        default='BILINEAR'
    )

    _sync_io_visibility = SourceIOColorSpaceNode._sync_io_visibility
    # Generated textures render at the requested size instead of being resampled
    accepts_procedural = True
    _resolve_kind = SourceIOColorSpaceNode._resolve_kind

    def draw_buttons(self, context, layout):
        layout.prop(self, "filter", text="")

    def init(self, context):
        self.inputs.new('SourceIOTextureSocket', "texture")
        self.inputs.new('SourceIOTextureChannelSocket', "channel")
        for name in ("Width", "Height"):
            self.inputs.new('NodeSocketInt', name).default_value = 1024
        self.outputs.new('SourceIOTextureSocket', "texture")
        self.outputs.new('SourceIOTextureChannelSocket', "channel")
        self._sync_io_visibility()

    def process(self, inputs: dict) -> dict | None:
        if self.inputs["texture"].is_linked and self.inputs["channel"].is_linked:
            raise ValueError("connect either texture or channel, not both")
        kind = self._resolve_kind()
        if kind is None:
            return None
        key = kind.lower()
        src = inputs.get(key)
        width = _dimension(inputs.get("Width"), "Width")
        height = _dimension(inputs.get("Height"), "Height")
        if isinstance(src, ProceduralTexture):
            # A generated texture renders at the exact size, without resampling
            return {key: src.bake((width, height))}
        if not (_is_texture(src) if kind == 'TEXTURE' else _is_channel(src)):
            return None
        if src.shape[:2] == (height, width):
            return {key: ensure_f32(src)}
        _check_output_size(src, width, height)
        return {key: _resize(src, width, height, self.filter == 'NEAREST')}


class SourceIOTextureTileNode(SourceIOTextureTreeNode):
    """Bake repeated copies of the input into the output texture."""
    bl_idname = "SourceIOTextureTileNode"
    bl_label = "Tile Texture"

    tiles_x: bpy.props.IntProperty(name="Tiles X", default=1, min=1)
    tiles_y: bpy.props.IntProperty(name="Tiles Y", default=1, min=1)
    resample: bpy.props.BoolProperty(
        name="Resize Output", description="Bilinearly resample to an exact resolution")
    output_width: bpy.props.IntProperty(name="Width", default=1024, min=1)
    output_height: bpy.props.IntProperty(name="Height", default=1024, min=1)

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

    exponent_mode: bpy.props.EnumProperty(name="Exponent", items=(
        ("PHYSICAL", "GGX matched",
         "Phong exponent matching GGX: n = (2 / roughness^4 - 2) / 4 "
         "(Source raises R.L, not N.H, so the Blinn exponent is divided by 4)"),
        ("LINEAR", "Linear gloss", "Exponent channel = 1 - roughness"),
    ), default="PHYSICAL")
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
    size_error: bpy.props.StringProperty(options={'HIDDEN'})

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
        roughness, metalness, rim = (
            _clamp01(_channel_like(self, inputs.get(label), normal, label))
            for label in ("Roughness", "Metalness", "Rim mask"))
        gloss = 1.0 - roughness
        exponent = phong_exponent(roughness, self.exponent_mode,
                                  self.max_exponent)
        exponent_channel = (np.maximum(exponent * self.exponent_scale, 1.0)
                            - 1.0) / 149.0
        phong = np.zeros((*shape, 4), np.float32)
        phong[..., 0] = exponent_channel
        phong[..., 1] = metalness
        phong[..., 3] = rim
        specular = (self.dielectric_mask
                    + (1.0 - self.dielectric_mask) * metalness)
        mask = specular * (gloss / self.mask_gloss_reference) ** self.mask_gloss_power
        if self.energy_peak > 0.0:
            mask = mask * (exponent + 2.0) / self.energy_peak
        mask = _clamp01(mask).astype(np.float32)
        bump = np.empty((*shape, 4), np.float32)
        bump[..., :3] = ensure_f32(normal[..., :3])
        bump[..., 3] = mask
        return {"Phong exponent": phong, "Normal": bump,
                "Specular mask": mask}


class SourceIOSolidColorNode(SourceIOTextureTreeNode):
    """One colour without a size: it takes the size of the textures it meets in the node it feeds, or 8×8
    straight into VTF Output. The colour is stored as shown (like an 8-bit image)."""
    bl_idname = "SourceIOSolidColorNode"
    bl_label = "Solid Color"

    color: bpy.props.FloatVectorProperty(name="Color", subtype='COLOR_GAMMA', size=4, min=0.0, max=1.0,
                                         default=(1.0, 1.0, 1.0, 1.0))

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

    ramp: bpy.props.PointerProperty(type=bpy.types.Texture, options={'HIDDEN'})
    texture_width: bpy.props.IntProperty(name="Width", default=256, min=1, max=8192)
    texture_height: bpy.props.IntProperty(name="Height", default=16, min=1, max=8192)
    color_space: bpy.props.EnumProperty(name="Store", items=(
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
    # Ramps render at this node's width instead of their own size
    accepts_procedural = True

    ramp_count: bpy.props.IntProperty(name="Ramps", default=2, min=1, max=16, update=_sync_ramp_inputs)
    texture_width: bpy.props.IntProperty(name="Width", default=256, min=1, max=8192)
    texture_height: bpy.props.IntProperty(name="Height", default=256, min=1, max=8192)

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
