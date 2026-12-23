"""Prop material/texture recipes and in-memory Source 1 asset rendering.

Paths in artifacts are game-root-relative (``materials/...``). A caller owns
writing and deduplicating them; none of these functions write to disk.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import bpy
import numpy as np

from SourceIO.library.utils.kv1 import KV1Block, Severity, dumps, loads
from SourceIO.library.utils.math_utilities import by_rows, linear_to_srgb
from SourceIO.library.utils.pylib.vtf import (
    ImageFormat, MipFilter, TextureFlags, VTFFile, load_vtf_texture)


@dataclass(frozen=True)
class BinaryArtifact:
    path: str
    data: bytes


@dataclass(frozen=True)
class ImageSourceRecipe:
    image: bpy.types.Image
    node_id: str = field(default='', compare=False, repr=False)


@dataclass(frozen=True)
class ExternalTextureSourceRecipe:
    path: str
    node_id: str = field(default='', compare=False, repr=False)


@dataclass(frozen=True)
class VTFRecipe:
    """Game-root-relative texture, either exported or referenced in place."""
    artifact: BinaryArtifact
    external: bool = False

    @property
    def reference(self) -> str:
        return self.artifact.path[len('materials/'):-len('.vtf')]


@dataclass(frozen=True)
class MaterialRecipe:
    material: bpy.types.Material
    vmt_path: str
    vmt_text: str
    vtf_artifacts: tuple[BinaryArtifact, ...]


@dataclass(frozen=True)
class MaterialParameters:
    model: bool = True
    translucent: bool = False
    alphatest: bool = False
    alphatest_reference: float = 0.5
    nocull: bool = False
    selfillum: bool = False
    phong: bool = False
    phong_boost: float = 1.0
    phong_exponent: float = 5.0
    envmap: str = ''
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class KVPair:
    key: str
    value: str | tuple[KVPair, ...]
    condition: str | None = None


def material_asset_path(value: str, extension: str) -> str:
    """Return a safe, normalized game-root-relative path under materials/."""
    name = value.strip().replace('\\', '/')
    if name.lower().startswith('materials/'):
        name = name[len('materials/'):]
    if (not name or name.startswith('/') or ':' in name or
            any(part in ('', '.', '..') for part in name.split('/')) or
            any(ord(char) < 32 or char == '"' for char in name)):
        raise ValueError(f'Expected a relative materials path with '
                         f'{extension} extension: {value!r}')
    if name.lower().endswith(extension):
        name = name[:-len(extension)]
    if not name.rsplit('/', 1)[-1]:
        raise ValueError(
            f'Expected a filename before {extension}: {value!r}')
    return f'materials/{name}{extension}'


def _entries(block: KV1Block) -> tuple[KVPair, ...]:
    return tuple(KVPair(entry.key,
                        _entries(entry.value)
                        if isinstance(entry.value, KV1Block) else entry.value,
                        entry.condition) for entry in block.entries)


def parse_kv_entries(text: str, label: str) -> tuple[KVPair, ...]:
    """Parse an ordered KV1 fragment.

    Duplicate keys and nested blocks are retained.
    """
    if not text.strip():
        return ()
    parsed = loads(f'"SourceIOFragment"\n{{\n{text}\n}}', name=label,
                   keep_disabled=True)
    errors = [str(diag) for diag in parsed.diagnostics
              if diag.severity == Severity.ERROR]
    if errors or parsed.includes or len(parsed.entries) != 1:
        detail = '; '.join(errors) or 'unexpected root or include directive'
        raise ValueError(f'Invalid {label}: {detail}')
    body = parsed.entries[0].value
    if not isinstance(body, KV1Block):
        raise ValueError(f'Invalid {label}: expected KeyValues entries')
    return _entries(body)


def _append_pairs(block: KV1Block, pairs: tuple[KVPair, ...]) -> None:
    for pair in pairs:
        if '"' in pair.key or (isinstance(pair.value, str)
                               and '"' in pair.value):
            raise ValueError(
                f'Quotes are not supported in VMT key/value {pair.key!r}')
        value = pair.value
        if isinstance(value, tuple):
            nested = KV1Block()
            _append_pairs(nested, value)
            value = nested
        block.append(pair.key, value, pair.condition)


def image_pixels(image: bpy.types.Image) -> np.ndarray:
    """Copy Blender-native image rows and RGBA values without color conversion."""
    width, height = map(int, image.size)
    if width < 1 or height < 1:
        raise ValueError(f'Image {image.name!r} has no pixels')
    # Blender's Image.pixels exposes RGBA floats regardless of source file
    # channels.
    data = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(data)
    return data.reshape((height, width, 4))


def _image_pixels(image: bpy.types.Image) -> np.ndarray:
    data = image_pixels(image)
    # Float buffers (16-bit PNG/TIFF, EXR) of an sRGB image hold linear values;
    # 8-bit images expose their stored values, so re-encode to match them.
    if image.is_float and image.colorspace_settings.name == 'sRGB':
        data[..., :3] = linear_to_srgb(data[..., :3].copy(), 1)
    return data


def texture_pixels(
        source: ImageSourceRecipe | ExternalTextureSourceRecipe) -> np.ndarray:
    """Decode a graph image source for editable texture operators and
    preview.
    """
    if isinstance(source, ImageSourceRecipe):
        return _image_pixels(source.image)
    if not isinstance(source, ExternalTextureSourceRecipe):
        raise ValueError('Expected an image or external texture source')
    path = Path(bpy.path.abspath(source.path))
    if path.suffix.lower() == '.vtf':
        raw = path.read_bytes()
        payload, width, height, is_float = load_vtf_texture(raw)
        pixels = np.frombuffer(payload,
                               dtype=np.float32 if is_float else np.uint8)
        pixels = pixels.reshape((height, width, 4))[::-1].astype(np.float32)
        if not is_float:
            pixels /= 255.0
        return pixels
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        # Temporary copy: decode the file's own values, not Blender's linear.
        image.colorspace_settings.is_data = True
        return _image_pixels(image)
    finally:
        bpy.data.images.remove(image)


#: Size (width, height) a procedural texture without its own size bakes to when nothing else sets one.
DEFAULT_PROCEDURAL_SIZE = (8, 8)


@dataclass(frozen=True, eq=False)
class ProceduralTexture:
    """A generated texture without pixels yet: ``render(width, height)`` returns bottom-up RGBA floats at any
    size. ``size`` is its own (width, height), None for one sized by what it meets (Solid Color)."""
    size: tuple[int, int] | None
    render: Callable[[int, int], np.ndarray]

    def bake(self, size: tuple[int, int] | None = None) -> np.ndarray:
        """Pixels at ``size``, else the texture's own size, else DEFAULT_PROCEDURAL_SIZE."""
        width, height = size or self.size or DEFAULT_PROCEDURAL_SIZE
        return self.render(width, height)


@dataclass(frozen=True, eq=False)
class ClampedTexture:
    """A texture or channel sampled up to its edge texels, per axis, instead of repeating. Never nested.
    ``node_name`` is the node that asked for it, for errors."""
    value: ImageSourceRecipe | ExternalTextureSourceRecipe | ProceduralTexture | np.ndarray
    clamp_u: bool
    clamp_v: bool
    node_name: str = field(default='', repr=False)


def bake_procedural(values: dict) -> dict:
    """``values`` with each ProceduralTexture baked at the size of the arrays among them (the first one), else
    the largest procedural texture's own size, else DEFAULT_PROCEDURAL_SIZE."""
    procedural = [value for value in values.values() if isinstance(value, ProceduralTexture)]
    if not procedural:
        return values
    array = next((value for value in values.values()
                  if isinstance(value, np.ndarray) and value.ndim in (2, 3)), None)
    if array is not None:
        size = (array.shape[1], array.shape[0])
    else:
        size = max((value.size for value in procedural if value.size), key=lambda item: item[0] * item[1],
                   default=None)
    return {name: value.bake(size) if isinstance(value, ProceduralTexture) else value
            for name, value in values.items()}


def _encode_vtf(pixels: np.ndarray, fmt: ImageFormat, mip_filter: MipFilter,
                generate_mipmaps: bool, is_normal: bool,
                linear_space: bool = True, on_resize=None, *, edge_flags: int = 0) -> bytes:
    """Encode bottom-up RGBA floats as a VTF.

    Blender exposes 8-bit images as their stored, already gamma-encoded
    values, so ``linear_space`` writes the pixels unchanged without the SRGB
    flag, like vtex does. Without it colours are converted from linear to
    sRGB and flagged SRGB. Normal maps are never converted.
    """
    pixels = np.asarray(pixels)
    if (pixels.ndim != 3 or pixels.shape[2] not in (3, 4)
            or min(pixels.shape[:2]) < 1):
        raise ValueError(
            'Texture source must contain an H x W x RGB/RGBA pixel array')
    height, width, channels = pixels.shape
    # Blender and existing graph operations use bottom-up, normalized pixels.
    # Source VTF expects top-down bytes. Never alter the shared input array.
    if not np.issubdtype(pixels.dtype, np.number):
        raise ValueError('Texture pixels must be numeric')
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    source = pixels[::-1]  # top row first
    work_dtype = np.result_type(pixels.dtype, np.float32)
    srgb = not is_normal and not linear_space

    def to_bytes(values, rows, first, last):
        values *= 255
        np.rint(values, out=values)
        rgba[rows, :, first:last] = values

    def work(rows):
        # clip, (sRGB, clip,) scale and round in place: the values the step-by-step version gave
        band = np.clip(np.asarray(source[rows], work_dtype), 0, 1)
        if srgb:  # in linear_to_srgb's precision, as before
            to_bytes(np.clip(linear_to_srgb(band[..., :3], 1), 0, 1), rows, 0, 3)
            if channels == 4:
                to_bytes(band[..., 3:], rows, 3, 4)
        else:
            to_bytes(band, rows, 0, channels)
        if channels == 3:
            rgba[rows, :, 3] = 255

    by_rows(height, width * 4, work)
    if is_normal:
        flags = TextureFlags.NORMAL
    else:
        flags = 0 if linear_space else TextureFlags.SRGB
    vtf = VTFFile()
    vtf.create_from_data(
        rgba.tobytes(), width, height,
        src_image_format=ImageFormat.RGBA8888, dst_image_format=fmt,
        filter_mode=mip_filter, flags=flags,
        generate_mipmaps=generate_mipmaps, generate_thumbnail=True,
        resize_to_pow2=3)
    if on_resize is not None and (vtf.width, vtf.height) != (width, height):
        on_resize(width, height, vtf.width, vtf.height)
    vtf.set_flag(TextureFlags.NORMAL, is_normal)
    vtf.set_flag(TextureFlags.SRGB, not is_normal and not linear_space)
    vtf.set_flag(TextureFlags.CLAMPS, bool(edge_flags & TextureFlags.CLAMPS))
    vtf.set_flag(TextureFlags.CLAMPT, bool(edge_flags & TextureFlags.CLAMPT))
    return vtf.to_bytes()


def clamped_vtf(recipe: VTFRecipe) -> VTFRecipe:
    """The VTF with CLAMPS | CLAMPT set: studiorender projects an iris over the whole eyeball, so a wrapping texture
    repeats the iris around it (Valve's iris VTFs are clamped)."""
    return _vtf_with_flags(recipe, TextureFlags.CLAMPS | TextureFlags.CLAMPT)


def _vtf_with_flags(recipe: VTFRecipe, added: int) -> VTFRecipe:
    data = recipe.artifact.data
    if not data or not added:
        return recipe
    if len(data) < 24:
        raise ValueError(f'{recipe.artifact.path}: truncated VTF header')
    # VTF header: signature, version[2], header size, width, height, then the uint32 flags.
    flags = int.from_bytes(data[20:24], 'little')
    if flags & added == added:
        return recipe
    data = b''.join((memoryview(data)[:20], int(flags | added).to_bytes(4, 'little'), memoryview(data)[24:]))
    return VTFRecipe(BinaryArtifact(recipe.artifact.path, data))


def render_vtf(source: (ImageSourceRecipe | ExternalTextureSourceRecipe
                        | bpy.types.Image | np.ndarray),
               name: str, image_format: str = 'DXT5',
               mip_filter: str = 'CATROM', generate_mipmaps: bool = True,
               is_normal: bool = False,
               linear_space: bool = True, on_resize=None, *,
               clamp_s: bool = False, clamp_t: bool = False) -> VTFRecipe:
    """Resolve an image or external path into VTF bytes without writing
    artifacts.

    External .vtf files are copied without re-encoding; requested clamp flags
    are added to their existing flags. Other files are decoded and re-encoded.
    """
    destination = material_asset_path(name, '.vtf')
    edge_flags = (TextureFlags.CLAMPS if clamp_s else 0) | (TextureFlags.CLAMPT if clamp_t else 0)
    if isinstance(source, ExternalTextureSourceRecipe):
        path = Path(bpy.path.abspath(source.path))
        if path.suffix.lower() == '.vtf':
            data = path.read_bytes()
            if not data.startswith(b'VTF\x00'):
                raise ValueError(f'External texture {path} is not a VTF file')
            return _vtf_with_flags(VTFRecipe(BinaryArtifact(destination, data)), edge_flags)
        pixels = texture_pixels(source)
    elif isinstance(source, ImageSourceRecipe):
        pixels = texture_pixels(source)
    elif isinstance(source, bpy.types.Image):
        pixels = _image_pixels(source)
    elif isinstance(source, np.ndarray):
        pixels = source
    elif isinstance(source, ProceduralTexture):
        pixels = source.bake()
    else:
        raise ValueError('VTF input must be an Image, path recipe, pixel array or generated texture, got '
                         f'{type(source).__name__}')
    try:
        fmt, filt = ImageFormat[image_format], MipFilter[mip_filter]
    except KeyError as exc:
        raise ValueError(f'Unknown VTF format or mip filter: {exc}') from exc
    return VTFRecipe(BinaryArtifact(destination, _encode_vtf(
        pixels, fmt, filt, generate_mipmaps, is_normal, linear_space,
        (lambda w, h, new_w, new_h: on_resize(
            f'{destination}: auto-resized {w}x{h} to {new_w}x{new_h}'))
        if on_resize is not None else None, edge_flags=edge_flags)))


def vmt_number(value) -> str:
    """A VMT number: 6 significant digits, so Blender's float32 values come
    out as typed (0.3, not 0.300000012)."""
    return format(value, '.6g')


def render_material(material: bpy.types.Material, path: str, shader: str,
                    params: MaterialParameters,
                    textures: tuple[tuple[str, VTFRecipe], ...] = (),
                    typed_pairs: tuple[KVPair, ...] = (),
                    raw_pairs: tuple[KVPair, ...] = (),
                    proxies: tuple[KVPair, ...] = ()) -> MaterialRecipe:
    """Render a VMT and collect the VTF artifacts its textures reference."""
    if material is None or not material.name:
        raise ValueError('VMT requires a Blender Material binding')
    if not shader or any(c in shader for c in '\r\n"{}'):
        raise ValueError('VMT shader name must be a single KeyValues name')
    destination = material_asset_path(path, '.vmt')
    entries = KV1Block()
    generated: set[str] = set()
    artifacts_by_path: dict[str, BinaryArtifact] = {}

    def append_generated(pair: KVPair) -> None:
        key = pair.key.lower()
        if key == 'proxies' or key in generated:
            raise ValueError(f'VMT parameter {pair.key!r} conflicts with a '
                             'generated parameter')
        _append_pairs(entries, (pair,))
        generated.add(key)

    for key, texture in textures:
        append_generated(KVPair(key, texture.reference))
        if texture.external:
            continue
        artifact = texture.artifact
        previous = artifacts_by_path.get(artifact.path)
        if previous is not None and previous.data != artifact.data:
            raise ValueError(f'Conflicting textures at {artifact.path}')
        artifacts_by_path[artifact.path] = artifact

    for key, enabled in (('$model', params.model),
                         ('$translucent', params.translucent),
                         ('$alphatest', params.alphatest),
                         ('$nocull', params.nocull),
                         ('$selfillum', params.selfillum),
                         ('$phong', params.phong)):
        if enabled:
            append_generated(KVPair(key, '1'))
    if params.alphatest:
        append_generated(KVPair('$alphatestreference',
                                vmt_number(params.alphatest_reference)))
    if params.phong:
        append_generated(KVPair('$phongboost', vmt_number(params.phong_boost)))
        # $phongexponent overrides the per-texel exponent, so it is omitted
        # when the texture is present.
        if not any(key.lower() == '$phongexponenttexture'
                   for key, _ in textures):
            append_generated(KVPair('$phongexponent',
                                    vmt_number(params.phong_exponent)))
    if params.envmap:
        append_generated(KVPair('$envmap', params.envmap))
    if params.color != (1.0, 1.0, 1.0):
        color = ' '.join(vmt_number(x) for x in params.color)
        append_generated(KVPair('$color2', f'[{color}]'))
    for pair in typed_pairs:
        append_generated(pair)
    for pair in raw_pairs:
        if pair.key.lower() in generated or pair.key.lower() == 'proxies':
            raise ValueError(f'Raw VMT parameter {pair.key!r} conflicts '
                             'with a generated parameter')
    _append_pairs(entries, raw_pairs)
    if proxies:
        proxy_block = KV1Block()
        _append_pairs(proxy_block, proxies)
        entries.append('Proxies', proxy_block)
    root = KV1Block()
    root.append(shader, entries)
    return MaterialRecipe(material, destination, dumps(root),
                          tuple(artifacts_by_path.values()))
