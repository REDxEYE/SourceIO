"""Experimental viewport preview of the compiled MDL drawn by Blender's GPU module with SFM's own shaders.

pylib's ``load_material_shader`` picks each material's SFM shader combo (the same selector as HLMV) and returns GLSL
bodies plus the register plan; this module only feeds them: CPU-deformed geometry from ``CompiledPreview.deform``,
textures decoded from the game's VTFs, and the frame registers HLMV fills (``src/hlmv/render/gl/sfm_shaders.cpp``).
``GpuViewer`` answers the OffscreenViewer calls the compiled preview makes (materials, pose, flex), so graph material
sync works the same; jiggle bones need HLMV's simulation and stay still here.

Textures decode on worker threads; until one arrives its material samples the plan's fallback colour.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import bpy
import gpu
import numpy as np
from mathutils import Matrix

from ....library.shared.content_manager import ContentManager
from ....library.source1.vmt import VMT
from ....library.utils import TinyPath, kv1
from ....library.utils.pylib.vtf import load_vtf_texture
from ...source1.model_export.compiler import builtin_studiomdl
from .nodes.base_node import tag_redraw

_VTF_ALPHA_FLAGS = 0x1000 | 0x2000  # ONEBITALPHA | EIGHTBITALPHA: HLMV's VtfHasAlpha
_CLAMP_S, _CLAMP_T = 0x4, 0x8  # VTF CLAMPS and CLAMPT
_NATIVE_WRAP = hasattr(gpu.types.GPUTexture, 'extend_mode_x')
_TEXTURE_CALL = re.compile(r'\b(texture|textureLod|textureProj)\(\s*(sampler\d+)\s*,')
_VC, _PC = 256, 224  # register rows of the 'sfm' uniform block
_COMPONENTS = {'FLOAT': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
# Source blend modes (planner names) as Blender blend states
_BLEND = {'NONE': 'NONE', 'ALPHA': 'ALPHA', 'ADD': 'ADDITIVE_PREMULT', 'BLEND_ADD': 'ADDITIVE'}
_programs: dict = {}  # shader_key -> GPUShader; pinned shader archives are immutable; 'ao_*' the SSAO passes
_decoder = ThreadPoolExecutor(max_workers=2, thread_name_prefix='sourceio_gpu_textures')
_waiting: set = set()  # viewers with decodes in flight or images to make


def release():
    """Free the cached GPU programs (the previews' own buffers and textures go with them)."""
    _programs.clear()


def _legacy_fragment(fragment, samplers):
    # Before Blender 5.1, image textures always repeat. Clamp at the texel centers of each sampled mip,
    # keeping the original UV derivatives so minification does not turn into magnification at the edge.
    units = {name: unit for unit, kind, name in samplers if kind == 'FLOAT_2D'}

    def wrap(match):
        call, name = match.groups()
        return f'sio_{call}({units[name]}, {name},' if name in units else match[0]

    return '''
vec2 sio_edge(int unit, sampler2D tex, vec2 uv, int level) {
    vec2 half_texel = 0.5 / vec2(textureSize(tex, level));
    bvec2 clamp_axis = notEqual(sio_clamp & ivec2(1 << unit), ivec2(0));
    return mix(uv, clamp(uv, half_texel, 1.0 - half_texel), clamp_axis);
}
vec4 sio_textureLod(int unit, sampler2D tex, vec2 uv, float lod) {
    if (((sio_clamp.x | sio_clamp.y) & (1 << unit)) == 0) {
        return textureLod(tex, uv, lod);
    }
    ivec2 size = textureSize(tex, 0);
    float last = floor(log2(float(max(size.x, size.y))));
    lod = clamp(lod, 0.0, last);
    int lo = int(lod), hi = min(lo + 1, int(last));
    return mix(textureLod(tex, sio_edge(unit, tex, uv, lo), float(lo)),
               textureLod(tex, sio_edge(unit, tex, uv, hi), float(hi)), fract(lod));
}
vec4 sio_texture(int unit, sampler2D tex, vec2 uv, float bias) {
    if (((sio_clamp.x | sio_clamp.y) & (1 << unit)) == 0) {
        return texture(tex, uv, bias);
    }
    vec2 size = vec2(textureSize(tex, 0));
    vec2 dx = dFdx(uv) * size, dy = dFdy(uv) * size;
    float lod = 0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-8)) + bias;
    return sio_textureLod(unit, tex, uv, lod);
}
vec4 sio_texture(int unit, sampler2D tex, vec2 uv) {
    return sio_texture(unit, tex, uv, 0.0);
}
vec4 sio_textureProj(int unit, sampler2D tex, vec3 uv) {
    return sio_texture(unit, tex, uv.xy / uv.z);
}
vec4 sio_textureProj(int unit, sampler2D tex, vec4 uv) {
    return sio_texture(unit, tex, uv.xy / uv.w);
}
''' + _TEXTURE_CALL.sub(wrap, fragment)


def _program(plan) -> gpu.types.GPUShader:
    """The GPU program of a material plan, made once per combo."""
    program = _programs.get(plan['shader_key'])
    if program is not None:
        return program
    info = gpu.types.GPUShaderCreateInfo()
    for index, (kind, name) in enumerate(plan['vertex_inputs']):
        info.vertex_in(index, kind, name)
    block_type, block_name, typedef = plan['uniform_block']
    info.typedef_source(typedef)
    info.uniform_buf(0, block_type, block_name)
    if plan['varyings']:
        interface = gpu.types.GPUStageInterfaceInfo('sourceio_sfm_interface')
        for name in plan['varyings']:
            interface.smooth('VEC4', name)
        info.vertex_out(interface)
    for unit, kind, name in plan['samplers']:
        info.sampler(unit, kind, name)
    for name in plan['light_uniforms']:
        info.push_constant('INT', name)
    # HLMV alpha-tests with glAlphaFunc(GL_GEQUAL, reference); Blender has no fixed-function test
    info.push_constant('INT', 'sio_alpha_test')
    info.push_constant('FLOAT', 'sio_alpha_ref')
    info.fragment_out(*plan['fragment_output'])
    info.vertex_source(plan['vertex'])
    fragment = plan['fragment']
    if not _NATIVE_WRAP and any(kind == 'FLOAT_2D' for _, kind, _ in plan['samplers']):
        info.push_constant('IVEC2', 'sio_clamp')
        fragment = _legacy_fragment(fragment, plan['samplers'])
    info.fragment_source(fragment.replace('void main()', 'void sfm_fragment_main()', 1) +
                         '\nvoid main() {\n\tsfm_fragment_main();\n'
                         '\tif (sio_alpha_test != 0 && !(fragColor.a >= sio_alpha_ref)) discard;\n}\n')
    program = _programs[plan['shader_key']] = gpu.shader.create_from_info(info)
    return program


# SFM's SSAO (ifm's ComputeAmbientOcclusion), as studiomdl_v2's render/gl/ambient_occlusion.cpp ports it; keep the two
# in step. A normal/depth pass of the opaque meshes (depth in world units along the view from the near plane), then
# sfm_ambientocclusion_ps30's nine reflected sphere samples, averaged over four hashed noise offsets for SFM's
# progressive refinement.
_AO_NORMAL_DEPTH = ("""
void main() {
    normal_depth = vec4(normal, dot(position - eye.xyz, forward.xyz));
    gl_Position = clip * vec4(position, 1.0);
}""", """
void main() { color = vec4(normalize(normal_depth.xyz), normal_depth.w); }""")
_AO_OCCLUSION = ("""
void main() {
    near_point = near;
    far_point = far;
    gl_Position = vec4(corner, 0.0, 1.0);
}""", """
vec3 noise(vec2 p) {
    vec2 h = fract(sin(vec2(dot(p, vec2(12.9898, 78.233)), dot(p, vec2(39.3468, 11.1351)))) * 43758.5453);
    float z = h.x * 2.0 - 1.0, a = h.y * 6.2831853, r = sqrt(1.0 - z * z);
    return vec3(r * cos(a), r * sin(a), z);
}
float sample_depth(vec2 uv) {
    ivec2 size = textureSize(normal_depth, 0);
    return texelFetch(normal_depth, clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1), 0).w;
}
void main() {
    const vec3 samples[9] = vec3[9](vec3(0.0835, 0.1817, 0.3113), vec3(-0.0507, -0.0137, 0.0391),
        vec3(0.0323, -0.0114, 0.2571), vec3(-0.2277, 0.4029, 0.0833), vec3(-0.6220, 0.0308, -0.1433),
        vec3(0.6091, -0.5845, 0.2022), vec3(0.0090, 0.4909, -0.4580), vec3(-0.4695, -0.2820, -0.2223),
        vec3(-0.3239, -0.6561, -0.4623));
    vec4 nd = texelFetch(normal_depth, ivec2(gl_FragCoord.xy), 0);
    if (nd.w > 1e29) {
        color = vec4(1.0);
        return;
    }
    vec3 a = near_point.xyz / near_point.w, b = far_point.xyz / far_point.w;
    vec3 position = a + (b - a) * ((nd.w - dot(a - eye.xyz, forward.xyz)) / dot(b - a, forward.xyz));
    vec3 normal = normalize(nd.xyz);
    position += normal * nd.w * params.z;
    vec2 tile = mod(floor(gl_FragCoord.xy), 32.0);
    float occlusion = 0.0;
    for (int j = 0; j < 4; ++j) {
        vec3 r = noise(tile + vec2(float(j) * 33.0, float(j) * 71.0));
        for (int i = 0; i < 9; ++i) {
            vec3 d = reflect(samples[i], r);
            if (dot(d, normal) < 0.0) d = reflect(d, normal);
            vec3 s = position + params.x * 0.25 * d;
            vec4 c = clip * vec4(s, 1.0);
            float delta = (dot(s - eye.xyz, forward.xyz) - sample_depth(c.xy / c.w * 0.5 + 0.5)) * params.y;
            occlusion += clamp(1.0 / (delta + 0.618) - 0.618, 0.0, 1.0) * clamp(delta * 1e7, 0.0, 1.0);
        }
    }
    float visibility = 1.0 - occlusion / 36.0;
    color = vec4(vec3(visibility * visibility), 1.0);
}""")


def _ao_program(name, inputs, varyings, matrices, sampler, sources) -> gpu.types.GPUShader:
    program = _programs.get(name)
    if program is None:
        info = gpu.types.GPUShaderCreateInfo()
        for index, (kind, attribute) in enumerate(inputs):
            info.vertex_in(index, kind, attribute)
        interface = gpu.types.GPUStageInterfaceInfo(f'sourceio_{name}')
        for varying in varyings:
            interface.smooth('VEC4', varying)
        info.vertex_out(interface)
        for matrix in matrices:
            info.push_constant('MAT4', matrix)
        for vector in ('eye', 'forward', 'params'):
            info.push_constant('VEC4', vector)
        if sampler:
            info.sampler(0, 'FLOAT_2D', sampler)
        info.fragment_out(0, 'VEC4', 'color')
        info.vertex_source(sources[0])
        info.fragment_source(sources[1])
        program = _programs[name] = gpu.shader.create_from_info(info)
    return program


def _decode(read, cube: bool):
    """Worker thread: (pixels, is_float, VTF flags) of the VTF bytes ``read()`` returns (first frame and mip,
    top row first like HLMV's upload: the UVs expect it; uint8 unless the VTF holds floats), or None without bytes."""
    data = read()
    if not data:
        return None
    faces, is_float = [], False
    for face in range(6 if cube else 1):
        raw, width, height, is_float = load_vtf_texture(data, 0, face, 0)
        faces.append(np.frombuffer(raw, np.float32 if is_float else np.uint8).reshape(height, width, 4))
    return np.stack(faces), is_float, int.from_bytes(data[20:24], 'little')


def _floats(pixels, is_float):
    """Decoded pixels as 0..1 floats (a copy), as Blender's texture and image uploads take them."""
    return pixels.astype(np.float32) if is_float else pixels.astype(np.float32) / 255.0


def _image(pixels, is_float: bool, srgb: bool, opaque: bool):
    """A hidden, unsaved (no users) Blender image of HxWx4 float pixels whose GPU texture samples them as the plan
    says: sRGB decoded or raw, the alpha untouched (a phong or envmap mask) or opaque."""
    if opaque:
        pixels[..., 3] = 1.0
    height, width = pixels.shape[:2]
    image = bpy.data.images.new('.SourceIO GPU preview', width, height, alpha=True, float_buffer=is_float)
    image.colorspace_settings.name = 'sRGB' if srgb and not is_float else 'Non-Color'
    image.alpha_mode = 'CHANNEL_PACKED'
    image.pixels.foreach_set(pixels.ravel())
    return image


def _wake(viewer):
    """Have the timer look after the viewer's decodes and images."""
    _waiting.add(viewer)
    if not bpy.app.timers.is_registered(_poll_decodes):
        bpy.app.timers.register(_poll_decodes, first_interval=0.1)


def _poll_decodes():
    """Timer: take finished background decodes, make the images the draw asked for, and redraw the 3D views."""
    redraw = False
    for viewer in list(_waiting):
        if any(future.done() for future in viewer.pending.values()):
            viewer._collect()
            redraw = True
        redraw = viewer.make_images() or redraw
    if redraw:
        tag_redraw('VIEW_3D')
    _waiting.difference_update([viewer for viewer in _waiting if not viewer.pending and not viewer.wanted])
    return 0.1 if _waiting else None


def _gpu_texture(pixels, is_float: bool, srgb: bool, cube: bool, opaque: bool) -> gpu.types.GPUTexture:
    if opaque:
        pixels[..., 3] = 1.0
    height, width = pixels.shape[1:3]
    texture = gpu.types.GPUTexture(width if cube else (width, height), is_cubemap=cube,
                                   format='RGBA32F' if is_float else 'SRGB8_A8' if srgb else 'RGBA8',
                                   data=gpu.types.Buffer('FLOAT', pixels.size, np.ascontiguousarray(pixels).ravel()))
    if hasattr(texture, 'filter_mode'):  # Blender 5.0+; 4.5 samples with its default filtering
        texture.filter_mode(True)
    return texture


class _Slot:
    """One compiled material: its pylib Material, shader plan, GPU program, texture sources and static registers."""

    def __init__(self, name: str, vmt: str | None, material):
        self.name, self.vmt, self.material = name, vmt, material
        self.planned = None  # (material revision, light count, base alpha) the plan was made for
        self.plan = self.program = self.ubo = None
        self.textures = []  # (unit, source key, srgb, cube, opaque, fallback RGBA)
        self.registers = None


class GpuViewer:
    """The compiled model of a CompiledPreview drawn into the current Blender view with SFM's shaders."""

    def __init__(self, session, game_root: Path, shaders: Path):
        self.session, self.shaders = session, shaders
        self.content = ContentManager()
        root = Path(game_root).resolve()
        # Mounting again would add the same providers once more; a file load may have cleared them
        if not any(Path(str(child.root)).resolve() == root for child in self.content.children):
            self.content.scan_for_content(TinyPath(game_root))
        self.sources = {}  # id -> attached Texture objects whose id() keys a decode
        self.decoded = {}  # source key -> ((faces, H, W, 4) pixels, is float, VTF flags)
        self.pending = {}  # source key -> Future of _decode
        self.gpu_textures = {}  # (source key, srgb, cube, opaque) of cube maps or (fallback, srgb, cube) -> GPUTexture
        self.images = {}  # (source key, srgb, False, opaque) -> hidden bpy Image of a 2D texture
        self.wanted = set()  # 2D texture variants the draw asked for, made into images by the timer
        self.slots = [_Slot(name, *self._load_material(name)) for name in session.materials]
        self.uvs = np.ascontiguousarray(session.uvs, np.float32)
        self.pose = self.flex = None
        self.vertices = None  # deformed (positions, normals, tangents, wrinkles)
        self.buffers = {}  # vertex input names -> GPUVertBuf of the deformed vertices
        self.groups = self._groups()
        self.eye_look = False
        self.occlusion = None  # SSAO (radius, strength, bias) or off
        self.occlusion_buffers = None  # (width, height, normal/depth, SSAO and depth textures, their framebuffers)

    # The OffscreenViewer calls the compiled preview makes
    def materials(self):
        return [{'name': slot.name, 'vmt': slot.vmt, 'material': slot.material} for slot in self.slots]

    def set_eye_look(self, enabled):
        self.eye_look = enabled

    def set_ambient_occlusion(self, enabled, radius=15.0, strength=1.0, bias=0.0005):
        self.occlusion = (radius, strength, bias) if enabled else None

    def material(self, index):
        return self.slots[index].material

    def set_material(self, index, material):
        slot = self.slots[index]
        slot.material = material if material is not None else self._load_material(slot.name)[1]
        slot.planned = None

    def set_pose(self, pose, jiggle=False):
        self.pose, self.vertices = np.ascontiguousarray(pose, np.float32), None

    def set_flex(self, values):
        self.flex, self.vertices = np.ascontiguousarray(values, np.float32), None

    def jiggles(self):
        return {}  # shortcut: no jiggle simulation outside HLMV; the bones follow the Blender pose

    def advance(self, step):
        pass

    def set_eyeball(self, *args, **kwargs):
        self.session.set_eyeball(*args, **kwargs)

    def set_max_eye_deflection(self, cosine):
        self.session.set_max_eye_deflection(cosine)

    def _load_material(self, name):
        """(VMT path, Material) of a compiled material name through $cdmaterials and the mounted game, Patch and
        conditional blocks resolved by SourceIO's VMT reader; a plain VertexLitGeneric when it isn't found."""
        studiomdl = builtin_studiomdl()
        for directory in self.session.material_paths:
            path = TinyPath('materials') / directory.replace('\\', '/') / (name.replace('\\', '/') + '.vmt')
            buffer = self.content.find_file(path)
            if buffer is not None:
                vmt = VMT(buffer, str(path), self.content)
                # Mapping conversion turns repeated parameters/proxies into non-numeric lists.
                root = kv1.KV1Block()
                root.append(vmt.shader, vmt.data)
                return str(path), studiomdl.Material.from_vmt(kv1.dumps(root), name=name)
        return None, studiomdl.Material('VertexLitGeneric', {}, name=name)

    def _groups(self):
        """[(material index, eyeball, GPUIndexBuf)] of the default body (model 0 of each body part)."""
        indices = np.asarray(self.session.indices, np.uint32)
        found = {}
        for (_, model, texture, first, count), eyeball in zip(self.session.ranges, self.session.range_eyeballs):
            if model == 0 and count:
                found.setdefault((texture, eyeball), []).append(indices[first:first + count])
        return [(texture, eyeball, gpu.types.GPUIndexBuf(type='TRIS', seq=np.concatenate(parts)))
                for (texture, eyeball), parts in found.items()]

    # Textures
    def _vtf(self, name: str) -> bytes | None:
        buffer = self.content.find_file(TinyPath('materials') / (name.replace('\\', '/') + '.vtf'))
        return buffer.read() if buffer is not None else None

    def _source(self, texture, name: str):
        """(key, read) of a texture: an attached in-memory Texture (encoded back to VTF: there's no pixel accessor),
        else the game's file of that name; (None, None) without either."""
        if texture is not None and texture.kind != 'game':
            self.sources[id(texture)] = texture  # keeps id() unique while the key is in use
            return ('memory', id(texture), texture.revision), lambda: texture.to_vtf_bytes(mipmaps=False)
        if name:
            return ('game', name.replace('\\', '/').casefold()), lambda: self._vtf(name)
        return None, None

    def _request(self, key, read, cube: bool):
        """Start decoding a texture source in the background unless it's decoded or on its way."""
        if key is not None and key not in self.decoded and key not in self.pending:
            self.pending[key] = _decoder.submit(_decode, read, cube)
            _wake(self)

    def _collect(self):
        """Take the finished decodes."""
        for key in [key for key, future in self.pending.items() if future.done()]:
            try:
                self.decoded[key] = self.pending.pop(key).result()
            except Exception as exc:  # a broken VTF: its fallback stays
                print(f'SourceIO GPU preview: texture {key[-1]!r}: {exc}')
                self.decoded[key] = None

    def _texture(self, key, srgb: bool, cube: bool, opaque: bool, fallback) -> gpu.types.GPUTexture:
        """The GPU texture of a decoded source, made once per sampling variant; until then the fallback colour.

        A 2D texture is a hidden Blender image, made by the timer (drawing can't add data-blocks): only images get
        mipmaps (GPUTexture.mipmap_mode fails), and without them a large normal or exponent map viewed at a distance
        sparkles with highlights HLMV doesn't show."""
        variant = (key, srgb, cube, opaque)
        image = self.images.get(variant)
        if image is not None:
            try:
                texture = gpu.texture.from_image(image)
                if _NATIVE_WRAP:
                    flags = self.decoded[key][2]
                    if flags & _CLAMP_S:
                        texture.extend_mode_x('EXTEND')
                    if flags & _CLAMP_T:
                        texture.extend_mode_y('EXTEND')
                return texture
            except ReferenceError:  # purged with the other orphan data
                del self.images[variant]
        texture = self.gpu_textures.get(variant)
        if texture is not None:
            return texture
        decoded = self.decoded.get(key)
        if decoded is not None and cube:
            pixels, is_float, _ = decoded
            texture = self.gpu_textures[variant] = _gpu_texture(_floats(pixels, is_float), is_float, srgb, cube,
                                                                opaque)
            return texture
        if decoded is not None:
            self.wanted.add(variant)
            _wake(self)
        variant = (tuple(fallback), srgb, cube)
        texture = self.gpu_textures.get(variant)
        if texture is None:
            pixels = np.tile(np.array(fallback, np.float32) / 255.0, (6 if cube else 1, 1, 1, 1))
            texture = self.gpu_textures[variant] = _gpu_texture(pixels, False, srgb, cube, False)
        return texture

    def make_images(self) -> bool:
        """Timer: the hidden images of the 2D texture variants the draw asked for; True when one was made."""
        made = False
        for variant in list(self.wanted):
            self.wanted.discard(variant)
            key, srgb, _, opaque = variant
            decoded = self.decoded.get(key)
            if decoded is None or variant in self.images:
                continue
            pixels, is_float, _ = decoded
            self.images[variant] = _image(_floats(pixels[0], is_float), is_float, srgb, opaque)
            made = True
        return made

    def free(self):
        """Remove the hidden images (the viewer is going)."""
        for image in self.images.values():
            try:
                bpy.data.images.remove(image)
            except ReferenceError:
                pass
        self.images.clear()
        _waiting.discard(self)

    # Materials
    def _base_alpha(self, material) -> bool:
        """HLMV's base_alpha: the base texture's VTF has an alpha flag; False until it's decoded."""
        base = material['$basetexture'] if '$basetexture' in material else None
        named = isinstance(base, str)
        key, read = self._source(None if named else base, base if named else getattr(base, 'name', ''))
        self._request(key, read, False)
        decoded = self.decoded.get(key)
        return bool(decoded and decoded[2] & _VTF_ALPHA_FLAGS)

    def _plan(self, slot, light_count: int):
        """(Re)plan a slot whose material, light count or base texture alpha changed; an error leaves it undrawn."""
        base_alpha = self._base_alpha(slot.material)
        state = (slot.material.revision, light_count, base_alpha)
        if slot.planned == state:
            return
        slot.planned = state
        slot.plan = None
        try:
            plan = builtin_studiomdl().load_material_shader(slot.material, str(self.shaders), base_alpha=base_alpha,
                                                            light_count=light_count)
            program = _program(plan)
        except Exception as exc:  # an unsupported shader or a broken archive: this material isn't drawn
            print(f'SourceIO GPU preview: {slot.name}: {exc}')
            return
        attached = plan['texture_objects']
        textures = []
        for unit, name, srgb, cube, opaque, fallback in plan['textures']:
            key, read = self._source(attached.get(unit), name)
            self._request(key, read, cube)
            textures.append((unit, key, srgb, cube, opaque, fallback))
        registers = np.zeros((_VC + _PC, 4), np.float32)
        registers[0] = (0, 1, 2, 0.5)  # Source math constants
        registers[48] = registers[52] = (1, 0, 0, 0)  # identity texture transforms
        registers[49] = registers[53] = (0, 1, 0, 0)
        registers[_VC + 1] = registers[_VC + 30] = (1, 1, 1, 1)  # white modulation; LDR output scales
        for index, value in plan['vc']:
            registers[index] = value
        for index, value in plan['pc']:
            registers[_VC + index] = value
        slot.plan, slot.program, slot.textures, slot.registers = plan, program, textures, registers

    # Geometry
    def _deform(self):
        if self.vertices is None:
            self.vertices = self.session.deform(self.pose, self.flex, material_vertices=True)
            self.buffers.clear()
        return self.vertices

    def _buffer(self, inputs):
        names = tuple(name for _, name in inputs)
        buffer = self.buffers.get(names)
        if buffer is None:
            positions, normals, tangents, wrinkles = self._deform()
            data = {'position': positions, 'normal': normals, 'tangent': tangents, 'wrinkle': wrinkles, 'uv': self.uvs}
            layout = gpu.types.GPUVertFormat()
            for kind, name in inputs:
                layout.attr_add(id=name, comp_type='F32', len=_COMPONENTS[kind], fetch_mode='FLOAT')
            buffer = self.buffers[names] = gpu.types.GPUVertBuf(layout, len(positions))
            for _, name in inputs:
                buffer.attr_fill(name, np.ascontiguousarray(data[name], np.float32))
        return buffer

    # Drawing
    def _frame(self, region_3d, matrix, lights, ambient):
        """The frame's vertex registers {row: value} and the pixel-shader values each plan places itself: model-space
        camera, ambient cube face, Source's packed pixel lights, ambient luminance."""
        camera = (np.linalg.inv(matrix) @ (*region_3d.view_matrix.inverted().translation, 1.0))[:3]
        clip = np.array(region_3d.window_matrix @ region_3d.view_matrix @ Matrix(matrix.tolist()), np.float32)
        positions = self._deform()[0]
        center = (positions.min(axis=0) + positions.max(axis=0)) / 2 if len(positions) else np.zeros(3)
        cube = (*ambient, 1.0)
        vc = {2: (*camera, 0.0)}
        vc.update((8 + row, clip[row]) for row in range(4))  # Blender's own clip rows: no Y or depth fixup
        vc.update((21 + face, cube) for face in range(6))
        packed = np.zeros((6, 4), np.float32)
        for slot in range(4):
            kind, vector, color, quadratic = lights[slot] if slot < len(lights) else \
                ('directional', (1, 0, 0), (0, 0, 0), 0.0)
            directional = kind == 'directional'
            position = center - np.array(vector) * 10000 if directional else np.array(vector)
            base = 27 + 5 * slot
            vc[base] = (*color, float(directional))
            vc[base + 1] = (*vector, 0.0) if directional else (0, 0, 0, 0)
            vc[base + 2] = (*position, 1.0)
            vc[base + 3] = (0, 1, 1, 1)
            vc[base + 4] = (1, 0, 0.0 if directional else quadratic, 0)
            if slot < min(len(lights), 3):
                packed[2 * slot] = (*color, 0)
                packed[2 * slot + 1] = (*position, 0)
            elif slot == 3 and len(lights) == 4:  # the fourth light rides in the six w lanes
                packed[:, 3] = (*color, *position)
        luminance = min(max(float(np.dot(ambient, (0.30, 0.59, 0.11))), 0.0), 1.0)
        return vc, camera, cube, packed, luminance

    def draw(self, region_3d, matrix, lights, ambient):
        """Draw into the bound Blender view; ``matrix`` places model space in the scene, ``lights``/``ambient`` as
        ``compiled_preview.hlmv_lights`` gives them."""
        self._collect()
        light_count = len(lights)
        for slot in self.slots:
            self._plan(slot, light_count)
        frame = self._frame(region_3d, matrix, lights, ambient)
        # HLMV's view target: along the "eyes" attachment (at the camera with eye look), turned by the eye look
        # controllers of the last deform and clamped to the max eye deflection
        eyes = None
        if any(eyeball >= 0 for _, eyeball, _ in self.groups):
            self._deform()
            eyes = self.session.eyes(self.pose, np.array([frame[1]], np.float32), self.eye_look)
        drawn = [(self.slots[texture], eyeball, indices) for texture, eyeball, indices in self.groups
                 if self.slots[texture].plan is not None]
        # studiorender: opaque meshes first, then the translucent ones in mesh order
        occlusion = self._occlusion(frame[0], drawn)
        for slot, eyeball, indices in sorted(drawn, key=lambda item: item[0].plan['blend'] != 'NONE'):
            self._draw_group(slot, eyeball, indices, frame, eyes, light_count, occlusion)

    def _occlusion(self, vc, drawn):
        """This frame's SSAO texture and cScreenSize, or None when off or no drawn material samples it."""
        if self.occlusion is None or not any(slot.plan['occlusion_unit'] is not None for slot, _, _ in drawn):
            return None
        x, y, width, height = gpu.state.viewport_get()
        if width <= 0 or height <= 0:
            return None
        if self.occlusion_buffers is None or self.occlusion_buffers[:2] != (width, height):
            # Framebuffers, not GPUOffScreen: their bind() restores the caller's framebuffer, an offscreen's the window
            # A GPUFrameBuffer doesn't keep its attachments alive: hold the depth texture here
            normal_depth = gpu.types.GPUTexture((width, height), format='RGBA32F')
            result = gpu.types.GPUTexture((width, height), format='RGBA8')
            depth = gpu.types.GPUTexture((width, height), format='DEPTH_COMPONENT32F')
            self.occlusion_buffers = (width, height, normal_depth, result, depth,
                                      gpu.types.GPUFrameBuffer(depth_slot=depth, color_slots=normal_depth),
                                      gpu.types.GPUFrameBuffer(color_slots=result))
        normal_depth, result, _, normal_depth_target, result_target = self.occlusion_buffers[2:]
        clip = np.array([vc[row] for row in range(8, 12)], np.float64)
        unproject = np.linalg.inv(clip)
        near, far = (unproject @ (0, 0, z, 1) for z in (-1, 1))
        near, far = near[:3] / near[3], far[:3] / far[3]
        forward = (far - near) / np.linalg.norm(far - near)
        eye, forward = (*near, 0.0), (*forward, 0.0)
        radius, strength, bias = self.occlusion
        radius = max(radius, 1e-3)
        params = (radius, 1.0 / (radius * max(strength, 1e-3)), bias, 0.0)
        clip_matrix = Matrix(clip.tolist())
        gpu.state.blend_set('NONE')
        gpu.state.face_culling_set('NONE')
        with normal_depth_target.bind():
            gpu.state.depth_mask_set(True)  # before the clear, which skips depth while writes are off
            normal_depth_target.clear(color=(0.0, 0.0, 0.0, 1e30), depth=1.0)
            gpu.state.depth_test_set('LESS_EQUAL')
            program = _ao_program('ao_normal_depth', (('VEC3', 'position'), ('VEC3', 'normal')), ('normal_depth',),
                                  ('clip',), None, _AO_NORMAL_DEPTH)
            program.bind()
            program.uniform_float('clip', clip_matrix)
            program.uniform_float('eye', eye)
            program.uniform_float('forward', forward)
            buffer = self._buffer((('VEC3', 'position'), ('VEC3', 'normal')))
            for slot, _, indices in drawn:
                if slot.plan['blend'] == 'NONE':
                    gpu.types.GPUBatch(type='TRIS', buf=buffer, elem=indices).draw(program)
        with result_target.bind():
            gpu.state.depth_test_set('NONE')
            gpu.state.depth_mask_set(False)
            program = _ao_program('ao_occlusion', (('VEC2', 'corner'), ('VEC4', 'near'), ('VEC4', 'far')),
                                  ('near_point', 'far_point'), ('clip',), 'normal_depth', _AO_OCCLUSION)
            # The near and far plane points of the view corners, homogeneous: they interpolate linearly on screen.
            corners = np.array(((-1, -1), (1, -1), (-1, 1), (1, 1)), np.float64)
            layout = gpu.types.GPUVertFormat()
            for name, size in (('corner', 2), ('near', 4), ('far', 4)):
                layout.attr_add(id=name, comp_type='F32', len=size, fetch_mode='FLOAT')
            quad = gpu.types.GPUVertBuf(layout, 4)
            quad.attr_fill('corner', corners.astype(np.float32))
            for name, z in (('near', -1.0), ('far', 1.0)):
                points = np.column_stack((corners, np.full(4, z), np.ones(4))) @ unproject.T
                quad.attr_fill(name, np.ascontiguousarray(points, np.float32))
            program.bind()
            program.uniform_float('clip', clip_matrix)
            program.uniform_float('eye', eye)
            program.uniform_float('forward', forward)
            program.uniform_float('params', params)
            program.uniform_sampler('normal_depth', normal_depth)
            gpu.types.GPUBatch(type='TRI_STRIP', buf=quad).draw(program)
        return result, (1.0 / width, 1.0 / height, -x / width, -y / height)

    def _draw_group(self, slot, eyeball, indices, frame, eyes, light_count, occlusion):
        vc, camera, cube, packed, luminance = frame
        plan = slot.plan
        registers = slot.registers.copy()
        for row, value in vc.items():
            registers[row] = value
        if plan['camera_pc'] is not None:  # w keeps the plan's own (the generic shaders' base-alpha opacity)
            registers[_VC + plan['camera_pc'], :3] = camera
        if plan['ambient_pc'] is not None:
            registers[_VC + plan['ambient_pc']:_VC + plan['ambient_pc'] + 6] = cube
        if plan['lights_pc'] is not None:
            registers[_VC + plan['lights_pc']:_VC + plan['lights_pc'] + 6] = packed
        if plan['luminance_pc'] is not None:
            registers[_VC + plan['luminance_pc']] = luminance
        if occlusion is not None and plan['screen_pc'] is not None:
            registers[_VC + plan['screen_pc']] = occlusion[1]
        if eyes is not None and 0 <= eyeball < len(eyes):
            for row, part in plan['eye_vc']:
                registers[row] = eyes[eyeball, part]
            for row, part in plan['eye_pc']:
                registers[_VC + row] = eyes[eyeball, part]
        data = gpu.types.Buffer('FLOAT', registers.size, registers.ravel())
        if slot.ubo is None:
            slot.ubo = gpu.types.GPUUniformBuf(data)
        else:
            slot.ubo.update(data)
        program = slot.program
        program.bind()
        program.uniform_block('sfm', slot.ubo)
        for name in plan['light_uniforms']:  # i0: light count; bN: light slot N is on
            program.uniform_int(name, light_count if name == 'i0' else int(int(name[1:]) < light_count))
        program.uniform_int('sio_alpha_test', int(plan['alpha_test'] is not None))
        program.uniform_float('sio_alpha_ref', plan['alpha_test'] or 0.0)
        samplers = {unit: name for unit, _, name in plan['samplers']}
        clamp_s = clamp_t = 0
        for unit, key, srgb, cube, opaque, fallback in slot.textures:
            if unit in samplers and occlusion is not None and unit == plan['occlusion_unit']:
                program.uniform_sampler(samplers[unit], occlusion[0])
            elif unit in samplers:
                program.uniform_sampler(samplers[unit], self._texture(key, srgb, cube, opaque, fallback))
                if not _NATIVE_WRAP and not cube and (decoded := self.decoded.get(key)) is not None:
                    flags = decoded[2]
                    if flags & _CLAMP_S:
                        clamp_s |= 1 << unit
                    if flags & _CLAMP_T:
                        clamp_t |= 1 << unit
        if not _NATIVE_WRAP and any(kind == 'FLOAT_2D' for _, kind, _ in plan['samplers']):
            program.uniform_int('sio_clamp', (clamp_s, clamp_t))
        gpu.state.blend_set(_BLEND.get(plan['blend'], 'ALPHA'))
        gpu.state.depth_test_set('NONE' if plan['ignore_z'] else 'LESS_EQUAL')
        gpu.state.depth_mask_set(plan['blend'] == 'NONE')
        # Source's front faces wind clockwise: Blender's back-face culling would remove them
        gpu.state.face_culling_set('NONE' if plan['no_cull'] else 'FRONT')
        gpu.types.GPUBatch(type='TRIS', buf=self._buffer(plan['vertex_inputs']), elem=indices).draw(program)
