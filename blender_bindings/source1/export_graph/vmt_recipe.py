"""Turn a Source 1 shader node's textures and typed parameters into a material recipe.

A shader node class declares ``vmt_params``: the ordered ``Param``/``Transform`` rows it can emit. The rows are
read in order, so the order is the order of the generated VMT keys.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from SourceIO.blender_bindings.source1.model_export.material_assets import (
    KVPair, MaterialParameters, VTFRecipe, clamped_vtf, parse_kv_entries, render_material, vmt_number)

# Iris and warps are sampled up to their edges: wrapping would bleed the far side in.
CLAMPED_TEXTURES = ('$iris', '$lightwarptexture', '$phongwarptexture')
UV_SLOTS = ('base', 'normal', 'detail')
_UV_KEYS = {'base': '$basetexturetransform', 'normal': '$bumptransform', 'detail': '$detailtexturetransform'}
_ONES = (1, 1, 1)


def linked_recipe(socket, resolve):
    if not socket.is_linked:
        return None
    result = resolve(socket)
    if result is None:
        raise ValueError(f'Linked input {socket.name!r} did not resolve')
    return result


def flag(_value) -> str:
    return '1'


def vector(values) -> str:
    return '[{}]'.format(' '.join(vmt_number(value) for value in values))


def transform(scale, rotation, offset) -> str:
    return ('center .5 .5 scale {} rotate {} translate {}'
            .format(' '.join(vmt_number(value) for value in scale),
                    vmt_number(rotation),
                    ' '.join(vmt_number(value) for value in offset)))


# Gates shared by the draw specs and the parameter rows.
def phong_enabled(node) -> bool:
    return node.phong


def exponent_texture_linked(node) -> bool:
    return node.inputs['Phong exponent texture'].is_linked


def phong_exponent_linked(node) -> bool:
    return node.phong and exponent_texture_linked(node)


def fresnel_enabled(node) -> bool:
    return node.phong and node.phong_fresnel_enabled


def rimlight_enabled(node) -> bool:
    return node.phong and node.rimlight


def rim_mask_available(node) -> bool:
    return rimlight_enabled(node) and exponent_texture_linked(node)


def envmap_set(node) -> bool:
    return bool(node.envmap)


def _always(_node) -> bool:
    return True


#: ``Param.default`` meaning the node property's own RNA default.
RNA_DEFAULT = object()


@dataclass(frozen=True)
class Param:
    """Typed VMT parameter read from node property ``prop``.

    Omitted when the value equals ``default`` (``RNA_DEFAULT``: the property's own default; ``None``: never
    omitted) or when ``when`` is false; ``check``
    raises for a combination that cannot be exported and runs only for parameters that would be written.
    """
    key: str
    prop: str
    encode: Callable[[Any], str] = vmt_number
    default: Any = None
    when: Callable[[Any], bool] = _always
    check: Callable[[Any], None] | None = None

    def pair(self, node) -> KVPair | None:
        value = getattr(node, self.prop)
        default = node.bl_rna.properties[self.prop].default if self.default is RNA_DEFAULT else self.default
        if isinstance(default, tuple):
            value = tuple(value)
        if value == default or not self.when(node):
            return None
        if self.check is not None:
            self.check(node)
        return KVPair(self.key, self.encode(value))


@dataclass(frozen=True)
class Transform:
    """UV transform of one slot, written when the slot's ``*_uv_enabled`` box is ticked."""
    slot: str

    def pair(self, node) -> KVPair | None:
        if not getattr(node, self.slot + '_uv_enabled'):
            return None
        return KVPair(_UV_KEYS[self.slot], transform(getattr(node, self.slot + '_uv_scale'),
                                                     getattr(node, self.slot + '_uv_rotation'),
                                                     getattr(node, self.slot + '_uv_offset')))


def uv_params(slots) -> tuple[Transform, ...]:
    return tuple(Transform(slot) for slot in slots)


def _check_albedo_tint(node):
    if tuple(node.phong_tint) != _ONES:
        raise ValueError(f'{node.name}: $phongtint disables $phongalbedotint; use one of them')


def _check_blend_tint(node):
    if node.selfillum or node.translucent or node.alphatest:
        raise ValueError(f'{node.name}: $blendtintbybasealpha uses the base alpha, so it cannot be combined '
                         f'with $selfillum, $translucent or $alphatest')


def _check_normal_alpha_mask(node):
    if not node.inputs['Normal texture'].is_linked:
        raise ValueError(f'{node.name}: $normalmapalphaenvmapmask needs a linked Normal texture')
    if node.inputs['Environment mask'].is_linked:
        raise ValueError(f'{node.name}: use either the Environment mask or $normalmapalphaenvmapmask')


DETAIL_PARAMS = (
    Param('$detailblendfactor', 'detail_blend_factor', default=1.0),
    Param('$detailscale', 'detail_scale', default=RNA_DEFAULT),
    Param('$detailblendmode', 'detail_blend_mode', encode=str, default='0'),
)
COLOR_PARAMS = (Param('$color', 'base_color', vector, _ONES),)
PHONG_TINT_PARAMS = (Param('$phongtint', 'phong_tint', vector, _ONES, phong_enabled),)
VERTEX_LIT_PARAMS = (
    Param('$halflambert', 'halflambert', flag, False),
    Param('$phongfresnelranges', 'phong_fresnel_ranges', vector, when=fresnel_enabled),
    Param('$phongalbedotint', 'phong_albedo_tint', flag, False, phong_exponent_linked, _check_albedo_tint),
    Param('$blendtintbybasealpha', 'blend_tint_by_base_alpha', flag, False, check=_check_blend_tint),
    Param('$rimlight', 'rimlight', flag, False, phong_enabled),
    Param('$rimlightboost', 'rimlight_boost', when=rimlight_enabled),
    Param('$rimlightexponent', 'rimlight_exponent', when=rimlight_enabled),
    Param('$rimmask', 'rim_mask', flag, False, rim_mask_available),
    # SFM's screen space ambient occlusion: full strength, darkening towards black, unless set.
    Param('$ambientocclusion', 'ambient_occlusion', default=1.0),
    Param('$ambientocclusiontint', 'ambient_occlusion_tint', vector, (0.0, 0.0, 0.0)),
)
NORMAL_ALPHA_MASK = Param('$normalmapalphaenvmapmask', 'normal_alpha_envmap_mask', flag, False,
                          check=_check_normal_alpha_mask)
UNLIT_PARAMS = (
    Param('$additive', 'additive', flag, False),
    Param('$vertexcolor', 'vertex_color', flag, False),
    Param('$vertexalpha', 'vertex_alpha', flag, False),
    Param('$alpha', 'alpha', default=1.0),
)
ENVMAP_PARAMS = (
    Param('$envmaptint', 'envmap_tint', vector, _ONES, envmap_set),
    Param('$envmapcontrast', 'envmap_contrast', default=0.0, when=envmap_set),
    Param('$envmapsaturation', 'envmap_saturation', default=1.0, when=envmap_set),
)


def _texture_recipes(node, resolve):
    bindings = [(label, key) for _, label, key in node.texture_slots]
    bindings.extend((socket.name, socket.name) for socket in node.inputs if socket.name.startswith('$'))
    textures = []
    for label, key in bindings:
        socket = node.inputs.get(label)  # absent on nodes saved before the slot existed
        texture = None if socket is None else linked_recipe(socket, resolve)
        if texture is None:
            continue
        if not isinstance(texture, VTFRecipe):
            raise ValueError(f'{label} must resolve to a VTF recipe')
        textures.append((key, clamped_vtf(texture) if key in CLAMPED_TEXTURES else texture))
    return tuple(textures)


def _kv_entries(text, label):
    return parse_kv_entries(text.as_string(), label) if text else ()


def _material_parameters(node) -> MaterialParameters:
    return MaterialParameters(
        model=node.model, translucent=node.translucent, alphatest=node.alphatest,
        alphatest_reference=node.alphatest_reference, nocull=node.nocull, selfillum=node.selfillum,
        phong=node.phong if 'phong' in node.vmt_ui else False,
        phong_boost=node.phong_boost, phong_exponent=node.phong_exponent,
        envmap=node.envmap if 'environment' in node.vmt_ui else '',
        color=tuple(node.color))


def material_recipe(node, resolve):
    textures = _texture_recipes(node, resolve)
    raw = _kv_entries(node.raw_parameters, 'VMT parameters')
    proxies = _kv_entries(node.proxy_parameters, 'VMT proxies')
    if any(not isinstance(pair.value, tuple) for pair in proxies):
        raise ValueError('Each Proxies entry must be a named KeyValues block')
    params = _material_parameters(node)
    # Keep raw mask choices on existing materials unless the node control was explicitly set.
    raw_mask = (NORMAL_ALPHA_MASK.prop not in node and any(
        pair.key.casefold() in (NORMAL_ALPHA_MASK.key, '$basemapalphaphongmask', '$normalmapalphaphongmask')
        for pair in raw))
    typed = tuple(pair for row in node.vmt_params if not (row is NORMAL_ALPHA_MASK and raw_mask)
                  if (pair := row.pair(node)) is not None)
    shader = node.shader_name.strip() if node.shader_editable else node.vmt_shader
    return render_material(node.mat, node.vmt_path, shader, params, textures=textures,
                           typed_pairs=typed, raw_pairs=raw, proxies=proxies)


def autofill_vmt_path(node):
    """Name the VMT after the material inside the model's material directory, when exactly one model uses it."""
    from SourceIO.blender_bindings.source1.export_graph.model import material_dirs

    paths = set()
    pending = [node.outputs['Material']]
    visited = set()
    while pending:
        socket = pending.pop()
        if socket in visited:
            continue
        visited.add(socket)
        for link in socket.links:
            target = link.to_node
            if target.type == 'REROUTE':
                pending.append(target.outputs[0])
            elif target.bl_idname == 'SourceIOPropSkinFamilyNode':
                pending.append(target.outputs['Skin family'])
            elif target.bl_idname == 'SourceIOPropModelNode':
                dirs = material_dirs(target)
                if dirs:
                    directory = dirs[0].replace('\\', '/').rstrip('/')
                    paths.add(f'{directory}/{node.mat.name}.vmt')
    return paths.pop() if len(paths) == 1 else None
