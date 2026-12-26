"""Versioned Model Definition API for separately registered Blender add-ons.

Register your own node/socket/operator classes and append/remove your own
``NODE_MT_add`` callback. Poll with ``is_ready()`` and ``is_model_tree(tree)``.
Nodes provide ``recipe(resolve)`` (no writes); consumers resolve typed inputs
with one fresh ``GraphResolver`` per output. See ``MODEL_INPUT_SOCKETS`` for the
shared model inputs. Custom material sockets and recipes belong to their add-on.
To insert a node for a direct connection, declare ``sourceio_link_wrappers``
on the destination node class: map ``(source_socket_id, target_input_name)``
to ``(registered_node_id, wrapper_input_name, wrapper_output_name)``.

Image/path and SFM rig recipes expose ``node_id`` provenance. IDs survive
renames and save/reopen; duplicating a producing node gives the copy a new ID.
An empty ID means no provenance (e.g. a legacy read-only linked graph).
``resolve_rig`` exposes producer IDs on its ``node_ids`` control-name map.

Flexes: ``collect_model`` binds the linked flex rules to the entries. Per
geometry, capture with ``include_shapes=True``, apply ``derive_rule_shapes``
with the rules of the entry's ``flex_rule_set`` (if any), then ``flex_setup``
gives the controls and rules, also for shape keys without authored rules.

Bones: pass ``used_bones(inputs)`` as ``keep_bones`` to every capture of a model
to leave out bones with Deform off that nothing in it uses (IK helpers).
"""

from dataclasses import dataclass

import bpy

from SourceIO.blender_bindings.source1.export_graph.flex_rules import bind_flex_rules, complete_flex_rules
from SourceIO.blender_bindings.source1.export_graph.model import collect_model_entries, recipe_bones
from SourceIO.blender_bindings.source1.export_graph.plan import advanced_flex, omit_muted_entry_flexes
from SourceIO.blender_bindings.source1.export_graph.write import merged_entry
from SourceIO.blender_bindings.source1.export_graph.resolver import (
    ANY_KIND_SOCKET, GraphBuildError, GraphResolver, linked_inputs, many_inputs, one_input,
    optional_many, optional_one, socket_kind, value_kind)
from SourceIO.blender_bindings.source1.model_export.direct_build import (
    AdvancedFlex, FlexControl, FlexSetup, flex_setup, parse_advanced_flex)
from SourceIO.blender_bindings.source1.model_export.dmx_flex import _stereo_balance as stereo_balance
from SourceIO.blender_bindings.source1.model_export.dmx_flex import _validate_expression as validate_flex_expression
from SourceIO.blender_bindings.source1.model_export.dmx_merge import merge_collection_capture as merge_geometry
from SourceIO.blender_bindings.source1.model_export.dmx_stereo import derive_rule_shapes
from SourceIO.blender_bindings.source1.model_export.dmx_types import Bone, Capture, Mesh, Rig, Shape
from SourceIO.blender_bindings.source1.model_export.geometry_capture import capture_geometry as _capture_geometry
from SourceIO.blender_bindings.source1.model_export.geometry_capture import export_shape_keys, material_key
from SourceIO.blender_bindings.source1.model_export.geometry_rig import resolve_geometry_rig
from SourceIO.blender_bindings.source1.model_export.material_assets import (
    ClampedTexture, ExternalTextureSourceRecipe, ImageSourceRecipe, ProceduralTexture, image_pixels, texture_pixels)
from SourceIO.blender_bindings.source1.model_export.procedural_bones import (
    HelperBoneRecipe, JiggleBoneRecipe, JiggleChainRecipe)
from SourceIO.blender_bindings.source1.model_export.procedural_constraints import AimRecipe, AxisInterpRecipe
from SourceIO.blender_bindings.source1.model_export.prop_qc import (
    FLEX_REFERENCE, AttachmentRecipe, BlankRecipe, BodygroupRecipe, FlexControllerRecipe, FlexRuleRecipe,
    FlexRuleSetRecipe, GeometryRecipe, ModelEntryRecipe, SkinFamilyRecipe, VirtualControllerRecipe, corrective_parts)
from SourceIO.blender_bindings.source1.model_export.sfm_rig import IKRigRecipe, resolve_rig
from .model_tree_nodes import SourceIO_NT_ModelTree

API_VERSION = 1
MODEL_TREE_ID = SourceIO_NT_ModelTree.bl_idname
TEXTURE_SOCKET_ID = 'SourceIOTextureSocket'
TEXTURE_CHANNEL_SOCKET_ID = 'SourceIOTextureChannelSocket'
TEXTURE_OR_CHANNEL_SOCKET_ID = ANY_KIND_SOCKET
# (input name, Blender socket ID, multi-input)
MODEL_INPUT_SOCKETS = (
    ('Models', 'SourceIOModelEntrySocket', True),
    ('Bodygroups', 'SourceIOBodygroupSocket', True),
    ('Skin families', 'SourceIOSkinGroupSocket', True),
    ('Attachments', 'SourceIOPropAttachmentSocket', True),
    ('Procedural bones', 'SourceIOProceduralBoneSocket', True),
    ('SFM rig', 'SourceIOSfmRigSocket', False),
    ('Flex Rules', 'SourceIOFlexRulesSocket', True),
)

__all__ = (
    'API_VERSION', 'MODEL_TREE_ID', 'MODEL_INPUT_SOCKETS',
    'TEXTURE_SOCKET_ID', 'TEXTURE_CHANNEL_SOCKET_ID', 'TEXTURE_OR_CHANNEL_SOCKET_ID',
    'is_ready', 'is_model_tree', 'ModelInputs', 'collect_model', 'used_bones', 'capture_geometry', 'material_key',
    'export_shape_keys',
    'GraphBuildError', 'GraphResolver', 'linked_inputs', 'many_inputs', 'one_input',
    'Bone', 'Capture', 'Mesh', 'Rig', 'AttachmentRecipe', 'BlankRecipe', 'BodygroupRecipe',
    'GeometryRecipe', 'ModelEntryRecipe', 'SkinFamilyRecipe', 'AimRecipe', 'AxisInterpRecipe',
    'HelperBoneRecipe', 'JiggleBoneRecipe', 'JiggleChainRecipe', 'IKRigRecipe', 'resolve_rig',
    'ImageSourceRecipe', 'ExternalTextureSourceRecipe', 'ProceduralTexture', 'ClampedTexture',
    'image_pixels', 'texture_pixels', 'socket_kind', 'value_kind',
    'Shape', 'FlexControllerRecipe', 'VirtualControllerRecipe', 'FlexRuleRecipe', 'FlexRuleSetRecipe',
    'FLEX_REFERENCE', 'bind_flex_rules', 'complete_flex_rules', 'derive_rule_shapes', 'corrective_parts',
    'validate_flex_expression', 'stereo_balance', 'FlexControl', 'FlexSetup', 'flex_setup',
    'AdvancedFlex', 'advanced_flex', 'parse_advanced_flex', 'merge_geometry', 'merged_entry',
)


def is_ready() -> bool:
    """Check registered RNA, not whether the Python package can be imported."""
    sockets = (TEXTURE_SOCKET_ID, TEXTURE_CHANNEL_SOCKET_ID, TEXTURE_OR_CHANNEL_SOCKET_ID,
               *(socket_id for _, socket_id, _ in MODEL_INPUT_SOCKETS))
    return (bpy.types.NodeTree.bl_rna_get_subclass_py(MODEL_TREE_ID) is not None
            and all(bpy.types.NodeSocket.bl_rna_get_subclass_py(socket_id) is not None for socket_id in sockets))


def is_model_tree(tree) -> bool:
    return getattr(tree, 'bl_idname', None) == MODEL_TREE_ID


ProceduralRecipe = HelperBoneRecipe | JiggleBoneRecipe | JiggleChainRecipe | AxisInterpRecipe | AimRecipe


@dataclass(frozen=True, slots=True)
class ModelInputs:
    """Linked authoring recipes; may hold Blender objects. Tuples preserve link order.

    ``geometries`` lists each distinct geometry recipe once, including bodygroup
    choices. A ``BlankRecipe`` in a group's entries remains a selectable blank.
    Skin families carry ordered material names, not paths or shader data.
    ``models`` have their flex rules bound; ``flex_entries`` carry the rules of
    bodygroup geometries no model entry uses.
    """

    models: tuple[ModelEntryRecipe, ...]
    bodygroups: tuple[BodygroupRecipe, ...]
    skinfamilies: tuple[SkinFamilyRecipe, ...]
    attachments: tuple[AttachmentRecipe, ...]
    procedural: tuple[ProceduralRecipe, ...]
    sfm_rig: IKRigRecipe | None
    geometries: tuple[GeometryRecipe, ...]
    flex_entries: tuple[ModelEntryRecipe, ...] = ()


def collect_model(output, resolve: GraphResolver | None = None) -> ModelInputs:
    """Resolve only shared inputs of the given output, never a Source 1 plan.

    Only ``Models`` is required as a socket; it can be empty if a bodygroup
    supplies geometry. Invalid links and recipes raise GraphBuildError or
    ValueError. Use a fresh resolver for each output. Each consumer validates
    its own supported features on the returned recipes (including geometry
    merge, stereo, or vertex animation requests) before calling capture.
    """
    if not is_model_tree(output.id_data):
        raise GraphBuildError('Expected a SourceIO Model Definition output')
    resolve = GraphResolver() if resolve is None else resolve
    if not output.inputs.get('Models'):
        raise GraphBuildError(f'{output.name}: expected a Models input')
    models = collect_model_entries(output, resolve)
    bodygroups = optional_many(output, 'Bodygroups', resolve, BodygroupRecipe)
    names = [item.name.casefold() for item in (*models, *bodygroups)]
    if len(set(names)) != len(names):
        raise GraphBuildError(f'{output.name}: model entry and bodygroup names must be unique')
    geometries = {}
    for geometry in (*(item.geometry for item in models),
                     *(entry for group in bodygroups for entry in group.entries if isinstance(entry, GeometryRecipe))):
        if geometries.setdefault(geometry.key.casefold(), geometry) is not geometry:
            raise GraphBuildError(f'{output.name}: ambiguous geometry key {geometry.key!r}')
    if not geometries:
        raise GraphBuildError(f'{output.name}: connect geometry in Models or Bodygroups')
    models, flex_entries = bind_flex_rules(
        models, optional_many(output, 'Flex Rules', resolve, FlexRuleSetRecipe), bodygroups)
    rigs = {resolve_geometry_rig(geometry.source, geometry.rig) for geometry in geometries.values()}
    rigs.discard(None)
    if len(rigs) > 1:
        raise GraphBuildError(f'{output.name}: model geometry uses multiple armatures')
    resolve.external_model = True
    resolve.attachment_armature = next(iter(rigs), None)
    skinfamilies = optional_many(output, 'Skin families', resolve, SkinFamilyRecipe)
    if len({len(family.materials) for family in skinfamilies}) > 1:
        raise GraphBuildError(f'{output.name}: skin families must have equal material counts')
    return ModelInputs(
        tuple(map(omit_muted_entry_flexes, models)), bodygroups, skinfamilies,
        optional_many(output, 'Attachments', resolve, AttachmentRecipe),
        optional_many(output, 'Procedural bones', resolve, ProceduralRecipe),
        optional_one(output, 'SFM rig', resolve, IKRigRecipe),
        tuple(geometries.values()),
        tuple(map(omit_muted_entry_flexes, flex_entries)),
    )


def used_bones(inputs: ModelInputs) -> frozenset[str]:
    """Names of the bones the model's recipes name, or that have weights or exported objects on them."""
    rigs = [(geometry, resolve_geometry_rig(geometry.source, geometry.rig)) for geometry in inputs.geometries]
    armature = next((rig for _, rig in rigs if rig is not None), None)
    if inputs.sfm_rig is not None and armature is None:
        raise ValueError('SFM IK rig needs geometry with an armature')
    return frozenset(recipe_bones(inputs.models, (*inputs.procedural, *inputs.attachments), inputs.sfm_rig,
                                  armature, rigs))


def capture_geometry(geometry: GeometryRecipe, *, include_tangents: bool = True,
                     include_shapes: bool = False, keep_bones: frozenset[str] | None = None) -> Capture:
    """Capture bind geometry on the Blender main thread; no Blender handles in the result.

    Positions, normals and tangents are mesh-local; UVs and bitangent signs
    follow Blender. Tangents are absent without an active UV layer. Faces index
    the original material slot table, with ``None`` for empty/unassigned slots.
    ``material_keys`` aligns with it; compare to ``material_key(material)``
    during this run, never use those IDs in saved files. The bind mesh has all
    shape keys at 0; ``include_shapes`` adds each unmuted key at 1 (absolute
    positions and corner normals, same order) and the stereo balance groups.
    Mesh/rig transforms are world matrices and bone rest matrices are in
    armature space; all are row-indexed and act on column vectors. Blender
    units, no axis conversion, Source material remap, or weight trimming.
    Every bone is captured, unless ``keep_bones`` (see ``used_bones``) is given.
    Merge Geometry recipes keep their original meshes here. Derive flex
    shapes against those meshes first, then use ``merge_geometry(capture,
    geometry.basename)`` and remap the exported entry with ``merged_entry``.
    """
    return _capture_geometry(
        geometry.source, geometry.rig, include_shapes=include_shapes, include_tangents=include_tangents,
        stereo_balance_groups=dict(geometry.stereo_balance_groups) if include_shapes else None,
        include_material_keys=True, keep_bones=keep_bones)
