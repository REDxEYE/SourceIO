"""Keep a saved model graph valid: add inputs old nodes lack, drop impossible links and wrap bare ones."""
from __future__ import annotations

from dataclasses import dataclass

from SourceIO.blender_bindings.source1.export_graph.resolver import ANY_KIND_SOCKET, SOCKET_KINDS, socket_kind
from SourceIO.blender_bindings.ui.export_nodes.nodes.material_nodes import VMT_NODE_TYPES
from SourceIO.blender_bindings.ui.export_nodes.nodes.prop_nodes import dedupe_inputs

# (input name, socket type, multi input) a node saved before the input existed gets, by node type
_ADDED_INPUTS = {
    'SourceIOModelEntryNode': (
        ('Flex Rules', 'SourceIOFlexRulesSocket', False),
        ('Eyeballs', 'SourceIOEyeballSocket', True)),
    'SourceIOPropModelNode': (
        ('Flex Rules', 'SourceIOFlexRulesSocket', True),
        ('Bone names', 'SourceIOBoneNamesSocket', False),
        ('SFM rig', 'SourceIOSfmRigSocket', False),
        ('Procedural bones', 'SourceIOProceduralBoneSocket', True)),
}


@dataclass(frozen=True)
class _Wrapper:
    """A node a bare link goes through: its input and output sockets, the target input it feeds and the property
    holding its unique name (the skin family has none)."""
    input_name: str
    output_name: str
    target_name: str
    name_property: str | None = None


_WRAPPERS = {
    'SourceIOModelEntryNode': _Wrapper('Geometry', 'Model', 'Models', 'entry_name'),
    'SourceIOPropBodygroupNode': _Wrapper('Choices', 'Bodygroup', 'Bodygroups', 'bodygroup_name'),
    'SourceIOPropSkinFamilyNode': _Wrapper('Materials', 'Skin family', 'Skin families', None),
}


def add_missing_inputs(tree) -> None:
    for node in tree.nodes:
        if callable(getattr(node, 'merge_kind_sockets', None)):
            node.merge_kind_sockets()
        specs = _ADDED_INPUTS.get(node.bl_idname)
        if specs is None:
            continue
        for name, socket_type, multi in specs:
            if not node.inputs.get(name):
                node.inputs.new(socket_type, name, use_multi_input=multi)
        dedupe_inputs(node)


def _wrapper_type(link) -> str | None:
    """The wrapper node a link of a bare geometry or material into a model output needs."""
    if (link.from_node.bl_idname in {'SourceIOPropGeometryNode', 'SourceIOMergeGeometryNode'}
            and link.from_socket.name == 'Geometry'
            and link.to_node.bl_idname == 'SourceIOPropModelNode'
            and link.to_socket.name in {'Models', 'Bodygroups'}):
        return 'SourceIOModelEntryNode' if link.to_socket.name == 'Models' else 'SourceIOPropBodygroupNode'
    if (link.from_socket.bl_idname == 'SourceIOMaterialSocket'
            and link.to_node.bl_idname == 'SourceIOPropModelNode'
            and link.to_socket.name == 'Skin families'):
        return 'SourceIOPropSkinFamilyNode'
    return None


def _vtf_parameter(link) -> str | None:
    """The texture parameter of the VMT input a texture link feeds."""
    return next((key for _, label, key in getattr(link.to_node, 'texture_slots', ())
                 if label == link.to_socket.name), None)


def _mismatched(link) -> bool:
    """Sockets of different types, other than a Texture or Channel socket with a texture or channel one."""
    kinds = {link.from_socket.bl_idname, link.to_socket.bl_idname}
    return (link.from_node.type != 'REROUTE' and link.to_node.type != 'REROUTE' and len(kinds) > 1
            and not (ANY_KIND_SOCKET in kinds and kinds <= {ANY_KIND_SOCKET, *SOCKET_KINDS}))


def _classify_links(tree):
    """Split the links into (invalid ones, links to wrap as (link, wrapper type, spec, rank), texture links to route
    through a VTF Output as (link, parameter))."""
    seen = set()
    invalid, wrappers, vtf_links = [], [], []
    for link in tree.links:
        endpoints = (link.from_socket, link.to_socket)
        if endpoints in seen:
            invalid.append(link)
            continue
        seen.add(endpoints)
        wrapper_type = _wrapper_type(link)
        spec = _WRAPPERS.get(wrapper_type)
        if spec is None and (routes := getattr(link.to_node, 'sourceio_link_wrappers', None)):
            target_name = link.to_socket.name
            if route := routes.get((link.from_socket.bl_idname, target_name)):
                wrapper_type, input_name, output_name = route
                spec = _Wrapper(input_name, output_name, target_name)
        if spec is not None:
            rank = sum(other.multi_input_sort_id > link.multi_input_sort_id for other in link.to_socket.links)
            wrappers.append((link, wrapper_type, spec, rank))
        elif (link.from_socket.bl_idname == 'SourceIOTextureSocket'
              and link.to_socket.bl_idname == 'SourceIOTextureVtfSocket'):
            parameter = _vtf_parameter(link)
            if parameter is None:
                invalid.append(link)
            else:
                vtf_links.append((link, parameter))
        elif _mismatched(link):
            invalid.append(link)
    return invalid, wrappers, vtf_links


def _unique_name(tree, node_type, wrapper, name_property, base) -> str:
    used = {getattr(node, name_property) for node in tree.nodes
            if node.bl_idname == node_type and node != wrapper}
    name, suffix = base, 1
    while name in used:
        name = f'{base}.{suffix:03d}'
        suffix += 1
    return name


def _restore_rank(target, new_link, rank) -> None:
    """Put the new link at the dropped link's position on the multi-input socket."""
    ordered = sorted(target.links, key=lambda item: item.multi_input_sort_id, reverse=True)
    rank = min(rank, len(ordered) - 1)
    index = ordered.index(new_link)
    while index != rank:
        next_index = index + (1 if index < rank else -1)
        new_link.swap_multi_input_sort_id(ordered[next_index])
        ordered[index], ordered[next_index] = ordered[next_index], ordered[index]
        index = next_index


def _wrap_link(tree, link, node_type, spec, rank) -> None:
    """Replace a bare link into a model output by a wrapper node (model entry, bodygroup, skin family)."""
    source, output = link.from_node, link.to_node
    source_socket = link.from_socket
    tree.links.remove(link)
    wrapper = tree.nodes.new(node_type)
    wrapper.location = (source.location_absolute + output.location_absolute) * 0.5
    if spec.name_property is not None:
        selected = None
        if source.bl_idname == 'SourceIOPropGeometryNode':
            selected = source.obj if source.source_type == 'OBJECT' else source.collection
        base = source.basename.strip() or (selected.name if selected else source.name)
        setattr(wrapper, spec.name_property, _unique_name(tree, node_type, wrapper, spec.name_property, base))
    tree.links.new(source_socket, wrapper.inputs[spec.input_name])
    target = output.inputs[spec.target_name]
    _restore_rank(target, tree.links.new(wrapper.outputs[spec.output_name], target), rank)


def _vtf_output_name(material, parameter) -> str:
    base = material.vmt_path.strip().replace('\\', '/')
    if base.lower().startswith('materials/'):
        base = base[len('materials/'):]
    if base.lower().endswith('.vmt'):
        base = base[:-4]
    suffix = 'albedo' if parameter == '$basetexture' else parameter[1:]
    return f'{base or "models/props/material"}_{suffix}.vtf'


def _route_through_vtf_output(tree, link, parameter) -> None:
    """Replace a texture link into a VMT texture input by a VTF Output node."""
    source_socket, target_socket = link.from_socket, link.to_socket
    source, material = link.from_node, link.to_node
    tree.links.remove(link)
    vtf = tree.nodes.new('SourceIOVTFOutputNode')
    vtf.location = (source.location_absolute + material.location_absolute) * 0.5
    vtf.vtf_name = _vtf_output_name(material, parameter)
    vtf.is_normal = parameter in {'$bumpmap', '$normalmap'}
    tree.links.new(source_socket, vtf.inputs['Texture'])
    tree.links.new(vtf.outputs['VTF'], target_socket)


def fix_links(tree) -> None:
    """Remove duplicate and mismatched links, wrap bare geometry/material links into model outputs and route bare
    texture links through VTF Output nodes."""
    invalid, wrappers, vtf_links = _classify_links(tree)
    for link in invalid:
        tree.links.remove(link)
    for link, node_type, spec, rank in wrappers:
        _wrap_link(tree, link, node_type, spec, rank)
    for node in tree.nodes:
        if isinstance(node, VMT_NODE_TYPES):
            node.autofill_vmt_path()
    for link, parameter in vtf_links:
        _route_through_vtf_output(tree, link, parameter)
    mark_kind_links(tree)


def mark_kind_links(tree) -> None:
    """Show red the links bringing a texture into a channel-only input or a channel into a texture-only one: a
    Texture or Channel output (or a reroute) changes kind with what's linked upstream, so these can't be removed
    when made. Exporting reports them (GraphResolver)."""
    for link in tree.links:
        required = SOCKET_KINDS.get(link.to_socket.bl_idname)
        if required is not None and link.from_socket.bl_idname not in SOCKET_KINDS:
            kind = socket_kind(link.from_socket)
            link.is_valid = kind is None or kind == required
