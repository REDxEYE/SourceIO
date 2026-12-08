"""Build an editable Source 1 export graph from a completed MDL import."""

from collections import defaultdict, deque
from math import acos, atan, degrees, isfinite
from pathlib import PurePosixPath
import re

import bpy
from mathutils import Matrix, Vector

from SourceIO.blender_bindings.source1.export_graph.rebuild.flex import add_flex_rules
from SourceIO.blender_bindings.source1.export_graph.rebuild.materials import add_materials
from SourceIO.blender_bindings.source1.model_export.procedural_rebuild import rebuild_procedural
from SourceIO.blender_bindings.ui.export_nodes.model_tree_nodes import paused_updates
from SourceIO.blender_bindings.source1.export_graph.procedural_graph import (
    add_constraint_nodes, add_helper_nodes, add_jiggle_nodes, armature_rest_bones)
from SourceIO.library.models.mdl.structs.header import StudioHDRFlags
from SourceIO.library.models.mdl.v44.mdl_file import MdlV44


def _model_path(mdl, path):
    for name in (mdl.header.name, str(path)):
        parts = PurePosixPath(name.replace('\\', '/')).parts
        for index, part in enumerate(parts):
            if (part.casefold() == 'models' and index + 1 < len(parts)
                    and all(p != '..' and not re.search(r'[:"\x00-\x1f]', p) for p in parts[index + 1:])):
                return str(PurePosixPath('models', *parts[index + 1:]).with_suffix('.mdl'))
    stem = re.sub(r'[^A-Za-z0-9_.-]', '_', PurePosixPath(str(path)).stem).strip('.') or 'model'
    header = PurePosixPath(mdl.header.name.replace('\\', '/'))
    if not header.is_absolute() and len(header.parts) > 1 and all(
            p != '..' and not re.search(r'[:"\x00-\x1f]', p) for p in header.parts):
        return str((PurePosixPath('models') / header).with_suffix('.mdl'))
    return f'models/{stem}.mdl'


def _arrange(tree, output, blocks=()):
    upstream = defaultdict(list)
    outgoing = dict.fromkeys(tree.nodes, 0)
    for link in tree.links:
        upstream[link.to_node].append(link.from_node)
        outgoing[link.from_node] += 1
    pending = deque(node for node, count in outgoing.items() if not count)
    depth = defaultdict(int)
    while pending:
        node = pending.popleft()
        for source in upstream[node]:
            depth[source] = max(depth[source], depth[node] + 1)
            outgoing[source] -= 1
            if not outgoing[source]:
                pending.append(source)

    nodes = [node for node in tree.nodes if node != output]
    for node in nodes:
        node.select = False
    y, start = 0, 0
    # Blocks list the end of each creation phase, including the output node.
    for label, end in blocks or ((None, len(nodes) + 1),):
        members = nodes[start:end - 1]
        start = end - 1
        if not members:
            continue
        frame = None
        if label:
            frame = tree.nodes.new('NodeFrame')
            frame.label = label
            frame.label_size = 28
            frame.location = (-160, y)
            frame.select = False
        rows = defaultdict(int)
        for node in members:
            column = max(1, depth[node])
            node.parent = frame
            node.location = (-320 * column, -rows[column])
            rows[column] += max(330, 140 + 24 * (len(node.inputs) + len(node.outputs)
                                                 + len(getattr(node, 'shapes', ()))))
        y -= max(rows.values()) + 110
    output.location = (0, 0)
    tree.nodes.active = output
    output.select = True


def _geometry(tree, obj, index):
    geometry = tree.nodes.new('SourceIOPropGeometryNode')
    geometry.obj = obj
    geometry.label = obj.name
    name = PurePosixPath(obj.name.replace('\\', '/')).name
    stem = re.sub(r'\.(smd|dmx)(\.\d+)?$', '', name, flags=re.IGNORECASE)
    geometry.basename = f'{index:03d}_{re.sub(r"[^A-Za-z0-9_.-]", "_", stem)}'
    return geometry


def _add_eyeballs(tree, entry, mdl, model, armature, scale, warnings):
    # StudioRender binds each eye through a tagged mesh, not the unused eyeball texture field.
    material_ids = {mesh.material_param: mesh.material_index for mesh in model.meshes if mesh.material_type == 1}
    for index, eye in enumerate(model.eyeballs):
        name = eye.name or f'eye_{index}'
        material_id = material_ids.get(index, -1)
        if not (0 <= eye.bone_index < len(mdl.bones) and 0 <= material_id < len(mdl.materials)
                and eye.radius > 0 and eye.iris_scale > 0):
            warnings.append(f'Eyeball {name!r}: invalid compiled bone, mesh material, or dimensions')
            continue
        bone = armature.data.bones[eye.bone_index]
        material = mdl.materials[material_id].bpy_material
        if material is None:
            warnings.append(f'Eyeball {name!r}: no imported material')
            continue
        node = tree.nodes.new('SourceIOEyeballNode')
        node.eyeball_name = name
        node.bone = bone.name
        node.armature = armature
        node.material = material
        node.position = armature.matrix_world @ bone.matrix_local @ (Vector(eye.org) * scale)
        node.diameter = 2 * eye.radius * scale
        node.z_angle = degrees(atan(eye.z_offset))
        node.iris_size = 1 / (eye.iris_scale * eye.radius * 2)
        tree.links.new(node.outputs[0], entry.inputs['Eyeballs'])


def _add_attachments(tree, output, mdl, armature, scale, warnings):
    taken = set()
    for attachment in reversed(mdl.attachments):
        if attachment.name in taken or not (0 <= attachment.parent_bone < len(armature.data.bones)):
            warnings.append(f'Attachment {attachment.name!r}: duplicate name or invalid bone')
            continue
        taken.add(attachment.name)
        node = tree.nodes.new('SourceIOPropAttachmentNode')
        node.attachment_name = attachment.name
        node.armature = armature
        node.bone = armature.data.bones[attachment.parent_bone].name
        matrix = attachment.matrix
        local = Matrix((matrix[:4], matrix[4:8], matrix[8:12], (0, 0, 0, 1)))
        local.translation *= scale
        angles = local.to_euler('XYZ')
        node.position = local.translation
        node.rotation = angles.y, angles.z, angles.x
        if attachment.flags:
            warnings.append(f'Attachment {attachment.name!r}: compiled attachment flags were not restored')
        tree.links.new(node.outputs[0], output.inputs['Attachments'])


def _add_output(tree, mdl, armature, path, scale):
    """The model output node with the compiled header's settings."""
    output = tree.nodes.new('SourceIOPropModelNode')
    output.model_path = path
    output.model_scale = 1 / scale
    output.compiler_backend = 'BUILTIN'
    flags = mdl.header.flags
    output.static_prop = bool(flags & StudioHDRFlags.STATIC_PROP)
    output.mostlyopaque = bool(flags & StudioHDRFlags.TRANSLUCENT_TWOPASS)
    output.ambientboost = bool(flags & StudioHDRFlags.AMBIENT_BOOST)
    if mdl.flex_controllers:
        eye_range = next((control.max for control in mdl.flex_controllers if control.name == 'eyes_updown'), 0)
        if 1 <= eye_range <= 180:
            output.eye_range = eye_range
    if armature is not None:
        if any(mdl.header.eye_position):
            output.use_eye_position = True
            output.eye_position = Vector(mdl.header.eye_position) * scale
        deflection = getattr(mdl.header, 'max_eye_deflection', 1.0)
        if -1 <= deflection <= 1 and deflection != 1.0:
            output.use_max_eye_deflection = True
            output.max_eye_deflection = degrees(acos(deflection))
    return output


def _model_entry_names(groups, body_parts, warnings):
    """Names of the single-mesh groups that become Model entries: the leading ones, plus later ones with eyeballs."""
    model_entries = set()
    seen_bodygroup = False
    for name, choices in groups.items():
        part = body_parts.get(name)
        if len(choices) == 1 and choices[0] is not None:
            has_eyes = part is not None and bool(part.models[0].eyeballs)
            if not seen_bodygroup or has_eyes:
                if seen_bodygroup:
                    warnings.append(f'Model entry {name!r}: moved before bodygroups to retain eyeballs')
                model_entries.add(name)
                continue
        seen_bodygroup = True
    return model_entries


def _add_model_entry(tree, output, entry_geometry, name, mdl, body_parts, armature, scale, warnings):
    entry = tree.nodes.new('SourceIOModelEntryNode')
    entry.entry_name = name
    tree.links.new(entry_geometry.outputs[0], entry.inputs['Geometry'])
    tree.links.new(entry.outputs[0], output.inputs['Models'])
    if armature and name in body_parts:
        _add_eyeballs(tree, entry, mdl, body_parts[name].models[0], armature, scale, warnings)


def _add_bodygroup(tree, output, name, choices, geometry, body_parts, warnings):
    group = tree.nodes.new('SourceIOPropBodygroupNode')
    group.bodygroup_name = name
    tree.links.new(group.outputs[0], output.inputs['Bodygroups'])
    if name in body_parts and any(model.eyeballs for model in body_parts[name].models):
        warnings.append(f'Bodygroup {name!r}: eyeballs on selectable meshes cannot be exported')
    for obj in reversed(choices):
        node = tree.nodes.new('SourceIOPropBlankNode') if obj is None else geometry[obj]
        tree.links.new(node.outputs[0], group.inputs['Choices'])


def _add_models(tree, output, container, mdl, scale, warnings):
    """Geometry nodes with the Model entries and bodygroups that use them."""
    geometry = {obj: _geometry(tree, obj, index) for index, obj in enumerate(container.objects, 1)}
    body_parts = {part.name: part for part in mdl.body_parts}
    groups = container.bodygroups or {obj.name: [obj] for obj in container.objects}
    model_entries = _model_entry_names(groups, body_parts, warnings)
    for name, choices in reversed(tuple(groups.items())):
        if name in model_entries:
            _add_model_entry(tree, output, geometry[choices[0]], name, mdl, body_parts, container.armature, scale,
                             warnings)
        elif choices:
            _add_bodygroup(tree, output, name, choices, geometry, body_parts, warnings)


def _add_flex_group(tree, output, mdl, objects, warnings):
    """The flex rule group of the compiled flex rules, arranged and linked to the output (None without rules)."""
    flex_group = add_flex_rules(tree, mdl, objects, warnings)
    if flex_group is not None:
        inner = flex_group.node_tree
        with paused_updates(inner):
            _arrange(inner, next(node for node in inner.nodes if node.type == 'GROUP_OUTPUT'))
        tree.links.new(flex_group.outputs['Flex Rules'], output.inputs['Flex Rules'])
    return flex_group


def _add_rig(tree, output, mdl, armature, scale, warnings):
    """Attachments and the procedural bones rebuilt from the compiled bones; returns the arrange blocks."""
    blocks = []
    _add_attachments(tree, output, mdl, armature, scale, warnings)
    blocks.append(('Attachments', len(tree.nodes)))
    helpers, jiggles, axes, aims = rebuild_procedural(
        mdl.bones, armature_rest_bones(armature), 1 / scale, {}, warnings, mdl.attachments)
    add_helper_nodes(output, armature, helpers)
    add_jiggle_nodes(output, armature, jiggles)
    add_constraint_nodes(output, axes, aims)
    blocks.append(('Procedural Bones', len(tree.nodes)))
    return blocks


def rebuild_mdl_graph(container, path, scale, content_manager=None):
    """Return the new graph and reconstruction warnings; leave imported objects untouched on failure."""
    mdl = getattr(container, 'mdl', None)
    if not isinstance(mdl, MdlV44):
        raise ValueError('export graph reconstruction requires a modern Source 1 MDL')
    if not container.objects:
        raise ValueError('no imported geometry to rebuild')
    if not isfinite(scale) or scale <= 0:
        raise ValueError('import scale must be positive to rebuild an export graph')

    path = _model_path(mdl, path)
    tree = bpy.data.node_groups.new(f'{PurePosixPath(path).stem} Export', 'sourceio.model_definition')
    warnings = []
    flex_group = None
    try:
        with paused_updates(tree):
            armature = container.armature
            output = _add_output(tree, mdl, armature, path, scale)
            _add_models(tree, output, container, mdl, scale, warnings)
            blocks = [('Geometry, Models & Bodygroups', len(tree.nodes))]
            flex_group = _add_flex_group(tree, output, mdl, container.objects, warnings)
            if flex_group is not None:
                blocks.append(('Flex Rules', len(tree.nodes)))
            add_materials(tree, output, mdl, warnings, content_manager)
            blocks.append(('Materials, Textures & Skins', len(tree.nodes)))
            if armature is not None:
                blocks += _add_rig(tree, output, mdl, armature, scale, warnings)
            _arrange(tree, output, blocks)
            tree.use_fake_user = True
            if warnings:
                tree['rebuild_warnings'] = '\n'.join(dict.fromkeys(warnings))
    except Exception:
        inner = flex_group.node_tree if flex_group is not None else None
        bpy.data.node_groups.remove(tree)
        if inner is not None:
            bpy.data.node_groups.remove(inner)
        raise
    return tree, tuple(dict.fromkeys(warnings))
