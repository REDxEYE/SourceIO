"""Building and migrating SFM IK rig nodes in an export graph: limb chain nodes, bone detection, pole target empties,
heel attachments and the migration of rig nodes saved by older versions."""

import bpy
from mathutils import Matrix, Vector

from SourceIO.blender_bindings.source1.model_export.sfm_rig import (
    BONE_FIELDS, LIMB_FIELDS, SIDES, IKChainRecipe, biped_limbs, default_pole_positions, detect_biped)
from SourceIO.blender_bindings.ui.export_nodes.nodes.prop_nodes import SourceIOPropAttachmentNode
from SourceIO.blender_bindings.ui.export_nodes.nodes.sfm_rig_nodes import (
    RIG_INPUTS, SourceIOSfmFingerNode, SourceIOSfmIkChainNode, SourceIOSfmIkRigNode)
from SourceIO.blender_bindings.utils.bpy_utils import is_blender_5
from .model import model_outputs
from .resolver import upstream_nodes
from .scene_objects import attach_to_bone, spawn_attachment_empty

# Side fields the rig node had before its limbs became IK chain nodes.
LEGACY_LIMB_FIELDS = tuple(f"{name}_{side.lower()}" for side, _ in SIDES for name in LIMB_FIELDS)
LEGACY_POLE_FIELDS = {
    ("ARM", "R"): "elbow_pole_r", ("LEG", "R"): "knee_pole_r",
    ("ARM", "L"): "elbow_pole_l", ("LEG", "L"): "knee_pole_l"}

# Name of the control a limb's pole target marks, by limb kind.
_POLE_CONTROLS = {"ARM": "rig_elbow_{}", "LEG": "rig_knee_{}", "CHAIN": "rig_{}_pole"}


def chain_nodes(node):
    """IK chain nodes feeding a rig node."""
    return [chain for chain in upstream_nodes(node) if isinstance(chain, SourceIOSfmIkChainNode)]


def _bone_parents(armature):
    return {bone.name: bone.parent.name if bone.parent else None for bone in armature.data.bones}


def add_limb_chains(tree, node, limbs, poles=None):
    """Add an IK chain node per ``biped_limbs`` row to a rig node, unless a chain on the same bones is connected
    already. Returns the new nodes.
    """
    covered = {(chain.start_bone.strip(), chain.end_bone.strip()) for chain in chain_nodes(node)}
    created = []
    for kind, name, start, end, collar, toe in limbs:
        if (start, end) in covered:
            continue
        chain = tree.nodes.new('SourceIOSfmIkChainNode')
        chain.label = f"{dict(SIDES).get(name, name)} {kind.lower()}"
        chain.kind, chain.chain_name = kind, name
        chain.start_bone, chain.end_bone = start, end
        chain.collar_bone, chain.toe_bone = collar, toe
        chain.pole_target = (poles or {}).get((kind, name))
        chain.location = (node.location.x - 300, node.location.y - 260 * len(covered))
        tree.links.new(chain.outputs['IK chain'], node.inputs['IK chains'])
        covered.add((start, end))
        created.append(chain)
    return created


def _move_fingers_to_constraints(tree, finger):
    """Re-create a finger node's output as a Constraint socket, keeping its links (a Fingers input becomes
    Constraints)."""
    # Socket changes update the tree again, which may remove the Fingers input, so keep names rather than sockets.
    targets = [(link.to_node, link.to_socket.name) for link in finger.outputs[0].links]
    finger.outputs.remove(finger.outputs[0])
    output = finger.outputs.new("SourceIOSfmConstraintSocket", "Constraint")
    for target, name in targets:
        name = "Constraints" if name == "Fingers" else name
        if name in target.inputs:
            tree.links.new(output, target.inputs[name])


def _merge_fingers_input(tree, node):
    for socket in [socket for socket in node.inputs if socket.name == "Fingers"]:
        for link in socket.links:
            tree.links.new(link.from_socket, node.inputs["Constraints"])
        node.inputs.remove(socket)


def _add_missing_inputs(node):
    present = {socket.name for socket in node.inputs}
    for socket_type, name in RIG_INPUTS:
        if name not in present:
            node.inputs.new(socket_type, name, use_multi_input=True)


def _legacy_limbs_to_chains(tree, node):
    """Turn the arm and leg fields of a rig node saved before IK chain nodes into chain nodes named R and L, which
    keeps their control names. Blender 5 keeps the values of properties a class no longer defines apart, where they
    can be found; 4.5 graphs are left to the user.
    """
    if not is_blender_5():
        return
    stored = node.bl_system_properties_get()
    if stored is None:
        return
    legacy = LEGACY_LIMB_FIELDS + tuple(LEGACY_POLE_FIELDS.values())
    found = {name: stored[name] for name in legacy if name in stored}
    for name in found:
        del stored[name]
    if found:
        limbs = biped_limbs({name: value for name, value in found.items() if isinstance(value, str)})
        add_limb_chains(tree, node, limbs, {key: found.get(name) for key, name in LEGACY_POLE_FIELDS.items()})


def migrate_rig_nodes(tree):
    """Bring rig nodes saved by older versions up to date: add the part inputs they lack, move fingers from the
    Fingers input they briefly had to Constraints, and, on Blender 5, turn the arm and leg fields they used to have
    into IK chain nodes.
    """
    for node in tree.nodes:
        if (isinstance(node, SourceIOSfmFingerNode) and node.outputs
                and node.outputs[0].bl_idname != "SourceIOSfmConstraintSocket"):
            _move_fingers_to_constraints(tree, node)
    for node in tree.nodes:
        # Adding sockets in init updates the tree before init is done; the output comes last, so a node without it
        # is still being created.
        if not isinstance(node, SourceIOSfmIkRigNode) or not node.outputs:
            continue
        _merge_fingers_input(tree, node)
        _add_missing_inputs(node)
        _legacy_limbs_to_chains(tree, node)


def detect_rig_bones(tree, node, armature):
    """Fill pelvis, chest and head of a rig node and add an IK chain node for every detected arm and leg that has
    none. Returns the new chain nodes, the number of limbs found and the names of what was not found.
    """
    node.armature = armature
    found = detect_biped(_bone_parents(armature))
    for name in BONE_FIELDS:
        if found[name]:  # keep hand-picked bones detection cannot find
            setattr(node, name, found[name])
    limbs = biped_limbs(found)
    created = add_limb_chains(tree, node, limbs)
    missing = [name for name in BONE_FIELDS if not getattr(node, name)]
    sides = {(kind, name) for kind, name, *_ in limbs}
    missing += [f"{word.lower()} {kind.lower()}"
                for kind in ("ARM", "LEG") for side, word in SIDES if (kind, side) not in sides]
    return created, len(limbs), missing


def _limb_recipe(bones, chain):
    """The recipe of an IK chain node, or a ValueError saying why it does not fit the armature's bones."""
    is_leg = chain.kind == "LEG"
    start, end = chain.start_bone.strip(), chain.end_bone.strip()
    toe = chain.toe_bone.strip() if is_leg else ""
    if not start or not end:
        raise ValueError("needs a start and an end bone")
    missing = [name for name in (start, end, toe) if name and name not in bones]
    if missing:
        raise ValueError("not in the armature: " + ", ".join(missing))
    middle = bones[end].parent
    if middle is None or middle.parent != bones[start]:
        raise ValueError(f"{end!r} must be the grandchild of {start!r}")
    return IKChainRecipe(chain.chain_name.strip(), start, end, chain.kind, toe=toe,
                         heel_attachment=chain.heel_attachment.strip() if is_leg else "")


def _rig_limbs(node, armature):
    """IK limbs of the chain nodes of a rig node that fit the armature.

    Returns ``(chain node, chain recipe)`` rows and a ``(kind, "limb: reason")`` row for every limb that was skipped.
    """
    bones = armature.data.bones
    limbs, skipped = [], []
    for chain in chain_nodes(node):
        try:
            limbs.append((chain, _limb_recipe(bones, chain)))
        except ValueError as exc:
            skipped.append((chain.kind, f"{chain.label or chain.name}: {exc}"))
    return limbs, skipped


def _spawn_pole_empty(armature, middle, recipe, position, distance, collections):
    """An empty named after the pole control, parented to the middle bone so the marker follows the pose."""
    handle = _POLE_CONTROLS[recipe.kind].format(recipe.name)
    empty = bpy.data.objects.new(f"{armature.name}_{handle}", None)
    empty.empty_display_type = 'ARROWS'
    empty.empty_display_size = 0.1 * distance
    for collection in collections:
        collection.objects.link(empty)
    attach_to_bone(empty, armature, middle.name, Matrix.Translation(position))
    return empty


def create_pole_targets(node, armature, scene):
    """Give every IK limb without a pole target an empty where the script would put the pole control. Returns the
    number created, the number that already had one and the skipped limbs.
    """
    limbs, skipped = _rig_limbs(node, armature)
    skipped = [text for _, text in skipped]
    bones = armature.data.bones
    parents = _bone_parents(armature)
    positions = {bone.name: tuple(armature.matrix_world @ bone.head_local) for bone in bones}
    defaults = default_pole_positions([recipe for _, recipe in limbs], parents, positions)
    collections = armature.users_collection or (scene.collection,)
    made = existing = 0
    for (chain, recipe), position in zip(limbs, defaults):
        if chain.pole_target is not None:
            existing += 1
            continue
        middle = armature.pose.bones[parents[recipe.end]]
        distance = (Vector(position) - Vector(positions[middle.name])).length
        chain.pole_target = _spawn_pole_empty(armature, middle, recipe, position, distance, collections)
        made += 1
    return made, existing, skipped


def _add_heel_attachment(tree, output, socket, armature, recipe, name, scene, count):
    """An Attachment node under the leg's ankle, at the height of its toe bone, linked to the output's Attachments
    socket with an empty on the foot bone to move it with."""
    foot, toe = armature.data.bones[recipe.end], armature.data.bones[recipe.toe]
    heel = foot.head_local.copy()
    heel.z = min(toe.head_local.z, toe.tail_local.z)
    attachment = tree.nodes.new('SourceIOPropAttachmentNode')
    attachment.attachment_name = name
    attachment.armature = armature
    attachment.bone = foot.name
    attachment.position = foot.matrix_local.inverted() @ heel
    attachment.location = (output.location.x - 260, output.location.y - 420 - 180 * count)
    tree.links.new(attachment.outputs['Attachment'], socket)
    spawn_attachment_empty(tree, attachment, scene)


def create_heel_attachments(tree, node, armature, scene):
    """Add the missing heel Attachment nodes of every leg with a toe bone to the model outputs of the rig, each with
    an empty on the foot bone to move it with. Returns the number created, the number that already existed and the
    skipped legs.
    """
    limbs, skipped = _rig_limbs(node, armature)
    skipped = [text for kind, text in skipped if kind == "LEG"]
    legs = [recipe for _, recipe in limbs if recipe.kind == "LEG"]
    made = existing = 0
    for output in model_outputs(tree, node):
        socket = output.inputs['Attachments']
        names = {link.from_node.attachment_name.strip() for link in socket.links
                 if isinstance(link.from_node, SourceIOPropAttachmentNode)}
        for recipe in legs:
            name = recipe.heel_attachment or f"pvt_heel_{recipe.name}"
            if not recipe.toe:
                skipped.append(f"leg {recipe.name}: needs a toe bone")
            elif name in names:
                existing += 1
            else:
                _add_heel_attachment(tree, output, socket, armature, recipe, name, scene, len(names))
                names.add(name)
                made += 1
    return made, existing, skipped
