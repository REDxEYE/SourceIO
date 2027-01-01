"""Deform-only copies of control rigs (Auto-Rig Pro, Rigify, ...) to export instead of the rig itself."""

from collections.abc import Collection, Mapping

import bpy
from mathutils import Vector


def export_parents(bones: Mapping[str, tuple[str | None, Vector, Vector]],
                   kept: Collection[str]) -> dict[str, str | None]:
    """Parents of the ``kept`` bones among themselves. ``bones``: name -> (parent, head, tail) of the whole rig.

    Control rigs hang deform bones off control bones, often off the root one, so the real parent is, in this order:
    the parent, if kept; the kept bone that ends where the bone starts (the previous limb segment), if an ancestor
    ends there too (face bones touch without being a chain); the nearest ancestor below the root that is kept, or that
    a kept bone lies on (the deform twin of a control bone); any kept bone that ends there; the root, likewise."""
    ancestors = {}
    for name in kept:
        chain, parent = [], bones[name][0]
        while parent is not None:
            chain.append(parent)
            parent = bones[parent][0]
        ancestors[name] = chain
    parents = {name: chain[0] for name, chain in ancestors.items() if chain and chain[0] in kept}

    def lead_to(name, target):
        while name is not None:
            if name == target:
                return True
            name = parents.get(name)
        return False

    def candidates(name):
        chain = ancestors[name]
        _, head, tail = bones[name]
        near = (tail - head).length * 1e-3

        def best_first(names):
            # Several bones may match: rather one the rig already puts above this bone, then the longest.
            return sorted(names, key=lambda item: (item not in chain, -(bones[item][2] - bones[item][1]).length, item))

        touching = best_first(item for item in kept if (bones[item][2] - head).length <= near)
        if any((bones[item][2] - head).length <= near for item in chain):
            yield from touching
        for ancestor in chain:
            if ancestor == chain[-1]:
                yield from touching
            if ancestor in kept:
                yield ancestor
            _, start, end = bones[ancestor]
            limit = (end - start).length * 1e-3
            yield from best_first(
                item for item in kept
                if max((bones[item][1] - start).length, (bones[item][2] - end).length) <= limit
                or max((bones[item][1] - end).length, (bones[item][2] - start).length) <= limit)

    for name in sorted(kept, key=lambda item: (len(ancestors[item]), item)):
        if name not in parents:
            parents[name] = next((item for item in candidates(name) if not lead_to(item, name)), None)
    return parents


def driver_bones(objects, rig) -> set[str]:
    """Bones of ``rig`` that unmuted shape-key drivers of ``objects`` read, with the parent of each bone read
    in local space, which the driver measures against."""
    found = set()
    for obj in objects:
        keys = obj.data.shape_keys if obj.type == 'MESH' else None
        if keys is None or keys.animation_data is None:
            continue
        for curve in keys.animation_data.drivers:
            if curve.mute:
                continue
            for variable in curve.driver.variables:
                for target in variable.targets:
                    bone = rig.data.bones.get(target.bone_target) if target.id == rig else None
                    if bone is None:
                        continue
                    found.add(bone.name)
                    if variable.type == 'TRANSFORMS' and target.transform_space == 'LOCAL_SPACE' and bone.parent:
                        found.add(bone.parent.name)
    return found


def create_export_skeleton(rig, keep_bones: Collection[str] = (), *, follow_control_rig=False):
    """New armature object with the deform bones of ``rig`` and ``keep_bones``, in a plain hierarchy.

    Names and rest pose are those of the rig. Pose constraints are optional; the rig is not changed."""
    kept = {bone.name for bone in rig.data.bones if bone.use_deform}
    kept.update(name for name in keep_bones if name in rig.data.bones)
    parents = export_parents(
        {bone.name: (bone.parent.name if bone.parent else None, bone.head_local, bone.tail_local)
         for bone in rig.data.bones}, kept)
    data = bpy.data.armatures.new(f'{rig.name}_export')
    skeleton = bpy.data.objects.new(data.name, data)
    bpy.context.scene.collection.objects.link(skeleton)
    skeleton.parent = rig
    if bpy.context.object is not None and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    objects = bpy.context.view_layer.objects
    active = objects.active
    objects.active = skeleton
    try:
        bpy.ops.object.mode_set(mode='EDIT')
        for name in parents:
            source = rig.data.bones[name]
            bone = data.edit_bones.new(name)
            bone.tail = (0, source.length, 0)
            bone.matrix = source.matrix_local
        for name, parent in parents.items():
            if parent is not None:
                data.edit_bones[name].parent = data.edit_bones[parent]
        bpy.ops.object.mode_set(mode='OBJECT')
    finally:
        objects.active = active
    if follow_control_rig:
        for bone in skeleton.pose.bones:
            constraint = bone.constraints.new('COPY_TRANSFORMS')
            constraint.target, constraint.subtarget = rig, bone.name
    return skeleton
