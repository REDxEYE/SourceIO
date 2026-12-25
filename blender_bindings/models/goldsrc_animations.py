from typing import Iterable

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from SourceIO.blender_bindings.utils.bpy_utils import ActionCurveFactory

# (name, parent-space positions in Blender units, XYZ euler angles), arrays are (bones, frames, 3)
SequenceData = tuple[str, npt.NDArray[np.float32], npt.NDArray[np.float32]]


def euler_to_quat(euler: npt.NDArray) -> npt.NDArray:
    """Convert (..., 3) XYZ euler angles to (..., 4) WXYZ quaternions."""
    sx, sy, sz = np.moveaxis(np.sin(euler * 0.5), -1, 0)
    cx, cy, cz = np.moveaxis(np.cos(euler * 0.5), -1, 0)
    return np.stack((
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    ), axis=-1)


def _to_rest_space(rest: Matrix, positions: npt.NDArray, eulers: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """Blender poses bones relative to the rest pose, GoldSrc stores parent-space transforms."""
    locations = (positions - np.array(rest.translation)) @ np.array(rest.to_3x3())

    w, x, y, z = rest.to_quaternion().conjugated()
    rest_inverse = np.array(((w, -x, -y, -z), (x, w, -z, y), (y, z, w, -x), (z, -y, x, w)))
    rotations = euler_to_quat(eulers) @ rest_inverse.T
    # q and -q are the same rotation, keep neighbours on the same side so interpolation takes the short way.
    flips = np.sum(rotations[1:] * rotations[:-1], axis=-1) < 0
    rotations[1:][np.cumsum(flips) % 2 == 1] *= -1
    return locations, rotations


def import_goldsrc_animations(armature: bpy.types.Object, model_name: str, bone_names: list[str],
                              sequences: Iterable[SequenceData]):
    rest_matrices = []
    for name in bone_names:
        bone = armature.data.bones[name]
        parent_inverse = bone.parent.matrix_local.inverted() if bone.parent else Matrix.Identity(4)
        rest_matrices.append(parent_inverse @ bone.matrix_local)

    factory = None
    for sequence_name, positions, eulers in sequences:
        if factory is None:
            factory = ActionCurveFactory(model_name, armature)
        factory.new_action(sequence_name)
        frame_count = positions.shape[1]
        keys = np.empty((frame_count, 2), np.float32)
        keys[:, 0] = np.arange(frame_count)
        linear = np.ones(frame_count, np.int32)

        for bone_id, bone_name in enumerate(bone_names):
            group = factory.new_group(bone_name)
            locations, rotations = _to_rest_space(rest_matrices[bone_id], positions[bone_id], eulers[bone_id])
            for channel, values in (('location', locations), ('rotation_quaternion', rotations)):
                for index in range(values.shape[1]):
                    curve = factory.new_fcurve(f'pose.bones["{bone_name}"].{channel}', index, group)
                    keys[:, 1] = values[:, index]
                    curve.keyframe_points.add(frame_count)
                    curve.keyframe_points.foreach_set('co', keys.ravel())
                    curve.keyframe_points.foreach_set('interpolation', linear)
                    curve.update()

    # Sequence 0 is what the engine plays by default. Without slots (before 4.4) no action gets assigned.
    action = armature.animation_data and armature.animation_data.action
    if action and getattr(action, 'slots', None):
        armature.animation_data.action_slot = action.slots[0]
