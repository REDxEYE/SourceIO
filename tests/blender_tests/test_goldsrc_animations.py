import struct
import unittest

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

from SourceIO.blender_bindings.models.goldsrc_animations import import_goldsrc_animations
from SourceIO.library.models.mdl.v10.mdl_file import Channels
from SourceIO.library.utils import MemoryBuffer


def local_matrix(position, euler):
    return Matrix.Translation(Vector(position)) @ Euler(euler).to_matrix().to_4x4()


class GoldSrcAnimationTests(unittest.TestCase):
    def test_pose_matches_the_stored_parent_space_transforms(self):
        rest = [local_matrix((1, 2, 3), (0.3, -0.4, 1.2)), local_matrix((0, 4, 0), (1.0, 0.2, -0.7))]
        data = bpy.data.armatures.new('goldsrc')
        armature = bpy.data.objects.new('goldsrc', data)
        bpy.context.scene.collection.objects.link(armature)
        bpy.context.view_layer.objects.active = armature
        bpy.ops.object.mode_set(mode='EDIT')
        for name, matrix in (('root', rest[0]), ('child', rest[0] @ rest[1])):
            bone = data.edit_bones.new(name)
            bone.tail = (0, 1, 0)
            bone.matrix = matrix
        data.edit_bones['child'].parent = data.edit_bones['root']
        bpy.ops.object.mode_set(mode='OBJECT')

        positions = np.array([[(1, 2, 3), (5, 2, 3)], [(0, 4, 0), (0, 4, 1)]], np.float32)
        # The child goes past 180 degrees between the frames.
        eulers = np.array([[(0.3, -0.4, 1.2), (0, 0, 2)], [(3.0, 0, 0), (3.3, 0, 0)]], np.float32)
        still = positions[:, :1], eulers[:, :1]
        import_goldsrc_animations(armature, 'model', ['root', 'child'],
                                  [('move', positions, eulers), ('still', *still)])

        scene = bpy.context.scene
        for frame in range(2):
            scene.frame_set(frame)
            root = local_matrix(positions[0, frame], eulers[0, frame])
            child = root @ local_matrix(positions[1, frame], eulers[1, frame])
            for name, expected in (('root', root), ('child', child)):
                np.testing.assert_allclose(armature.pose.bones[name].matrix, expected, atol=1e-4)
        scene.frame_set(0, subframe=0.5)
        middle = armature.pose.bones['root'].matrix.inverted() @ armature.pose.bones['child'].matrix
        np.testing.assert_allclose(middle.to_3x3(), Euler((3.15, 0, 0)).to_matrix(), atol=1e-3)

    def test_v10_channel_runs_can_be_longer_than_127_frames(self):
        # One stored value held for 200 frames, then two more values.
        data = struct.pack('<H2Bh2B2h', 2, 1, 200, 7, 2, 2, 8, 9)
        values = Channels.read_channel(MemoryBuffer(data), 202, 0)
        self.assertEqual(values.tolist(), [7] * 200 + [8, 9])


if __name__ == '__main__':
    unittest.main()
