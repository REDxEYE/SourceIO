"""Splitting geometry over studiomdl's per-model vertex limit, without Blender."""

from __future__ import annotations

import unittest
from collections import Counter

import numpy as np

from SourceIO.blender_bindings.source1.model_export.direct_build import AdvancedFlex, FlexControl
from SourceIO.blender_bindings.source1.model_export.dmx_builder import build_document
from SourceIO.blender_bindings.source1.model_export.dmx_types import FACE_DTYPE, Capture, Mesh, Shape
from SourceIO.blender_bindings.source1.model_export.model_split import (
    MODEL_VERTEX_LIMIT, compiled_vertex_count, explicit_entry, linked_shapes, moved_faces, piece_advanced,
    piece_advanced_text, piece_entry, piece_flex, split_capture)
from SourceIO.blender_bindings.source1.model_export.prop_qc import (
    FlexControllerRecipe, FlexRuleRecipe, FlexRuleSetRecipe, GeometryRecipe, ModelEntryRecipe,
    VirtualControllerRecipe)
from SourceIO.library.utils import datamodel_v2 as dm

IDENTITY = ((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))


def _frozen(array):
    array = np.ascontiguousarray(array)
    array.setflags(write=False)
    return array


def grid(rows, cols, shapes=(), materials=('skin',), material_of=None):
    """A rows x cols vertex grid in the XY plane, smooth +Z normals, weights naming each vertex's column.

    ``shapes``: (name, predicate(x, y) -> bool) pairs; the shape lifts matching vertices by 1.
    ``material_of``: face index -> material index (default: 0)."""
    y, x = np.mgrid[0:rows, 0:cols]
    positions = np.stack([x.ravel(), y.ravel(), np.zeros(rows * cols)], 1).astype(np.float32)
    quads = [(r * cols + c, r * cols + c + 1, (r + 1) * cols + c + 1, (r + 1) * cols + c)
             for r in range(rows - 1) for c in range(cols - 1)]
    triangles = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], dtype=np.int32)
    faces = np.zeros(len(triangles), dtype=FACE_DTYPE)
    faces['vertices'] = triangles
    faces['normals'][..., 2] = 1
    faces['uvs'] = positions[triangles][..., :2] / max(rows, cols)
    if material_of is not None:
        faces['material'] = [material_of(index) for index in range(len(triangles))]
    normals = _frozen(faces['normals'].copy())
    built = []
    for name, predicate in shapes:
        moved = positions.copy()
        moved[[predicate(px, py) for px, py, _ in positions], 2] += 1
        built.append(Shape(name, _frozen(moved), normals))
    weights = tuple(((f'col{int(px) % 4}', 1.0),) for px, _, _ in positions)
    return Mesh('grid', IDENTITY, None, None, None, _frozen(positions), _frozen(faces), tuple(materials), weights,
                tuple(built))


def plain_corners(mesh, faces=None):
    faces = mesh.faces if faces is None else faces
    rows = np.concatenate([np.repeat(faces['material'], 3)[:, None].astype(np.float64),
                           faces['vertices'].reshape(-1, 1).astype(np.float64),
                           faces['normals'].reshape(-1, 3).astype(np.float64),
                           faces['uvs'].reshape(-1, 2).astype(np.float64)], 1)
    return len(np.unique(rows, axis=0))


def triangles(capture):
    """Multiset of triangles as world-position tuples, over every mesh."""
    found = Counter()
    for mesh in capture.meshes:
        for face in mesh.faces:
            found[tuple(sorted(tuple(np.round(mesh.positions[v], 4)) for v in face['vertices']))] += 1
    return found


class CountTests(unittest.TestCase):
    def test_count_is_unique_corners_without_shapes(self):
        mesh = grid(10, 12)
        self.assertEqual(compiled_vertex_count(Capture('g', (mesh,), None)), 120)

    def test_count_adds_flex_border(self):
        # Shape moves the left half: its faces and the others share the border column, counted twice
        mesh = grid(10, 12, shapes=(('left', lambda x, y: x < 6),))
        moved = moved_faces(mesh)[:, 0]
        border = plain_corners(mesh, mesh.faces[moved]) + plain_corners(mesh, mesh.faces[~moved]) \
            - plain_corners(mesh)
        self.assertGreater(border, 0)
        self.assertEqual(compiled_vertex_count(Capture('g', (mesh,), None)), plain_corners(mesh) + border)

    def test_normal_only_shape_moves_faces(self):
        mesh = grid(4, 4)
        normals = np.array(mesh.faces['normals'])
        normals[0] = ((0., 1., 0.),) * 3
        shaped = _with_shapes(mesh, (Shape('crease', mesh.positions, _frozen(normals)),))
        flags = moved_faces(shaped)[:, 0]
        self.assertTrue(flags[0])
        self.assertFalse(flags[1:].any())


def _with_shapes(mesh, shapes):
    return Mesh(mesh.name, mesh.matrix_world, mesh.parent, mesh.parent_type, mesh.parent_bone, mesh.positions,
                mesh.faces, mesh.materials, mesh.weights, tuple(shapes), mesh.balance, mesh.tangents,
                mesh.material_keys)


class SplitTests(unittest.TestCase):
    def test_under_limit_returns_the_capture_itself(self):
        capture = Capture('g', (grid(10, 10),), None)
        pieces = split_capture(capture)
        self.assertEqual(len(pieces), 1)
        self.assertIs(pieces[0], capture)

    def test_pieces_stay_within_limit_and_cover_every_triangle(self):
        capture = Capture('g', (grid(120, 250),), None)
        pieces = split_capture(capture)
        self.assertGreaterEqual(len(pieces), 2)
        for piece in pieces:
            self.assertLessEqual(compiled_vertex_count(piece), MODEL_VERTEX_LIMIT)
        self.assertEqual(sum((triangles(piece) for piece in pieces), Counter()), triangles(capture))

    def test_local_shape_only_in_pieces_it_moves(self):
        capture = Capture('g', (grid(40, 100, shapes=(('left', lambda x, y: x < 10), ('all', lambda x, y: True))),),
                          None)
        pieces = split_capture(capture, limit=2000)
        self.assertGreaterEqual(len(pieces), 2)
        for piece in pieces:
            (mesh,) = piece.meshes
            names = {shape.name for shape in mesh.shapes}
            self.assertIn('all', names)
            self.assertEqual('left' in names, bool((mesh.positions[:, 0] < 10).any()))
        self.assertTrue(any('left' not in {s.name for s in piece.meshes[0].shapes} for piece in pieces))

    def test_static_faces_form_key_free_pieces(self):
        capture = Capture('g', (grid(60, 60, shapes=(('smile', lambda x, y: y >= 50),)),), None)
        pieces = split_capture(capture, limit=1000)
        self.assertTrue(any(not piece.meshes[0].shapes for piece in pieces))
        moving = [piece for piece in pieces if piece.meshes[0].shapes]
        self.assertLessEqual(len(moving), 2)

    def test_seam_vertices_keep_position_weights_and_shapes(self):
        original = grid(40, 100, shapes=(('wave', lambda x, y: (x + y) % 3 == 0),))
        lookup = {tuple(p): i for i, p in enumerate(original.positions.tolist())}
        for piece in split_capture(Capture('g', (original,), None), limit=1500):
            (mesh,) = piece.meshes
            for index, position in enumerate(mesh.positions.tolist()):
                source = lookup[tuple(position)]
                self.assertEqual(mesh.weights[index], original.weights[source])
                for shape in mesh.shapes:
                    np.testing.assert_array_equal(shape.positions[index], original.shapes[0].positions[source])
            for shape in mesh.shapes:
                self.assertEqual(len(shape.normals), len(mesh.faces))

    def test_normal_only_shape_is_kept(self):
        mesh = grid(40, 100)
        normals = np.array(mesh.faces['normals'])
        normals[:10] = ((0., 1., 0.),) * 3
        shaped = _with_shapes(mesh, (Shape('crease', mesh.positions, _frozen(normals)),))
        pieces = split_capture(Capture('g', (shaped,), None), limit=1500)
        holders = [piece for piece in pieces if piece.meshes[0].shapes]
        self.assertGreaterEqual(len(holders), 1)
        self.assertLess(len(holders), len(pieces))
        kept = sum(int(moved_faces(piece.meshes[0]).any(axis=1).sum()) for piece in holders)
        self.assertEqual(kept, 10)

    def test_first_materials_all_land_in_piece_one(self):
        mesh = grid(40, 100, materials=('skin', 'eye_l'), material_of=lambda index: 1 if index % 97 == 0 else 0)
        eye_faces = int((mesh.faces['material'] == 1).sum())
        pieces = split_capture(Capture('g', (mesh,), None), limit=1500, first_materials=frozenset({'eye_l'}))
        self.assertGreaterEqual(len(pieces), 2)

        def eye_count(piece):
            return sum(int((m.faces['material'] == m.materials.index('eye_l')).sum())
                       for m in piece.meshes if 'eye_l' in m.materials)

        self.assertEqual(eye_count(pieces[0]), eye_faces)
        self.assertTrue(all(eye_count(piece) == 0 for piece in pieces[1:]))

    def test_linked_shapes_stay_together(self):
        # A two-way slider: 'down' and 'up' move opposite ends; every part with one gets both
        mesh = grid(40, 100, shapes=(('down', lambda x, y: x < 10), ('up', lambda x, y: x >= 90)))
        pieces = split_capture(Capture('g', (mesh,), None), limit=1500, linked=(frozenset({'down', 'up'}),))
        self.assertGreaterEqual(len(pieces), 3)
        for piece in pieces:
            names = {shape.name for shape in piece.meshes[0].shapes}
            self.assertIn(names, (set(), {'down', 'up'}))
        self.assertTrue(any(not piece.meshes[0].shapes for piece in pieces))

    def test_meshes_keep_their_names_and_empty_ones_are_dropped(self):
        small = _with_shapes(grid(3, 3), ())
        small = Mesh('small', *[getattr(small, f) for f in ('matrix_world', 'parent', 'parent_type', 'parent_bone',
                                                            'positions', 'faces', 'materials', 'weights', 'shapes')])
        pieces = split_capture(Capture('g', (grid(40, 100), small), None), limit=1500)
        names = [tuple(mesh.name for mesh in piece.meshes) for piece in pieces]
        self.assertEqual(sum(name.count('small') for name in names), 1)
        self.assertTrue(all(name for name in names))


def _only_shapes(capture, names):
    """The capture with each mesh keeping only the shapes in ``names`` (a piece without the others)."""
    return Capture(capture.source_name, tuple(_with_shapes(mesh, tuple(s for s in mesh.shapes if s.name in names))
                                              for mesh in capture.meshes), capture.rig)


def _entry(**flex):
    return ModelEntryRecipe('body', GeometryRecipe(object(), 'body'), **flex)


SHAPES = (('A', lambda x, y: x < 3), ('B', lambda x, y: y < 3), ('A_B', lambda x, y: x < 3 and y < 3))


class PieceFlexTests(unittest.TestCase):
    def setUp(self):
        self.capture = Capture('g', (grid(6, 6, shapes=SHAPES),), None)
        self.piece = _only_shapes(self.capture, {'A_B'})

    def test_piece_entry_keeps_rules_of_its_shapes_and_every_control(self):
        controls = (VirtualControllerRecipe('a'), FlexControllerRecipe('b', ('B',)))
        rules = tuple(FlexRuleRecipe('grid', name, expression)
                      for name, expression in (('A', 'a'), ('A_B', 'a * b')))
        entry = _entry(flex_rule_set=FlexRuleSetRecipe(None, controls, rules))
        restricted = piece_entry(entry, self.piece)
        self.assertEqual([c.name for c in restricted.flex_rule_set.controls], ['a', 'b'])
        self.assertEqual(restricted.flex_rule_set.controls[1].raw_names, ())
        self.assertEqual([(r.object_name, r.shape_name) for r in restricted.flex_rule_set.rules], [('grid', 'A_B')])

    def test_piece_entry_drops_controllers_without_raw_names(self):
        entry = _entry(flex_controllers=(FlexControllerRecipe('a', ('A',)), FlexControllerRecipe('ab', ('A_B',)),
                                         FlexControllerRecipe('free', (), wrinkle_scales=())))
        restricted = piece_entry(entry, self.piece)
        self.assertEqual([c.name for c in restricted.flex_controllers], ['ab', 'free'])

    def test_automatic_corrective_rule_survives_missing_part(self):
        entry = explicit_entry(_entry(), self.capture)
        self.assertIsNotNone(entry.flex_rule_set)
        document = build_document(self.piece, encoding_version=5, model_version=18,
                                  entry=piece_entry(entry, self.piece))
        names = {control.name for control in document.root['combinationOperator']['controls']}
        self.assertLessEqual({'A', 'B'}, names)

    def test_explicit_entry_keeps_an_entry_with_its_own_flex_settings(self):
        entry = _entry(flex_controllers=(FlexControllerRecipe('a', ('A',)),))
        self.assertIs(explicit_entry(entry, self.capture), entry)

    def test_piece_advanced_text_drops_absent_targets(self):
        other = Mesh('other', *[getattr(self.capture.meshes[0], f) for f in (
            'matrix_world', 'parent', 'parent_type', 'parent_bone', 'positions', 'faces', 'materials', 'weights',
            'shapes')])
        full = Capture('g', (self.capture.meshes[0], other), None)
        entry = _entry(flex_rule_set=FlexRuleSetRecipe(None, (FlexControllerRecipe('a', (), wrinkle_scales=()),), tuple(
            FlexRuleRecipe(mesh, name, 'a') for mesh in ('grid', 'other') for name in ('A', 'B', 'A_B'))))
        text = dm.dump(build_document(full, encoding_version=4, model_version=18, entry=entry),
                       encoding='keyvalues2')
        piece = Capture('g', (_only_shapes(self.capture, {'A_B'}).meshes[0],), None)
        restricted = piece_advanced_text(text, piece)
        operator = dm.parse(restricted).root['combinationOperator']
        targets = {target.name: [rule.name for rule in target['deltaStates']] for target in operator['targets']}
        self.assertEqual(targets, {'grid': ['A_B']})
        build_document(piece, encoding_version=5, model_version=18,
                       entry=_entry(flex_controller_source='flex'), advanced_text=restricted)

    def test_piece_flex_restricts_every_part_from_the_whole(self):
        head = _with_shapes(grid(4, 4, shapes=(('smile', lambda x, y: True),)), ())
        head = Mesh('head', *[getattr(head, f) for f in ('matrix_world', 'parent', 'parent_type', 'parent_bone',
                                                         'positions', 'faces', 'materials', 'weights')],
                    shapes=grid(4, 4, shapes=(('smile', lambda x, y: True),)).shapes)
        torso = Mesh('torso', *[getattr(head, f) for f in ('matrix_world', 'parent', 'parent_type', 'parent_bone',
                                                           'positions', 'faces', 'materials', 'weights')],
                     shapes=grid(4, 4, shapes=(('breathe', lambda x, y: True),)).shapes)
        advanced = AdvancedFlex(
            (FlexControl('smile', ('smile',)), FlexControl('breathe', ('breathe',))), (),
            (('rules', 'head', (('expression', 'smile', 'smile'),)),
             ('rules', 'torso', (('expression', 'breathe', 'breathe'),))))
        pieces = (Capture('g', (head,), None), Capture('g', (torso,), None))
        results = piece_flex(pieces, None, advanced)
        self.assertEqual([item[1].targets for item in results],
                         [(('rules', 'head', (('expression', 'smile', 'smile'),)),),
                          (('rules', 'torso', (('expression', 'breathe', 'breathe'),)),)])

    def test_linked_shapes_come_from_multi_raw_controllers(self):
        entry = _entry(flex_controllers=(FlexControllerRecipe('brow', ('down', 'up'), wrinkle_scales=(0., 0.)),
                                         FlexControllerRecipe('a', ('A',))))
        advanced = AdvancedFlex((FlexControl('lid', ('close', 'open')), FlexControl('b', ('B',))), (), ())
        self.assertEqual(set(linked_shapes(entry, advanced)), {frozenset({'down', 'up'}), frozenset({'close', 'open'})})
        self.assertEqual(linked_shapes(None, None), ())

    def test_piece_advanced_drops_absent_targets(self):
        advanced = AdvancedFlex(
            (FlexControl('a', ('A',)), FlexControl('ab', ('A_B',))), ((('A',), ('B',)),),
            (('rules', 'grid', (('expression', 'A', 'a'), ('expression', 'A_B', 'ab'), ('local', 'v', 'a'))),
             ('mesh', 'other', ())))
        restricted = piece_advanced(advanced, self.piece)
        # 'a' lost its raw name but the kept local rule still reads it
        self.assertEqual([(c.name, c.raw) for c in restricted.controls], [('a', ()), ('ab', ('A_B',))])
        self.assertEqual(restricted.dominators, ())
        self.assertEqual(restricted.targets,
                         (('rules', 'grid', (('expression', 'A_B', 'ab'), ('local', 'v', 'a'))),))


if __name__ == '__main__':
    unittest.main()
