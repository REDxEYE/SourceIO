"""Cut geometry over studiomdl's per-model vertex limit into pieces that carry only their own flex keys.

studiomdl cuts a model with too many vertices into pieces itself, but copies every flex key of the model into every
piece (``CClampedSource::CopyFlexKeys``), so a large flexed body passes the 512 flex key limit. Splitting the
capture first, each piece keeps only the shapes that move it.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .dmx_types import Capture, Mesh, Shape, shape_normal_delta

# studiomdl cuts a model once its vertices (unique mesh/material/vertex/normal/UV corners) reach MAXSTUDIOVERTS / 3
# = 21845 (measured with pylib); a piece may hold one less.
MODEL_VERTEX_LIMIT = 21844
# Deltas the DMX and direct builders write (see ``dmx_builder._Builder.delta``)
_MOVE_EPSILON = 1e-6


def _unit(values) -> np.ndarray:
    normals = np.asarray(values, dtype=np.float64)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    return normals / np.maximum(lengths, 1e-12)


def moved_faces(mesh: Mesh) -> np.ndarray:
    """(faces, shapes) bools: the shape moves a corner of the face (its vertex, or the face's corner normal)."""
    flags = np.zeros((len(mesh.faces), len(mesh.shapes)), dtype=bool)
    if not mesh.shapes:
        return flags
    base = np.asarray(mesh.positions, dtype=np.float64)
    base_normals = _unit(mesh.faces['normals'])
    corners = mesh.faces['vertices']
    for index, shape in enumerate(mesh.shapes):
        moved = (np.abs(np.asarray(shape.positions, dtype=np.float64) - base) > _MOVE_EPSILON).any(axis=1)
        normal = (np.abs(shape_normal_delta(shape, _unit, base_normals)) > _MOVE_EPSILON).any(axis=2)
        flags[:, index] = (moved[corners] | normal).any(axis=1)
    return flags


class _Faces:
    """Every face of a capture, flattened: its corners' vertex ids as studiomdl counts them, and whether a shape
    moves it (pylib's flex optimization gives flexed and static faces separate vertices)."""

    def __init__(self, capture: Capture):
        self.mesh = np.concatenate([np.full(len(mesh.faces), index) for index, mesh in enumerate(capture.meshes)])
        self.face = np.concatenate([np.arange(len(mesh.faces)) for mesh in capture.meshes])
        rows = np.concatenate([self._corner_rows(index, mesh) for index, mesh in enumerate(capture.meshes)])
        rows += 0.0  # -0.0 and 0.0 are one value
        keys = np.ascontiguousarray(rows).view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1])))
        self.corners = np.unique(keys.ravel(), return_inverse=True)[1].reshape(-1, 3)
        self.moves = [moved_faces(mesh) for mesh in capture.meshes]
        self.moved = np.concatenate([flags.any(axis=1) for flags in self.moves])

    @staticmethod
    def _corner_rows(index: int, mesh: Mesh) -> np.ndarray:
        faces = mesh.faces
        count = len(faces) * 3
        return np.concatenate([np.full((count, 1), index, dtype=np.float64),
                               np.repeat(faces['material'], 3)[:, None].astype(np.float64),
                               faces['vertices'].reshape(-1, 1).astype(np.float64),
                               faces['normals'].reshape(-1, 3).astype(np.float64),
                               faces['uvs'].reshape(-1, 2).astype(np.float64)], axis=1)

    def count(self, selection) -> int:
        """Compiled vertices of the faces at ``selection`` (indices or mask)."""
        corners, moved = self.corners[selection], self.moved[selection]
        return len(np.unique(corners[moved])) + len(np.unique(corners[~moved]))


def compiled_vertex_count(capture: Capture) -> int:
    """Vertices studiomdl gives the capture as one model, after pylib's flex optimization."""
    if not capture.meshes:
        return 0
    return _Faces(capture).count(slice(None))


def _morton(centres: np.ndarray) -> np.ndarray:
    """Z-order of face centres (10 bits per axis), so consecutive faces stay close together."""
    low, high = centres.min(axis=0), centres.max(axis=0)
    cells = ((centres - low) / np.maximum(high - low, 1e-9) * 1023).astype(np.uint64)
    code = np.zeros(len(centres), dtype=np.uint64)
    for bit in range(10):
        for axis in range(3):
            code |= ((cells[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
    return code


def _face_order(capture: Capture, faces: _Faces, first_materials: frozenset[str]) -> tuple[np.ndarray, np.ndarray]:
    """Face order: first-material faces first, then faces grouped by the shapes that move them, in space within a
    group; and the first-material mask."""
    first = np.concatenate([
        np.isin(mesh.faces['material'], [index for index, name in enumerate(mesh.materials)
                                         if name in first_materials])
        for mesh in capture.meshes])
    signatures = np.concatenate([
        np.array([bytes(row) for row in np.packbits(flags, axis=1)], dtype=object)
        if flags.shape[1] else np.full(len(flags), b'', dtype=object)
        for flags in faces.moves])
    _, signature_ids = np.unique(signatures.astype(bytes), return_inverse=True)
    centres = np.concatenate([np.asarray(mesh.positions, dtype=np.float64)[mesh.faces['vertices']].mean(axis=1)
                              for mesh in capture.meshes])
    return np.lexsort((_morton(centres), signature_ids, faces.mesh, ~first)), first


def _piece_mesh(mesh: Mesh, face_indices: np.ndarray, moves: np.ndarray) -> Mesh:
    faces = np.array(mesh.faces[face_indices])
    used, inverse = np.unique(faces['vertices'], return_inverse=True)
    faces['vertices'] = inverse.reshape(-1, 3)

    def frozen(array):
        array = np.ascontiguousarray(array)
        array.setflags(write=False)
        return array

    shapes = tuple(
        Shape(shape.name, frozen(np.asarray(shape.positions)[used]), frozen(np.asarray(shape.normals)[face_indices]),
              tuple((sign, frozen(np.asarray(term)[face_indices])) for sign, term in shape.normal_terms))
        for index, shape in enumerate(mesh.shapes) if moves[face_indices, index].any())
    return replace(
        mesh, positions=frozen(np.asarray(mesh.positions)[used]), faces=frozen(faces),
        weights=tuple(mesh.weights[i] for i in used.tolist()) if mesh.weights else (),
        shapes=shapes,
        balance=tuple(mesh.balance[i] for i in used.tolist()) if mesh.balance is not None else None,
        tangents=frozen(np.asarray(mesh.tangents)[face_indices]) if mesh.tangents is not None else None)


def split_capture(capture: Capture, limit: int = MODEL_VERTEX_LIMIT,
                  first_materials: frozenset[str] = frozenset()) -> tuple[Capture, ...]:
    """``(capture,)`` when it compiles to at most ``limit`` vertices, else pieces within it.

    Each piece has the capture's rig and name; its meshes keep their names and hold their faces of the piece, with
    only the shapes that move one of them. Vertices on a seam are in both pieces, with the same data. Faces of
    ``first_materials`` (eyeball materials) all go in the first piece."""
    if capture.vertex_animations:
        raise ValueError(f'{capture.source_name!r}: geometry with vertex animations cannot be split')
    faces = _Faces(capture) if capture.meshes else None
    if faces is None or faces.count(slice(None)) <= limit:
        return (capture,)
    order, first = _face_order(capture, faces, first_materials)
    pieces, start = [], 0
    while start < len(order):
        # Largest end whose faces fit: the count only grows with more faces
        low, high = start + 1, len(order)
        while low < high:
            middle = (low + high + 1) // 2
            if faces.count(order[start:middle]) <= limit:
                low = middle
            else:
                high = middle - 1
        if faces.count(order[start:low]) > limit:
            raise ValueError(f'{capture.source_name!r}: a face has more than {limit} vertices')
        pieces.append(np.sort(order[start:low]))
        start = low
    if any(first[piece].any() for piece in pieces[1:]):
        raise ValueError(f'{capture.source_name!r}: the eyeball meshes alone pass {limit} vertices')
    result = []
    for piece in pieces:
        meshes = []
        for index, mesh in enumerate(capture.meshes):
            chosen = faces.face[piece[faces.mesh[piece] == index]]
            if len(chosen):
                meshes.append(_piece_mesh(mesh, chosen, faces.moves[index]))
        result.append(replace(capture, meshes=tuple(meshes)))
    return tuple(result)
