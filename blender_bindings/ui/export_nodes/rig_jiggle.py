"""Jiggle bones on the Blender rig in real time, whether or not the timeline plays.

The Jiggle bone nodes of a model output run through Source's own simulation (pylib.studiomdl.JiggleSimulation) in
world space, scaled to Source units by the output's model scale, so moving the rig object or its bones swings them
like in game. A timer steps it and writes each jiggle bone's swing on top of its own pose (``matrix_basis``); turning
it off puts the bones back.
"""
from __future__ import annotations

import time

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Matrix

from ...source1.model_export.compiler import builtin_studiomdl
from ...source1.model_export.procedural_bones import JIGGLE_Y_FORWARD

_Y_FORWARD = Matrix(JIGGLE_Y_FORWARD)
_FROM_Y_FORWARD = _Y_FORWARD.transposed()

_STEP = 1 / 60  # seconds between steps
_REFRESH = 0.25  # seconds between rereading the graph's jiggle nodes and rig
_TOLERANCE = 1e-5


class _RigJiggle:
    """The simulation of one model output's jiggle bones."""

    def __init__(self):
        self.rig = None  # armature name
        self.bones = ()  # jiggle bone names, parents first
        self.parents = ()  # nearest jiggling ancestor's index, else -1
        self.scale = 1.0
        self.y_forward = frozenset()
        self.simulation = None
        self.rules = {}  # bone index -> rule fields sent
        self.authored = {}  # bone name -> its own matrix_basis
        self.written = {}  # bone name -> (matrix_basis written, swing it holds)
        self.refreshed = None
        self.time = 0.0
        self.error = ''

    def restore(self):
        """Put the bones back to their own pose."""
        rig = bpy.data.objects.get(self.rig) if self.rig else None
        for name, (written, _) in self.written.items():
            bone = rig.pose.bones.get(name) if rig is not None and rig.type == 'ARMATURE' else None
            if bone is not None and _same(bone.matrix_basis, written):
                bone.matrix_basis = self.authored[name]
        self.authored.clear()
        self.written.clear()

    def refresh(self, output):
        """Reread the rig, scale and jiggle nodes of ``output``."""
        from ...source1.export_graph.model import output_armature
        from ...source1.export_graph.plan import graph_jiggles
        from .compiled_preview import jiggle_fields
        rig = output_armature(output)
        recipes = {recipe.bone: recipe for recipe in graph_jiggles(output)} if rig is not None else {}
        self.error = ('Connect geometry with an armature to jiggle its bones' if rig is None else
                      '' if recipes.keys() & rig.data.bones.keys() else 'No Jiggle bone node names a bone of the rig')
        names = [bone.name for bone in rig.data.bones if bone.name in recipes] if rig is not None else []
        names.sort(key=lambda name: len(rig.data.bones[name].parent_recursive))
        rig_name, scale = (rig.name if rig is not None else None), output.model_scale
        y_forward = frozenset(i for i, name in enumerate(names) if recipes[name].y_forward)
        if (rig_name, tuple(names), scale, y_forward) != (self.rig, self.bones, self.scale, self.y_forward):
            self.restore()
            self.rig, self.bones, self.scale = rig_name, tuple(names), scale
            self.y_forward = y_forward
            index = {name: position for position, name in enumerate(names)}
            self.parents = tuple(next((index[parent.name] for parent in rig.data.bones[name].parent_recursive
                                       if parent.name in index), -1) for name in names)
            self.simulation = builtin_studiomdl().JiggleSimulation(self.parents) if names else None
            self.rules = {}
        for position, name in enumerate(self.bones):
            fields = jiggle_fields(recipes[name])
            if self.rules.get(position) != fields:
                self.simulation.set_rule(position, fields)
                self.rules[position] = fields

    def step(self, depsgraph, seconds: float):
        rig = bpy.data.objects.get(self.rig) if self.rig else None
        if self.simulation is None or rig is None or rig.type != 'ARMATURE' or rig.mode == 'EDIT':
            return
        self.time += seconds
        evaluated = rig.evaluated_get(depsgraph)
        world = evaluated.matrix_world
        scale = Matrix.Diagonal((self.scale,) * 3 + (1.0,))
        bones, goals, current = [], [], []
        for position, name in enumerate(self.bones):
            bone = rig.pose.bones[name]
            written, swing = self.written.get(name, (None, None))
            if written is None or not _same(bone.matrix_basis, written):
                # Posed or animated since the last step: that is the bone's own pose now
                self.authored[name] = bone.matrix_basis.copy()
                swing = Matrix.Identity(4)
            posed = world @ evaluated.pose.bones[name].matrix
            own = posed @ swing.inverted()  # without this bone's swing
            parent = self.parents[position]
            # Without the swing of the jiggling ancestors either: the bone keeps its place under the nearest one
            goals.append(own if parent < 0 else goals[parent] @ current[parent].inverted() @ own)
            current.append(posed)
            bones.append(bone)
        # Change frames only at the solver boundary; parent and child swings stay in Blender space.
        inputs = [scale @ goal for goal in goals]
        for i in self.y_forward:
            inputs[i] = inputs[i] @ _Y_FORWARD
        pose = np.array(inputs, dtype=np.float32)[:, :3, :]
        result = self.simulation.solve(pose, self.time)
        unscale = scale.inverted()
        jiggled = []
        for position, (bone, goal) in enumerate(zip(bones, goals)):
            matrix = Matrix(np.vstack((result[position], (0.0, 0.0, 0.0, 1.0))).tolist())
            if position in self.y_forward:
                matrix = matrix @ _FROM_Y_FORWARD
            jiggled.append(unscale @ matrix)
            parent = self.parents[position]
            follow = Matrix.Identity(4) if parent < 0 else goals[parent] @ jiggled[parent].inverted()
            swing = goal.inverted() @ follow @ jiggled[position]
            bone.matrix_basis = self.authored[bone.name] @ swing
            self.written[bone.name] = (bone.matrix_basis.copy(), swing)


def _same(a, b) -> bool:
    return all(abs(x - y) <= _TOLERANCE for row_a, row_b in zip(a, b) for x, y in zip(row_a, row_b))


_simulations: dict[tuple[str, str], _RigJiggle] = {}
_clock = None


def _output(key):
    tree = bpy.data.node_groups.get(key[0])
    node = tree.nodes.get(key[1]) if tree is not None else None
    return node if getattr(node, 'simulate_rig_jiggle', False) else None


def _drop(key):
    simulation = _simulations.pop(key, None)
    if simulation is not None:
        simulation.restore()


def step():
    """Timer: advance every jiggling rig by the real time since the last step."""
    global _clock
    now = time.monotonic()
    # The native solver clamps the step and resets after gaps longer than half a second.
    seconds = 0.0 if _clock is None else now - _clock
    depsgraph = bpy.context.evaluated_depsgraph_get()  # also evaluates the swing written last step
    for key in list(_simulations):
        output = _output(key)
        if output is None:
            _drop(key)
            continue
        simulation = _simulations[key]
        try:
            if simulation.refreshed is None or now - simulation.refreshed >= _REFRESH:
                simulation.refresh(output)
                simulation.refreshed = now
            simulation.step(depsgraph, seconds)
            error = simulation.error
        except Exception as exc:
            _drop(key)
            error = str(exc)
        if output.rig_jiggle_error != error:  # a node property write updates the tree
            output.rig_jiggle_error = error
    if not _simulations:
        _clock = None
        return None
    _clock = now
    return _STEP


def start(output):
    key = (output.id_data.name, output.name)
    if key not in _simulations:
        _simulations[key] = _RigJiggle()
    if not bpy.app.timers.is_registered(step):
        bpy.app.timers.register(step, persistent=True)


def toggled(output, context):
    if output.simulate_rig_jiggle:
        start(output)
    else:
        _drop((output.id_data.name, output.name))
        output.rig_jiggle_error = ''


@persistent
def _clear(*_):
    for key in list(_simulations):
        _drop(key)


@persistent
def _restore_bones(*_):
    # Saved files keep the bones' own pose; the next step swings them again
    for simulation in _simulations.values():
        simulation.restore()


@persistent
def _resume(*_):
    for tree in bpy.data.node_groups:
        for node in getattr(tree, 'nodes', ()):
            if getattr(node, 'simulate_rig_jiggle', False):
                start(node)


_HANDLERS = ((bpy.app.handlers.load_pre, _clear), (bpy.app.handlers.load_post, _resume),
             (bpy.app.handlers.save_pre, _restore_bones))


def register_rig_jiggle():
    for handlers, function in _HANDLERS:
        if function not in handlers:
            handlers.append(function)


def unregister_rig_jiggle():
    for handlers, function in _HANDLERS:
        if function in handlers:
            handlers.remove(function)
    if bpy.app.timers.is_registered(step):
        bpy.app.timers.unregister(step)
    _clear()
