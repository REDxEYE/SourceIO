"""Prop-only graph nodes. Recipes are inert; the export operator owns every
write.

``resolve(upstream_output_socket)`` must return that socket's
node.recipe(resolve), with reroutes/cycles handled by the graph evaluator.
Multi-input link order is QC order. No legacy node output is interpreted
implicitly.
"""
from math import atan2, cos, degrees, pi, radians
from pathlib import PurePosixPath
import re
import textwrap

import bpy
from bpy.types import Node, NodeSocket, Operator, PropertyGroup
from mathutils import Euler, Matrix, Vector

from SourceIO.blender_bindings.source1.model_export.dmx_capture import rest_world_matrix
from SourceIO.blender_bindings.source1.model_export.dmx_types import (
    VertexAnimationRange)
from SourceIO.blender_bindings.source1.model_export.geometry_rig import (
    resolve_geometry_rig)
from SourceIO.blender_bindings.source1.model_export.material_assets import (
    MaterialRecipe)
from SourceIO.blender_bindings.source1.model_export.procedural_bones import HelperBoneRecipe, JiggleBoneRecipe
from SourceIO.blender_bindings.source1.model_export.procedural_constraints import AimRecipe, AxisInterpRecipe
from SourceIO.blender_bindings.source1.model_export.prop_qc import (
    BLANK, AttachmentRecipe, BodygroupRecipe, CollisionRecipe, EyeballRecipe,
    FlexControllerRecipe, FlexRuleSetRecipe, GeometryRecipe, HitboxRecipe, IRIS_RATIO,
    IdleRecipe, LODRecipe, ModelEntryRecipe, ModelRecipe, RawQcRecipe,
    SkinFamilyRecipe, BoneRenameRecipe, eyes_attachment_aim, parse_bone_table,
)
from SourceIO.blender_bindings.source1.model_export.sfm_rig import (
    IKRigRecipe)
from .base_node import SourceIOModelTreeNode as _PropNode


def _linked(socket, resolve):
    if resolve is None:
        raise ValueError(
            "Linked prop sockets require a resolve(output_socket) callback")
    # Blender displays multi-input links from the highest sort ID downward.
    if socket.is_multi_input:
        links = sorted(socket.links, key=lambda link: link.multi_input_sort_id,
                       reverse=True)
    else:
        links = socket.links
    return tuple(resolve(link.from_socket) for link in links)


def _one(node, name, resolve, expected, required=False):
    values = _linked(node.inputs[name], resolve)
    if len(values) > 1:
        raise ValueError(f"{node.name}: {name} accepts only one link")
    if not values:
        if required:
            raise ValueError(f"{node.name}: {name} is required")
        return None
    if not isinstance(values[0], expected):
        raise ValueError(f"{node.name}: {name} has the wrong recipe type")
    return values[0]


def _many(node, name, resolve, expected):
    values = _linked(node.inputs[name], resolve)
    if any(not isinstance(value, expected) for value in values):
        raise ValueError(f"{node.name}: {name} has the wrong recipe type")
    return values


def _text_or_string(text, string):
    """Contents of an optional Text block, else the inline string."""
    return text.as_string() if text else string


def _material_dirs(output):
    return tuple(line.strip() for line in
                 _text_or_string(output.material_dirs_text, output.material_dirs).splitlines()
                 if line.strip())



def _attach_to_bone(obj, armature, bone_name, rest_world):
    """Parent an object to a bone so that it follows the pose and sits at
    ``rest_world`` while the bone is in its rest pose.
    """
    pose_bone = armature.pose.bones[bone_name]
    rest = armature.matrix_world @ pose_bone.bone.matrix_local
    pose = armature.matrix_world @ pose_bone.matrix
    # A bone parent sits at the tail of the bone.
    parent = pose @ Matrix.Translation((0, pose_bone.bone.length, 0))
    obj.parent = armature
    obj.parent_type = 'BONE'
    obj.parent_bone = bone_name
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_basis = parent.inverted() @ (
        pose @ rest.inverted() @ rest_world)


def _model_outputs(tree, node):
    """Model outputs the node feeds."""
    from ..build_graph import _upstream_nodes
    return [output for output in tree.nodes
            if isinstance(output, SourceIOPropModelNode)
            and node in set(_upstream_nodes(output))]


def _output_armature(output, resolver=None):
    """Armature of the geometry exported by a model output."""
    from ..build_graph import GraphResolver, _upstream_nodes
    resolver = resolver or GraphResolver()
    for geometry_node in _upstream_nodes(output):
        if not isinstance(geometry_node, SourceIOPropGeometryNode):
            continue
        try:
            geometry = resolver(geometry_node.outputs[0])
            rig = (
                resolve_geometry_rig(geometry.source, geometry.rig)
                if isinstance(geometry, GeometryRecipe) else None)
        except (ValueError, RuntimeError):
            continue
        if rig is not None:
            return rig
    return None


def _connected_armature(tree, node):
    """Armature of the geometry exported by the model outputs of a node."""
    from ..build_graph import GraphResolver
    resolver = GraphResolver()
    for output in _model_outputs(tree, node):
        rig = _output_armature(output, resolver)
        if rig is not None:
            return rig
    return None


class _PropSocket(NodeSocket):
    bl_label = "Model socket"
    color = (0.35, 0.55, 0.75, 1.0)

    def draw(self, context, layout, node, text):
        layout.label(text=text)

    def draw_color(self, context, node):
        return self.color


class SourceIOModelEntrySocket(_PropSocket):
    bl_idname = "SourceIOModelEntrySocket"
    bl_label = "Model entry"


class SourceIOPropLodSocket(_PropSocket):
    bl_idname = "SourceIOPropLodSocket"
    bl_label = "LOD"


class SourceIOPropCollisionSocket(_PropSocket):
    bl_idname = "SourceIOPropCollisionSocket"
    bl_label = "Collision"


class SourceIOPropAttachmentSocket(_PropSocket):
    bl_idname = "SourceIOPropAttachmentSocket"
    bl_label = "Attachment"


class SourceIOPropHitboxSocket(_PropSocket):
    bl_idname = "SourceIOPropHitboxSocket"
    bl_label = "Hitbox"


class SourceIOPropIdleSocket(_PropSocket):
    bl_idname = "SourceIOPropIdleSocket"
    bl_label = "Idle sequence"


class SourceIOPropRawQcSocket(_PropSocket):
    bl_idname = "SourceIOPropRawQcSocket"
    bl_label = "Raw QC"


class SourceIOEyeballSocket(_PropSocket):
    bl_idname = "SourceIOEyeballSocket"
    bl_label = "Eyeball"


class SourceIOPropGeometryNode(_PropNode, Node):
    bl_idname = "SourceIOPropGeometryNode"
    bl_label = "Geometry"

    source_type: bpy.props.EnumProperty(name="Source", items=(
        ("OBJECT", "Object", ""), ("COLLECTION", "Collection", "")),
        update=lambda self, context: self._autofill_rig())
    obj: bpy.props.PointerProperty(name="Mesh object", type=bpy.types.Object,
                                   poll=lambda self, obj: obj.type in {'MESH', 'CURVE'},
                                   update=lambda self, context: self._autofill_rig())
    collection: bpy.props.PointerProperty(name="Mesh collection", type=bpy.types.Collection,
                                          update=lambda self, context: self._autofill_rig())
    rig: bpy.props.PointerProperty(
        name="Rig",
        description="Armature for weighted meshes without an armature "
                    "parent or modifier",
        type=bpy.types.Object, poll=lambda self, obj: obj.type == "ARMATURE")
    auto_rig: bpy.props.PointerProperty(type=bpy.types.Object, options={'HIDDEN'})
    basename: bpy.props.StringProperty(
        name="Export basename",
        description="Leave blank to use the selected object or collection "
                    "name")
    subdir: bpy.props.StringProperty(name="Export subdirectory")
    auto_merge: bpy.props.BoolProperty(
        name="Auto-merge collection",
        description="Combine collection meshes into one DMX mesh",
        default=False)
    stereo_balance_groups: bpy.props.StringProperty(
        name="Stereo balance groups",
        description="One object_name=vertex_group per line")
    stereo_balance_groups_text: bpy.props.PointerProperty(
        name="Stereo groups Text", type=bpy.types.Text)
    vertex_animation_ranges: bpy.props.StringProperty(
        name="Vertex animation ranges",
        description="One clip start end [sequence] per line; end is "
                    "exclusive")
    vertex_animation_ranges_text: bpy.props.PointerProperty(
        name="Vertex animation Text", type=bpy.types.Text)

    def _autofill_rig(self):
        if self.rig is not None and self.rig != self.auto_rig:
            return
        objects = ((self.obj,) if self.source_type == 'OBJECT' else
                   self.collection.all_objects if self.collection else ())
        modifiers = [mod for obj in objects if obj is not None and obj.type in {'MESH', 'CURVE'}
                     for mod in obj.modifiers if mod.type == 'ARMATURE']
        rig = modifiers[0].object if len(modifiers) == 1 else None
        self.rig = self.auto_rig = rig if rig is not None and rig.type == 'ARMATURE' else None

    def init(self, context):
        self.width = 210
        self.outputs.new("SourceIOObjectSocket", "Geometry")

    def draw_buttons(self, context, layout):
        layout.prop(self, "source_type")
        layout.prop(self, "obj" if self.source_type == "OBJECT"
                    else "collection")
        layout.prop(self, "rig")
        layout.prop(self, "basename")
        if not self.basename.strip():
            source = (self.obj if self.source_type == "OBJECT"
                      else self.collection)
            if source is not None:
                layout.label(text=f"Using {source.name} as export basename")
        layout.prop(self, "subdir")
        if self.source_type == "COLLECTION":
            layout.prop(self, "auto_merge")
        layout.prop(self, "stereo_balance_groups_text")
        if self.stereo_balance_groups_text is None:
            layout.prop(self, "stereo_balance_groups")
        layout.prop(self, "vertex_animation_ranges_text")
        if self.vertex_animation_ranges_text is None:
            layout.prop(self, "vertex_animation_ranges")

    def _balance_groups(self):
        groups = []
        seen_objects = set()
        source = _text_or_string(self.stereo_balance_groups_text,
                                 self.stereo_balance_groups)
        for line_number, raw in enumerate(source.splitlines(), 1):
            line = raw.strip()
            if not line:
                continue
            if line.count("=") != 1:
                raise ValueError(
                    f"{self.name}: stereo balance line {line_number} must "
                    f"be object_name=vertex_group")
            object_name, group_name = (part.strip()
                                       for part in line.split("="))
            if not object_name or not group_name:
                raise ValueError(
                    f"{self.name}: stereo balance line {line_number} needs "
                    f"an object and vertex group")
            if object_name in seen_objects:
                raise ValueError(
                    f"{self.name}: duplicate stereo balance object "
                    f"{object_name!r} on line {line_number}")
            seen_objects.add(object_name)
            groups.append((object_name, group_name))
        return tuple(groups)

    def _vertex_animations(self):
        animations = []
        seen_clips = set()
        source = _text_or_string(self.vertex_animation_ranges_text,
                                 self.vertex_animation_ranges)
        for line_number, raw in enumerate(source.splitlines(), 1):
            parts = raw.split()
            if not parts:
                continue
            if len(parts) not in (3, 4) or (len(parts) == 4
                                            and parts[3] != "sequence"):
                raise ValueError(
                    f"{self.name}: vertex animation line {line_number} must "
                    f"be clip start end [sequence]")
            clip = parts[0]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", clip):
                raise ValueError(
                    f"{self.name}: vertex animation line {line_number} has "
                    f"unsafe clip name {clip!r}")
            if clip in seen_clips:
                raise ValueError(
                    f"{self.name}: duplicate vertex animation clip {clip!r} "
                    f"on line {line_number}")
            try:
                start, end = int(parts[1]), int(parts[2])
            except ValueError as exc:
                raise ValueError(
                    f"{self.name}: vertex animation line {line_number} needs "
                    f"integer start and end frames") from exc
            if start < 0 or end <= start:
                raise ValueError(
                    f"{self.name}: vertex animation line {line_number} needs "
                    f"0 <= start < end (exclusive)")
            seen_clips.add(clip)
            animations.append(
                VertexAnimationRange(clip, start, end, len(parts) == 4))
        return tuple(animations)

    def recipe(self, resolve=None):
        if self.source_type == "OBJECT":
            source = self.obj
            if source is None or source.type not in {"MESH", "CURVE"}:
                raise ValueError(
                    f"{self.name}: select a mesh or curve Object")
        else:
            source = self.collection
            if source is None or not any(obj.type in {"MESH", "CURVE"}
                                         for obj in source.all_objects):
                raise ValueError(
                    f"{self.name}: select a Collection with mesh or curve "
                    f"Objects")
        return GeometryRecipe(
            source, self.basename.strip() or source.name,
            self.subdir.strip(), self.rig,
            stereo_balance_groups=self._balance_groups(),
            vertex_animations=self._vertex_animations(),
            auto_merge=(self.auto_merge
                        if self.source_type == "COLLECTION" else False))


class SourceIO_PG_FlexController(PropertyGroup):
    raw_name: bpy.props.StringProperty(name="Shape key")
    second_raw_name: bpy.props.StringProperty(name="Second shape key")
    stereo: bpy.props.BoolProperty(
        name="Stereo",
        description="Split the controller using DMX balance values")
    eyelid: bpy.props.BoolProperty(name="Eyelid",
                                   description="Enable eyelid tracking")
    minimum: bpy.props.FloatProperty(name="Minimum", default=0.0)
    maximum: bpy.props.FloatProperty(name="Maximum", default=1.0)
    wrinkle_scale: bpy.props.FloatProperty(name="Wrinkle scale", default=0.0)
    second_wrinkle_scale: bpy.props.FloatProperty(
        name="Second wrinkle scale", default=0.0)


class SourceIOModelEntryNode(_PropNode, Node):
    bl_idname = "SourceIOModelEntryNode"
    bl_label = "Model entry"

    entry_name: bpy.props.StringProperty(name="Entry name", default="studio")
    directive: bpy.props.EnumProperty(name="Directive", items=(
        ("MODEL", "$model", "Model entry"),
        ("BODY", "$body", "Shortcut model entry"),
    ), default="MODEL")
    flex_controller_text: bpy.props.PointerProperty(
        name="DMX flex controllers",
        description="Advanced KeyValues2 flex controller/rule Text",
        type=bpy.types.Text)
    flex_controllers: bpy.props.CollectionProperty(
        type=SourceIO_PG_FlexController)
    flex_controller_index: bpy.props.IntProperty(default=0, min=0)

    def init(self, context):
        self.width = 200
        self.inputs.new("SourceIOObjectSocket", "Geometry")
        self.inputs.new("SourceIOFlexRulesSocket", "Flex Rules")
        self.inputs.new("SourceIOEyeballSocket", "Eyeballs", use_multi_input=True)
        dedupe_inputs(self)
        self.outputs.new("SourceIOModelEntrySocket", "Model")

    def draw_buttons(self, context, layout):
        layout.prop(self, "entry_name")
        layout.prop(self, "directive")

    def recipe(self, resolve=None):
        flex_rules = (_one(self, "Flex Rules", resolve, FlexRuleSetRecipe)
                      if self.inputs.get("Flex Rules") else None)
        if flex_rules is not None and self.flex_controllers:
            raise ValueError(f"{self.name}: remove direct flex controllers "
                             f"before using Flex Rules")
        controls = ()
        if flex_rules is None:
            controls = tuple(self._controller(item)
                             for item in self.flex_controllers)
        eyeballs = (_many(self, "Eyeballs", resolve, EyeballRecipe)
                    if self.inputs.get("Eyeballs") else ())
        return ModelEntryRecipe(
            self.entry_name.strip(),
            _one(self, "Geometry", resolve, GeometryRecipe, required=True),
            self.directive,
            (self.flex_controller_text.name
             if self.flex_controller_text else None),
            controls, flex_rules, eyeballs)

    @staticmethod
    def _controller(item):
        raw_names = (item.raw_name.strip(),)
        wrinkle_scales = (item.wrinkle_scale,)
        if item.second_raw_name.strip():
            raw_names += (item.second_raw_name.strip(),)
            wrinkle_scales += (item.second_wrinkle_scale,)
        return FlexControllerRecipe(
            item.name.strip(), raw_names, item.stereo, item.eyelid,
            item.minimum, item.maximum, wrinkle_scales)


class SourceIOEyeballNode(_PropNode, Node):
    bl_idname = "SourceIOEyeballNode"
    bl_label = "Eyeball"

    eyeball_name: bpy.props.StringProperty(name="Name", default="righteye")
    armature: bpy.props.PointerProperty(
        name="Armature", type=bpy.types.Object,
        poll=lambda self, obj: obj.type == "ARMATURE",
        description="Used to pick the bone")
    bone: bpy.props.StringProperty(name="Bone", description="Bone the eyeball turns with, usually the head")
    empty: bpy.props.PointerProperty(
        name="Center", type=bpy.types.Object,
        description="Object at the eyeball center; its rest pose world location replaces Position")
    position: bpy.props.FloatVectorProperty(
        name="Position", size=3, subtype="TRANSLATION",
        description="Eyeball center in world space")
    material: bpy.props.PointerProperty(
        name="Material", type=bpy.types.Material,
        description="Material of the eyeball surface (an Eyes / EyeRefract VMT); must be on the entry's mesh")
    diameter: bpy.props.FloatProperty(name="Diameter", default=1.0, min=0.0, precision=4,
                                      description="Eyeball diameter in Blender units (model scale applies)")
    diameter_from_empty: bpy.props.BoolProperty(
        name="Diameter from center", default=False,
        description="Diameter = twice the center Empty's display size, times its largest world scale "
                    "(a Sphere empty drawn over the eye)")
    z_angle: bpy.props.FloatProperty(
        name="Iris angle", default=0.0, soft_min=-10.0, soft_max=10.0,
        description="Degrees the iris is turned toward the model's right (the engine doubles it): outward is "
                    "positive on the right eye, negative on the left")
    iris_size: bpy.props.FloatProperty(
        name="Iris size", default=IRIS_RATIO, min=0.0, soft_max=2.0,
        description="Width the iris texture covers, as a fraction of the diameter (the QC's pupil scale over the "
                    "diameter; it depends on the iris texture: TF2's heavy uses 0.33)")

    def init(self, context):
        self.width = 220
        self.outputs.new("SourceIOEyeballSocket", "Eyeball")

    def draw_buttons(self, context, layout):
        layout.prop(self, "eyeball_name")
        layout.prop(self, "armature")
        if self.armature is not None:
            layout.prop_search(self, "bone", self.armature.data, "bones")
        else:
            layout.prop(self, "bone")
        layout.prop(self, "empty")
        if self.empty is None:
            layout.prop(self, "position")
            layout.operator("sourceio.spawn_eyeball_empty", icon='SPHERE').node_name = self.name
        layout.prop(self, "material")
        if self.empty is not None:
            layout.prop(self, "diameter_from_empty")
        if self.empty is None or not self.diameter_from_empty:
            layout.prop(self, "diameter")
        layout.prop(self, "z_angle")
        layout.prop(self, "iris_size")

    def recipe(self, resolve=None):
        if self.material is None:
            raise ValueError(f"{self.name}: Material is required")
        position, diameter = tuple(self.position), self.diameter
        if self.empty is not None:
            world = rest_world_matrix(self.empty)
            position = tuple(world.translation)
            if self.diameter_from_empty:
                if self.empty.type != "EMPTY":
                    raise ValueError(f"{self.name}: Diameter from center needs an Empty as the center")
                diameter = 2 * self.empty.empty_display_size * max(world.to_scale())
        return EyeballRecipe(self.eyeball_name.strip(), self.bone.strip(), position, self.material.name,
                             diameter, self.z_angle, self.iris_size * diameter)


class SourceIOPropBlankNode(_PropNode, Node):
    bl_idname = "SourceIOPropBlankNode"
    bl_label = "Blank bodygroup choice"

    def init(self, context):
        self.outputs.new("SourceIOObjectSocket", "Blank")

    def draw_buttons(self, context, layout):
        layout.label(text="Explicit blank choice")

    def recipe(self, resolve=None):
        return BLANK


class SourceIOPropBodygroupNode(_PropNode, Node):
    bl_idname = "SourceIOPropBodygroupNode"
    bl_label = "Bodygroup"

    bodygroup_name: bpy.props.StringProperty(name="Bodygroup name")

    def init(self, context):
        self.inputs.new("SourceIOObjectSocket", "Choices",
                        use_multi_input=True)
        self.outputs.new("SourceIOBodygroupSocket", "Bodygroup")

    def draw_buttons(self, context, layout):
        layout.prop(self, "bodygroup_name")

    def recipe(self, resolve=None):
        return BodygroupRecipe(
            self.bodygroup_name.strip(),
            _many(self, "Choices", resolve, (GeometryRecipe, type(BLANK))))


class SourceIOPropSkinFamilyNode(_PropNode, Node):
    bl_idname = "SourceIOPropSkinFamilyNode"
    bl_label = "Skin family"

    material_names: bpy.props.StringProperty(
        name="Replacement VMT names (one per line)",
        description="Ordered material names, without .vmt or directories")
    material_names_text: bpy.props.PointerProperty(
        name="Replacement names text", type=bpy.types.Text)

    def init(self, context):
        self.inputs.new("SourceIOMaterialSocket", "Materials",
                        use_multi_input=True)
        self.outputs.new("SourceIOSkinGroupSocket", "Skin family")

    def draw_buttons(self, context, layout):
        layout.prop(self, "material_names_text")
        if self.material_names_text is None:
            layout.prop(self, "material_names", text="Names")

    def recipe(self, resolve=None):
        linked = _many(self, "Materials", resolve, MaterialRecipe)
        if linked:
            return SkinFamilyRecipe(tuple(PurePosixPath(mat.vmt_path).stem
                                          for mat in linked))
        source = _text_or_string(self.material_names_text,
                                 self.material_names)
        names = tuple(line.strip() for line in source.splitlines())
        if any(not name or "/" in name or "\\" in name
               or name.lower().endswith(".vmt") for name in names):
            raise ValueError(f"{self.name}: use one bare VMT name per line")
        return SkinFamilyRecipe(names)


class SourceIOPropLodNode(_PropNode, Node):
    bl_idname = "SourceIOPropLodNode"
    bl_label = "LOD"

    distance: bpy.props.FloatProperty(name="Switch distance", default=20.0,
                                      min=0.0)
    shadow: bpy.props.BoolProperty(name="Shadow LOD", default=False)

    def init(self, context):
        self.inputs.new("SourceIOObjectSocket", "Original mesh")
        self.inputs.new("SourceIOObjectSocket", "Replacement mesh")
        self.outputs.new("SourceIOPropLodSocket", "LOD")

    def draw_buttons(self, context, layout):
        layout.prop(self, "shadow")
        if not self.shadow:
            layout.prop(self, "distance")

    def recipe(self, resolve=None):
        return LODRecipe(
            _one(self, "Original mesh", resolve, GeometryRecipe,
                 required=True),
            _one(self, "Replacement mesh", resolve, GeometryRecipe,
                 required=True),
            self.distance, self.shadow)


class SourceIOPropCollisionNode(_PropNode, Node):
    bl_idname = "SourceIOPropCollisionNode"
    bl_label = "Collision"

    mass: bpy.props.FloatProperty(name="Mass", default=1.0, min=0.0)
    concave: bpy.props.BoolProperty(name="Concave")
    mode: bpy.props.EnumProperty(name="Mode", items=(
        ("MODEL", "$collisionmodel", "Static collision geometry"),
        ("JOINTS", "$collisionjoints",
         "Per-bone convex hulls for a skinned model"),
    ), default="MODEL")
    joint_qc: bpy.props.StringProperty(
        name="Joint QC directives",
        description="Optional caller-authored QC directives inside "
                    "$collisionjoints")
    joint_qc_text: bpy.props.PointerProperty(name="Joint QC text block",
                                             type=bpy.types.Text)

    def init(self, context):
        self.inputs.new("SourceIOObjectSocket", "Geometry")
        self.outputs.new("SourceIOPropCollisionSocket", "Collision")

    def draw_buttons(self, context, layout):
        layout.prop(self, "mode")
        layout.prop(self, "mass")
        if self.mode == "MODEL":
            layout.prop(self, "concave")
        else:
            layout.prop(self, "joint_qc_text")
            if self.joint_qc_text is None:
                layout.prop(self, "joint_qc")

    def recipe(self, resolve=None):
        return CollisionRecipe(
            _one(self, "Geometry", resolve, GeometryRecipe, required=True),
            self.mass, self.concave, self.mode,
            _text_or_string(self.joint_qc_text, self.joint_qc))


def _bone_space(armature, bone_name, world, label):
    """Position and QC angles (pitch, yaw, roll) of a world matrix in the rest space of the bone."""
    if armature is not None:
        bone = armature.data.bones.get(bone_name)
        if bone is None:
            raise ValueError(f"{label}: bone {bone_name!r} is not in armature {armature.name!r}")
        world = (armature.matrix_world @ bone.matrix_local).inverted() @ world
    location, rotation, _ = world.decompose()
    # QC angles are pitch, yaw, roll: turns around Y, Z and X.
    matrix = rotation.to_matrix()
    angles = rotation.to_euler('XYZ')
    roll, pitch, yaw = angles.x, angles.y, angles.z
    if abs(cos(pitch)) < 1e-3:
        # Pitched straight up or down (within float32 noise, ~0.06 degrees), any yaw and roll adding up to the same
        # turn are equal: keep it all in yaw, as QC authors write it (an upright head bone facing forward: -90 -90 0,
        # not -90 0 -90)
        roll, yaw = 0.0, atan2(-matrix[0][1], matrix[1][1])
    else:
        # The same rotation is also (roll + 180, 180 - pitch, yaw + 180); write the smaller (-90.5 -90 0, not
        # -89.5 90 180)
        other = [(angle + pi) % (2 * pi) - pi for angle in (roll + pi, pi - pitch, yaw + pi)]
        if sum(map(abs, other)) < sum(map(abs, (roll, pitch, yaw))) - 1e-6:
            roll, pitch, yaw = other
    return tuple(location), tuple(degrees(angle) + 0.0 for angle in (pitch, yaw, roll))


def _eye_attachments(models, eye_position):
    """Attachments for the eyes: ``eyes``, the one the engine aims the eyes from (C_BaseAnimating looks it up by
    name), and one per eyeball named after it (``lefteye`` / ``righteye``), on the bone shared by the eyeballs' bones
    (the head, not an eye bone that may turn). ``eyes`` sits at the eye position (usually the bridge of the nose),
    +X from between the eyeballs toward it; without one, between the eyeballs, +X along the model's forward
    (Blender -Y, the eyeballs' forward). +Z stays as near the model's up as +X allows. Each eye's attachment has the
    same rotation and the same offset from its eyeball as ``eyes`` from between them."""
    eyes = [(entry, eye) for entry in models for eye in entry.eyeballs]
    if not eyes:
        return ()
    entry, first = eyes[0]
    between = sum((Vector(eye.position) for _, eye in eyes), Vector()) / len(eyes)
    center = Vector(eye_position) if eye_position is not None else between
    rig = resolve_geometry_rig(entry.geometry.source, entry.geometry.rig)
    bone = first.bone
    if rig is not None and all(eye.bone in rig.data.bones for _, eye in eyes):
        shared = [rig.data.bones[first.bone], *rig.data.bones[first.bone].parent_recursive]
        for _, eye in eyes[1:]:
            chain = {item.name for item in (rig.data.bones[eye.bone], *rig.data.bones[eye.bone].parent_recursive)}
            shared = [item for item in shared if item.name in chain]
        if shared:
            bone = shared[0].name
    aim = eyes_attachment_aim([eye for _, eye in eyes], eye_position)
    forward = Vector(aim if aim is not None else (0.0, -1.0, 0.0))
    up = Vector((0.0, 0.0, 1.0))
    up -= forward * up.dot(forward)
    if up.length < 1e-6:  # aimed straight up or down: +Z toward the model's back or front
        up = Vector((0.0, 1.0, 0.0)) - forward * forward.y
    up.normalize()
    frame = Matrix((forward, up.cross(forward), up)).transposed().to_4x4()
    offset = center - between
    result = []
    for name, point in (("eyes", center), *((eye.name, Vector(eye.position) + offset) for _, eye in eyes)):
        position, rotation = _bone_space(rig, bone, Matrix.Translation(point) @ frame, f"Eyeball {first.name!r}")
        result.append(AttachmentRecipe(name, bone, position, rotation))
    return tuple(result)


class SourceIOPropAttachmentNode(_PropNode, Node):
    bl_idname = "SourceIOPropAttachmentNode"
    bl_label = "Attachment"

    attachment_name: bpy.props.StringProperty(name="Name")
    armature: bpy.props.PointerProperty(
        name="Armature", type=bpy.types.Object,
        poll=lambda self, obj: obj.type == "ARMATURE",
        description="Used to pick the bone and to place the empty relative "
                    "to it")
    bone: bpy.props.StringProperty(name="Bone", default="root")
    empty: bpy.props.PointerProperty(
        name="Empty", type=bpy.types.Object,
        description="Object marking the attachment; its rest pose transform "
                    "relative to the bone replaces Position and Rotation")
    position: bpy.props.FloatVectorProperty(
        name="Position", size=3, subtype="TRANSLATION")
    rotation: bpy.props.FloatVectorProperty(
        name="Rotation", size=3, subtype="EULER",
        description="QC angles: pitch (around Y), yaw (around Z) and roll "
                    "(around X)")

    def init(self, context):
        self.width = 220
        self.outputs.new("SourceIOPropAttachmentSocket", "Attachment")

    def draw_buttons(self, context, layout):
        layout.prop(self, "attachment_name")
        layout.prop(self, "armature")
        if self.armature is not None:
            layout.prop_search(self, "bone", self.armature.data, "bones")
        else:
            layout.prop(self, "bone")
        layout.prop(self, "empty")
        if self.empty is None:
            layout.prop(self, "position")
            column = layout.column(align=True)
            column.label(text="Rotation")
            for index, label in enumerate(("Pitch", "Yaw", "Roll")):
                column.prop(self, "rotation", index=index, text=label)
            layout.operator(
                "sourceio.spawn_attachment_empty", icon='EMPTY_ARROWS'
            ).node_name = self.name

    def _empty_transform(self):
        """Position and QC angles of the empty in the space of the bone."""
        armature = self.armature
        parent = self.empty.parent
        if armature is None and parent is not None and (
                parent.type == 'ARMATURE'):
            armature = parent
        if armature is None:
            armature = _connected_armature(self.id_data, self)
        return _bone_space(armature, self.bone.strip(), rest_world_matrix(self.empty), self.name)

    def recipe(self, resolve=None):
        if self.empty is not None:
            position, rotation = self._empty_transform()
        else:
            position = tuple(self.position)
            rotation = tuple(degrees(angle) for angle in self.rotation)
        return AttachmentRecipe(self.attachment_name.strip(),
                                self.bone.strip(), position, rotation)


def spawn_attachment_empty(tree, node, scene):
    """Create the empty of an Attachment node at its Position and Rotation,
    parented to its bone when the armature has it.
    """
    armature = node.armature or _connected_armature(tree, node)
    bone = None
    if armature is not None:
        node.armature = armature
        bone = armature.data.bones.get(node.bone.strip())
    pitch, yaw, roll = node.rotation
    rest = Matrix.Translation(node.position) @ Euler(
        (roll, pitch, yaw), 'XYZ').to_matrix().to_4x4()
    empty = bpy.data.objects.new(
        node.attachment_name.strip() or "attachment", None)
    empty.empty_display_type = 'ARROWS'
    collections = (armature.users_collection if armature else ()) or (
        scene.collection,)
    for collection in collections:
        collection.objects.link(empty)
    if bone is not None:
        empty.empty_display_size = max(bone.length * 0.5, 1e-3)
        _attach_to_bone(empty, armature, bone.name,
                        armature.matrix_world @ bone.matrix_local @ rest)
    else:
        empty.matrix_basis = rest
    node.empty = empty
    return empty


class SourceIO_OP_SpawnAttachmentEmpty(Operator):
    bl_idname = "sourceio.spawn_attachment_empty"
    bl_label = "Create empty"
    bl_description = (
        "Create an empty at the attachment's Position and Rotation and use "
        "it instead. It is parented to the bone when the armature (the "
        "node's, or the rig of the connected model output) has that bone")
    bl_options = {'REGISTER', 'UNDO'}
    node_name: bpy.props.StringProperty()

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return bool(space and space.type == 'NODE_EDITOR' and
                    space.edit_tree and
                    space.edit_tree.bl_idname == 'sourceio.model_definition')

    _node_type = SourceIOPropAttachmentNode
    _node_label = 'an Attachment'

    def execute(self, context):
        tree = context.space_data.edit_tree
        node = tree.nodes.get(self.node_name) or context.active_node
        if not isinstance(node, self._node_type):
            self.report({'ERROR'}, f'Select {self._node_label} node')
            return {'CANCELLED'}
        if node.empty is not None:
            self.report({'ERROR'}, f'{node.name} already uses an empty')
            return {'CANCELLED'}
        empty = self.spawn(tree, node, context.scene)
        if empty.parent is not None:
            self.report({'INFO'}, f'Created {empty.name} on bone '
                                  f'{empty.parent_bone}')
        else:
            self.report({'WARNING'},
                        f'Created {empty.name} unparented: no armature '
                        f'with bone {node.bone.strip()!r}')
        return {'FINISHED'}

    @staticmethod
    def spawn(tree, node, scene):
        return spawn_attachment_empty(tree, node, scene)


def spawn_eyeball_empty(tree, node, scene):
    """Create a sphere empty the size of an Eyeball node's eye at its Position, parented to its bone when the armature
    has it; the node then takes its center and diameter from the empty.
    """
    armature = node.armature or _connected_armature(tree, node)
    bone = None
    if armature is not None:
        node.armature = armature
        bone = armature.data.bones.get(node.bone.strip())
    empty = bpy.data.objects.new(node.eyeball_name.strip() or "eyeball", None)
    empty.empty_display_type = 'SPHERE'
    empty.empty_display_size = max(node.diameter / 2, 1e-3)
    for collection in (armature.users_collection if armature else ()) or (scene.collection,):
        collection.objects.link(empty)
    rest = Matrix.Translation(node.position)
    if bone is not None:
        _attach_to_bone(empty, armature, bone.name, rest)
    else:
        empty.matrix_basis = rest
    node.empty = empty
    node.diameter_from_empty = True
    return empty


class SourceIO_OP_SpawnEyeballEmpty(SourceIO_OP_SpawnAttachmentEmpty):
    bl_idname = "sourceio.spawn_eyeball_empty"
    bl_label = "Create empty"
    bl_description = (
        "Create a sphere empty at the eyeball's Position, sized by its Diameter, and use it for both. It is "
        "parented to the bone when the armature (the node's, or the rig of the connected model output) has that "
        "bone")
    _node_type = SourceIOEyeballNode
    _node_label = 'an Eyeball'

    @staticmethod
    def spawn(tree, node, scene):
        return spawn_eyeball_empty(tree, node, scene)


# Custom property marking the empty "Place eye position" created; only that one is deleted when storing.
EYE_POSITION_TAG = "sourceio_eye_position"


def toggle_eye_position_empty(tree, output, scene):
    """Place, then store a model output's eye position (the eyes attachment and $eyeposition).

    Placing creates an empty between the output's eyeballs (at the Eye position object, or Eye position, when set),
    parented to the first eyeball's bone when its armature has that bone, and uses it. Storing (the Eye position
    object is that empty) keeps its rest position in Eye position, turns $eyeposition on and deletes the empty.
    Returns the created empty, or None after storing.
    """
    empty = output.eye_position_empty
    if empty is not None and empty.get(EYE_POSITION_TAG):
        output.eye_position = rest_world_matrix(empty).translation
        output.eye_position_empty = None
        bpy.data.objects.remove(empty, do_unlink=True)
        output.use_eye_position = True
        return None
    from ..build_graph import _upstream_nodes
    upstream = set(_upstream_nodes(output))
    eyes = [node for node in tree.nodes if isinstance(node, SourceIOEyeballNode) and node in upstream]
    centers = [rest_world_matrix(node.empty).translation if node.empty else Vector(node.position) for node in eyes]
    if empty is not None:  # an object the user picked: start from it, never delete it
        point = rest_world_matrix(empty).translation
    elif output.use_eye_position or not centers:
        point = Vector(output.eye_position)
    else:
        point = sum(centers, Vector()) / len(centers)
    armature = bone = None
    if eyes:
        armature = eyes[0].armature or _connected_armature(tree, eyes[0])
        bone = armature.data.bones.get(eyes[0].bone.strip()) if armature is not None else None
    empty = bpy.data.objects.new("eye position", None)
    empty[EYE_POSITION_TAG] = True
    empty.empty_display_type = 'PLAIN_AXES'
    empty.empty_display_size = max((eyes[0].diameter if eyes else 0.0) / 2, 1e-3)
    empty.show_in_front = True
    for collection in (armature.users_collection if armature else ()) or (scene.collection,):
        collection.objects.link(empty)
    if bone is not None:
        _attach_to_bone(empty, armature, bone.name, Matrix.Translation(point))
    else:
        empty.matrix_basis = Matrix.Translation(point)
    output.eye_position_empty = empty
    return empty


class SourceIO_OP_PlaceEyePosition(Operator):
    bl_idname = "sourceio.place_eye_position"
    bl_label = "Place eye position"
    bl_description = (
        "Create an empty between the eyeballs to place the eye position in the viewport (usually on the bridge of "
        "the nose): the eyes attachment sits there, facing it from between the eyes, and $eyeposition copies it. "
        "Press again to store its position and delete the empty")
    bl_options = {'REGISTER', 'UNDO'}
    node_name: bpy.props.StringProperty()

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return bool(space and space.type == 'NODE_EDITOR' and space.edit_tree and
                    space.edit_tree.bl_idname == 'sourceio.model_definition')

    def execute(self, context):
        tree = context.space_data.edit_tree
        node = tree.nodes.get(self.node_name) or context.active_node
        if not isinstance(node, SourceIOPropModelNode):
            self.report({'ERROR'}, 'Select a model output node')
            return {'CANCELLED'}
        empty = toggle_eye_position_empty(tree, node, context.scene)
        if empty is None:
            self.report({'INFO'}, 'Eye position stored: ({:.4g}, {:.4g}, {:.4g})'.format(*node.eye_position))
        else:
            self.report({'INFO'}, f'Move {empty.name} to the eye position, then press again')
        return {'FINISHED'}


class SourceIOPropHitboxNode(_PropNode, Node):
    bl_idname = "SourceIOPropHitboxNode"
    bl_label = "Hitbox"

    group: bpy.props.IntProperty(name="Group", min=0)
    bone: bpy.props.StringProperty(name="Bone", default="root")
    minimum: bpy.props.FloatVectorProperty(name="Minimum", size=3)
    maximum: bpy.props.FloatVectorProperty(name="Maximum", size=3)

    def init(self, context):
        self.outputs.new("SourceIOPropHitboxSocket", "Hitbox")

    def draw_buttons(self, context, layout):
        for prop in ("group", "bone", "minimum", "maximum"):
            layout.prop(self, prop)

    def recipe(self, resolve=None):
        return HitboxRecipe(self.group, self.bone.strip(),
                            tuple(self.minimum), tuple(self.maximum))


class SourceIOPropIdleNode(_PropNode, Node):
    bl_idname = "SourceIOPropIdleNode"
    bl_label = "Idle sequence"

    sequence_name: bpy.props.StringProperty(name="Sequence name",
                                            default="idle")
    fps: bpy.props.FloatProperty(name="FPS", default=1.0, min=0.001)

    def init(self, context):
        self.inputs.new("SourceIOObjectSocket", "Geometry")
        self.outputs.new("SourceIOPropIdleSocket", "Idle")

    def draw_buttons(self, context, layout):
        layout.prop(self, "sequence_name")
        layout.prop(self, "fps")

    def recipe(self, resolve=None):
        return IdleRecipe(self.sequence_name.strip(),
                          _one(self, "Geometry", resolve, GeometryRecipe),
                          self.fps)


class SourceIOBoneNamesSocket(_PropSocket):
    bl_idname = "SourceIOBoneNamesSocket"
    bl_label = "Bone names"


class SourceIOBoneRenameNode(_PropNode, Node):
    bl_idname = "SourceIOBoneRenameNode"
    bl_label = "Bone rename table"

    table: bpy.props.PointerProperty(
        name="Rename table", type=bpy.types.Text,
        description="Lines of 'Blender name = exported name'")

    def init(self, context):
        self.width = 220
        self.outputs.new("SourceIOBoneNamesSocket", "Bone names")

    def draw_buttons(self, context, layout):
        layout.prop(self, "table")
        layout.operator("sourceio.generate_bone_table",
                        icon='FILE_REFRESH').rename_node = self.name

    def recipe(self, resolve=None):
        if self.table is None:
            raise ValueError(f"{self.name}: assign or generate a rename table")
        try:
            return BoneRenameRecipe(parse_bone_table(self.table.as_string()))
        except ValueError as exc:
            raise ValueError(
                f"{self.name} ({self.table.name}): {exc}") from exc


class SourceIOPropRawQcNode(_PropNode, Node):
    bl_idname = "SourceIOPropRawQcNode"
    bl_label = "Raw QC"

    snippet: bpy.props.StringProperty(
        name="QC lines",
        description="Emitted verbatim after typed directives")
    snippet_text: bpy.props.PointerProperty(name="QC text block",
                                            type=bpy.types.Text)

    def init(self, context):
        self.outputs.new("SourceIOPropRawQcSocket", "QC")

    def draw_buttons(self, context, layout):
        layout.prop(self, "snippet_text")
        if self.snippet_text is None:
            layout.prop(self, "snippet", text="Line")

    def recipe(self, resolve=None):
        return RawQcRecipe(_text_or_string(self.snippet_text, self.snippet))


def _compiled_preview():
    from .. import compiled_preview
    return compiled_preview


class SourceIOPropModelNode(_PropNode, Node):
    bl_idname = "SourceIOPropModelNode"
    bl_label = "Source 1 model output"

    model_path: bpy.props.StringProperty(
        name="Model path", description="Game-relative models/.../*.mdl")
    mostlyopaque: bpy.props.BoolProperty(name="$mostlyopaque", default=True)
    ambientboost: bpy.props.BoolProperty(name="$ambientboost", default=True)
    static_prop: bpy.props.BoolProperty(name="$staticprop")
    material_dirs: bpy.props.StringProperty(
        name="$cdmaterials paths",
        description="One material-root-relative path per line")
    material_dirs_text: bpy.props.PointerProperty(
        name="$cdmaterials text block", type=bpy.types.Text)
    content_root: bpy.props.StringProperty(name="Content root",
                                           subtype="DIR_PATH")
    game_root: bpy.props.StringProperty(name="Game root", subtype="DIR_PATH")
    geometry_format: bpy.props.EnumProperty(name="Geometry format", items=(
        ("DMX", "DMX", "Export DMX using SourceIO's native exporter"),
        ("SMD", "SMD", "Export SMD using SourceIO's native exporter"),
    ), default="DMX")
    dmx_encoding_version: bpy.props.EnumProperty(
        name="DMX encoding version", items=(
            ("2", "2", ""), ("3", "3", ""), ("4", "4", ""), ("5", "5", ""),
        ), default="2")
    dmx_model_version: bpy.props.EnumProperty(
        name="DMX model version", items=(
            ("1", "1", ""), ("15", "15", ""), ("18", "18", ""),
        ), default="1")
    dmx_trim_weights: bpy.props.BoolProperty(
        name="Limit weights to 3 bones", default=True,
        description="Keep the three strongest bone weights of every vertex "
                    "and renormalize, as Source 1 studiomdl skins with at "
                    "most three bones. Off writes every weight untrimmed")
    dmx_up_axis: bpy.props.EnumProperty(name="Geometry up axis", items=(
        ("Z", "Z up", "Blender coordinates"),
        ("Y", "Y up", "Rotate Blender Z-up coordinates to Y-up"),
    ), default="Z")
    native_settings_confirmed: bpy.props.BoolProperty(
        name="Native settings reviewed",
        description="Confirm up axis, collection merge and triangulation "
                    "(and DMX version for DMX graphs) after migration from "
                    "BST",
        default=False)
    compiler_backend: bpy.props.EnumProperty(name="Compiler backend", items=(
        ("COMMAND", "Custom command",
         "Invoke configured compiler command without a shell"),
        ("STUDIOMDL", "Blender Source Tools",
         "Use Blender Source Tools' Windows studiomdl.exe backend"),
        ("BUILTIN", "Built-in studiomdl",
         "Compile inside Blender with SourceIO's bundled studiomdl; needs no external tools or Wine"),
        ("DIRECT", "Direct export (built-in)",
         "Build the model in memory and compile it with SourceIO's bundled studiomdl: no QC or mesh files are "
         "written. Use Check direct export for what it can't build yet"),
    ), default="COMMAND")
    # Last direct export check: one "SEVERITY\tmessage" line per issue
    direct_issues: bpy.props.StringProperty()
    direct_checked: bpy.props.BoolProperty()
    texture_issues: bpy.props.StringProperty()
    fit_weight_poses: bpy.props.IntProperty(
        name="Fit weight poses", default=24, min=0, soft_max=200,
        description="Built-in and direct export: sample poses for both fitting and testing "
                    "vertex weights. 0 turns fitting off")
    compiler_command: bpy.props.StringProperty(
        name="Compiler command",
        description="Argument template with {game} and {qc}")
    bst_engine_root: bpy.props.StringProperty(name="BST engine root",
                                              subtype="DIR_PATH")
    auto_idle: bpy.props.BoolProperty(name="Simple idle sequence",
                                      default=True)
    use_export_cache: bpy.props.BoolProperty(
        name="Use export cache", default=True,
        description="Only re-export meshes and textures whose inputs "
                    "changed since the last export (fingerprints are kept "
                    "in <model>.sourceio-cache.json next to the QC). Direct "
                    "export writes no meshes: there it only skips encoding "
                    "VTFs that are unchanged on disk")
    keep_existing_vmts: bpy.props.BoolProperty(
        name="Keep existing VMTs",
        description="Leave VMT files already on disk as they are, so hand edits survive an "
                    "export; textures are still written, and missing VMTs are created")
    model_scale: bpy.props.FloatProperty(
        name="Model scale", default=1.0, min=1e-6, soft_min=0.001,
        soft_max=1000.0, precision=4,
        description="Multiplies every exported position, bone offset, shape "
                    "delta, attachment and hitbox (Blender units to Source "
                    "units, e.g. 39.37 for metres to inches). Not QC $scale")
    use_eye_position: bpy.props.BoolProperty(
        name="$eyeposition", default=False,
        description="Set the point the model looks from (default: the model origin). With eyeballs, the eyes "
                    "attachment sits there too, facing it from between the eyes")
    eye_position_empty: bpy.props.PointerProperty(
        name="Eye position object", type=bpy.types.Object,
        description="Object at the eye position; its rest pose world location replaces Eye position")
    eye_position: bpy.props.FloatVectorProperty(
        name="Eye position", size=3, subtype="TRANSLATION",
        description="Eye position in world space (model scale applies)")
    use_max_eye_deflection: bpy.props.BoolProperty(
        name="$maxeyedeflection", default=False,
        description="Limit how far the eyeballs turn to look at a target")
    max_eye_deflection: bpy.props.FloatProperty(
        name="Max eye deflection", default=30.0, min=0.0, max=180.0,
        description="Degrees the eyes may turn from straight ahead")
    eye_range: bpy.props.FloatProperty(
        name="Eye range", default=45.0, min=1.0, max=180.0,
        description="How far eyes_updown and eyes_rightleft turn the eyes, +- degrees")
    show_compiled_preview: bpy.props.BoolProperty(
        name="Show compiled model", default=False,
        update=lambda self, context: _compiled_preview().preview_toggled(self, context),
        description="Render the last compiled model with HLMV in the 3D view, posed by the armature and flexed "
                    "by the controller sliders, in place of the exported meshes (hidden meanwhile); refreshed by "
                    "Compile. The 3D view sidebar edits its materials")
    compiled_preview_jiggle: bpy.props.BoolProperty(
        name="Simulate jiggle bones", default=False,
        update=lambda self, context: _compiled_preview().jiggle_toggled(self, context),
        description="Let HLMV spring the jiggle bones on top of the Blender pose in real time")
    compiled_preview_error: bpy.props.StringProperty()

    def init(self, context):
        self.width = 290
        self.native_settings_confirmed = True
        self.inputs.new("SourceIOModelEntrySocket", "Models",
                        use_multi_input=True)
        self.inputs.new("SourceIOMaterialSocket", "Materials",
                        use_multi_input=True)
        for socket_id, name in (
            ("SourceIOBodygroupSocket", "Bodygroups"),
            ("SourceIOSkinGroupSocket", "Skin families"),
            ("SourceIOPropLodSocket", "LODs"),
            ("SourceIOPropAttachmentSocket", "Attachments"),
            ("SourceIOPropHitboxSocket", "Hitboxes"),
            ("SourceIOPropRawQcSocket", "Raw QC"),
        ):
            self.inputs.new(socket_id, name, use_multi_input=True)
        self.inputs.new("SourceIOFlexRulesSocket", "Flex Rules",
                        use_multi_input=True)
        self.inputs.new("SourceIOPropCollisionSocket", "Collision")
        self.inputs.new("SourceIOPropIdleSocket", "Idle")
        self.inputs.new("SourceIOBoneNamesSocket", "Bone names")
        self.inputs.new("SourceIOSfmRigSocket", "SFM rig")
        self.inputs.new("SourceIOProceduralBoneSocket", "Procedural bones", use_multi_input=True)
        dedupe_inputs(self)

    def draw_buttons(self, context, layout):
        for prop in ("model_path", "model_scale", "static_prop", "mostlyopaque",
                     "ambientboost", "material_dirs_text"):
            layout.prop(self, prop)
        if self.material_dirs_text is None:
            layout.prop(self, "material_dirs")
        layout.prop(self, "use_eye_position")
        if self.use_eye_position:
            layout.prop(self, "eye_position_empty")
            if self.eye_position_empty is None:
                layout.prop(self, "eye_position")
        if any(isinstance(node, SourceIOEyeballNode) for node in self.id_data.nodes):
            placing = self.eye_position_empty is not None and bool(self.eye_position_empty.get(EYE_POSITION_TAG))
            layout.operator("sourceio.place_eye_position", icon='CHECKMARK' if placing else 'EMPTY_AXIS',
                            text="Store eye position" if placing else "Place eye position").node_name = self.name
            own_eyes = any(isinstance(node, SourceIOPropAttachmentNode)
                           and node.attachment_name.strip().casefold() == "eyes" for node in self.id_data.nodes)
            if not self.use_eye_position and not own_eyes:
                layout.label(text="No eye position: eyes attachment between the eyes", icon='ERROR')
            layout.prop(self, "eye_range")
        layout.prop(self, "use_max_eye_deflection")
        if self.use_max_eye_deflection:
            layout.prop(self, "max_eye_deflection")
        for prop in ("auto_idle", "content_root", "game_root",
                     "geometry_format", "use_export_cache", "keep_existing_vmts",
                     "compiler_backend"):
            if prop == "geometry_format" and self.compiler_backend == "DIRECT":
                continue
            if prop == "use_export_cache" and self.compiler_backend == "DIRECT":
                layout.prop(self, prop, text="Skip unchanged textures")
            else:
                layout.prop(self, prop)
        # The built-in studiomdl uses fixed DMX settings (see BUILTIN_DMX_VERSIONS); direct export writes no meshes
        if self.compiler_backend == "DIRECT":
            layout.label(text="Mesh format and DMX settings don't apply", icon="INFO")
        elif self.geometry_format == "DMX" and self.compiler_backend != "BUILTIN":
            layout.prop(self, "dmx_encoding_version")
            layout.prop(self, "dmx_model_version")
            layout.prop(self, "dmx_trim_weights")
        layout.prop(self, "dmx_up_axis")
        if not self.native_settings_confirmed:
            layout.prop(self, "native_settings_confirmed")
        if self.compiler_backend in {"BUILTIN", "DIRECT"}:
            layout.prop(self, "fit_weight_poses")
        if self.compiler_backend == "COMMAND":
            layout.prop(self, "compiler_command")
        elif self.compiler_backend == "STUDIOMDL":
            layout.prop(self, "bst_engine_root")
        elif self.compiler_backend == "DIRECT":
            self._draw_direct_issues(layout)
        if self.texture_issues:
            box = layout.box()
            box.label(text="Last texture export:", icon="ERROR")
            for message in self.texture_issues.splitlines():
                column = box.column(align=True)
                for index, part in enumerate(textwrap.wrap(message, 48)):
                    column.label(text=part, icon="ERROR" if index == 0 else "BLANK1")
        for operator in ("sourceio.preview_export_graph",
                         "sourceio.export_model_graph",
                         "sourceio.export_model_meshes",
                         "sourceio.export_model_materials",
                         "sourceio.compile_model_graph",
                         "sourceio.package_model"):
            layout.operator(operator).output_node = self.name
        row = layout.row(align=True)
        row.prop(self, "show_compiled_preview", toggle=True, icon='HIDE_OFF')
        row.prop(self, "compiled_preview_jiggle", toggle=True, text="", icon='FORCE_HARMONIC')
        if self.compiled_preview_error:
            for index, part in enumerate(textwrap.wrap(self.compiled_preview_error, 48)):
                layout.label(text=part, icon="ERROR" if index == 0 else "BLANK1")

    def recipe(self, resolve=None):
        return collect_model(self, resolve)

    def _draw_direct_issues(self, layout):
        box = layout.box()
        box.operator("sourceio.check_direct_export").output_node = self.name
        if not self.direct_checked:
            return
        if not self.direct_issues:
            box.label(text="Last check: no issues", icon="CHECKMARK")
            return
        for line in self.direct_issues.splitlines():
            severity, _, message = line.partition("\t")
            column = box.column(align=True)
            # Errors red; warnings with the warning icon
            column.alert = severity == "ERROR"
            for index, part in enumerate(textwrap.wrap(message, 48)):
                column.label(text=part, icon=("CANCEL" if severity == "ERROR" else "ERROR") if index == 0
                             else "BLANK1")


def dedupe_inputs(node):
    """Keep the last input of each name, moving links of earlier copies.

    Adding the first socket in ``init`` runs the tree update, whose migration then adds sockets that ``init`` creates
    again later.
    """
    tree = node.id_data
    kept = {}
    for socket in reversed(node.inputs[:]):
        target = kept.setdefault(socket.name, socket)
        if target == socket:
            continue
        for link in sorted(socket.links,
                           key=lambda item: item.multi_input_sort_id):
            tree.links.new(link.from_socket, target)
        node.inputs.remove(socket)


def collect_model(output_node: SourceIOPropModelNode, resolve) -> ModelRecipe:
    """Resolve one output; callback receives each upstream output socket."""
    from ..flex_graph import bind_flex_rules
    models = _many(output_node, "Models", resolve, ModelEntryRecipe)
    bodygroups = _many(output_node, "Bodygroups", resolve, BodygroupRecipe)
    shared = (_many(output_node, "Flex Rules", resolve, FlexRuleSetRecipe)
              if output_node.inputs.get("Flex Rules") else ())
    models, flex_entries = bind_flex_rules(models, shared, bodygroups)
    renames = (_one(output_node, "Bone names", resolve, BoneRenameRecipe)
               if output_node.inputs.get("Bone names") else None)
    sfm_rig = (_one(output_node, "SFM rig", resolve, IKRigRecipe)
               if output_node.inputs.get("SFM rig") else None)
    procedural = (
        _many(output_node, "Procedural bones", resolve, (HelperBoneRecipe, JiggleBoneRecipe, AxisInterpRecipe, AimRecipe))
        if output_node.inputs.get("Procedural bones") else ())
    procedural_bones = tuple(item for item in procedural if isinstance(item, HelperBoneRecipe))
    jiggle_bones = tuple(item for item in procedural if isinstance(item, JiggleBoneRecipe))
    idle = _one(output_node, "Idle", resolve, IdleRecipe)
    if idle is None and output_node.auto_idle:
        idle = IdleRecipe()
    eye_position = None
    if output_node.use_eye_position:
        eye_position = (tuple(rest_world_matrix(output_node.eye_position_empty).translation)
                        if output_node.eye_position_empty is not None else tuple(output_node.eye_position))
    attachments = _many(output_node, "Attachments", resolve, AttachmentRecipe)
    taken = {item.name.casefold() for item in attachments}  # an Attachment node of the same name wins
    for item in _eye_attachments(models, eye_position):
        if item.name.casefold() not in taken:
            taken.add(item.name.casefold())
            attachments += (item,)
    result = ModelRecipe(
        model_path=output_node.model_path.strip().replace('\\', '/'), models=models,
        mostlyopaque=output_node.mostlyopaque,
        ambientboost=output_node.ambientboost,
        material_dirs=_material_dirs(output_node),
        bodygroups=bodygroups, flex_entries=flex_entries,
        scale=output_node.model_scale,
        bone_names=renames.names if renames else (),
        skinfamilies=_many(output_node, "Skin families", resolve,
                           SkinFamilyRecipe),
        lods=_many(output_node, "LODs", resolve, LODRecipe),
        collision=_one(output_node, "Collision", resolve, CollisionRecipe),
        attachments=attachments,
        hitboxes=_many(output_node, "Hitboxes", resolve, HitboxRecipe),
        idle=idle,
        raw_snippets=_many(output_node, "Raw QC", resolve, RawQcRecipe),
        sfm_rig=sfm_rig, procedural_bones=procedural_bones, jiggle_bones=jiggle_bones, eye_position=eye_position,
        max_eye_deflection=(output_node.max_eye_deflection if output_node.use_max_eye_deflection else None),
        eye_range=output_node.eye_range,
        static_prop=output_node.static_prop,
        axis_interps=tuple(item for item in procedural if isinstance(item, AxisInterpRecipe)),
        aim_constraints=tuple(item for item in procedural if isinstance(item, AimRecipe)),
    )
    result.geometries()
    return result


# Register sockets before nodes; parent owns insertion into package
# registration.
classes = (
    SourceIO_PG_FlexController,
    SourceIOModelEntrySocket, SourceIOPropLodSocket,
    SourceIOPropCollisionSocket, SourceIOPropAttachmentSocket,
    SourceIOPropHitboxSocket, SourceIOPropIdleSocket, SourceIOPropRawQcSocket,
    SourceIOEyeballSocket,
    SourceIOPropGeometryNode, SourceIOModelEntryNode, SourceIOEyeballNode, SourceIOPropBlankNode,
    SourceIOPropBodygroupNode, SourceIOPropSkinFamilyNode,
    SourceIOPropLodNode, SourceIOPropCollisionNode,
    SourceIOPropAttachmentNode, SourceIO_OP_SpawnAttachmentEmpty, SourceIO_OP_SpawnEyeballEmpty,
    SourceIO_OP_PlaceEyePosition,
    SourceIOPropHitboxNode, SourceIOPropIdleNode,
    SourceIOPropRawQcNode, SourceIOBoneNamesSocket, SourceIOBoneRenameNode,
    SourceIOPropModelNode,
)
