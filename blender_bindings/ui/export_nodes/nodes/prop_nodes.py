"""Prop-only graph nodes. Recipes are inert; the export operator owns every
write.

``resolve(upstream_output_socket)`` must return that socket's
node.recipe(resolve), with reroutes/cycles handled by the graph evaluator.
Multi-input link order is QC order. No legacy node output is interpreted
implicitly.
"""

from math import degrees
from pathlib import PurePosixPath
import re
import textwrap

import bpy
from bpy.types import Node, NodeSocket, PropertyGroup

from SourceIO.blender_bindings.source1.export_graph.resolver import (
    many_inputs, one_input, optional_many, optional_one, text_or_string)
from SourceIO.blender_bindings.source1.model_export.geometry_capture import rest_world_matrix
from SourceIO.blender_bindings.source1.model_export.geometry_rig import resolve_geometry_rig, source_objects
from SourceIO.blender_bindings.source1.model_export.dmx_types import VertexAnimationRange
from SourceIO.blender_bindings.source1.model_export.material_assets import MaterialRecipe
from SourceIO.blender_bindings.source1.model_export.prop_qc import (
    AttachmentRecipe, BLANK, BodygroupRecipe, BoneRenameRecipe, CollisionRecipe, EyeballRecipe, FlexControllerRecipe,
    FlexRuleSetRecipe, GeometryRecipe, HitboxRecipe, IRIS_RATIO, IdleRecipe, LODRecipe, ModelEntryRecipe, RawQcRecipe,
    SkinFamilyRecipe, parse_bone_table)
from SourceIO.blender_bindings.ui.export_nodes.nodes.base_node import SourceIOModelTreeNode as _PropNode


class PropSocket(NodeSocket):
    """Base socket of the model export graph."""

    bl_label = "Model socket"
    color = (0.35, 0.55, 0.75, 1.0)

    def draw(self, context, layout, node, text):
        layout.label(text=text)

    def draw_color(self, context, node):
        return self.color


class SourceIOModelEntrySocket(PropSocket):
    """A $model/$body entry sent to the model output."""

    bl_idname = "SourceIOModelEntrySocket"
    bl_label = "Model entry"


class SourceIOPropLodSocket(PropSocket):
    """A $lod replacement sent to the model output."""

    bl_idname = "SourceIOPropLodSocket"
    bl_label = "LOD"


class SourceIOPropCollisionSocket(PropSocket):
    """A $collisionmodel/$collisionjoints block sent to the model output."""

    bl_idname = "SourceIOPropCollisionSocket"
    bl_label = "Collision"


class SourceIOPropAttachmentSocket(PropSocket):
    """A $attachment sent to the model output."""

    bl_idname = "SourceIOPropAttachmentSocket"
    bl_label = "Attachment"


class SourceIOPropHitboxSocket(PropSocket):
    """A $hbox hitbox sent to the model output."""

    bl_idname = "SourceIOPropHitboxSocket"
    bl_label = "Hitbox"


class SourceIOPropIdleSocket(PropSocket):
    """The idle $sequence sent to the model output."""

    bl_idname = "SourceIOPropIdleSocket"
    bl_label = "Idle sequence"


class SourceIOPropRawQcSocket(PropSocket):
    """Raw QC lines sent to the model output."""

    bl_idname = "SourceIOPropRawQcSocket"
    bl_label = "Raw QC"


class SourceIOEyeballSocket(PropSocket):
    """An eyeball sent to a model entry."""

    bl_idname = "SourceIOEyeballSocket"
    bl_label = "Eyeball"


class SourceIOPropGeometryNode(_PropNode, Node):
    bl_idname = "SourceIOPropGeometryNode"
    bl_label = "Geometry"
    bl_description = "Mesh object or collection to export as DMX/SMD geometry for a model entry, bodygroup or LOD"

    source_type: bpy.props.EnumProperty(name="Source", items=(
        ("OBJECT", "Object", ""), ("COLLECTION", "Collection", "")),
        description="Export a single object or all meshes of a collection as this geometry",
        update=lambda self, context: self._autofill_rig())
    obj: bpy.props.PointerProperty(name="Mesh object", type=bpy.types.Object,
                                   poll=lambda self, obj: obj.type in {'MESH', 'CURVE'},
                                   description="Mesh or curve object to export",
                                   update=lambda self, context: self._autofill_rig())
    collection: bpy.props.PointerProperty(name="Mesh collection", type=bpy.types.Collection,
                                          description="Collection whose mesh and curve objects are exported",
                                          update=lambda self, context: self._autofill_rig())
    rig: bpy.props.PointerProperty(
        name="Rig",
        description="Armature for weighted meshes without an armature "
                    "parent or modifier",
        type=bpy.types.Object, poll=lambda self, obj: obj.type == "ARMATURE")
    auto_rig: bpy.props.PointerProperty(
        type=bpy.types.Object, options={'HIDDEN'},
        description="Armature found automatically from the mesh's armature modifier")
    basename: bpy.props.StringProperty(
        name="Export basename",
        description="Leave blank to use the selected object or collection "
                    "name")
    subdir: bpy.props.StringProperty(
        name="Export subdirectory",
        description="Folder under the model's mesh folder where the geometry file is written")
    auto_merge: bpy.props.BoolProperty(
        name="Auto-merge collection",
        description="Combine collection meshes into one DMX mesh",
        default=False)
    stereo_balance_groups: bpy.props.StringProperty(
        name="Stereo balance groups",
        description="One object_name=vertex_group per line")
    stereo_balance_groups_text: bpy.props.PointerProperty(
        name="Stereo groups Text", type=bpy.types.Text,
        description="Text block with stereo balance lines, used instead of the field above")
    vertex_animation_ranges: bpy.props.StringProperty(
        name="Vertex animation ranges",
        description="One clip start end [sequence] per line; end is "
                    "exclusive")
    vertex_animation_ranges_text: bpy.props.PointerProperty(
        name="Vertex animation Text", type=bpy.types.Text,
        description="Text block with vertex animation lines, used instead of the field above")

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
        row = layout.row(align=True)
        row.prop(self, "rig")
        row.operator_context = 'INVOKE_DEFAULT'
        row.operator("sourceio.create_export_skeleton", text="", icon="BONE_DATA").geometry_node = self.name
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
        source = text_or_string(self.stereo_balance_groups_text,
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
        source = text_or_string(self.vertex_animation_ranges_text,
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


class SourceIOMergeGeometryNode(_PropNode, Node):
    bl_idname = "SourceIOMergeGeometryNode"
    bl_label = "Merge Geometry"
    bl_description = "Join geometry using the same export rig into one mesh without editing the source objects"

    basename: bpy.props.StringProperty(name="Export basename", default="merged")
    subdir: bpy.props.StringProperty(name="Export subdirectory")

    def init(self, context):
        self.inputs.new("SourceIOObjectSocket", "Geometries", use_multi_input=True)
        self.outputs.new("SourceIOObjectSocket", "Geometry")

    def draw_buttons(self, context, layout):
        layout.prop(self, "basename")
        layout.prop(self, "subdir")

    def recipe(self, resolve=None):
        inputs = many_inputs(self, "Geometries", resolve, GeometryRecipe)
        if not inputs:
            raise ValueError(f"{self.name}: connect geometry to merge")
        rig = resolve_geometry_rig(inputs[0].source, inputs[0].rig)
        clips = inputs[0].vertex_animations
        objects = {}
        balances = {}
        for geometry in inputs:
            if resolve_geometry_rig(geometry.source, geometry.rig) != rig:
                raise ValueError(f"{self.name}: all inputs must use the same rig (or all be unrigged)")
            if geometry.vertex_animations != clips:
                raise ValueError(f"{self.name}: all inputs must define identical vertex animation ranges")
            members = [obj for obj in source_objects(geometry.source) if obj.type in {'MESH', 'CURVE'}]
            if not members:
                raise ValueError(f"{self.name}: {geometry.key!r} has no geometry to merge")
            if isinstance(geometry.source, bpy.types.Collection):
                members.sort(key=lambda obj: obj.name)
            groups = dict(geometry.stereo_balance_groups)
            if groups.keys() - {obj.name for obj in members}:
                raise ValueError(f"{self.name}: {geometry.key!r} has stereo balance for a mesh outside that input")
            for obj in members:
                if obj in objects:
                    raise ValueError(f"{self.name}: {obj.name!r} is connected more than once")
                objects[obj] = None
            balances.update(groups)
        return GeometryRecipe(tuple(objects), self.basename.strip(), self.subdir.strip(),
                              rig, tuple(balances.items()), clips, auto_merge=True)


class SourceIO_PG_FlexController(PropertyGroup):
    """One flex controller of a model entry, built from shape keys."""

    raw_name: bpy.props.StringProperty(name="Shape key", description="Shape key driven by this controller")
    second_raw_name: bpy.props.StringProperty(
        name="Second shape key", description="Optional second shape key, for a multi-shape controller")
    stereo: bpy.props.BoolProperty(
        name="Stereo",
        description="Split the controller using DMX balance values")
    eyelid: bpy.props.BoolProperty(name="Eyelid",
                                   description="Enable eyelid tracking")
    minimum: bpy.props.FloatProperty(
        name="Minimum", default=0.0, description="Lowest value of the flex controller slider (flexMin)")
    maximum: bpy.props.FloatProperty(
        name="Maximum", default=1.0, description="Highest value of the flex controller slider (flexMax)")
    wrinkle_scale: bpy.props.FloatProperty(
        name="Wrinkle scale", default=0.0, description="Scale of the wrinkle delta written for the shape key")
    second_wrinkle_scale: bpy.props.FloatProperty(
        name="Second wrinkle scale", default=0.0,
        description="Scale of the wrinkle delta written for the second shape key")


class SourceIOModelEntryNode(_PropNode, Node):
    bl_idname = "SourceIOModelEntryNode"
    bl_label = "Model entry"
    bl_description = "One $model or $body line of the QC, with its geometry, eyeballs and flex rules"

    entry_name: bpy.props.StringProperty(
        name="Entry name", default="studio", description="Name written after $model or $body in the QC")
    directive: bpy.props.EnumProperty(name="Directive", items=(
        ("MODEL", "$model", "Model entry"),
        ("BODY", "$body", "Shortcut model entry"),
    ), default="MODEL", description="QC directive used for this entry")
    flex_controller_text: bpy.props.PointerProperty(
        name="DMX flex controllers",
        description="Advanced KeyValues2 flex controller/rule Text",
        type=bpy.types.Text)
    flex_controllers: bpy.props.CollectionProperty(
        type=SourceIO_PG_FlexController,
        description="Flex controllers built directly from shape keys; unused when Flex Rules is linked")
    flex_controller_index: bpy.props.IntProperty(
        default=0, min=0, description="Index of the active flex controller")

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
        flex_rules = optional_one(self, "Flex Rules", resolve, FlexRuleSetRecipe)
        if flex_rules is not None and self.flex_controllers:
            raise ValueError(f"{self.name}: remove direct flex controllers "
                             f"before using Flex Rules")
        controls = ()
        if flex_rules is None:
            controls = tuple(self._controller(item)
                             for item in self.flex_controllers)
        eyeballs = optional_many(self, "Eyeballs", resolve, EyeballRecipe)
        return ModelEntryRecipe(
            self.entry_name.strip(),
            one_input(self, "Geometry", resolve, GeometryRecipe, required=True),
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
    bl_description = "Eyeball of a $model entry, written as a QC eyeball line"

    eyeball_name: bpy.props.StringProperty(
        name="Name", default="righteye", description="Name written after eyeball in the QC")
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
    bl_description = "Bodygroup choice that shows nothing (QC blank)"

    def init(self, context):
        self.outputs.new("SourceIOObjectSocket", "Blank")

    def draw_buttons(self, context, layout):
        layout.label(text="Explicit blank choice")

    def recipe(self, resolve=None):
        return BLANK


class SourceIOPropBodygroupNode(_PropNode, Node):
    bl_idname = "SourceIOPropBodygroupNode"
    bl_label = "Bodygroup"
    bl_description = "A $bodygroup block listing the geometry choices, in order"

    bodygroup_name: bpy.props.StringProperty(
        name="Bodygroup name", description="Name written after $bodygroup in the QC")

    def init(self, context):
        self.inputs.new("SourceIOObjectSocket", "Choices",
                        use_multi_input=True)
        self.outputs.new("SourceIOBodygroupSocket", "Bodygroup")

    def draw_buttons(self, context, layout):
        layout.prop(self, "bodygroup_name")

    def recipe(self, resolve=None):
        return BodygroupRecipe(
            self.bodygroup_name.strip(),
            many_inputs(self, "Choices", resolve, (GeometryRecipe, type(BLANK))))


class SourceIOPropSkinFamilyNode(_PropNode, Node):
    bl_idname = "SourceIOPropSkinFamilyNode"
    bl_label = "Skin family"
    bl_description = "Skin families of the $texturegroup, each a list of replacement materials"

    material_names: bpy.props.StringProperty(
        name="Replacement VMT names (one per line)",
        description="Ordered material names, without .vmt or directories")
    material_names_text: bpy.props.PointerProperty(
        name="Replacement names text", type=bpy.types.Text,
        description="Text block with one replacement VMT name per line, used instead of the field above")

    def init(self, context):
        self.inputs.new("SourceIOMaterialSocket", "Materials",
                        use_multi_input=True)
        self.outputs.new("SourceIOSkinGroupSocket", "Skin family")

    def draw_buttons(self, context, layout):
        layout.prop(self, "material_names_text")
        if self.material_names_text is None:
            layout.prop(self, "material_names", text="Names")

    def recipe(self, resolve=None):
        if (getattr(resolve, 'external_model', False)
                and resolve.links(self.inputs["Materials"])):
            raise ValueError(f"{self.name}: linked VMT materials are Source 1 only; use named replacements")
        linked = many_inputs(self, "Materials", resolve, MaterialRecipe)
        if linked:
            return SkinFamilyRecipe(tuple(PurePosixPath(mat.vmt_path).stem
                                          for mat in linked))
        source = text_or_string(self.material_names_text,
                                 self.material_names)
        names = tuple(line.strip() for line in source.splitlines())
        if any(not name or "/" in name or "\\" in name
               or name.lower().endswith(".vmt") for name in names):
            raise ValueError(f"{self.name}: use one bare VMT name per line")
        return SkinFamilyRecipe(names)


class SourceIOPropLodNode(_PropNode, Node):
    bl_idname = "SourceIOPropLodNode"
    bl_label = "LOD"
    bl_description = "Replace one mesh with a cheaper one at a distance ($lod replacemodel or $shadowlod)"

    distance: bpy.props.FloatProperty(
        name="Switch distance", default=20.0, min=0.0,
        description="Distance at which the replacement mesh is used ($lod value)")
    shadow: bpy.props.BoolProperty(
        name="Shadow LOD", default=False, description="Use the replacement mesh for shadows ($shadowlod)")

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
            one_input(self, "Original mesh", resolve, GeometryRecipe,
                 required=True),
            one_input(self, "Replacement mesh", resolve, GeometryRecipe,
                 required=True),
            self.distance, self.shadow)


class SourceIOPropCollisionNode(_PropNode, Node):
    bl_idname = "SourceIOPropCollisionNode"
    bl_label = "Collision"
    bl_description = "Physics mesh of the model ($collisionmodel or $collisionjoints)"

    mass: bpy.props.FloatProperty(
        name="Mass", default=1.0, min=0.0, description="Total mass of the physics model ($mass)")
    concave: bpy.props.BoolProperty(
        name="Concave", description="Keep the collision mesh concave instead of one convex hull ($concave)")
    mode: bpy.props.EnumProperty(name="Mode", items=(
        ("MODEL", "$collisionmodel", "Static collision geometry"),
        ("JOINTS", "$collisionjoints",
         "Per-bone convex hulls for a skinned model"),
    ), default="MODEL", description="Static collision mesh, or per-bone hulls for a skinned model")
    joint_qc: bpy.props.StringProperty(
        name="Joint QC directives",
        description="Optional caller-authored QC directives inside "
                    "$collisionjoints")
    joint_qc_text: bpy.props.PointerProperty(name="Joint QC text block",
                                             type=bpy.types.Text,
                                             description="Text block with joint QC directives, used instead "
                                                         "of the field above")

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
            one_input(self, "Geometry", resolve, GeometryRecipe, required=True),
            self.mass, self.concave, self.mode,
            text_or_string(self.joint_qc_text, self.joint_qc))


class SourceIOPropAttachmentNode(_PropNode, Node):
    bl_idname = "SourceIOPropAttachmentNode"
    bl_label = "Attachment"
    bl_description = "Named point on a bone that the game uses to attach effects or other models ($attachment)"

    attachment_name: bpy.props.StringProperty(name="Name", description="Name written after $attachment in the QC")
    armature: bpy.props.PointerProperty(
        name="Armature", type=bpy.types.Object,
        poll=lambda self, obj: obj.type == "ARMATURE",
        description="Used to pick the bone and to place the empty relative "
                    "to it")
    bone: bpy.props.StringProperty(name="Bone", default="root", description="Bone the attachment follows")
    empty: bpy.props.PointerProperty(
        name="Empty", type=bpy.types.Object,
        description="Object marking the attachment; its rest pose transform "
                    "relative to the bone replaces Position and Rotation")
    position: bpy.props.FloatVectorProperty(
        name="Position", size=3, subtype="TRANSLATION",
        description="Attachment offset from the bone, in Source units (model scale applies)")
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

    def _empty_transform(self, resolve=None):
        """Position and QC angles of the empty in the space of the bone."""
        from SourceIO.blender_bindings.source1.export_graph.model import bone_space, connected_armature
        armature = self.armature
        parent = self.empty.parent
        if armature is None and parent is not None and (
                parent.type == 'ARMATURE'):
            armature = parent
        if armature is None:
            armature = (resolve.attachment_armature if getattr(resolve, 'external_model', False)
                        else connected_armature(self.id_data, self))
        return bone_space(armature, self.bone.strip(), rest_world_matrix(self.empty), self.name)

    def recipe(self, resolve=None):
        if self.empty is not None:
            position, rotation = self._empty_transform(resolve)
        else:
            position = tuple(self.position)
            rotation = tuple(degrees(angle) for angle in self.rotation)
        return AttachmentRecipe(self.attachment_name.strip(),
                                self.bone.strip(), position, rotation)


class SourceIOPropHitboxNode(_PropNode, Node):
    bl_idname = "SourceIOPropHitboxNode"
    bl_label = "Hitbox"
    bl_description = "Axis-aligned hit box on a bone ($hbox)"

    group: bpy.props.IntProperty(
        name="Group", min=0, description="Hit group number, e.g. 0 generic, 1 head, 2 chest ($hbox group)")
    bone: bpy.props.StringProperty(
        name="Bone", default="root", description="Bone the hit box follows")
    minimum: bpy.props.FloatVectorProperty(
        name="Minimum", size=3, description="Corner of the box with the smallest coordinates, in bone space")
    maximum: bpy.props.FloatVectorProperty(
        name="Maximum", size=3, description="Corner of the box with the largest coordinates, in bone space")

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
    bl_description = "Single-frame $sequence that gives the model an idle pose"

    sequence_name: bpy.props.StringProperty(name="Sequence name",
                                            default="idle",
                                            description="Name written after $sequence in the QC")
    fps: bpy.props.FloatProperty(
        name="FPS", default=1.0, min=0.001, description="Frame rate of the idle sequence (fps)")

    def init(self, context):
        self.inputs.new("SourceIOObjectSocket", "Geometry")
        self.outputs.new("SourceIOPropIdleSocket", "Idle")

    def draw_buttons(self, context, layout):
        layout.prop(self, "sequence_name")
        layout.prop(self, "fps")

    def recipe(self, resolve=None):
        return IdleRecipe(self.sequence_name.strip(),
                          one_input(self, "Geometry", resolve, GeometryRecipe),
                          self.fps)


class SourceIOBoneNamesSocket(PropSocket):
    """A table of Blender to exported bone names."""

    bl_idname = "SourceIOBoneNamesSocket"
    bl_label = "Bone names"


class SourceIOBoneRenameNode(_PropNode, Node):
    bl_idname = "SourceIOBoneRenameNode"
    bl_label = "Bone rename table"
    bl_description = "Rename bones on export from a 'Blender name = exported name' table"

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
    bl_description = "QC lines written verbatim into the generated QC"

    snippet: bpy.props.StringProperty(
        name="QC lines",
        description="Emitted verbatim after typed directives")
    snippet_text: bpy.props.PointerProperty(name="QC text block",
                                            type=bpy.types.Text,
                                            description="Text block with QC lines, used instead of the field above")

    def init(self, context):
        self.outputs.new("SourceIOPropRawQcSocket", "QC")

    def draw_buttons(self, context, layout):
        layout.prop(self, "snippet_text")
        if self.snippet_text is None:
            layout.prop(self, "snippet", text="Line")

    def recipe(self, resolve=None):
        return RawQcRecipe(text_or_string(self.snippet_text, self.snippet))


# Operators the model output lists, in order
_EXPORT_OPERATORS = ("sourceio.preview_export_graph", "sourceio.export_model_graph", "sourceio.export_model_meshes",
                     "sourceio.export_model_materials", "sourceio.compile_model_graph", "sourceio.package_model")
# The one setting of the compiler backends that have no more
_BACKEND_PROPS = {"COMMAND": "compiler_command", "STUDIOMDL": "bst_engine_root"}


def _label_wrapped(layout, message, icon="ERROR"):
    """Labels of the message wrapped to the node width, the icon on the first line."""
    for index, part in enumerate(textwrap.wrap(message, 48)):
        layout.label(text=part, icon=icon if index == 0 else "BLANK1")


def _compiled_preview():
    from .. import compiled_preview
    return compiled_preview


def _rig_jiggle():
    from .. import rig_jiggle
    return rig_jiggle


class SourceIOPropModelNode(_PropNode, Node):
    bl_idname = "SourceIOPropModelNode"
    bl_label = "Source 1 model output"
    bl_description = "Final model output: collects the graph into a QC, writes meshes, materials and compiles the MDL"

    model_path: bpy.props.StringProperty(
        name="Model path", description="Game-relative models/.../*.mdl")
    mostlyopaque: bpy.props.BoolProperty(
        name="$mostlyopaque", default=True,
        description="Treat the model as mostly opaque, so it is not depth-sorted as translucent")
    ambientboost: bpy.props.BoolProperty(
        name="$ambientboost", default=True, description="Boost the ambient lighting of the model")
    static_prop: bpy.props.BoolProperty(
        name="$staticprop", description="Make the model a static prop: bones are flattened and it cannot animate")
    material_dirs: bpy.props.StringProperty(
        name="$cdmaterials paths",
        description="One material-root-relative path per line")
    material_dirs_text: bpy.props.PointerProperty(
        name="$cdmaterials text block", type=bpy.types.Text,
        description="Text block with one $cdmaterials path per line, used instead of the field above")
    content_root: bpy.props.StringProperty(
        name="Content root", subtype="DIR_PATH",
        description="Folder where the QC, meshes and materialsrc files are written")
    game_root: bpy.props.StringProperty(
        name="Game root", subtype="DIR_PATH",
        description="Game folder (the one with gameinfo.txt) that receives the compiled model and VMT/VTF files")
    geometry_format: bpy.props.EnumProperty(name="Geometry format", items=(
        ("DMX", "DMX", "Export DMX using SourceIO's native exporter"),
        ("SMD", "SMD", "Export SMD using SourceIO's native exporter"),
    ), default="DMX", description="Mesh file format written for studiomdl")
    dmx_encoding_version: bpy.props.EnumProperty(
        name="DMX encoding version", items=(
            ("2", "2", ""), ("3", "3", ""), ("4", "4", ""), ("5", "5", ""),
        ), default="2", description="DMX file encoding version of the exported meshes")
    dmx_model_version: bpy.props.EnumProperty(
        name="DMX model version", items=(
            ("1", "1", ""), ("15", "15", ""), ("18", "18", ""),
        ), default="1", description="DMX model format version of the exported meshes")
    dmx_trim_weights: bpy.props.BoolProperty(
        name="Limit weights to 3 bones", default=True,
        description="Keep the three strongest bone weights of every vertex "
                    "and renormalize, as Source 1 studiomdl skins with at "
                    "most three bones. Off writes every weight untrimmed")
    dmx_up_axis: bpy.props.EnumProperty(name="Geometry up axis", items=(
        ("Z", "Z up", "Blender coordinates"),
        ("Y", "Y up", "Rotate Blender Z-up coordinates to Y-up"),
    ), default="Z", description="Up axis of the exported geometry; Y up rotates Blender's Z-up coordinates")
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
    ), default="COMMAND", description="Tool used to compile the QC into an MDL")
    # Last direct export check: one "SEVERITY\tmessage" line per issue
    direct_issues: bpy.props.StringProperty(description="Result lines of the last direct export check")
    direct_checked: bpy.props.BoolProperty(description="Whether a direct export check has been run")
    texture_issues: bpy.props.StringProperty(description="Problems reported by the last texture export")
    fit_weight_poses: bpy.props.IntProperty(
        name="Fit weight poses", default=24, min=0, soft_max=200,
        description="Built-in and direct export: sample poses for both fitting and testing "
                    "vertex weights. 0 turns fitting off")
    compiler_command: bpy.props.StringProperty(
        name="Compiler command",
        description="Argument template with {game} and {qc}")
    bst_engine_root: bpy.props.StringProperty(
        name="BST engine root", subtype="DIR_PATH",
        description="Engine bin folder containing studiomdl.exe for the Blender Source Tools backend")
    auto_idle: bpy.props.BoolProperty(
        name="Simple idle sequence", default=True,
        description="Add an idle $sequence from the first model entry's geometry when no Idle node is linked")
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
        description="Show the last compiled model in the 3D view with the chosen renderer (arrow), posed by the "
                    "armature and flexed by the controller sliders, in place of the exported meshes (hidden "
                    "meanwhile); refreshed by Compile. The 3D view sidebar edits its materials")
    compiled_preview_eye_look: bpy.props.BoolProperty(
        name="Eyes look at the view", default=False,
        update=lambda self, context: _compiled_preview().eye_look_toggled(self, context),
        description="Aim the preview's eyes at the 3D view's camera; off, they look where the model's eyes "
                    "attachment points")
    compiled_preview_ambient_occlusion: bpy.props.BoolProperty(
        name="Ambient occlusion", default=False,
        update=lambda self, context: _compiled_preview().ambient_occlusion_toggled(self, context),
        description="SFM's screen-space ambient occlusion (its default radius, strength and bias): darkens "
                    "Phong and EyeRefract materials by their $ambientocclusion")
    compiled_preview_mode: bpy.props.EnumProperty(
        name="Preview renderer", default='HLMV',
        items=(('HLMV', "HLMV preview", "HLMV renders the model offscreen and the 3D view shows its frame"),
               ('GPU', "Preview", "Experimental: Blender's GPU draws the compiled model with SFM's shaders")),
        update=lambda self, context: _compiled_preview().preview_toggled(self, context),
        description="Renderer used to show the compiled model in the 3D view")
    compiled_preview_error: bpy.props.StringProperty(description="Last compiled preview error")
    simulate_rig_jiggle: bpy.props.BoolProperty(
        name="Jiggle the rig", default=False,
        update=lambda self, context: _rig_jiggle().toggled(self, context),
        description="Spring the armature's jiggle bones in the 3D view in real time with Source's own simulation and "
                    "the Jiggle bone nodes' settings, whether or not the timeline plays. Moving the rig or its bones "
                    "swings them; turning this off puts them back")
    rig_jiggle_error: bpy.props.StringProperty(description="Why the rig's jiggle bones don't simulate")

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
        self._draw_eye_settings(layout)
        self._draw_export_settings(layout)
        self._draw_backend_settings(layout)
        if self.texture_issues:
            box = layout.box()
            box.label(text="Last texture export:", icon="ERROR")
            for message in self.texture_issues.splitlines():
                _label_wrapped(box.column(align=True), message)
        for operator in _EXPORT_OPERATORS:
            layout.operator(operator).output_node = self.name
        row = layout.row(align=True)
        mode = self.bl_rna.properties['compiled_preview_mode'].enum_items[self.compiled_preview_mode].name
        row.prop(self, "show_compiled_preview", toggle=True, icon='HIDE_OFF', text=mode)
        row.prop_menu_enum(self, "compiled_preview_mode", text="", icon='DOWNARROW_HLT')
        row.prop(self, "compiled_preview_eye_look", toggle=True, text="", icon='CAMERA_DATA')
        row.prop(self, "compiled_preview_ambient_occlusion", toggle=True, text="", icon='SHADING_RENDERED')
        if self.compiled_preview_error:
            _label_wrapped(layout, self.compiled_preview_error)
        layout.prop(self, "simulate_rig_jiggle", toggle=True, icon='FORCE_HARMONIC')
        if self.simulate_rig_jiggle and self.rig_jiggle_error:
            _label_wrapped(layout, self.rig_jiggle_error)

    def _draw_eye_settings(self, layout):
        layout.prop(self, "use_eye_position")
        if self.use_eye_position:
            layout.prop(self, "eye_position_empty")
            if self.eye_position_empty is None:
                layout.prop(self, "eye_position")
        if any(isinstance(node, SourceIOEyeballNode) for node in self.id_data.nodes):
            self._draw_eye_placement(layout)
        layout.prop(self, "use_max_eye_deflection")
        if self.use_max_eye_deflection:
            layout.prop(self, "max_eye_deflection")

    def _draw_eye_placement(self, layout):
        from SourceIO.blender_bindings.source1.export_graph.scene_objects import EYE_POSITION_TAG
        placing = self.eye_position_empty is not None and bool(self.eye_position_empty.get(EYE_POSITION_TAG))
        layout.operator("sourceio.place_eye_position", icon='CHECKMARK' if placing else 'EMPTY_AXIS',
                        text="Store eye position" if placing else "Place eye position").node_name = self.name
        own_eyes = any(isinstance(node, SourceIOPropAttachmentNode)
                       and node.attachment_name.strip().casefold() == "eyes" for node in self.id_data.nodes)
        if not self.use_eye_position and not own_eyes:
            layout.label(text="No eye position: eyes attachment between the eyes", icon='ERROR')
        layout.prop(self, "eye_range")

    def _draw_export_settings(self, layout):
        direct = self.compiler_backend == "DIRECT"
        for prop in ("auto_idle", "content_root", "game_root"):
            layout.prop(self, prop)
        if not direct:
            layout.prop(self, "geometry_format")
        layout.prop(self, "use_export_cache", **({"text": "Skip unchanged textures"} if direct else {}))
        layout.prop(self, "keep_existing_vmts")
        layout.prop(self, "compiler_backend")

    def _draw_backend_settings(self, layout):
        backend = self.compiler_backend
        # The built-in studiomdl uses fixed DMX settings (see BUILTIN_DMX_VERSIONS); direct export writes no meshes
        if backend == "DIRECT":
            layout.label(text="Mesh format and DMX settings don't apply", icon="INFO")
        elif self.geometry_format == "DMX" and backend != "BUILTIN":
            for prop in ("dmx_encoding_version", "dmx_model_version", "dmx_trim_weights"):
                layout.prop(self, prop)
        layout.prop(self, "dmx_up_axis")
        if not self.native_settings_confirmed:
            layout.prop(self, "native_settings_confirmed")
        if backend in {"BUILTIN", "DIRECT"}:
            layout.prop(self, "fit_weight_poses")
        if backend in _BACKEND_PROPS:
            layout.prop(self, _BACKEND_PROPS[backend])
        elif backend == "DIRECT":
            self._draw_direct_issues(layout)

    def recipe(self, resolve=None):
        from SourceIO.blender_bindings.source1.export_graph.model import collect_model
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
            _label_wrapped(column, message, "CANCEL" if severity == "ERROR" else "ERROR")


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


# Register sockets before nodes; parent owns insertion into package
# registration.
classes = (
    SourceIO_PG_FlexController,
    SourceIOModelEntrySocket, SourceIOPropLodSocket,
    SourceIOPropCollisionSocket, SourceIOPropAttachmentSocket,
    SourceIOPropHitboxSocket, SourceIOPropIdleSocket, SourceIOPropRawQcSocket,
    SourceIOEyeballSocket,
    SourceIOPropGeometryNode, SourceIOMergeGeometryNode, SourceIOModelEntryNode, SourceIOEyeballNode,
    SourceIOPropBlankNode,
    SourceIOPropBodygroupNode, SourceIOPropSkinFamilyNode,
    SourceIOPropLodNode, SourceIOPropCollisionNode,
    SourceIOPropAttachmentNode,
    SourceIOPropHitboxNode, SourceIOPropIdleNode,
    SourceIOPropRawQcNode, SourceIOBoneNamesSocket, SourceIOBoneRenameNode,
    SourceIOPropModelNode,
)
