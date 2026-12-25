from collections import defaultdict
from typing import BinaryIO

import bpy
import numpy as np
from mathutils import Matrix, Vector

from SourceIO.blender_bindings.models.goldsrc_animations import import_goldsrc_animations
from SourceIO.blender_bindings.operators.import_settings_base import ModelOptions
from SourceIO.blender_bindings.utils.fast_mesh import FastMesh
from SourceIO.library.models.mdl.v4.mdl_file import Mdl
from SourceIO.library.models.mdl.v4.structs.texture import StudioTexture
from SourceIO.library.utils import Buffer
from SourceIO.blender_bindings.material_loader.shaders.goldsrc_shaders.goldsrc_shader import \
    GoldSrcShader
from SourceIO.blender_bindings.shared.model_container import ModelContainer
from SourceIO.blender_bindings.utils.bpy_utils import add_material, get_or_create_material
from SourceIO.library.utils.path_utilities import path_stem


def get_name(mdl_file: BinaryIO):
    if hasattr(mdl_file, 'name'):
        model_name = path_stem(mdl_file.name) + '_MODEL'
    else:
        model_name = 'GoldSrc_v4_MODEL'
    return model_name


def create_armature(model_name: str, mdl: Mdl, scale):
    armature = bpy.data.armatures.new(f"{model_name}_ARM_DATA")
    armature_obj = bpy.data.objects.new(f"{model_name}_ARM", armature)
    armature_obj['MODE'] = 'SourceIO'
    armature_obj.show_in_front = True
    bpy.context.scene.collection.objects.link(armature_obj)

    armature_obj.select_set(True)
    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.object.mode_set(mode='EDIT')

    for n, mdl_bone_info in enumerate(mdl.bones):
        name = f'Bone_{n}'
        mdl_bone = armature.edit_bones.new(name)
        mdl_bone.head = Vector(mdl_bone_info.pos) * scale
        mdl_bone.tail = (Vector([0, 0, 0.25]) * scale) + mdl_bone.head
        if mdl_bone_info.parent != -1:
            mdl_bone.parent = armature.edit_bones.get(f'Bone_{mdl_bone_info.parent}')

    bpy.ops.object.mode_set(mode='POSE')

    mdl_bone_transforms = []

    for n, mdl_bone_info in enumerate(mdl.bones):
        mdl_bone = armature_obj.pose.bones.get(f'Bone_{n}')
        # mdl_bone.rotation_mode = 'XYZ'
        mdl_bone_pos = Vector(mdl_bone_info.pos) * scale
        mdl_bone_mat = Matrix.Translation(mdl_bone_pos)
        mdl_bone.matrix.identity()
        mdl_bone.matrix = mdl_bone.parent.matrix @ mdl_bone_mat if mdl_bone.parent else mdl_bone_mat

        if mdl_bone.parent:
            mdl_bone_transforms.append(mdl_bone_transforms[mdl_bone_info.parent] @ mdl_bone_mat)
        else:
            mdl_bone_transforms.append(mdl_bone_mat)

    bpy.ops.pose.armature_apply()
    bpy.ops.object.mode_set(mode='OBJECT')

    return armature_obj, mdl_bone_transforms


def import_model(name: str, mdl_buffer: Buffer, options: ModelOptions):
    mdl = Mdl.from_buffer(mdl_buffer)
    objects = []

    armature, bone_transforms = create_armature(name, mdl, options.scale)
    load_animations(mdl, armature, name, options.scale)
    bpy.context.scene.collection.objects.unlink(armature)

    for model in mdl.models:
        model_name = model.name

        model_mesh = FastMesh.new(f'{model_name}_mesh')
        model_object = bpy.data.objects.new(f'{model_name}', model_mesh)

        objects.append(model_object)

        modifier = model_object.modifiers.new(name='Skeleton', type='ARMATURE')
        modifier.object = armature
        model_object.parent = armature

        model_vertices = model.vertices * options.scale
        model_normals = []
        model_indices = []
        model_materials = []

        uv_per_mesh = []
        textures = []
        for model_index, mesh in enumerate(model.meshes):
            mesh_texture = mesh.texture
            model_materials.extend(np.full(len(mesh.triangles) // 3, model_index))
            mesh_triverts = mesh.triangles
            for index in range(0, len(mesh_triverts), 3):
                v0 = mesh_triverts[index + 0]
                v1 = mesh_triverts[index + 1]
                v2 = mesh_triverts[index + 2]

                model_indices.append([v0.vertex_index, v1.vertex_index, v2.vertex_index])
                model_normals.extend((model.normals[v0.normal_index],
                                      model.normals[v1.normal_index],
                                      model.normals[v2.normal_index]))
                uv_per_mesh.append({
                    v0.vertex_index: (v0.uv[0] / mesh.texture_width, 1 - v0.uv[1] / mesh.texture_height),
                    v1.vertex_index: (v1.uv[0] / mesh.texture_width, 1 - v1.uv[1] / mesh.texture_height),
                    v2.vertex_index: (v2.uv[0] / mesh.texture_width, 1 - v2.uv[1] / mesh.texture_height)
                })
            textures.append(mesh_texture)
        remap = {}
        for model_material_index in np.unique(model_materials):
            model_texture_info = textures[model_material_index]
            remap[model_material_index] = load_material(model_name, model_material_index, model_texture_info,
                                                        model_object)

        model_mesh.from_pydata(model_vertices, [], np.asarray(model_indices, np.uint32))
        model_mesh.update()
        model_mesh.polygons.foreach_set("use_smooth", np.ones(len(model_mesh.polygons), np.uint32))
        model_mesh.normals_split_custom_set(model_normals)
        model_mesh.polygons.foreach_set('material_index', model_materials)

        model_mesh.uv_layers.new()
        model_mesh_uv = model_mesh.uv_layers[0].data
        for poly in model_mesh.polygons:
            for loop_index in range(poly.loop_start, poly.loop_start + poly.loop_total):
                model_mesh_uv[loop_index].uv = uv_per_mesh[poly.index][model_mesh.loops[loop_index].vertex_index]

        mdl_vertex_groups = {}
        for vertex_index, vertex_info in enumerate(model.bone_vertex_info):
            mdl_vertex_group = mdl_vertex_groups.setdefault(vertex_info, [])
            mdl_vertex_group.append(vertex_index)

        for vertex_bone_index, vertex_bone_vertices in mdl_vertex_groups.items():
            vertex_group = model_object.vertex_groups.new(name=f'Bone_{vertex_bone_index}')
            vertex_group.add(vertex_bone_vertices, 1.0, 'ADD')
            vertex_group_transform = bone_transforms[vertex_bone_index]
            for vertex in vertex_bone_vertices:
                model_mesh.vertices[vertex].co = vertex_group_transform @ model_mesh.vertices[vertex].co
        model_mesh.validate()
    return ModelContainer(objects, defaultdict(list), [], [], armature, None)


def load_material(model_name, texture_id, model_texture_info: StudioTexture, model_object):
    material = get_or_create_material(f'{model_name}_texture_{texture_id}', f'{model_name}_texture_{texture_id}')
    mat_id = add_material(material, model_object)
    bpy_material = GoldSrcShader(model_texture_info)
    bpy_material.create_nodes(material)
    bpy_material.align_nodes()
    return mat_id


def load_animations(mdl: Mdl, armature, model_name, scale):
    rest_positions = np.asarray([bone.pos for bone in mdl.bones], np.float32)

    def sequences():
        for sequence, animation in zip(mdl.sequences, mdl.animations):
            # Only the root moves, the other bones keep their offset from the parent.
            positions = np.repeat(rest_positions[:, None], sequence.frame_count, axis=1)
            for bone_id, bone in enumerate(mdl.bones):
                if bone.parent == -1:
                    positions[bone_id] = [root_motion for root_motion, _ in animation]
            rotations = np.stack([bone_rotations for _, bone_rotations in animation], axis=1)
            yield sequence.name, positions * scale, rotations

    import_goldsrc_animations(armature, model_name, [f'Bone_{n}' for n in range(len(mdl.bones))], sequences())
