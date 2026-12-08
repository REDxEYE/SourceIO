"""Import a compiled MDL through the operator and export its rebuilt graph."""
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import unittest

import bpy
import numpy as np

from SourceIO.blender_bindings.bindings import register, unregister
from SourceIO.blender_bindings.source1.model_export.material_assets import render_vtf
from SourceIO.blender_bindings.source1.export_graph.compile import compile_plan
from SourceIO.blender_bindings.source1.export_graph.flex_drivers import driver_variables
from SourceIO.blender_bindings.source1.export_graph.plan import plan_model
from SourceIO.blender_bindings.source1.export_graph.resolver import GraphResolver
from SourceIO.library.models.mdl.structs.header import StudioHDRFlags
from SourceIO.library.models.mdl.v49.mdl_file import MdlV49
from SourceIO.library.utils import MemoryBuffer, kv1
from SourceIO.library.utils.pylib import studiomdl


_SMD = '''version 1
nodes
0 "root" -1
end
skeleton
time 0
0 0 0 0 0 0 0
end
triangles
rebuild_skin
0 0 0 0 0 0 1 0 0
0 4 0 0 0 0 1 1 0
0 0 4 0 0 0 1 0 1
rebuild_trim
0 4 0 0 0 0 1 0 0
0 8 0 0 0 0 1 1 0
0 4 4 0 0 0 1 0 1
rebuild_fixed
0 8 0 0 0 0 1 0 0
0 12 0 0 0 0 1 1 0
0 8 4 0 0 0 1 0 1
end
'''


class MdlRebuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.owns_registration = not hasattr(bpy.types.Scene, 'sourceio_props')
        if cls.owns_registration:
            register()

    @classmethod
    def tearDownClass(cls):
        if cls.owns_registration:
            unregister()

    def test_import_option_rebuilds_bodygroups_materials_and_textures(self):
        data = {name: getattr(bpy.data, name) for name in ('node_groups', 'objects', 'meshes', 'collections',
                                                         'materials', 'images', 'texts')}
        before = {name: set(items) for name, items in data.items()}
        self.addCleanup(lambda: bpy.data.batch_remove([item for name, items in data.items() for item in items
                                                       if item not in before[name]]))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            game = root / 'source'
            game.mkdir()
            (game / 'gameinfo.txt').write_text('"GameInfo" { "game" "SourceIO Test" "FileSystem" '
                                               '{ "SearchPaths" { "Game" "|gameinfo_path|." } } }')
            qc = root / 'model.qc'
            qc.write_text('$modelname "props/rebuild.mdl"\n$staticprop\n$cdmaterials "models/rebuild"\n'
                          '$bodygroup "toggle" {\n    blank\n    studio "body.smd"\n}\n'
                          '$texturegroup "skinfamilies" {\n'
                          '    { "rebuild_skin" "rebuild_trim" }\n'
                          '    { "rebuild_red" "rebuild_blue" }\n'
                          '    { "rebuild_blue" "rebuild_blue" }\n}\n'
                          '$sequence "idle" "body.smd"\n')
            (root / 'body.smd').write_text(_SMD)
            result = studiomdl.compile_qc(qc, game_dir=game)
            for path, contents in result.files.items():
                target = game / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(contents)
            materials = game / 'materials/models/rebuild'
            materials.mkdir(parents=True)
            (materials / 'rebuild_skin.vmt').write_text('VertexLitGeneric { $basetexture "models/rebuild/color" '
                                                       '$surfaceprop "metal" $phong 1 $phongboost 2 $halflambert 1 '
                                                       '$color2 "[0.5 0.25 1]" $rimlightboost 3 }')
            for name in ('rebuild_trim', 'rebuild_fixed', 'rebuild_red', 'rebuild_blue'):
                (materials / f'{name}.vmt').write_text('VertexLitGeneric { $surfaceprop "metal" }')
            pixels = np.full((4, 4, 4), 0.5, np.float32)
            (materials / 'color.vtf').write_bytes(render_vtf(pixels, 'models/rebuild/color').artifact.data)

            mdl = game / 'models/props/rebuild.mdl'
            settings = dict(filepath=str(mdl), directory=str(mdl.parent), files=[{'name': mdl.name}],
                            scale=0.25, use_bvlg=False, create_flex_drivers=False)
            self.assertEqual(bpy.ops.sourceio.mdl(**settings), {'FINISHED'})
            self.assertFalse(any(tree.bl_idname == 'sourceio.model_definition' and tree not in before['node_groups']
                                 for tree in bpy.data.node_groups))
            self.assertEqual(bpy.ops.sourceio.mdl(rebuild_graph=True, **settings), {'FINISHED'})
            tree, = (tree for tree in bpy.data.node_groups if tree.bl_idname == 'sourceio.model_definition'
                     and tree not in before['node_groups'])
            output = tree.nodes.active
            output.content_root = str(root / 'content')
            output.game_root = str(root / 'rebuilt')
            output.fit_weight_poses = 0
            plan = plan_model(output)
            self.assertEqual(plan.model.model_path, 'models/props/rebuild.mdl')
            self.assertEqual(plan.model.scale, 4.0)
            self.assertIn('$bodygroup "toggle" {\n    blank\n    studio ', plan.qc_text)
            self.assertIn('$staticprop', plan.qc_text)
            self.assertIn('$texturegroup "skinfamilies" {\n    { "rebuild_skin" "rebuild_trim" }\n'
                          '    { "rebuild_red" "rebuild_blue" }\n    { "rebuild_blue" "rebuild_blue" }\n}',
                          plan.qc_text)
            families = {node.label: node for node in tree.nodes if node.bl_idname == 'SourceIOPropSkinFamilyNode'}
            self.assertEqual(set(families), {'Skin 0 (default)', 'Skin 1', 'Skin 2'})
            self.assertEqual(families['Skin 2'].material_names_text.as_string(), 'rebuild_blue\nrebuild_blue')
            self.assertEqual(len(families['Skin 1'].inputs['Materials'].links), 2)
            for node in tree.nodes:
                if node.bl_idname in {'SourceIOPropGeometryNode', 'SourceIOPropBlankNode', 'SourceIOPropBodygroupNode'}:
                    self.assertEqual(node.parent.label, 'Geometry, Models & Bodygroups')
                if node.bl_idname in {'SourceIOImageSourceNode', 'SourceIOVTFOutputNode', 'SourceIOPropSkinFamilyNode'}:
                    self.assertEqual(node.parent.label, 'Materials, Textures & Skins')
            image_sources = [node.image for node in tree.nodes if node.bl_idname == 'SourceIOImageSourceNode']
            self.assertEqual([image.get('full_path') for image in image_sources], ['models/rebuild/color'])
            artifacts = {path.name: contents for path, contents in plan.assets}
            self.assertIn(b'"$surfaceprop" "metal"', artifacts['rebuild_skin.vmt'])
            # Parameters a VMT node has properties for land on them, so the node shows the imported material;
            # $rimlightboost without $rimlight wouldn't render from the property and stays raw text
            skin = next(node for node in tree.nodes if getattr(node, 'vmt_path', '').endswith('rebuild_skin.vmt'))
            self.assertEqual((skin.phong, skin.phong_boost, skin.halflambert, tuple(skin.color)),
                             (True, 2.0, True, (0.5, 0.25, 1.0)))
            self.assertEqual((skin.rimlight, skin.rimlight_boost), (False, 1.0))
            self.assertEqual({entry.key for entry in kv1.loads(skin.raw_parameters.as_string()).entries},
                             {'$surfaceprop', '$rimlightboost'})
            for key in (b'"$phong" "1"', b'"$phongboost" "2"', b'"$halflambert" "1"', b'"$rimlightboost" "3"'):
                self.assertIn(key, artifacts['rebuild_skin.vmt'])
            self.assertTrue(artifacts['color.vtf'].startswith(b'VTF\0'))
            for backend in ('BUILTIN', 'DIRECT'):
                with self.subTest(backend=backend):
                    output.compiler_backend = backend
                    output.game_root = str(root / backend)
                    plan = plan_model(output)
                    compile_plan(plan)
                    compiled = MdlV49.from_buffer(MemoryBuffer(plan.model_file.read_bytes()))
                    self.assertTrue(compiled.header.flags & StudioHDRFlags.STATIC_PROP)
                    self.assertEqual([entry.vertex_count != 0 for entry in compiled.body_parts[0].models], [False, True])
                    slots = {PurePosixPath(item.name).stem: i for i, item in enumerate(compiled.skin_groups[0])}
                    self.assertEqual(
                        [[PurePosixPath(family[slots[name]].name).stem
                          for name in ('rebuild_skin', 'rebuild_trim', 'rebuild_fixed')]
                         for family in compiled.skin_groups],
                        [['rebuild_skin', 'rebuild_trim', 'rebuild_fixed'],
                         ['rebuild_red', 'rebuild_blue', 'rebuild_fixed'],
                         ['rebuild_blue', 'rebuild_blue', 'rebuild_fixed']])

    def test_compiled_flex_and_procedural_rules_rebuild_and_compile(self):
        data = {name: getattr(bpy.data, name) for name in ('node_groups', 'objects', 'armatures', 'meshes',
                                                         'collections', 'materials', 'images', 'texts')}
        before = {name: set(items) for name, items in data.items()}
        self.addCleanup(lambda: bpy.data.batch_remove([item for name, items in data.items() for item in items
                                                       if item not in before[name]]))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            game = root / 'source'
            game.mkdir()
            (game / 'gameinfo.txt').write_text('"GameInfo" { "game" "SourceIO Test" "FileSystem" '
                                               '{ "SearchPaths" { "Game" "|gameinfo_path|." } } }')
            original = studiomdl.Model('props/rebuild_rules')
            original.add_bone('root')
            for name in ('control', 'helper', 'jiggle', 'axis', 'aim_at_attachment'):
                original.add_bone(name, 'root', (1, 2, 3))
            helper = original.add_quat_interp('helper', 'root', 'root', 'control')
            helper.add_trigger(60, (0, 10, 0), (0, 0, 20), (1, 3, 4))
            jiggle = original.add_jiggle_bone('jiggle')
            jiggle.flexible, jiggle.length, jiggle.yaw_stiffness = True, 5.0, 125.0
            axis = original.add_axis_interp('axis', 'control', 2)
            for i in range(6):
                axis.set_orientation(i, (i, 2, 3), (i * 3, i * 4, i * 5))
            original.add_attachment('aim_marker', 'control', (1, 0, 0))
            aim = original.add_aim_constraint('aim_at_attachment', 'root', aim_attachment='aim_marker')
            aim.aim_vector, aim.up_vector, aim.base_position = (1, 0, 0), (0, 0, 1), (1, 2, 3)
            mesh = original.create_mesh('rules')
            geo = mesh.geometry
            base = ((0., 0., 0.), (4., 0., 0.), (0., 4., 0.))
            geo.set_positions(tuple((x + offset, y, z) for offset in (0., 5., 10.) for x, y, z in base))
            geo.set_weights(((0,),) * 9, ((1.,),) * 9)
            for name in ('rebuild_rules_skin', 'rebuild_eye_l', 'rebuild_eye_r'):
                geo.add_material(name)
            geo.set_triangles(((0, 1, 2), (3, 4, 5), (6, 7, 8)), (0, 1, 2))
            geo.set_corner_normals(((0., 0., 1.),) * 9)
            geo.set_corner_uvs(((0., 0.), (1., 0.), (0., 1.)) * 3)
            mesh.add_eyeball('right', 'root', (10., 0., 1.), 'rebuild_eye_r', 1., pupil_scale=0.5)
            mesh.add_eyeball('left', 'root', (5., 0., 1.), 'rebuild_eye_l', 1., pupil_scale=0.5)
            original.add_flex_controller('drive')
            original.add_flex_controller('bias', min=-1, max=1)
            stereo_names = ('left_Eyes-Sad', 'right_Eyes-Sad', 'left_Brow Raise', 'right_Brow Raise')
            for name in (stereo_names[1], stereo_names[0], stereo_names[3], stereo_names[2],
                         'right_blink', 'left_blink'):
                original.add_flex_controller(name)
            bounded = lambda value: f'min(max({value}, 0), 1)'
            smooth = lambda value: f'({value}*{value}*(3-2*{value}))'
            position = bounded('(drive-0.25)*2')
            rules = {
                'clamped': bounded('drive + bias'),
                'remapped': 'min(max(bias, -0.5), 0.5) * 0.5 + 0.5',
                'fade_in': smooth(position), 'fade_out': '1-' + smooth(position),
                'first': smooth(bounded('1-drive*2')),
                'middle': smooth('max(min(drive*2-0, 2-drive*2), 0)'),
                'last': smooth(bounded('drive*2-1')),
                'corrective': '%clamped * drive',
                'arithmetic': '(drive + bias * 2) / (1.25 - bias)',
            }
            for i, name in enumerate(rules, 1):
                mesh.add_flex(name, geo.add_shape(name, [0], [(0., 0., i * 0.125)]))
            for name in ('smile', 'brow', 'blink'):
                mesh.add_flex_pair(name, 1., geo.add_shape(name, [0, 1], [(0., 0., 0.5), (0., 0., 0.5)]))
            rules.update(smileL=bounded('"left_Eyes-Sad" * 2'), smileR=bounded('"right_Eyes-Sad" * 2'),
                         browL='"left_Brow Raise"', browR='"right_Brow Raise"',
                         blinkL=bounded('left_blink * drive'), blinkR='right_blink')
            for name, expression in rules.items():
                original.add_flex_rule(name, expression)
            original.create_sequence('idle').add_animation(original.create_animation('@idle', 30., 1))
            compiled = original.compile()
            for path, contents in compiled.files.items():
                target = game / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(contents)
            mdl = game / 'models/props/rebuild_rules.mdl'
            self.assertEqual(bpy.ops.sourceio.mdl(filepath=str(mdl), directory=str(mdl.parent), files=[{'name': mdl.name}],
                                                rebuild_graph=True, scale=0.125, import_textures=False,
                                                create_flex_drivers=False), {'FINISHED'})
            tree, = (tree for tree in bpy.data.node_groups if tree.bl_idname == 'sourceio.model_definition'
                     and tree not in before['node_groups'] and tree.nodes.active
                     and tree.nodes.active.bl_idname == 'SourceIOPropModelNode')
            output = tree.nodes.active
            group = output.inputs['Flex Rules'].links[0].from_node
            self.assertEqual(group.bl_idname, 'SourceIOFlexGroupNode')
            self.assertEqual(group.parent.label, 'Flex Rules')
            self.assertFalse(any(node.bl_idname == 'SourceIOFlexRulesNode' for node in tree.nodes))
            inner = group.node_tree
            area = next(area for area in bpy.context.screen.areas if area.type == 'VIEW_3D')
            area.type = 'NODE_EDITOR'
            try:
                with bpy.context.temp_override(area=area):
                    space = area.spaces.active
                    space.tree_type = tree.bl_idname
                    space.pin = True
                    space.node_tree = tree
                    tree.nodes.active = group
                    self.assertEqual(bpy.ops.sourceio.edit_flex_group(action='ENTER'), {'FINISHED'})
                    self.assertEqual(space.edit_tree, inner)
                    self.assertEqual(bpy.ops.sourceio.edit_flex_group(action='BACK'), {'FINISHED'})
                    self.assertEqual(space.edit_tree, tree)
            finally:
                area.type = 'VIEW_3D'
            node_types = {node.bl_idname for node in inner.nodes}
            self.assertTrue({'SourceIOFlexMathNode', 'SourceIOFlexClampNode', 'SourceIOFlexRemapNode',
                             'SourceIOFlexSequenceRuleNode', 'SourceIOFlexCrossfadeNode', 'SourceIOFlexCorrectiveRuleNode',
                             'SourceIOFlexStereoRuleNode'}.issubset(node_types), node_types)
            procedural = [node for node in tree.nodes if node.parent and node.parent.label == 'Procedural Bones']
            self.assertEqual({node.bl_idname for node in procedural},
                             {'SourceIOHelperBoneNode', 'SourceIOJiggleBoneNode', 'SourceIOAxisInterpNode',
                              'SourceIOAimConstraintNode'})
            stereo = {node.left_shape: node for node in inner.nodes if node.bl_idname == 'SourceIOFlexStereoRuleNode'}
            self.assertEqual({left: node.right_shape for left, node in stereo.items()},
                             {'smileL': 'smileR', 'browL': 'browR', 'blinkL': 'blinkR'})
            self.assertEqual({node.control_name for node in inner.nodes
                              if node.bl_idname == 'SourceIOFlexControllerNode' and node.stereo},
                             {'Eyes-Sad', 'Brow Raise'})
            self.assertIsNone(stereo['smileL'].inputs.get('Right Value'))
            self.assertIsNone(stereo['browL'].inputs.get('Right Value'))
            self.assertIsNotNone(stereo['blinkL'].inputs.get('Right Value'))
            graph = GraphResolver()(group.outputs['Flex Rules'])
            expressions = {rule.shape_name: rule.expression for rule in graph.rules}
            for drive, bias in ((0., -0.8), (0.2, 0.3), (0.6, 0.2), (1., 0.8)):
                values = dict(drive=drive, bias=bias, left_blink=0.39, right_blink=0.86)
                values.update(zip(stereo_names, (0.17, 0.41, 0.21, 0.65)))
                env = {'__builtins__': {}, 'min': min, 'max': max}
                for name, expr in rules.items():
                    expr = expr.replace('%clamped', '(' + rules['clamped'] + ')')
                    for control in stereo_names:
                        expr = expr.replace(f'"{control}"', repr(values[control]))
                    expression, variables = driver_variables(expressions[name], values)
                    self.assertAlmostEqual(eval(expression, env, {alias: values[control] for alias, control
                                                                  in variables.items()}),
                                           eval(expr, env, values), places=5, msg=name)
            self.assertEqual({node.eyeball_name: node.material.name for node in tree.nodes
                              if node.bl_idname == 'SourceIOEyeballNode'},
                             {'eye_0': 'rebuild_eye_r', 'eye_1': 'rebuild_eye_l'})
            eyes = [obj for obj in bpy.data.objects if obj not in before['objects'] and 'eye_material' in obj]
            self.assertEqual(len(eyes), 2)
            positions = {'eye_0': (10., 0., 1.), 'eye_1': (5., 0., 1.)}
            bpy.context.view_layer.update()
            for eye in eyes:
                self.assertEqual(eye.parent_type, 'BONE')
                self.assertEqual(eye.parent_bone, 'root')
                self.assertFalse(eye.constraints)
                bone_world = eye.parent.matrix_world @ eye.parent.pose.bones['root'].matrix
                np.testing.assert_allclose((bone_world.inverted() @ eye.matrix_world).translation,
                                           np.array(positions[eye.name]) * 0.125, atol=1e-5)

            for backend in ('BUILTIN', 'DIRECT'):
                with self.subTest(backend=backend):
                    output.compiler_backend = backend
                    output.content_root, output.game_root = str(root / 'content'), str(root / backend)
                    output.fit_weight_poses = 0
                    plan = plan_model(output)
                    compile_plan(plan)
                    rebuilt = MdlV49.from_buffer(MemoryBuffer(plan.model_file.read_bytes()))
                    self.assertTrue(set(stereo_names).issubset(control.name for control in rebuilt.flex_controllers))
                    studio = rebuilt.body_parts[0].models[0]
                    eye_materials = {part.material_param: rebuilt.materials[part.material_index].name
                                     for part in studio.meshes if part.material_type == 1}
                    self.assertEqual(len(studio.eyeballs), 2)
                    self.assertEqual(set(eye_materials.values()), {'rebuild_eye_r', 'rebuild_eye_l'})
                    bones = {bone.name: bone.procedural_rule for bone in rebuilt.bones}
                    self.assertAlmostEqual(bones['helper'].triggers[0].pos[2], 4.0, places=5)
                    self.assertAlmostEqual(bones['jiggle'].yaw_stiffness, 125.)
                    self.assertEqual(bones['axis'].axis, 1)
                    np.testing.assert_allclose(bones['axis'].pos[5], (5, 2, 3), atol=1e-5)
                    np.testing.assert_allclose(bones['aim_at_attachment'].position, (1, 2, 3), atol=1e-5)
                    self.assertEqual(rebuilt.attachments[bones['aim_at_attachment'].target].name, 'aim_marker')
                    self.assertTrue(set(rules).issubset(rebuilt.flex_names))
