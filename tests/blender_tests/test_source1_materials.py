import unittest
from unittest.mock import patch

import bpy

from SourceIO.blender_bindings.bindings import register, unregister
from SourceIO.blender_bindings.material_loader import material_loader
from SourceIO.blender_bindings.material_loader.shader_base import ShaderBase
from SourceIO.library.shared.content_manager import ContentManager
from SourceIO.library.source1.vmt import VMT
from SourceIO.library.utils import MemoryBuffer


class Source1MaterialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.owns_registration = not hasattr(bpy.types.Scene, 'sourceio_props')
        if cls.owns_registration:
            register()

    @classmethod
    def tearDownClass(cls):
        if cls.owns_registration:
            unregister()

    def setUp(self):
        self.materials = []
        self.addCleanup(lambda: bpy.data.batch_remove(self.materials))
        bvlg = ShaderBase.use_bvlg_status
        self.addCleanup(ShaderBase.use_bvlg, bvlg)

    def build(self, shader, params, bvlg=True):
        ShaderBase.use_bvlg(bvlg)
        body = ''.join(f'"{key}" "{value}"\n' for key, value in params.items())
        vmt = VMT(MemoryBuffer(f'"{shader}"\n{{\n{body}}}\n'.encode()), 'materials/test.vmt', ContentManager())
        material = bpy.data.materials.new('source1_test')
        self.materials.append(material)
        with patch.object(material_loader.logger, 'error') as error:
            material_loader.ShaderRegistry.source1_create_nodes(ContentManager(), material, vmt, {})
        failures = [call.args[0] for call in error.call_args_list if 'Failed' in call.args[0]]
        self.assertEqual(failures, [], f'{shader} {params}')
        return material

    @staticmethod
    def surface_nodes(material):
        """Every node upstream of the material outputs' surface inputs."""
        found, pending = set(), [node for node in material.node_tree.nodes if node.bl_idname == 'ShaderNodeOutputMaterial']
        while pending:
            node = pending.pop()
            for socket in node.inputs:
                for link in socket.links:
                    if link.from_node not in found:
                        found.add(link.from_node)
                        pending.append(link.from_node)
        return found

    def test_every_detail_blend_mode_reaches_the_surface(self):
        cases = [('VertexLitGeneric', True), ('VertexLitGeneric', False), ('LightmappedGeneric', False)]
        for shader, bvlg in cases:
            for mode in range(12):
                with self.subTest(shader=shader, bvlg=bvlg, mode=mode):
                    params = {'$basetexture': 'base', '$detail': 'detail', '$detailblendmode': mode,
                              '$detailblendfactor': 0.75}
                    if mode == 9:  # masks only alpha, which an opaque material ignores
                        params['$translucent'] = 1
                    material = self.build(shader, params, bvlg)
                    detail = material.node_tree.nodes['$detail']
                    self.assertIn(detail, self.surface_nodes(material))  # consumed, not left dangling
                    # Modes 2-4 read the detail as colour, the rest as raw values
                    self.assertEqual(detail.image.colorspace_settings.name,
                                     'sRGB' if mode in (2, 3, 4) else 'Non-Color')
                    post = material.node_tree.nodes.get('detail post lighting')
                    self.assertEqual(post is not None and post in self.surface_nodes(material), mode in (5, 6))

    def test_additive_adds_to_the_background_and_scales_by_translucent_alpha(self):
        for shader, bvlg in (('VertexLitGeneric', True), ('VertexLitGeneric', False), ('LightmappedGeneric', False)):
            for translucent in (0, 1):
                with self.subTest(shader=shader, bvlg=bvlg, translucent=translucent):
                    material = self.build(shader, {'$basetexture': 'base', '$additive': 1,
                                                   '$translucent': translucent}, bvlg)
                    nodes = self.surface_nodes(material)
                    kinds = {node.bl_idname for node in nodes}
                    self.assertIn('ShaderNodeAddShader', kinds)
                    self.assertIn('ShaderNodeBsdfTransparent', kinds)
                    if hasattr(material, 'surface_render_method'):
                        self.assertEqual(material.surface_render_method, 'BLENDED')
                    if not bvlg:
                        principled = next(node for node in nodes if node.bl_idname == 'ShaderNodeBsdfPrincipled')
                        # Alpha scales the added light instead of blending the surface over the background
                        self.assertFalse(principled.inputs['Alpha'].is_linked)
                        alpha_mix = material.node_tree.nodes.get('$additive alpha')
                        self.assertEqual(alpha_mix is not None and alpha_mix in nodes, bool(translucent))


if __name__ == '__main__':
    unittest.main()
