import nodeitems_utils
from nodeitems_utils import NodeCategory, NodeItem

from SourceIO.blender_bindings.utils.bpy_utils import is_blender_4_1

from . import sockets
from .compiled_preview import register_compiled_preview, unregister_compiled_preview
from .model_tree_nodes import SourceIO_NT_ModelTree
from .nodes.flex_nodes import classes as flex_classes
from .nodes.material_nodes import classes as material_classes
from .nodes.prop_nodes import classes as prop_classes
from .nodes.procedural_bone_nodes import classes as procedural_bone_classes, sockets as procedural_bone_sockets
from .nodes.procedural_constraint_nodes import classes as procedural_constraint_classes
from .nodes.sfm_rig_nodes import (
    classes as sfm_rig_classes, sockets as sfm_rig_sockets)
from .nodes.textures import texture_ops
from .nodes.textures.texture_preview import (
    SourceIOTexturePreviewNode, SourceIO_OP_EvaluatePreview)


class SourceIONodeCategory(NodeCategory):
    @classmethod
    def poll(cls, context):
        return context.space_data.tree_type == 'sourceio.model_definition'


node_categories = [
    SourceIONodeCategory('Output', "Output", items=[
        NodeItem("SourceIOPropModelNode"),
    ]),
    SourceIONodeCategory('Geometry', "Geometry", items=[
        NodeItem("SourceIOPropGeometryNode"),
        NodeItem("SourceIOMergeGeometryNode"),
        NodeItem("SourceIOModelEntryNode"),
        NodeItem("SourceIOEyeballNode"),
        NodeItem("SourceIOPropBlankNode"),
        NodeItem("SourceIOPropBodygroupNode"),
        NodeItem("SourceIOPropLodNode"),
        NodeItem("SourceIOPropCollisionNode"),
    ]),
    SourceIONodeCategory('FlexRules', "Flex rules", items=[
        NodeItem("SourceIOFlexGroupNode"),
        NodeItem("SourceIOFlexRulesNode"),
        NodeItem("SourceIOFlexControllerNode"),
        NodeItem("SourceIOVirtualControllerNode"),
        NodeItem("SourceIOFlexShapeRuleNode"),
        NodeItem("SourceIOFlexStereoRuleNode"),
        NodeItem("SourceIOFlexCorrectiveRuleNode"),
        NodeItem("SourceIOFlexSequenceRuleNode"),
        NodeItem("SourceIOFlexConstantNode"),
        NodeItem("SourceIOFlexMathNode"),
        NodeItem("SourceIOFlexClampNode"),
        NodeItem("SourceIOFlexRemapNode"),
        NodeItem("SourceIOFlexInvertNode"),
        NodeItem("SourceIOFlexCrossfadeNode"),
        NodeItem("SourceIOFlexRawExpressionNode"),
    ]),
    SourceIONodeCategory('ModelSettings', "Model settings", items=[
        NodeItem("SourceIOPropSkinFamilyNode"),
        NodeItem("SourceIOPropAttachmentNode"),
        NodeItem("SourceIOPropHitboxNode"),
        NodeItem("SourceIOPropIdleNode"),
        NodeItem("SourceIOPropRawQcNode"),
        NodeItem("SourceIOBoneRenameNode"),
    ]),
    SourceIONodeCategory('ProceduralBones', "Procedural bones", items=[
        NodeItem("SourceIOHelperBoneNode"),
        NodeItem("SourceIOWristTwistNode"),
        NodeItem("SourceIOJiggleBoneNode"),
        NodeItem("SourceIOJiggleChainNode"),
        NodeItem("SourceIOAxisInterpNode"),
        NodeItem("SourceIOAimConstraintNode"),
    ]),
    SourceIONodeCategory('SfmRig', "SFM rig", items=[
        NodeItem("SourceIOSfmIkRigNode"),
        NodeItem("SourceIOSfmIkChainNode"),
        NodeItem("SourceIOSfmFkChainNode"),
        NodeItem("SourceIOSfmFingerNode"),
        NodeItem("SourceIOSfmConstraintNode"),
    ]),
    SourceIONodeCategory('Materials', "Materials", items=[
        NodeItem("SourceIOVertexLitGenericVMTNode"),
        NodeItem("SourceIOUnlitGenericVMTNode"),
        NodeItem("SourceIOEyeRefractVMTNode"),
        NodeItem("SourceIOEyesVMTNode"),
        NodeItem("SourceIORefractVMTNode"),
        NodeItem("SourceIOTeethVMTNode"),
        NodeItem("SourceIOHairVMTNode"),
        NodeItem("SourceIOSkinVMTNode"),
        NodeItem("SourceIOGenericVMTNode"),
        NodeItem("SourceIOVTFOutputNode"),
        NodeItem("SourceIOExternalVTFNode"),
    ]),
    SourceIONodeCategory('Textures', "Textures", items=[
        NodeItem("SourceIOImageSourceNode"),
        NodeItem("SourceIOExternalTextureNode"),
        NodeItem("SourceIOTextureInvertChannelsNode"),
        NodeItem("SourceIOTextureSplitChannelsNode"),
        NodeItem("SourceIOTextureCombineChannelsNode"),
        NodeItem("SourceIOTextureBrightnessContrastNode"),
        NodeItem("SourceIOTextureMathNode"),
        NodeItem("SourceIOTextureMixNode"),
        NodeItem("SourceIOChannelRemapNode"),
        NodeItem("SourceIONormalOpsNode"),
        NodeItem("SourceIOHeightToNormalNode"),
        NodeItem("SourceIONormalBlendNode"),
        NodeItem("SourceIOColorSpaceNode"),
        NodeItem("SourceIOTextureResizeNode"),
        NodeItem("SourceIOTextureTileNode"),
        NodeItem("SourceIOTextureClampNode"),
        NodeItem("SourceIOPBRToPhongNode"),
        NodeItem("SourceIOSolidColorNode"),
        NodeItem("SourceIOColorRampNode"),
        NodeItem("SourceIOPhongWarpNode"),
        NodeItem("SourceIOTexturePreviewNode"),
    ]),
]

texture_classes = (
    texture_ops.SourceIOTextureInvertChannelsNode,
    texture_ops.SourceIOTextureSplitChannelsNode,
    texture_ops.SourceIOTextureCombineChannelsNode,
    texture_ops.SourceIOTextureBrightnessContrastNode,
    texture_ops.SourceIOTextureMathNode,
    texture_ops.SourceIOTextureMixNode,
    texture_ops.SourceIOChannelRemapNode,
    texture_ops.SourceIONormalOpsNode,
    texture_ops.SourceIOHeightToNormalNode,
    texture_ops.SourceIONormalBlendNode,
    texture_ops.SourceIOPBRToPhongNode,
    texture_ops.SourceIOColorSpaceNode,
    texture_ops.SourceIOTextureResizeNode,
    texture_ops.SourceIOTextureTileNode,
    texture_ops.SourceIOTextureClampNode,
    texture_ops.SourceIOSolidColorNode,
    texture_ops.SourceIOColorRampNode,
    texture_ops.SourceIOPhongWarpNode,
    SourceIOTexturePreviewNode,
)

drop_classes = ()
if is_blender_4_1():
    from .file_drop import (
        NODE_FH_SourceIOExportAssets, SOURCEIO_OT_DropExportAsset)
    drop_classes = (SOURCEIO_OT_DropExportAsset, NODE_FH_SourceIOExportAssets)


classes = (
    SourceIO_NT_ModelTree,
    sockets.SourceIOObjectSocket,
    sockets.SourceIOBodygroupSocket,
    sockets.SourceIOMaterialSocket,
    sockets.SourceIOSkinGroupSocket,
    sockets.SourceIOTextureSocket,
    sockets.SourceIOTextureVtfSocket,
    sockets.SourceIOTextureChannelSocket,
    sockets.SourceIOTextureOrChannelSocket,
    sockets.SourceIOFactorSocket,
    # Before the model output node that uses them.
    *sfm_rig_sockets,
    *procedural_bone_sockets,
    *prop_classes,
    *sfm_rig_classes[len(sfm_rig_sockets):],
    *procedural_bone_classes,
    *procedural_constraint_classes,
    *flex_classes,
    *material_classes,
    *texture_classes,
    *drop_classes,
    SourceIO_OP_EvaluatePreview,
)


def _ui_classes():
    # Imported here, not above: these modules import the graph logic, which imports the node modules of this package.
    from .export_ui import classes as export_ui_classes
    from .flex_ui import classes as flex_ui_classes
    from .prop_ui import classes as prop_ui_classes
    from .compiled_preview_ui import classes as compiled_preview_ui_classes
    from .procedural_ui import classes as procedural_ui_classes
    from .rig_ui import classes as rig_ui_classes
    return (*flex_ui_classes, *prop_ui_classes, *rig_ui_classes, *procedural_ui_classes,
            *compiled_preview_ui_classes, *export_ui_classes)


def register_nodes():
    from bpy.utils import register_class
    from SourceIO.blender_bindings.source1.export_graph.flex_sync import register_flex_sync
    from SourceIO.blender_bindings.source1.export_graph.procedural_graph import register_preview
    from .compiled_preview_ui import register_sidebar_props
    from .flex_ui import register_keymaps
    from .rig_jiggle import register_rig_jiggle
    for cls in (*classes, *_ui_classes()):
        register_class(cls)
    register_sidebar_props()
    register_keymaps()

    nodeitems_utils.register_node_categories('SourceIO_Nodes', node_categories)
    register_flex_sync()
    register_preview()
    register_compiled_preview()
    register_rig_jiggle()


def unregister_nodes():
    from SourceIO.blender_bindings.source1.export_graph.flex_sync import unregister_flex_sync
    from SourceIO.blender_bindings.source1.export_graph.procedural_graph import unregister_preview
    from .compiled_preview_ui import unregister_sidebar_props
    from .flex_ui import unregister_keymaps
    from .rig_jiggle import unregister_rig_jiggle
    unregister_keymaps()
    unregister_rig_jiggle()
    nodeitems_utils.unregister_node_categories('SourceIO_Nodes')
    unregister_flex_sync()
    unregister_preview()
    unregister_compiled_preview()
    unregister_sidebar_props()

    from bpy.utils import unregister_class
    for cls in reversed((*classes, *_ui_classes())):
        unregister_class(cls)
