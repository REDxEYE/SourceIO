"""Resolve the nodes upstream of an export-graph output into recipes."""
from __future__ import annotations

import numpy as np

from SourceIO.blender_bindings.source1.model_export.material_assets import (
    ClampedTexture, ExternalTextureSourceRecipe, ImageSourceRecipe, ProceduralTexture, bake_procedural, texture_pixels)


class GraphBuildError(RuntimeError):
    pass


TEXTURE, CHANNEL = 'TEXTURE', 'CHANNEL'
#: Sockets taking or giving one kind of pixels; SourceIOTextureOrChannelSocket takes either.
SOCKET_KINDS = {'SourceIOTextureSocket': TEXTURE, 'SourceIOTextureChannelSocket': CHANNEL}
ANY_KIND_SOCKET = 'SourceIOTextureOrChannelSocket'


def value_kind(value) -> str | None:
    """TEXTURE for HxWx3/4 pixels or a generated texture, CHANNEL for HxW values, else None (a number, a recipe)."""
    if isinstance(value, ClampedTexture):
        value = value.value
    if isinstance(value, np.ndarray):
        return {3: TEXTURE, 2: CHANNEL}.get(value.ndim)
    return TEXTURE if isinstance(value, ProceduralTexture) else None


def socket_kind(socket, seen=None) -> str | None:
    """TEXTURE or CHANNEL an output gives or a linked input receives, from the graph alone (no pixels computed);
    None when it can't tell yet (unlinked, a cycle). Texture or Channel outputs ask their node's ``result_kind``."""
    if not socket.is_output:
        return socket_kind(socket.links[0].from_socket, seen) if socket.is_linked else None
    node = socket.node
    if node.type == 'REROUTE':
        return socket_kind(node.inputs[0], seen)
    if node.mute:
        link = next((item for item in node.internal_links if item.to_socket == socket), None)
        return socket_kind(link.from_socket, seen) if link is not None else None
    kind = SOCKET_KINDS.get(socket.bl_idname)
    if kind is not None or not callable(getattr(node, 'result_kind', None)):
        return kind
    seen = set() if seen is None else seen
    if node.as_pointer() in seen:
        return None
    seen.add(node.as_pointer())
    return node.result_kind(lambda item: socket_kind(item, seen))


class GraphResolver:
    """Compute each upstream output once, preserving multi-input link order."""

    def __init__(self):
        self.cache = {}
        self.pixels = {}
        self.active = set()
        self._links = {}  # tree pointer -> link_index

    def pixels_for(self, value):
        if not isinstance(value, (ImageSourceRecipe, ExternalTextureSourceRecipe)):
            return value
        if value not in self.pixels:
            self.pixels[value] = texture_pixels(value)
        return self.pixels[value]

    def __call__(self, socket):
        if not socket.is_output:
            return self._input(socket)
        node = socket.node
        key = (node, socket)
        if key in self.cache:
            return self.cache[key]
        if node in self.active:
            raise GraphBuildError(f'Cycle detected at {node.name}')
        self.active.add(node)
        try:
            result = self._output(node, socket)
            if result is None:
                raise GraphBuildError(
                    f'{node.name}: output {socket.name} is unavailable')
            self.cache[key] = result
            return result
        finally:
            self.active.remove(node)

    def link_index(self, tree) -> dict:
        """The :func:`link_index` of a tree, made once per resolver."""
        index = self._links.get(tree.as_pointer())
        if index is None:
            index = self._links[tree.as_pointer()] = link_index(tree)
        return index

    def links(self, socket):
        """The links into an input socket."""
        return self.link_index(socket.id_data).get(socket.as_pointer(), ())

    def upstream(self, node):
        """:func:`upstream_nodes` of a node through this resolver's link index."""
        return upstream_nodes(node, self.link_index(node.id_data))

    def _input(self, socket):
        """The value an input socket receives: its one link, else its default. An input that takes only textures or
        only channels rejects the other kind (a Texture or Channel output, or a reroute, can bring either)."""
        links = self.links(socket)
        if not links:
            return getattr(socket, 'default_value', None)
        if len(links) != 1:
            raise GraphBuildError(
                f'{socket.node.name}: {socket.name} needs one input')
        value = self(links[0].from_socket)
        required = SOCKET_KINDS.get(socket.bl_idname)
        got = value_kind(value) if required else None
        if got is not None and got != required:
            raise GraphBuildError(f'{socket.node.name}: {socket.name} needs a {required.lower()}, '
                                  f'not a {got.lower()}')
        return value

    def _output(self, node, socket):
        if node.type == 'REROUTE':
            return self(node.inputs[0])
        if node.mute:
            return self._bypass(node, socket)
        if callable(getattr(node, 'recipe', None)):
            return node.recipe(self)
        if callable(getattr(node, 'process', None)):
            return self._process(node, socket)
        raise GraphBuildError(f'{node.name} is not an export graph node')

    def _bypass(self, node, socket):
        """A muted node passes its internal link through."""
        link = next((item for item in node.internal_links if item.to_socket == socket), None)
        if link is None:
            raise GraphBuildError(f'{node.name}: muted output has no bypass')
        return self(link.from_socket)

    def _process(self, node, socket):
        """Run a texture/flex process node; every output it produces is cached, the asked one is returned."""
        inputs = {}
        for item in node.inputs:
            if not item.enabled:
                continue
            value = self(item)
            if isinstance(value, ClampedTexture):
                raise GraphBuildError(f'{node.name}: its input comes from {value.node_name or "a Texture Clamp node"}, '
                                      f'whose clamping would be lost here; put the clamp node last, after {node.name}')
            inputs[item.name] = self.pixels_for(value)
        if not getattr(node, 'accepts_procedural', False):
            inputs = bake_procedural(inputs)
        try:
            values = node.process(inputs) or {}
        except ValueError as exc:
            # Texture ops raise ValueError without their node name; Export and Update Preview report
            # GraphBuildError. Flex nodes name themselves and their callers catch ValueError.
            # Not at the top: the node modules import this module
            from SourceIO.blender_bindings.ui.export_nodes.nodes.base_node import SourceIOTextureTreeNode
            if not isinstance(node, SourceIOTextureTreeNode):
                raise
            raise GraphBuildError(f'{node.name}: {exc}') from exc
        for output in node.outputs:
            if output.name in values:
                self.cache[(node, output)] = values[output.name]
        return self.cache.get((node, socket))


def link_index(tree) -> dict:
    """{input socket pointer: its links in Blender's multi-input order}. NodeSocket.links scans every link of the
    tree on each call, which made walking a large graph quadratic."""
    index = {}
    for link in tree.links:
        index.setdefault(link.to_socket.as_pointer(), []).append(link)
    for links in index.values():
        if len(links) > 1:
            links.sort(key=lambda link: link.multi_input_sort_id, reverse=True)
    return index


def upstream_nodes(output, links=None):
    """Nodes feeding ``output`` (itself first), each once; ``links``: a :func:`link_index` of its tree."""
    links = link_index(output.id_data) if links is None else links
    seen = set()
    queue = [output]
    while queue:
        node = queue.pop()
        if node in seen:
            continue
        seen.add(node)
        yield node
        for socket in node.inputs:
            queue.extend(link.from_node for link in links.get(socket.as_pointer(), ()))


def linked_inputs(socket, resolve):
    if resolve is None:
        raise ValueError(
            "Linked prop sockets require a resolve(output_socket) callback")
    # Blender displays multi-input links from the highest sort ID downward (as both orders give them)
    links = resolve.links(socket) if isinstance(resolve, GraphResolver) else socket.links
    return tuple(resolve(link.from_socket) for link in links)


def one_input(node, name, resolve, expected, required=False):
    values = linked_inputs(node.inputs[name], resolve)
    if len(values) > 1:
        raise ValueError(f"{node.name}: {name} accepts only one link")
    if not values:
        if required:
            raise ValueError(f"{node.name}: {name} is required")
        return None
    if not isinstance(values[0], expected):
        raise ValueError(f"{node.name}: {name} has the wrong recipe type")
    return values[0]


def many_inputs(node, name, resolve, expected):
    values = linked_inputs(node.inputs[name], resolve)
    if any(not isinstance(value, expected) for value in values):
        raise ValueError(f"{node.name}: {name} has the wrong recipe type")
    return values


# Nodes saved before an input existed lack its socket until the tree update adds it.
def optional_one(node, name, resolve, expected):
    return one_input(node, name, resolve, expected) if node.inputs.get(name) else None


def optional_many(node, name, resolve, expected):
    return many_inputs(node, name, resolve, expected) if node.inputs.get(name) else ()


def text_or_string(text, string):
    """Contents of an optional Text block, else the inline string."""
    return text.as_string() if text else string
