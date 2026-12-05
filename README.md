[![Blender](https://img.shields.io/badge/Blender->=_4.5-orange?logo=blender&logoColor=white)](https://www.blender.org/download)
[![Download](https://img.shields.io/github/downloads/REDxEYE/SourceIO/total?label=Download&logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIyNCIgaGVpZ2h0PSIyNCIgdmlld0JveD0iMCAwIDI0IDI0Ij4KCTxwYXRoIGZpbGw9IndoaXRlIiBkPSJNMTEuMiAwYS44LjggMCAwIDAtLjguOHYxMS40TDcuMjYgOS40NGEuODAzLjgwMyAwIDAgMC0xLjEzLjA3NGwtMS4wNSAxLjJhLjguOCAwIDAgMCAuMDczIDEuMTNsNi4zMyA1LjU0YS43OTUuNzk1IDAgMCAwIDEuMDUgMGw2LjMyLTUuNTRhLjguOCAwIDAgMCAuMDc0LTEuMTNsLTEuMDUtMS4yYS44MDQuODA0IDAgMCAwLTEuMTMtLjA3NGwtMy4xNCAyLjc2Vi44YS44LjggMCAwIDAtLjgtLjh6bS04IDIwLjhhLjguOCAwIDAgMC0uOC44djEuNmEuOC44IDAgMCAwIC44LjhoMTcuNmEuOC44IDAgMCAwIC44LS44di0xLjZhLjguOCAwIDAgMC0uOC0uOHoiPjwvcGF0aD4KPC9zdmc+Cg==)](https://github.com/REDxEYE/SourceIO/archive/refs/heads/master.zip)
[![Discord](https://img.shields.io/discord/554001378532655104?label=Chat&logo=discord&logoColor=white)](https://discord.gg/SF82W6aZ67)

# SourceIO
SourceIO is a Blender(4.5+) addon for importing source engine textures/models/maps
Our Discord server https://discord.gg/SF82W6aZ67

Current TODO list -> [TODO.md](TODO.md)

Small WIKI -> [WIKI](https://github.com/REDxEYE/SourceIO/wiki)
# Usage
In order to find the import tools you simply need to go to File>Import>Source Engine Assets
![](https://cdn.discordapp.com/attachments/786989240529059900/1143975506589515886/image.png)

Enable **Rebuild export graph** when importing a modern Source 1 MDL to
reconstruct editable flex rules, procedural bones, and materials from the
imported model and Blender images. Use **Edit flex rules** on the **Flex rule
group** to open its rules. Set separate content and game output roots before
exporting. The import log lists omissions.
Flex controllers keep hyphens and spaces in their names. In raw flex expressions,
double-quote those names, for example `"Eyes-Sad"`.
Flex Sequence nodes can blend linearly, crossfade smoothly, or fade through Basis between stops.
**Cumulative** ramps each key in without fading the previous keys out. A Basis
stop holds the current blend rather than resetting it.

With a Blender material selected and a VMT node linked to the model output,
SourceIO fills the default VMT path from the first `$cdmaterials` directory.
Use **External VTF** to link an existing game texture directly to a VMT node.
Enter its path under `materials/`. The texture is referenced, not exported.
Selecting a Geometry source fills **Rig** if it has exactly one Armature
modifier with a target. Explicit VMT paths and rig picks are preserved.
Muted shape keys are omitted from export and flex rule generation. Existing
rule connections are kept so unmuting a key can restore its behavior.
On automatic flex export, an underscore name gets its own slider unless its
distinct parts are all exported shape keys on the same mesh. For example,
`JAW_0` is a slider, while `jaw_smile` is a corrective if `jaw` and `smile`
exist. Geometry with vertex animation clips keeps the legacy combination setup.
Direct export checks the bundled StudioMDL's 512-slot flex controller limit
before submitting the model. Stereo, N-way, and eyelid controls can use more
than one slot. SFM's HLMV still crashes on models with more than 128 controllers.

After compiling from the **Source 1 model output**, click **Package** and
choose a folder. It copies the compiled model and sidecars, plus referenced
VMTs and VTFs, into `models/` and `materials/` without recompiling.

In the Source 1 export graph, use **Add → Textures → Tile Texture** to bake
horizontal and vertical repeats into the input pixels without changing material
UVs. By default, output dimensions are the source dimensions multiplied by the
tile counts. Enable **Resize Output** for bilinear resampling to an exact width
and height.

Use **Add → Textures → Mix Textures** to blend two textures of the same
resolution. Set a constant **Factor**, or link a same-resolution channel as a
per-pixel mask. A factor of 0 selects A, and 1 selects B. Alpha is blended too.

On **Stereo flex rule**, selecting a `.L` or `.R` shape key fills the
opposite field if it is empty and the matching unmuted key exists.

Use **Add → Flex rules → Flex sequence rule** to crossfade through an ordered
list of shape keys on one mesh. Connect a single non-stereo controller's
**Value** to the sequence and its **Controller** output to the **Flex rules**
collector. Connect the sequence's **Rule** to the same collector. The first
pose is at 0, the last at 1, and adjacent poses ease in and out between
evenly spaced stops. Choose **Basis** first for a neutral default pose.
Enable **Use shape key range** to use each key's Blender slider maximum
instead of a unit peak. A negative slider minimum adds a reversed pose before
that key's forward pose. The controller still runs from 0 to 1.

# Credits
* [datamodel.py](https://github.com/Artfunkel/BlenderSourceTools/blob/master/io_scene_valvesource/datamodel.py) by [Artfunkel](https://github.com/Artfunkel)
* [ValveResourceFormat](https://github.com/SteamDatabase/ValveResourceFormat) For initial research on Source2 file formats
* [BlenderVertexLitGeneric](https://github.com/syborg64/BlenderVertexLitGeneric) Shader nodegroup by [syborg64](https://github.com/syborg64)
* [equilib](https://github.com/haruishi43/equilib) Cubemap to equirectangular converter by [haruishi43](https://github.com/haruishi43/equilib)
* [HFSExtract](https://github.com/yretenai/HFSExtract) HFS extractor that was used to write native decryptor by [yretenai](https://github.com/yretenai)
* Idea for better HWM expression handling by [hisanimations](https://youtube.com/c/hisanimations)
# Supported formats (v5.3.0):

## Source 1
| File Type | Contents                          | Import             | Export            |
| ------    | ------                            | ------             | ------            |
| .MDL      | Model                             | :heavy_check_mark: | Model graph (native DMX/SMD; StudioMDL) |
| .BSP      | Map Files (Compiled)              | :heavy_check_mark: | Not Planned       |
| .VMF      | Map Files (Hammer Format)         | Not Planned        | Not Planned       |
| .VTF      | Textures                          | :heavy_check_mark: | :heavy_check_mark: |
| .VMT      | Materials                         | :heavy_check_mark: | Model graph |

## Source 2
| File Type | Contents                          | Import              | Export       |
|-----------| ------                            |---------------------|--------------|
| .VMDL     | Model                             | :heavy_check_mark:  | Not Planned  |
| .VMAP     | Map Files (Compiled)              | :heavy_check_mark:  | Not Planned  |
| .VMAP     | Map Files (Hammer Format)         | Not Planned         | Not Planned  |
| .VTEX     | Textures                          | :heavy_check_mark:  | :x:          |
| .VMAT     | Materials                         | :heavy_check_mark:  | :x:          |

## Supported games
| Game      | Status                                                                                          |
|-----------| ------------------------------------------------------------------------------------------------|
| CSGO              | Partial support: models, maps(not all entities), textures, materials                    | 
| TF2               | Full support                                                                            |
| Source FilmMaker  | Full support                                                                            |
| Garry's Mod       | Full support                                                                            |
| HL2 and episodes  | Full support                                                                            |
| Portal 1/2        | Full support                                                                            |
| L4D2              | Full support(expect infected materials)                                                 | 
| Vindictus         | Partial support: (models, maps(not all entities), textures, materials(not all shaders)  | 
| BlackMesa         | Full support                                                                            |
| Titanfall 1       | Partial support: maps(not all entities), models, textures, materials                    |
| Counter Strike 2  | Partial support: (models, maps(not all entities), textures, materials(not all shaders, require blender 3.4 or newer)  |
| Half-Life: Alyx   | Partial support: (models, maps(not all entities), textures, materials(not all shaders)  |
| S&BOX             | Partial support: Waiting for full release                                               |
| Aperture Desk Job | Partial support: (models, maps(not all entities), textures, materials(not all shaders)  |
