__all__ = [
    "VPKFile",
    "compression", "image", "mesh", "vtf",
]

import importlib
import platform
import sys


def _plat_pkg() -> str:
    sysplat = sys.platform  # 'win32', 'linux', 'darwin', 'android'
    # CPython 3.13+ reports 'android'; older Android builds (e.g. Termux) report 'linux' but have getandroidapilevel.
    if sysplat == "android" or hasattr(sys, "getandroidapilevel"):
        arch = {"aarch64": "arm64", "x86_64": "x86_64"}.get(platform.machine())
        if arch is None:
            raise ImportError(f"{__name__}: unsupported Android architecture {platform.machine()}")
        # The module needs libpython3.so, which Blender's Android port does not ship and Termux keeps off the
        # linker's search path. A bundled stub with that soname, depending on this version's (already loaded)
        # libpython3.X.so, stands in for it: once loaded by path the linker matches the dependency by soname.
        import ctypes, os
        stub = os.path.join(os.path.dirname(__file__), f"android_{arch}",
                            "python{}.{}".format(*sys.version_info[:2]), "libpython3.so")
        if os.path.isfile(stub):
            ctypes.CDLL(stub)
        return f".android_{arch}.pylib"
    if sysplat == "win32":
        return ".windows.pylib"
    if sysplat.startswith("linux"):
        machine = platform.machine().lower()
        if machine in ("x86_64", "amd64"):
            return ".linux.pylib"
        if machine in ("aarch64", "arm64"):
            return ".linux_arm64.pylib"
        raise ImportError(f"{__name__}: unsupported Linux architecture {platform.machine()}")
    if sysplat == "darwin":
        return ".macos.pylib"
    raise ImportError(f"{__name__}: unsupported platform {sysplat}")

def _load_native_and_alias():
    native_mod_name = _plat_pkg()
    native = importlib.import_module(native_mod_name, __package__)

    # Re-export top-level API (add/remove names as you like)
    for name in ("VPKFile",):
        if hasattr(native, name):
            globals()[name] = getattr(native, name)

    # Alias native submodules under our *current* package path
    # so 'from my_addon.sub1.sub2.pylib.compression import ...' works.
    # A native build without studiomdl leaves it out: `from ...pylib import studiomdl` raises ImportError there.
    for sub in ("compression", "image", "mesh", "vtf", "studiomdl"):
        submod = getattr(native, sub, None)
        if submod is None:
            continue
        setattr(sys.modules[__name__], sub, submod)
        sys.modules[f"{__name__}.{sub}"] = submod
        if sub not in __all__:
            __all__.append(sub)

_load_native_and_alias()