"""Load robosuite with the MuJoCo 3.2 DLL layout on Windows."""

import ctypes
import importlib
import os
from pathlib import Path


def load():
    if os.name != "nt":
        return importlib.import_module("robosuite")

    if os.environ.get("MUJOCO_GL", "").lower() in {"", "egl", "glx", "osmesa"}:
        os.environ["MUJOCO_GL"] = "wgl"

    import mujoco

    mujoco_dll = Path(mujoco.__file__).with_name("mujoco.dll")
    original_win_dll = ctypes.WinDLL

    def win_dll(name, *args, **kwargs):
        if (
            isinstance(name, (str, os.PathLike))
            and Path(name).name.lower() == "mujoco.dll"
            and not Path(name).exists()
        ):
            name = str(mujoco_dll)
        return original_win_dll(name, *args, **kwargs)

    ctypes.WinDLL = win_dll
    try:
        suite = importlib.import_module("robosuite")
    finally:
        ctypes.WinDLL = original_win_dll

    import robosuite.macros as macros

    macros.MUJOCO_GPU_RENDERING = False
    import robosuite.utils.binding_utils as binding_utils

    binding_utils._MUJOCO_GL = "wgl"
    return suite


suite = load()
