"""Offline build environment; used by build.py."""
import os
from pathlib import Path
import sysconfig

BASE = Path("/opt/minimax-h3-env")

def build_environment():
    env = os.environ.copy()
    env.pop("XMAKE_PROGRAM_DIR", None)
    env.update({
        "MINIMAX_ENV_ROOT": str(BASE), "MINIMAX_OFFLINE_ROOT": str(BASE / "build_tools"),
        "INFINI_ROOT": str(BASE / "infini"), "PYTHON": str(BASE / "venv/bin/python"),
        "HYGON_ARCH": "gfx936", "PYTORCH_ROCM_ARCH": "gfx936", "INFINILM_CXX11_ABI": "1",
        "XMAKE_ROOT": "y", "XMAKE_GLOBALDIR": str(BASE / "cache/xmake-global"),
        "XMAKE_PKG_INSTALLDIR": str(BASE / "cache/xmake-packages"),
        "XMAKE_PKG_CACHEDIR": str(BASE / "cache/xmake-downloads"),
        "XMAKE_TMPDIR": str(BASE / "cache/tmp"),
        "XMAKE_RCFILES": str(BASE / "build_tools/offline/xmake-extra.lua"),
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_SYSTEM": "/dev/null", "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0", "PIP_NO_INDEX": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    })
    env["PATH"] = ":".join([str(BASE / "venv/bin"), str(BASE / "build_tools/tools/bin"),
                               "/opt/dtk/cuda/cuda/bin", env.get("PATH", "")])
    env["PYTHONPATH"] = ":".join([str(BASE / "src/InfiniCore/python"), str(BASE / "src/InfiniLM/python")])
    env["LD_LIBRARY_PATH"] = ":".join([str(BASE / "infini/lib"),
        "/usr/local/lib/python3.11/site-packages/torch/lib", env.get("LD_LIBRARY_PATH", "")])
    # The vendor Python lives under /usr/local. The offline pybind11 recipe is
    # headers-only, so GCC must also receive Python's own development headers.
    for key in ("C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
        env[key] = ":".join(filter(None, [sysconfig.get_path("include"), env.get(key, "")]))
    for directory in ("cache/xmake-global", "cache/xmake-packages", "cache/xmake-downloads", "cache/tmp", "infini"):
        (BASE / directory).mkdir(parents=True, exist_ok=True)
    return env
