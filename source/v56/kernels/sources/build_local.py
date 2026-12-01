"""Offline cross-compilation of the NineToothed AdaLN pair for gfx936."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory
import time
import traceback


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "delivery/mha_full_tile_v38/run_minimax_h3_mha_full_tile_v38.py"
REFERENCE_SHA = "1628e48b6621fa0507d7c4019dd14067984e437636960ff6bf44737a7df18462"
IMAGE = "harbor.sourcefind.cn:5443/dcu/admin/base/pytorch@sha256:05bb498a89d1828af64b16c946cc49569e7bb1f0d8fe6e4fff2f1f89163c66c8"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def compile_pair(output, compiler_compat):
    import ast
    import torch
    import triton
    import ninetoothed.generation as generation
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    install = load("v54_backend_compat", compiler_compat).install
    definition = load("v54_adaln_definition", output / "adaln_definition.py")
    compatibility = install(output / "compiler_compatibility")
    generation.CACHE_DIR = output / "generated"
    generation.CACHE_DIR.mkdir()
    version = dict(torch=torch.__version__, triton=importlib.metadata.version("triton"),
                   ninetoothed=importlib.metadata.version("ninetoothed"))
    if torch.cuda.device_count() or version["ninetoothed"] != "0.26.0" or version["triton"] != "3.5.1+das.opt1.dtk2604.torch290":
        raise RuntimeError("Expected pinned toolchain with no visible GPU")

    class FixedTileGenerator(generation.CodeGenerator):
        def __init__(self):
            ast.NodeTransformer.__init__(self)
            self._min_num_elements = 1
            self._max_num_elements = definition.TILE

    args_pattern = ("pointer", "size_0", "size_1", "stride_0", "stride_1")
    kernels = {}
    for application in (definition.adaln, definition.gated_residual):
        name = application.__name__
        location = output / name
        location.mkdir()
        symbol = "minimax_nine_" + name
        source = Path(FixedTileGenerator()(application, "torch", symbol, 4, 1, 1, False))
        (location / "ninetoothed_generated.py").write_bytes(source.read_bytes())
        kernel = getattr(load("generated_" + name, source), symbol)
        expected = [f"ninetoothed_{letter}_{role}_{field}"
                    for letter, role in zip("abcd", application.__annotations__) for field in args_pattern]
        if kernel.arg_names != expected:
            raise RuntimeError(f"Unexpected generated positional signature: {kernel.arg_names}")
        signature = {arg: "*bf16" if arg.endswith("_pointer") else "i64" for arg in expected}
        compiled = triton.compile(ASTSource(kernel, signature=signature), target=GPUTarget("hip", "gfx936", 64),
                                  options={"num_warps": 4, "num_stages": 1, "enable_fp_fusion": False})
        metadata = compiled.metadata._asdict()
        if metadata["shared"] or metadata.get("global_scratch_size") or metadata.get("profile_scratch_size"):
            raise RuntimeError("Unexpected LDS or scratch")
        for extension, value in compiled.asm.items():
            (location / f"kernel.{extension}").write_bytes(value if isinstance(value, bytes) else value.encode())
        llir = compiled.asm["llir"]
        header = next(line for line in llir.splitlines() if line.startswith("define amdgpu_kernel"))
        arguments = header.partition("(")[2].split(") local_unnamed_addr", 1)[0]
        types = re.findall(r"(?:^|, )(ptr\b|i64\b)", arguments)
        expected_types = ["ptr" if kind == "*bf16" else "i64" for kind in signature.values()] + ["ptr", "ptr"]
        if types != expected_types:
            raise RuntimeError("Unexpected V54 LLVM ABI")
        bf16_rounds = llir.count("cvt.rn.bf16") + len(re.findall(r"fptrunc .* to bfloat", llir))
        if not bf16_rounds and "and i32" not in llir:
            raise RuntimeError("No BF16 rounding found in lowered LLVM")
        binary = compiled.asm["hsaco"]
        if binary[:9] != b"\x7fELF\x02\x01\x01@\x03" or struct.unpack_from("<H", binary, 18)[0] != 224 or struct.unpack_from("<I", binary, 48)[0] != 1410:
            raise RuntimeError("Unexpected gfx936 HSACO ELF flags")
        (location / "compiler_metadata.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n")
        kernels[name] = dict(sha256=sha(binary), bytes=len(binary), symbol=symbol, tile=definition.TILE, threads=256,
                             shared_bytes=0, signature=signature, trailing_null_scratch_arguments=2,
                             generated_source_sha256=sha(source.read_bytes()))
        print("LOCAL_H3_V54_NINE_BUILT", name, kernels[name]["sha256"], flush=True)
    return dict(kernels=kernels, llvm_abi_verified=True, local_visible_gpu_count=0, versions=version,
                compiler_compatibility=compatibility)


def main():
    output, run_id = Path(sys.argv[1]), sys.argv[2]
    start = time.monotonic()
    report = dict(status="FAILED", local_run_id=run_id, started_utc=datetime.now(timezone.utc).isoformat(),
                  image=IMAGE, gpu_executed=False, actual_model_executed=False)
    try:
        if sha(REFERENCE.read_bytes()) != REFERENCE_SHA or sys.platform != "linux" or sys.version_info[:2] != (3, 11):
            raise RuntimeError("Incorrect source reference or build runtime")
        reference = load("v54_verified_staging_helpers", REFERENCE)
        definition = Path(__file__).with_name("adaln_definition.py").read_bytes()
        (output / "adaln_definition.py").write_bytes(definition)
        (output / "build_local.py").write_bytes(Path(__file__).read_bytes())
        report.update(source_sha256=sha(definition), build_driver_sha256=sha(Path(__file__).read_bytes()),
                      compiler_site_sha256=reference.TOOLCHAIN_SHA)
        with TemporaryDirectory(prefix="minimax_v54_adaln_build_") as directory:
            build = Path(directory)
            site = build / "site"
            reference.stage_compiler_site(REFERENCE.parent / reference.TOOLCHAIN_NAME, site, output)
            reference.unpack_release(ROOT / "delivery/mha_full_tile_v36" / reference.BUNDLE_NAME, build)
            os.environ["TRITON_CACHE_DIR"] = str(build / "triton-cache")
            sys.path.insert(0, str(site))
            backend = build / "build_sources/C64K64_REBUILD/backend_compat.py"
            (output / "backend_compat.py").write_bytes(backend.read_bytes())
            report.update(compile_pair(output, backend))
        report["status"] = "LOCAL_GFX936_ADALN_PAIR_BUILD_COMPLETE"
    except Exception:
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic() - start)
        (output / "local_build_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
