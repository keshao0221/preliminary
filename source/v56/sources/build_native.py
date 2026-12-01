"""Rebuild the pinned InfiniLM model extension for both full FL2VA arms."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
import time
import traceback
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[3]
MODEL = "InfiniLM/csrc/models/minimax_h3/minimax_h3_transformer.cpp"
EXTENSION = "_infinilm.cpython-311-x86_64-linux-gnu.so"
IMAGE = "harbor.sourcefind.cn:5443/dcu/admin/base/pytorch@sha256:05bb498a89d1828af64b16c946cc49569e7bb1f0d8fe6e4fff2f1f89163c66c8"
INPUTS = {
    "source": ("source/native_sources.zip",
               "1b6207f1638214ac7e8a89ca0aea0957a49fd2b5df89ea260ea45e643a58274c"),
    "tools": ("dependencies/build/build_tools.zip",
              "7583e972c492b7cdc8472dc1d2bfa6140b817e537c1b7dfca9163e86e22b932e"),
    "runtime": ("runtime/minimax_h3_portable_v1.zip",
                "c5aa13d94a918a348be9df9154acdd2ad250656156c0d4f2289c519363577946"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(command, log):
    with log.open("wb") as stream:
        proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if proc.returncode:
        raise RuntimeError(f"{command[0]} returned {proc.returncode}; see {log.name}")


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Expected one model integration anchor: " + old)
    return source.replace(old, new)


def patch_model(model):
    source = model.read_text()
    source = replace(source, '#include "minimax_h3_transformer.hpp"',
                     '#include "minimax_h3_transformer.hpp"\n#include "adaln_native.hpp"')
    for kind in ("msa", "mlp"):
        original = f"    normalized = apply_adaln(normalized, scale_{kind}, shift_{kind});"
        source = replace(source, original,
                         f"""    if (auto fused = minimax_v56::apply(minimax_v56::Operation::AdaLN, normalized, scale_{kind}, shift_{kind})) {{
        normalized = std::move(fused);
    }} else {{
    {original}
    }}""")
    source = replace(source, """    auto output = infinicore::op::add(
        hidden_states, infinicore::op::mul(gate_msa, attention_output));""",
                     """    auto output = minimax_v56::apply(minimax_v56::Operation::Residual, hidden_states, gate_msa, attention_output);
    if (!output) {
        output = infinicore::op::add(hidden_states, infinicore::op::mul(gate_msa, attention_output));
    }""")
    return replace(source, "    output = infinicore::op::add(output, infinicore::op::mul(gate_mlp, mlp_output));",
                   """    if (auto fused = minimax_v56::apply(minimax_v56::Operation::Residual, output, gate_mlp, mlp_output)) {
        output = std::move(fused);
    } else {
        output = infinicore::op::add(output, infinicore::op::mul(gate_mlp, mlp_output));
    }""")


def build(work, output, report):
    inputs = {}
    for role, (location, expected) in INPUTS.items():
        path = ROOT / location
        if digest(path) != expected:
            raise ValueError(f"{role} archive SHA differs")
        inputs[role] = path
    report["inputs_sha256"] = {role: sha for role, (_, sha) in INPUTS.items()}
    with ZipFile(inputs["source"]) as archive:
        archive.extractall(work, [name for name in archive.namelist()
                                 if name.startswith(("InfiniLM/csrc/", "InfiniCore/include/",
                                                     "InfiniLM/third_party/json/single_include/",
                                                     "InfiniLM/third_party/spdlog/include/"))])
    with ZipFile(inputs["tools"]) as archive:
        archive.extractall(work, [name for name in archive.namelist()
                                 if name.startswith("payload/cpp_deps/pybind11/include/")])
    libraries = ("infinicore_cpp_api", "infiniop", "infinirt", "infiniccl")
    link_dir = work / "link"
    link_dir.mkdir()
    with ZipFile(inputs["runtime"]) as archive:
        for lib in libraries:
            name = f"lib{lib}.so"
            (link_dir / name).write_bytes(archive.read(f"python/infinicore/lib/{name}"))
        reference_extension = link_dir / EXTENSION
        reference_extension.write_bytes(archive.read(f"python/infinilm/lib/{EXTENSION}"))
    model = work / MODEL
    report["pinned_transformer_sha256"] = digest(model)
    if report["pinned_transformer_sha256"] != "49c65828008ae2bb15f8e620d48717ed92ee781f4e7cdadff6e315b45374606a":
        raise RuntimeError("Unexpected pinned H3 transformer source")
    patched = patch_model(model)
    model.write_text(patched)
    (output / model.name).write_text(patched)
    header = Path(__file__).with_name("adaln_native.hpp").read_bytes()
    model.with_name("adaln_native.hpp").write_bytes(header)
    (output / "adaln_native.hpp").write_bytes(header)
    lm = work / "InfiniLM"
    includes = [work / "InfiniCore/include", work / "payload/cpp_deps/pybind11/include",
                lm / "third_party/spdlog/include", lm / "third_party/json/single_include",
                Path(sysconfig.get_path("include"))]
    options = ["-std=c++17", "-O3", "-DNDEBUG", "-D_GLIBCXX_USE_CXX11_ABI=1", "-fPIC", "-pthread"]
    sources = sorted(path for path in (lm / "csrc").rglob("*") if path.suffix in {".cpp", ".cc"})
    object_dir, log_dir = work / "object", output / "compile"
    object_dir.mkdir()
    log_dir.mkdir()
    objects = [object_dir / f"{i:03}.o" for i in range(len(sources))]
    report.update(compile_flags=options, sources=len(sources), jobs=4, patched_source_sha256=digest(model),
                  header_sha256=digest(output / "adaln_native.hpp"))
    print("H3_V56_NATIVE_COMPILE_BEGIN", len(sources), flush=True)

    def compile_object(row):
        source, obj = row
        run(["g++", *options, *[f"-I{path}" for path in includes], "-c", str(source), "-o", str(obj)],
            log_dir / (obj.stem + "_" + source.name + ".log"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(compile_object, zip(sources, objects)))
    result = output / EXTENSION
    run(["g++", "-shared", "-pthread", "-o", str(result), *map(str, objects), f"-L{link_dir}",
         *[f"-l{name}" for name in libraries], "-ldl"], output / "link.log")
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", str(result)], text=True)
    if not all(any(line.endswith(" " + name) for line in symbols.splitlines())
               for name in ("PyInit__infinilm", "minimax_v56_adaln_launch_count")):
        raise RuntimeError("Required model extension symbols are missing")
    dynamic = subprocess.check_output(["readelf", "-d", str(result)], text=True)
    (output / "dynamic.txt").write_text(dynamic)
    reference_dynamic = subprocess.check_output(["readelf", "-d", str(reference_extension)], text=True)
    needed = lambda table: [line.split("[", 1)[1].split("]", 1)[0]
                             for line in table.splitlines() if "(NEEDED)" in line]
    if "RUNPATH" in dynamic or "RPATH" in dynamic or needed(dynamic) != needed(reference_dynamic):
        raise RuntimeError("Unexpected extension dynamic dependencies")
    report.update(extension_name=result.name, extension_sha256=digest(result), extension_bytes=result.stat().st_size)
    print("H3_V56_NATIVE_COMPILE_COMPLETE", report["extension_sha256"], flush=True)


def main():
    output, run_id = Path(sys.argv[1]), sys.argv[2]
    started = time.monotonic()
    report = dict(status="FAILED", local_run_id=run_id, started_utc=datetime.now(timezone.utc).isoformat(),
                  image=IMAGE, gpu_executed=False, actual_model_executed=False)
    try:
        if sys.platform != "linux" or sys.version_info[:2] != (3, 11) or os.environ.get("HIP_VISIBLE_DEVICES") != "":
            raise RuntimeError("Expected offline Linux Python 3.11 build with no device mapping")
        (output / "build_native.py").write_bytes(Path(__file__).read_bytes())
        with TemporaryDirectory(prefix="minimax_v56_native_") as directory:
            build(Path(directory), output, report)
        report["status"] = "LOCAL_H3_V56_NATIVE_EXTENSION_BUILT"
    except BaseException:
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic() - started)
        (output / "local_build_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
