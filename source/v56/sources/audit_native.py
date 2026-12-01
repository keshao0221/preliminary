"""Independently audit the linked ELF without importing or running the extension."""

from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
import time
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[3]
ENVIRONMENT = ROOT / "submission_20261104/staging/dependencies/runtime/minimax_h3_portable_v1.zip"
PROJECT = ROOT / "optimization_20261104/delivery/resident_vae_reuse_vs_sync_v44/minimax_h3_resident_vae_reuse_vs_sync_v44_project.zip"
EXTENSION = "_infinilm.cpython-311-x86_64-linux-gnu.so"


class Elf:
    def __init__(self, data):
        if data[:7] != bytes.fromhex("7f454c46020101") or struct.unpack_from("<HH", data, 16) != (3, 62):
            raise ValueError("Expected an x86-64 Linux shared object")
        self.data = data
        offset = struct.unpack_from("<Q", data, 40)[0]
        width, count, strings = struct.unpack_from("<HHH", data, 58)
        rows = [struct.unpack_from("<IIQQQQIIQQ", data, offset + i * width) for i in range(count)]
        base, size = rows[strings][4:6]
        names = data[base:base + size]
        self.sections = {names[r[0]:names.index(b"\0", r[0])].decode(): r for r in rows}
        self.strings = self.section(".dynstr")

    def section(self, name):
        offset, size = self.sections[name][4:6]
        return self.data[offset:offset + size]

    def text(self, offset):
        return self.strings[offset:self.strings.index(b"\0", offset)].decode()

    def dynamic(self):
        return [(tag, self.text(value)) for tag, value in struct.iter_unpack("<qQ", self.section(".dynamic"))
                if tag in {1, 15, 29}]

    def symbols(self):
        return {self.text(name): (section, info >> 4)
                for name, info, other, section, value, size in struct.iter_unpack("<IBBHQQ", self.section(".dynsym"))
                if name}

    def versions(self):
        data = self.section(".gnu.version_r")
        offset = 0
        versions = set()
        while offset < len(data):
            version, count, file, aux, step = struct.unpack_from("<HHIII", data, offset)
            pos = offset + aux
            for i in range(count):
                _, _, _, name, following = struct.unpack_from("<IHHII", data, pos)
                versions.add((self.text(file), self.text(name)))
                pos += following
            if not step:
                break
            offset += step
        return versions


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def inspect(build):
    raw = (build / EXTENSION).read_bytes()
    original_report = (build / "local_build_report.json").read_bytes()
    prior = json.loads(original_report)
    if prior["status"] != "FAILED" or "Unexpected extension dynamic dependencies" not in prior["traceback"]:
        raise RuntimeError("Expected the specific recorded post-link check failure")
    if (len(list((build / "compile").glob("*.log"))) != prior["sources"] or (build / "link.log").stat().st_size
            or sha((build / "adaln_native.hpp").read_bytes()) != prior["header_sha256"]
            or sha((build / "minimax_h3_transformer.cpp").read_bytes()) != prior["patched_source_sha256"]):
        raise RuntimeError("Original build evidence differs")
    candidate = Elf(raw)
    with ZipFile(ENVIRONMENT) as environment, ZipFile(PROJECT) as project:
        original = Elf(environment.read("python/infinilm/lib/" + EXTENSION))
        with ZipFile(BytesIO(project.read("development/runtime/registered_core_release.zip"))) as registered:
            actual_core = registered.read("core_artifacts/libinfinicore_cpp_api.so")
        library_names = ("libinfiniop.so", "libinfinirt.so", "libinfiniccl.so")
        support = {name: environment.read("python/infinicore/lib/" + name) for name in library_names}
    if sha(actual_core) != "ab4240894cfd0c686df3303a790c9c82331cd1603dd71092b21da1d771372db4":
        raise RuntimeError("The current V44-registered core SHA differs")
    if candidate.dynamic() != original.dynamic() or any(tag != 1 for tag, _ in candidate.dynamic()):
        raise RuntimeError("Direct dynamic dependencies or search path changed")
    symbols = candidate.symbols()
    if not all(symbols.get(name, (0,))[0] for name in ("PyInit__infinilm", "minimax_v56_adaln_launch_count")):
        raise RuntimeError("Model initialization or dispatch counter symbol missing")
    dependencies = [Elf(actual_core), *(Elf(data) for data in support.values())]
    exports = {name for lib in dependencies for name, (section, binding) in lib.symbols().items() if section and binding}
    required = {name for name, (section, binding) in symbols.items()
                if not section and binding != 2 and ("10infinicore" in name or name.startswith("infini"))}
    if not required or required - exports:
        raise RuntimeError(f"Current V44 runtime is missing required symbols: {sorted(required - exports)}")
    added_versions = candidate.versions() - original.versions()
    if added_versions - {("libc.so.6", "GLIBC_2.3.4"), ("libstdc++.so.6", "GLIBCXX_3.4.9")}:
        raise RuntimeError(f"Unexpected dynamic symbol versions: {added_versions}")
    return dict(extension_name=EXTENSION, extension_sha256=sha(raw), extension_bytes=len(raw),
                original_build_id=prior["local_run_id"], original_build_report_sha256=sha(original_report),
                original_build_status=prior["status"], same_direct_dependencies_as_portable=True,
                direct_dependencies=[value for _, value in candidate.dynamic()],
                added_dynamic_symbol_versions=sorted(added_versions), current_core_sha256=sha(actual_core),
                resolved_infini_symbols=len(required), image=prior["image"],
                patched_source_sha256=prior["patched_source_sha256"], header_sha256=prior["header_sha256"])


def main():
    build, output = map(Path, sys.argv[1:])
    began = datetime.now(timezone.utc)
    started = time.monotonic()
    details = inspect(build)
    output.mkdir()
    report = dict(status="LOCAL_H3_V56_NATIVE_EXTENSION_BUILT", verification="STATIC_ELF_AUDIT_AFTER_LINK",
                  local_run_id=output.name, started_utc=began.isoformat(),
                  finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic() - started,
                  gpu_executed=False, actual_model_executed=False, **details)
    (output / "local_build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
