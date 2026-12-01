"""Verify repository files and embedded ZIP manifests; no GPU or model execution."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile


ROOT = Path(__file__).resolve().parent


def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_member(archive, name):
    digest = hashlib.sha256()
    with archive.open(name) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_member(name):
    part = PurePosixPath(name)
    if part.is_absolute() or ".." in part.parts or ":" in name or "\\" in name:
        raise RuntimeError("Unsafe archive member: " + name)


def verify_submission():
    manifest = json.loads((ROOT / "submission_manifest.json").read_text(encoding="utf-8"))
    seen = set()
    for item in manifest["files"]:
        name = item["path"]
        safe_member(name)
        if name in seen:
            raise RuntimeError("Duplicate submission member: " + name)
        seen.add(name)
        path = ROOT.joinpath(*PurePosixPath(name).parts)
        if not path.is_file():
            raise RuntimeError("Missing submission file: " + name)
        if path.stat().st_size != item["bytes"] or sha_file(path) != item["sha256"]:
            raise RuntimeError("Changed submission file: " + name)
    return len(manifest["files"])


def verify_zip_manifest(relative, manifest_name, rows_key="files"):
    path = ROOT / relative
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise RuntimeError("Duplicate ZIP member in " + relative)
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError("CRC failure in " + relative + ": " + bad)
        if manifest_name not in names:
            raise RuntimeError("Missing internal manifest in " + relative)
        manifest = json.loads(archive.read(manifest_name))
        rows = manifest[rows_key]
        seen = set()
        for item in rows:
            name = item["path"]
            safe_member(name)
            if name in seen:
                raise RuntimeError("Duplicate manifest member in " + relative + ": " + name)
            seen.add(name)
            if name not in names:
                raise RuntimeError("Manifest member missing from " + relative + ": " + name)
            if archive.getinfo(name).file_size != item["bytes"]:
                raise RuntimeError("Manifest size differs in " + relative + ": " + name)
            if sha_member(archive, name) != item["sha256"]:
                raise RuntimeError("Manifest SHA differs in " + relative + ": " + name)
        return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    parser.add_argument("--quick", action="store_true", help="Check submission files only")
    args = parser.parse_args()

    files = verify_submission()
    result = dict(status="FINAL_DELIVERY_INTEGRITY_VERIFIED", files=files,
                  gpu_executed=False, model_executed=False,
                  model_weights_bundled=False, formal_acceptance=False)
    if not args.quick:
        result["native_source_files"] = verify_zip_manifest("source/native_sources.zip", "source_manifest.json")
        result["portable_files"] = verify_zip_manifest("runtime/minimax_h3_portable_v1.zip", "portable_manifest.json")
        result["project_files"] = verify_zip_manifest(
            "runtime/minimax_h3_resident_adaln_ab_v56_project.zip", "release_manifest.json")
        with zipfile.ZipFile(ROOT / "runtime/minimax_h3_resident_adaln_ab_v56_project.zip") as archive:
            release = archive.read("release_manifest.json")
        if (ROOT / "runtime/project_manifest.json").read_bytes() != release:
            raise RuntimeError("runtime/project_manifest.json differs from the resident release manifest")
        identity = json.loads((ROOT / "config/runtime_identity.json").read_text(encoding="utf-8"))
        runtime_checks = {
            "run.py": "entry_sha256",
            "runtime/original_entry.py": "original_entry_sha256",
            "runtime/original_integration_manifest.json": "original_manifest_sha256",
            "runtime/runtime_template.zip": "template_sha256",
        }
        for relative, key in runtime_checks.items():
            if not (ROOT / relative).is_file() or sha_file(ROOT / relative) != identity[key]:
                raise RuntimeError("Runtime identity differs: " + relative)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
