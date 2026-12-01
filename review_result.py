"""Review a final result ZIP structurally and by SHA256; no GPU or model execution."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


SUCCESS = "FINAL_FL2VA_OUTPUT_VERIFIED"
EXPECTED_H3 = 49
EXPECTED_MHA = 20384


def sha_member(archive, name):
    digest = hashlib.sha256()
    with archive.open(name) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, help="Optional project ZIP used by this run")
    parser.add_argument("--portable", type=Path, help="Optional portable environment ZIP used by this run")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()

    if not args.result.is_file():
        raise RuntimeError("Missing result ZIP: " + str(args.result))
    with zipfile.ZipFile(args.result) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise RuntimeError("Duplicate result ZIP member")
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError("Result ZIP CRC failure: " + bad)
        if "entry_report.json" not in names:
            raise RuntimeError("Result ZIP has no entry_report.json")
        report = json.loads(archive.read("entry_report.json"))
        videos = [name for name in names
                  if name.lower().endswith(".mp4") and "/" not in name]
        if len(videos) != 1:
            raise RuntimeError("Expected one root-level MP4, found: " + repr(videos))
        video = videos[0]
        video_sha = sha_member(archive, video)
        expected_video = report.get("video_sha256") or report.get("arms", {}).get("baseline", {}).get("final_video_sha256")
        if not expected_video or expected_video != video_sha:
            raise RuntimeError("Result MP4 SHA differs from entry_report.json")

    success = report.get("status") == SUCCESS
    checks = dict(archive_crc=True, entry_report=True, mp4_member=video, mp4_sha256=video_sha,
                  entry_status=report.get("status"), success=success,
                  expected_h3=EXPECTED_H3, actual_h3=report.get("completed_h3_calls"),
                  expected_mha=EXPECTED_MHA, actual_mha=report.get("mha_launches"),
                  complete_cases=report.get("complete_cases"))
    if success:
        if report.get("complete_cases") != 1:
            raise RuntimeError("Successful result does not contain exactly one completed case")
        if report.get("completed_h3_calls") != EXPECTED_H3 or report.get("mha_launches") != EXPECTED_MHA:
            raise RuntimeError("Successful result H3/MHA counters differ from the final profile")
    if args.bundle:
        expected = report.get("expected_bundle_sha256")
        checks["bundle_sha256_checked"] = bool(expected)
        if expected:
            if sha_file(args.bundle) != expected:
                raise RuntimeError("Provided project bundle differs from the result report")
            checks["bundle_sha256_matches"] = True
    if args.portable:
        expected = report.get("expected_environment_sha256")
        checks["portable_sha256_checked"] = bool(expected)
        if expected:
            if sha_file(args.portable) != expected:
                raise RuntimeError("Provided portable bundle differs from the result report")
            checks["portable_sha256_matches"] = True

    result = dict(status="FINAL_RESULT_ARCHIVE_REVIEWED" if success else "FINAL_RESULT_ARCHIVE_REVIEWED_NON_SUCCESS",
                  result_path=str(args.result.resolve()), archive_entries=len(names), checks=checks,
                  formal_quality_reviewed=False, official_acceptance_confirmed=False,
                  note="Structural and SHA review only; not a new GPU execution or similarity score.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
