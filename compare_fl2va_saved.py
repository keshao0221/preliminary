"""Run the unmodified InfiniLM FL2VA video comparison through a simple wrapper."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
TOOL = ROOT / "tools/minimax_h3_compare.py"


def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-video", type=Path, required=True)
    parser.add_argument("--reference-video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=ROOT)
    args = parser.parse_args()

    for path in (args.candidate_video, args.reference_video):
        if not path.is_file():
            raise RuntimeError("Missing MP4: " + str(path))
    if not TOOL.is_file():
        raise RuntimeError("Missing comparison tool: " + str(TOOL))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    identity = dict(candidate_video=str(args.candidate_video.resolve()),
                    candidate_sha256=sha_file(args.candidate_video),
                    reference_video=str(args.reference_video.resolve()),
                    reference_sha256=sha_file(args.reference_video),
                    comparison_tool_sha256=sha_file(TOOL))
    print("FINAL_COMPARE_INPUTS " + json.dumps(identity, ensure_ascii=False), flush=True)
    command = [sys.executable, str(TOOL), "--tasks=fl2va",
               "--model-path", str(args.model_path),
               "--reference-fl2va-video", str(args.reference_video),
               "--infinilm-fl2va-video", str(args.candidate_video),
               "--output-dir", str(args.output_dir)]
    completed = subprocess.run(command, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
