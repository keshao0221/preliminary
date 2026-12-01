#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export REPO
export IFAB_AFS_HOME="${IFAB_AFS_HOME:-$REPO/work}"
export MODEL="${MODEL:-/public/home/aclsylqidf/shared/MiniMax-H3}"
export REFERENCE_VIDEO="${REFERENCE_VIDEO:-}"
export JOBS="${JOBS:-6}"
if [[ -z "$REFERENCE_VIDEO" && -f "$REPO/examples/reference_fl2va.mp4" ]]; then
  export REFERENCE_VIDEO="$REPO/examples/reference_fl2va.mp4"
fi

mkdir -p "$IFAB_AFS_HOME"
WORK="$(mktemp -d "${IFAB_AFS_HOME}/h3_final_XXXXXX")"
export WORK
BUILD="$WORK/build"
mkdir -p "$WORK"

source /opt/dtk/env.sh
cd "$REPO"

# Precompiled path is the default. Set BUILD=1 to run the optional local build.
if [[ "${BUILD:-0}" == "1" ]]; then
  if ! python3.11 prepare_dependencies.py --check >/dev/null 2>&1; then
    python3.11 prepare_dependencies.py \
      --archive "$REPO/environment/final_dependencies.zip" \
      2>&1 | tee "$WORK/dependencies.log"
  fi
  python3.11 prepare_dependencies.py --check
  python3.11 build.py --workdir "$BUILD" --stage all --jobs "$JOBS" \
    2>&1 | tee "$WORK/build.log"
fi

python3.11 verify.py --output "$WORK/integrity.json" \
  2>&1 | tee "$WORK/integrity.log"

mkdir -p "$IFAB_AFS_HOME/input/runtime"
cp "$REPO/run.py" "$IFAB_AFS_HOME/input/run.py"
cp "$REPO/assets/Golde33443.jpg" "$IFAB_AFS_HOME/input/Golde33443.jpg"
cp "$REPO/runtime/minimax_h3_portable_v1.zip" \
   "$IFAB_AFS_HOME/input/runtime/"
cp "$REPO/runtime/minimax_h3_resident_adaln_ab_v56_project.zip" \
   "$IFAB_AFS_HOME/input/runtime/"

python3.11 "$IFAB_AFS_HOME/input/run.py" \
  2>&1 | tee "$WORK/run_console.log"

RESULT_ZIP="$(ls -1t "$IFAB_AFS_HOME"/outputs/final_fl2va_*.zip | head -n 1)"
printf 'RESULT_ZIP=%s\n' "$RESULT_ZIP"
unzip -p "$RESULT_ZIP" fl2va_768x928_50steps.mp4 > "$WORK/candidate_fl2va.mp4"

python3.11 review_result.py \
  --result "$RESULT_ZIP" \
  --bundle "$REPO/runtime/minimax_h3_resident_adaln_ab_v56_project.zip" \
  --portable "$REPO/runtime/minimax_h3_portable_v1.zip" \
  --output "$WORK/result_review.json" \
  2>&1 | tee "$WORK/result_review.log"

if [[ -n "$REFERENCE_VIDEO" && -f "$REFERENCE_VIDEO" ]]; then
  python3.11 "$REPO/tools/minimax_h3_compare.py" \
    --tasks fl2va --model-path "$MODEL" \
    --reference-fl2va-video "$REFERENCE_VIDEO" \
    --infinilm-fl2va-video "$WORK/candidate_fl2va.mp4" \
    --output-dir "$WORK/official_comparison" \
    2>&1 | tee "$WORK/official_compare.log"
else
  printf 'REFERENCE_VIDEO_NOT_PROVIDED: official comparison skipped\n'
fi

printf 'MANUAL_OUTPUT_DIRECTORY=%s\n' "$WORK"
