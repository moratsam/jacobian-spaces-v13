#!/usr/bin/env bash
# Fit lenses across the Pythia checkpoint sweep, then generate plots.
#
#   ./run_all.sh            full sweep (19 checkpoints, ~48 prompts each)
#   ./run_all.sh --quick    smoke test (6 checkpoints, ~12 prompts each)
#
# Extra arguments (e.g. --model pythia-160m, --workers 8) are forwarded to
# both scripts.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"

# fit_checkpoints.py consumes --quick; plot.py doesn't, so filter it out.
PLOT_ARGS=()
for a in "$@"; do
  [[ "$a" == "--quick" ]] || PLOT_ARGS+=("$a")
done

if [[ "${1:-}" == "--quick" ]]; then
  shift
  "$PY" fit_checkpoints.py --steps quick "$@"
else
  "$PY" fit_checkpoints.py "$@"
fi
"$PY" plot.py "${PLOT_ARGS[@]}"
