#!/usr/bin/env bash
# Train and evaluate every model in the report. Run from any directory with a GPU:
#   bash scripts/run_all.sh                  # all runs
#   bash scripts/run_all.sh baseline r4_rope # selected runs
# Finished runs are skipped, so the script can be restarted after an interruption.
# Extra train.py arguments can be passed through EXTRA_ARGS.
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE="${DEVICE:-cuda}"
RUNS_DIR="${RUNS_DIR:-runs}"
RESULTS_DIR="${RESULTS_DIR:-results}"
SELECTED="$*"

run() {  # name, preset ("-" = Problem 2 model), training config
  local name="$1" preset="$2" config="$3" out="$RUNS_DIR/$1" module=model_refined
  if [ -n "$SELECTED" ] && [[ " $SELECTED " != *" $name "* ]]; then return; fi
  if [ -f "$RESULTS_DIR/$name/val_metrics.json" ]; then echo "skip $name (finished)"; return; fi
  # Only an unfinished run can remain here; keep it aside instead of deleting it.
  if [ -d "$out" ]; then mv "$out" "$out.incomplete.$(date +%s)"; fi
  if [ "$preset" = "-" ]; then module=model; preset=baseline; fi
  echo "=== $name: module=$module preset=$preset config=$config ==="
  export HW8_PRESET="$preset"
  mkdir -p "$RESULTS_DIR/$name"
  python train.py --module "$module" --config "configs/$config.json" --out "$out" --device "$DEVICE" ${EXTRA_ARGS:-} \
    | tee "$RESULTS_DIR/$name/train_log.txt"
  python sample.py --checkpoint "$out/best.pt" --prompt "Once upon a time" --device "$DEVICE" | tee "$RESULTS_DIR/$name/sample.txt"
  # Problem 3 models are compared on validation only; test is for the Problem 2 result.
  if [ "$module" = model ]; then python evaluate.py --checkpoint "$out/best.pt" --split test --device "$DEVICE"; fi
  python evaluate.py --checkpoint "$out/best.pt" --split val --device "$DEVICE"
  cp "$out"/*.json "$RESULTS_DIR/$name/"
}

run baseline            -                small
run r0_postln_lr1e-3    baseline         lr1e-3
run r1_preln            preln            small
run r2_preln_lr1e-3     preln            lr1e-3
run r3_nodrop           preln_nodrop     lr1e-3
run r4_rope             rope             lr1e-3
run r5_swiglu           rope_swiglu      lr1e-3
run r6_bs64             rope_swiglu      lr1e-3_bs64
run r7_bs64_drop        rope_swiglu_drop lr1e-3_bs64

python scripts/summarize.py "$RESULTS_DIR"
