#!/bin/bash
set -euo pipefail

HERE="."
VENV_PY="python3"
RUN_DIR="$HERE/runs/C300M-zh-SFT"
PACK_DIR="$HERE/packed-SFT-zh-assistant"
BASE_CKPT="$HERE/runs/C300M-zh/checkpoints/step-00003052"

cd "$HERE"

if [[ -f "$RUN_DIR/latest.json" ]]; then
  echo "[offline-sft] Resuming existing SFT run in $RUN_DIR"
  caffeinate -i bash run.sh sft \
    --pack "$PACK_DIR" \
    --run "$RUN_DIR" \
    --resume
else
  echo "[offline-sft] Starting fresh SFT run in $RUN_DIR"
  caffeinate -i bash run.sh sft \
    --base "$BASE_CKPT" \
    --pack "$PACK_DIR" \
    --run "$RUN_DIR" \
    --learning-rate 1.5e-5 \
    --warmup-fraction 0.05 \
    --accumulation 32 \
    --checkpoint-every 50 \
    --seed 20261205
fi

echo "[offline-sft] Running offline paired evaluation..."
caffeinate -i /usr/bin/sandbox-exec -p '(version 1) (allow default) (deny network*)' \
  "$VENV_PY" -B -u "$HERE/tools/eval_sft_assistant.py"
echo "[offline-sft] All done."
