#!/bin/bash
set -euo pipefail

HERE="."
VENV_PY="python3"
BASE_INIT="$HERE/runs/C300M-zh-SFT/checkpoints/step-00000219"
R4_PACK="$HERE/packed-C500M-zh-pure"
R4_RUN="$HERE/runs/C500M-zh-pure"
SFT_PACK="$HERE/packed-SFT-zh-assistant"
SFT_RUN="$HERE/runs/C500M-zh-pure-SFT"

cd "$HERE"

echo "[round4-offline] Stage 1: 200M pure Simplified Chinese continuation (FP16 mixed-precision + mx.compile)"
if [[ -f "$R4_RUN/latest.json" ]]; then
  caffeinate -i /usr/bin/sandbox-exec -p '(version 1) (allow default) (deny network*)' \
    "$VENV_PY" -B -u "$HERE/tools/train_zh_fast.py" \
    --pack "$R4_PACK" \
    --run "$R4_RUN" \
    --resume
else
  caffeinate -i /usr/bin/sandbox-exec -p '(version 1) (allow default) (deny network*)' \
    "$VENV_PY" -B -u "$HERE/tools/train_zh_fast.py" \
    --pack "$R4_PACK" \
    --run "$R4_RUN" \
    --base "$BASE_INIT" \
    --precision fp16_mixed \
    --micro-batch 2 \
    --accumulation 32 \
    --learning-rate 6e-5 \
    --warmup-fraction 0.03 \
    --checkpoint-every 100 \
    --seed 20261205
fi

echo "[round4-offline] Stage 2: Assistant SFT on C500M-zh-pure"
if [[ -f "$SFT_RUN/latest.json" ]]; then
  caffeinate -i bash run.sh sft \
    --pack "$SFT_PACK" \
    --run "$SFT_RUN" \
    --resume
else
  caffeinate -i bash run.sh sft \
    --base "$R4_RUN" \
    --pack "$SFT_PACK" \
    --run "$SFT_RUN" \
    --learning-rate 1.5e-5 \
    --warmup-fraction 0.05 \
    --accumulation 32 \
    --checkpoint-every 50 \
    --seed 20261205
fi

echo "[round4-offline] Stage 3: Offline paired evaluation"
caffeinate -i /usr/bin/sandbox-exec -p '(version 1) (allow default) (deny network*)' \
  "$VENV_PY" -B -u "$HERE/tools/eval_sft_assistant.py" \
  --base "$R4_RUN" \
  --sft-run "$SFT_RUN"

echo "[round4-offline] All stages completed successfully."
