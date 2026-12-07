#!/bin/bash
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
base="$HERE/runs/C200M-enriched/checkpoints/step-00003052"
command=${1:-}

if [[ "$command" == check ]]; then
  exec /bin/bash "$HERE/run.sh" check-round3 --output "$HERE/round3-verification.json"
fi

mix=${2:-}
if [[ "$mix" != zh && "$mix" != control ]]; then
  printf '%s\n' 'bash round3.sh check | pilot <zh|control> | score <zh|control> <步数> | resume <zh|control> [步数]' >&2
  exit 2
fi

pack="$HERE/packed-C300M-$mix"
run="$HERE/runs/C300M-$mix"
step=${3:-}
if [[ -n "$step" && ! "$step" =~ ^[1-9][0-9]*$ ]]; then
  printf '%s\n' '请使用十进制正整数填写步数。' >&2
  exit 2
fi

case "$command" in
  pilot)
    if [[ -f "$run/checkpoints/step-00000300/state.json" ]]; then
      printf '%s\n' "${mix} 的第 300 步检查点已存在。"
      exit 0
    fi
    set -- continue --base "$base" --pack "$pack" --run "$run" --learning-rate 0.00005 \
      --warmup-fraction 0.02 --stop-at-step 300
    if [[ -f "$run/latest.json" ]]; then
      set -- "$@" --resume
    fi
    exec /usr/bin/caffeinate -i /bin/bash "$HERE/run.sh" "$@"
    ;;
  score)
    if [[ -z "$step" ]]; then
      printf '%s\n' '请选择要评测的检查点步数。' >&2
      exit 2
    fi
    printf -v checkpoint 'step-%08d' "$step"
    exec /usr/bin/caffeinate -i /bin/bash "$HERE/run.sh" evaluate-round3 \
      --run "$run/checkpoints/$checkpoint" --output "$run/evaluations/round3-dev-$checkpoint-r4"
    ;;
  resume)
    set -- continue --pack "$pack" --run "$run" --resume
    if [[ -n "$step" ]]; then
      set -- "$@" --stop-at-step "$step"
    fi
    exec /usr/bin/caffeinate -i /bin/bash "$HERE/run.sh" "$@"
    ;;
  *)
    printf '%s\n' '请选择 check、pilot、score 或 resume。' >&2
    exit 2
    ;;
esac
