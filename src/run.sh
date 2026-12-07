#!/bin/bash
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
BASE_PYTHON=${LOOPLM_PYTHON:-python3}
if [[ ! -x "$BASE_PYTHON" ]]; then
  BASE_PYTHON=$(command -v python3.12 || true)
fi
if [[ -z "$BASE_PYTHON" || ! -x "$BASE_PYTHON" ]]; then
  printf '%s\n' '请将 LOOPLM_PYTHON 设为本机 arm64 CPython 3.12 的完整路径。' >&2
  exit 2
fi

exec /usr/bin/sandbox-exec -p '(version 1) (allow default) (deny network*)' \
  "$BASE_PYTHON" -B -u "$HERE/bootstrap.py" "$@"
