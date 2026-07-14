#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "$root/.venv/bin/python" ]]; then
  python3 -m venv "$root/.venv"
  "$root/.venv/bin/pip" install "$root"
fi
cd "$root"
exec "$root/.venv/bin/python" -m qwen36_repro.private_validation "$@"
