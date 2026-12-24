#!/usr/bin/env bash
# Install qwen-sparse-attn-mars runtime dependencies (offline-aware).
#
# Usage:
#   bash mars/scripts/install_deps.sh [PYTHON]
#
# Behavior:
#   - Offline (real GPU machine): if a wheelhouse directory is given via
#     WHEELHOUSE env (or exists at ./wheelhouse next to the tree root), install
#     with `pip install --no-index --find-links <wheelhouse>` from
#     mars/requirements.txt.
#   - Online fallback: plain `pip install -r mars/requirements.txt` (only works
#     where the Mars platform builds are published; they are not on public
#     PyPI).
#
# The package itself is installed separately after a wheel build:
#   pip install --no-index --no-deps dist/qwen_sparse_attn-*.whl
set -eu

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TREE_ROOT="$(cd "$HERE/../.." && pwd)"
REQ="$TREE_ROOT/mars/requirements.txt"
PYTHON="${1:-python3}"
WHEELHOUSE="${WHEELHOUSE:-$TREE_ROOT/wheelhouse}"

if [ ! -f "$REQ" ]; then
  echo "ERROR: requirements file not found: $REQ" >&2
  exit 1
fi

if [ -d "$WHEELHOUSE" ] && [ -n "$(ls -A "$WHEELHOUSE" 2>/dev/null)" ]; then
  echo "== offline install from wheelhouse: $WHEELHOUSE =="
  "$PYTHON" -m pip install --no-index --find-links "$WHEELHOUSE" -r "$REQ"
else
  echo "== no wheelhouse at $WHEELHOUSE — falling back to online pip =="
  echo "== (Mars platform builds are not on public PyPI; provide a wheelhouse"
  echo "==  on the real machine for offline install)"
  "$PYTHON" -m pip install -r "$REQ"
fi

echo "done. Next: build & install the package wheel:"
echo "  python3 setup.py bdist_wheel -d dist"
echo "  $PYTHON -m pip install --no-index --no-deps dist/qwen_sparse_attn-*.whl"