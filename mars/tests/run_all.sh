#!/usr/bin/env bash
# One-click functional test runner for qwen-sparse-attn-mars (real Mars GPU).
#
# Conditions:
#   - Real Mars GPU machine with the Mars toolchain at /opt/hpcc (HPCC_PATH
#     and companion env are auto-exported below; the Mars torch build gates
#     its device backend on HPCC_PATH at import time).
#   - Two venvs (defaults, overridable):
#       VENV_OURS   ($HOME/venv-qsa)        — this source port installed
#       VENV_VENDOR ($HOME/venv-qsa-vendor) — vendor prebuilt wheel (oracle;
#                                             step is skipped if absent)
#   - GPU selection via CUDA_VISIBLE_DEVICES (default 1 on the shared
#     real-machine; overridable). The GPU is taken through the shared test
#     lock file when it exists (flock, 7200s wait).
#
# Usage:
#   bash mars/tests/run_all.sh
#   CUDA_VISIBLE_DEVICES=0 SKIP_VENDOR=1 bash mars/tests/run_all.sh
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- environment (auto-export; caller values win) -------------------------
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export PATH="$HPCC_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

VENV_OURS="${VENV_OURS:-$HOME/venv-qsa}"
VENV_VENDOR="${VENV_VENDOR:-$HOME/venv-qsa-vendor}"
RESULTS_DIR="${RESULTS_DIR:-$(mktemp -d /tmp/qsa-test-XXXXXX)}"
LOCK_FILE="${GPU_LOCK_FILE:-$HOME/.gpu-test.lock}"

# ---- shared-GPU queue: re-exec under flock when the lock file exists ------
if [ -e "$LOCK_FILE" ] && [ -z "${QSA_LOCKED:-}" ]; then
  export QSA_LOCKED=1
  exec flock -w 7200 "$LOCK_FILE" bash "$0" "$@"
fi

PY_OURS="$VENV_OURS/bin/python"
PY_VENDOR="$VENV_VENDOR/bin/python"

if [ ! -x "$PY_OURS" ]; then
  echo "ERROR: our venv python not found: $PY_OURS (set VENV_OURS)" >&2
  exit 2
fi

echo "== environment =="
echo "HPCC_PATH=$HPCC_PATH"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "our venv:      $VENV_OURS"
echo "vendor venv:   $VENV_VENDOR"
echo "results dir:   $RESULTS_DIR"

"$PY_OURS" - <<'EOF'
import os
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")
import torch, qwen_sparse_attn
print("torch:", torch.__version__)
print("triton:", __import__("triton").__version__)
print("qwen_sparse_attn:", qwen_sparse_attn.__version__,
      "from", os.path.dirname(qwen_sparse_attn.__file__))
assert torch.cuda.is_available(), "no visible CUDA device"
print("device:", torch.cuda.get_device_name(0))
EOF
[ $? -eq 0 ] || { echo "ERROR: environment probe failed" >&2; exit 2; }

rc=0

echo; echo "== step 1/5: contract assertions (CPU, no GPU required) =="
"$PY_OURS" "$HERE/test_contract_assertions.py" \
  2>&1 | tee "$RESULTS_DIR/step1-contract.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || rc=1

echo; echo "== step 2/5: kernel functional test (ours vs FP32 reference) =="
"$PY_OURS" "$HERE/test_qsa_mars.py" --dump-cases "$RESULTS_DIR/cases" \
  2>&1 | tee "$RESULTS_DIR/step1-test.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || rc=1

CASES_PT="$RESULTS_DIR/cases/qsa_cases.pt"
VENDOR_PT="$RESULTS_DIR/vendor_out.pt"

echo; echo "== step 3/5: cross-process bitwise determinism =="
"$PY_OURS" "$HERE/test_determinism.py" --save "$RESULTS_DIR/det-a.pt" \
  2>&1 | tee "$RESULTS_DIR/step2-determinism.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
"$PY_OURS" "$HERE/test_determinism.py" --compare "$RESULTS_DIR/det-a.pt" \
  2>&1 | tee -a "$RESULTS_DIR/step2-determinism.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || rc=1

echo; echo "== step 4/5: vendor wheel oracle =="
if [ -n "${SKIP_VENDOR:-}" ]; then
  echo "SKIP_VENDOR set — skipping vendor oracle step"
elif [ ! -x "$PY_VENDOR" ]; then
  echo "vendor venv not found ($VENV_VENDOR) — skipping vendor oracle step"
else
  "$PY_VENDOR" "$HERE/run_vendor_oracle.py" "$CASES_PT" "$VENDOR_PT" \
    2>&1 | tee "$RESULTS_DIR/step3-vendor.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
fi

echo; echo "== step 5/5: three-way comparison (ours / vendor / FP32 ref) =="
if [ -f "$VENDOR_PT" ]; then
  "$PY_OURS" "$HERE/compare_vendor.py" "$CASES_PT" "$VENDOR_PT" \
    2>&1 | tee "$RESULTS_DIR/step4-compare.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
else
  echo "no vendor outputs — comparison needs the vendor step; skipping"
fi

echo; echo "== summary: logs in $RESULTS_DIR =="
if [ "$rc" -eq 0 ]; then
  echo "ALL PASS"
else
  echo "FAILURES PRESENT (see logs above)"
fi
exit "$rc"
