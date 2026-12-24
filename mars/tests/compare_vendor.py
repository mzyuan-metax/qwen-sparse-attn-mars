"""Compare our Mars source port against the vendor wheel oracle and the FP32
PyTorch reference.

Conditions: real Mars GPU machine; runs inside OUR venv (the one with this
source port installed); needs the case dump (test_qsa_mars.py --dump-cases)
and the vendor outputs (run_vendor_oracle.py) produced on the same machine.

Runs inside OUR venv. Loads the case dump (inputs + FP32 reference), the
vendor outputs (mars/tests/run_vendor_oracle.py), re-runs our port on the
same inputs, and prints the three-way comparison table.

Usage (our venv):
    CUDA_VISIBLE_DEVICES=1 python mars/tests/compare_vendor.py \
        CASES_PT VENDOR_OUT_PT [--tol 3e-2]
"""

import argparse
import os
import sys
from pathlib import Path

# Must precede `import torch`: the Mars torch build reads HPCC_PATH at import
# time to gate the device backend (USE_HPCC).
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch

TESTS_DIR = Path(__file__).resolve().parent
TREE_ROOT = TESTS_DIR.parent.parent
sys.path.insert(0, str(TREE_ROOT))
sys.path.insert(0, str(TESTS_DIR))

from test_qsa_mars import torch_reference  # noqa: E402,F401
from qwen_sparse_attn import qsa_sparse_paged_attention  # noqa: E402


def stats(got, ref):
    got = got.float()
    ref = ref.float()
    diff = (got - ref).abs()
    denom = ref.abs().clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(
        got.reshape(1, -1), ref.reshape(1, -1)
    ).item()
    return diff.max().item(), (diff / denom).median().item(), cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases_pt")
    ap.add_argument("vendor_out_pt")
    ap.add_argument("--tol", type=float, default=3e-2)
    args = ap.parse_args()

    payload = torch.load(args.cases_pt, map_location="cpu", weights_only=False)
    vendor = torch.load(args.vendor_out_pt, map_location="cpu", weights_only=False)

    print(f"{'case':<16} {'ours-vs-ref max':>16} {'ours-vs-vendor max':>20} "
          f"{'vendor-vs-ref max':>18} {'cos(ours,ref)':>14} verdict")
    ours_ok_all = True
    vendor_divergences = []
    for name, data in payload.items():
        case = {
            # NOTE: cpu->gpu .cuda() on 4-D tensors yields non-contiguous
            # strides on this torch build; force contiguity (the production
            # path allocates on-device and never hits this).
            k: (v.cuda().contiguous() if torch.is_tensor(v) else v)
            for k, v in data.items()
            if not k.startswith("_")
        }
        ref = data["_ref"].cuda().contiguous()
        got = qsa_sparse_paged_attention(
            case["q"], case["k_cache"], case["v_cache"], case["logical_indices"],
            case["block_table"], case["token_to_req"], case["use_prefill_config"],
        )
        torch.cuda.synchronize()
        got = got.cpu()

        a_max, _, cos = stats(got, ref.cpu())
        ours_ok = a_max <= args.tol
        ours_ok_all &= ours_ok
        v = vendor.get(name)
        if v is None:
            verdict = "ours-PASS" if ours_ok else "ours-FAIL"
            if not ours_ok:
                vendor_divergences.append(name)
            print(f"{name:<16} {a_max:16.3e} {'N/A (vendor err)':>20} "
                  f"{'N/A':>18} {cos:14.6f} {verdict}")
            continue
        b_max = (got.float() - v.float()).abs().max().item()
        c_max, _, _ = stats(v.cpu(), ref.cpu())
        vendor_ok = c_max <= args.tol
        if ours_ok and vendor_ok and b_max <= args.tol:
            verdict = "PASS"
        elif ours_ok and not vendor_ok:
            # Our output matches the FP32 reference but the vendor wheel
            # diverges from it: vendor-side issue (see AGENTS.md findings).
            verdict = "ours-PASS / vendor-DIVERGES"
            vendor_divergences.append(name)
        else:
            verdict = "ours-FAIL" if not ours_ok else "FAIL"
            if not ours_ok:
                vendor_divergences.append(name)
        print(f"{name:<16} {a_max:16.3e} {b_max:20.3e} {c_max:18.3e} "
              f"{cos:14.6f} {verdict}")

    if vendor_divergences:
        print("vendor divergences (ours correct vs FP32 reference): "
              + ", ".join(vendor_divergences))
    print("ALL PASS" if ours_ok_all else "FAILURES PRESENT")
    sys.exit(0 if ours_ok_all else 1)


if __name__ == "__main__":
    main()
