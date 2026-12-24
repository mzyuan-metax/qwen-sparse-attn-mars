"""Cross-process bitwise determinism check for the QSA kernel.

Conditions: real Mars GPU machine; runs inside our venv (this source port
installed). The check runs the same fixed inputs in TWO separate processes
(`--save` then `--compare`); the outputs must be bitwise identical. Triton
JIT cache may differ between runs, so this exercises launch-to-launch
determinism rather than cache-state determinism.

Usage (our venv):
    CUDA_VISIBLE_DEVICES=1 python mars/tests/test_determinism.py --save A.pt
    CUDA_VISIBLE_DEVICES=1 python mars/tests/test_determinism.py --compare A.pt
"""

import argparse
import os
import sys

# Must precede `import torch`: the Mars torch build reads HPCC_PATH at import
# time to gate the device backend (USE_HPCC).
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

from qwen_sparse_attn import qsa_sparse_paged_attention  # noqa: E402
from test_qsa_mars import make_case  # noqa: E402

# Fixed production-adjacent shape: h_kv=1 keeps it vendor-comparable in
# principle; the check itself only involves our port.
CASE_KWARGS = dict(
    s_q=16, h_q=16, h_kv=1, d=256, page_size=16, num_blocks=64,
    topk=64, prefill=False,
)


def run_fixed_case():
    gen = torch.Generator(device="cuda")
    gen.manual_seed(1234)
    case = make_case(gen, **CASE_KWARGS)
    out = qsa_sparse_paged_attention(
        case["q"], case["k_cache"], case["v_cache"], case["logical_indices"],
        case["block_table"], case["token_to_req"], case["use_prefill_config"],
    )
    torch.cuda.synchronize()
    return out.cpu()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--save", metavar="PT", help="run and save output")
    g.add_argument("--compare", metavar="PT", help="run and compare bitwise")
    args = ap.parse_args()

    out = run_fixed_case()
    if args.save:
        torch.save(out, args.save)
        print(f"[determinism] saved -> {args.save} {tuple(out.shape)} {out.dtype}")
        return 0

    ref = torch.load(args.compare, map_location="cpu")
    if torch.equal(out, ref):
        print("[determinism] PASS: bitwise identical across processes")
        return 0
    diff = (out.float() - ref.float()).abs().max().item()
    print(f"[determinism] FAIL: outputs differ (max|diff|={diff:.3e})")
    return 1


if __name__ == "__main__":
    sys.exit(main())