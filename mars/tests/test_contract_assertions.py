"""Contract assertion test for the public qsa_sparse_paged_attention API.

Conditions: pure-Python contract checks — runs on CPU, no GPU needed, but
requires torch (and the package importable). Verifies that every documented
assertion in qsa_interface.py fires with the expected input violations, so
the API contract surface (assertion set) stays aligned with the vendor
contract.

Usage:
    python mars/tests/test_contract_assertions.py
"""

import os
import sys

# Must precede `import torch` on the Mars build (HPCC_PATH gates the device
# backend at import time); harmless on CPU-only runs.
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from qwen_sparse_attn import qsa_sparse_paged_attention  # noqa: E402


def _valid_inputs(dtype=torch.bfloat16, idx_dtype=torch.int32):
    s_q, h_q, h_kv, d = 4, 4, 2, 64
    q = torch.randn(s_q, h_q, d, dtype=dtype)
    k = torch.randn(8, 16, h_kv, d, dtype=dtype)
    v = torch.randn(8, 16, h_kv, d, dtype=dtype)
    idx = torch.full((s_q, 9), -1, dtype=idx_dtype)
    idx[:, 8] = 1  # packed count column
    idx[:, 0] = 0
    table = torch.arange(8, dtype=idx_dtype).unsqueeze(0).expand(s_q, -1).contiguous()
    t2r = torch.arange(s_q, dtype=idx_dtype)
    return q, k, v, idx, table, t2r


def expect_assert(name, **overrides):
    q, k, v, idx, table, t2r = _valid_inputs()
    args = dict(q=q, k_cache=k, v_cache=v, logical_indices=idx,
                block_table=table, token_to_req=t2r)
    args.update(overrides)
    try:
        qsa_sparse_paged_attention(
            args["q"], args["k_cache"], args["v_cache"], args["logical_indices"],
            args["block_table"], args["token_to_req"], False,
        )
    except AssertionError as exc:
        print(f"  [PASS] {name}: AssertionError ({exc})")
        return True
    except Exception as exc:  # wrong exception type -> contract drift
        print(f"  [FAIL] {name}: got {type(exc).__name__}: {exc}")
        return False
    print(f"  [FAIL] {name}: no assertion raised")
    return False


def main():
    print("contract assertions (CPU, no GPU required):")
    ok = True
    ok &= expect_assert("q-ndim", q=torch.randn(4, 4, 4, 4, dtype=torch.bfloat16))
    ok &= expect_assert("k-v-shape-mismatch",
                        v_cache=torch.randn(8, 16, 2, 64, dtype=torch.bfloat16)[:, :, :, :32])
    ok &= expect_assert("indices-rows-mismatch",
                        logical_indices=torch.full((3, 9), -1, dtype=torch.int32))
    ok &= expect_assert("indices-width<2",
                        logical_indices=torch.full((4, 1), 0, dtype=torch.int32))
    ok &= expect_assert("table-ndim", block_table=torch.arange(8, dtype=torch.int32))
    ok &= expect_assert("t2r-shape", token_to_req=torch.arange(3, dtype=torch.int32))
    ok &= expect_assert("head-dim-mismatch",
                        k_cache=torch.randn(8, 16, 2, 32, dtype=torch.bfloat16),
                        v_cache=torch.randn(8, 16, 2, 32, dtype=torch.bfloat16))
    ok &= expect_assert("hq-not-divisible-by-hkv",
                        k_cache=torch.randn(8, 16, 3, 64, dtype=torch.bfloat16),
                        v_cache=torch.randn(8, 16, 3, 64, dtype=torch.bfloat16))
    ok &= expect_assert("dtype-not-bf16", q=torch.randn(4, 4, 64, dtype=torch.float16))
    ok &= expect_assert("indices-not-int32",
                        logical_indices=torch.full((4, 9), -1, dtype=torch.int64))
    # Last-dim stride != 1: build via as_strided (torch .t() is 2-D only).
    q_base = torch.randn(4, 4, 64, dtype=torch.bfloat16)
    q_nc = q_base.as_strided((4, 4, 64), (64, 1, 4))
    ok &= expect_assert("q-last-dim-stride", q=q_nc)
    print("ALL PASS" if ok else "FAILURES PRESENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()