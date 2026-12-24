"""Real-card functional test for the qwen_sparse_attn Mars source port.

Conditions (all required):
  - Real Mars GPU machine with the Mars toolchain at /opt/hpcc (HPCC_PATH is
    auto-exported below before torch is imported; the Mars torch build gates
    its device backend on that variable).
  - A Python venv with the Mars torch + hcTriton builds installed, and this
    package importable (installed wheel or the tree root on sys.path).
  - Run with CUDA_VISIBLE_DEVICES set to the GPU under test (e.g. 1); the
    test allocates a few hundred MB of BF16 cache at most.

Semantics reference: a vectorized pure-PyTorch gather-based sparse paged
attention computed in FP32 (the exact contract of the packed selection
buffer + block table). Each case runs the Triton kernel through the public
``qsa_sparse_paged_attention`` API and compares against the reference.

Cases beyond the vendor wheel's instantiated coverage (head_dim=256 only)
are marked and still validated against the PyTorch reference.

Usage (real card, see AGENTS.md for the environment):
    CUDA_VISIBLE_DEVICES=1 python mars/tests/test_qsa_mars.py [--dump-cases DIR]
"""

import argparse
import os
import sys

# Must precede `import torch`: the Mars torch build reads HPCC_PATH at import
# time to gate the device backend (USE_HPCC). Auto-export the real-machine
# SDK location when the caller did not set it.
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from qwen_sparse_attn import qsa_sparse_paged_attention  # noqa: E402

DEVICE = "cuda"
TOL_BF16 = 3e-2  # max |diff| gate for bf16 attention vs fp32 reference


def make_case(
    gen,
    *,
    s_q,
    h_q,
    h_kv,
    d,
    page_size,
    num_blocks,
    topk,
    prefill,
    mode="normal",
):
    """Deterministic case inputs for the packed QSA contract."""
    num_requests = max(1, s_q // 4) if prefill else s_q
    total_logical = num_blocks * page_size
    width = min(num_blocks, (total_logical + page_size - 1) // page_size)

    q = (torch.randn(s_q, h_q, d, generator=gen, device=DEVICE) * 0.5).to(torch.bfloat16)
    k_cache = torch.randn(num_blocks, page_size, h_kv, d, generator=gen, device=DEVICE).to(torch.bfloat16)
    v_cache = torch.randn(num_blocks, page_size, h_kv, d, generator=gen, device=DEVICE).to(torch.bfloat16)

    # token_to_req: prefill packs tokens per request; decode is one token per request.
    if prefill:
        per = (s_q + num_requests - 1) // num_requests
        token_to_req = torch.arange(s_q, device=DEVICE) // per
        token_to_req = token_to_req.clamp(max=num_requests - 1).to(torch.int32)
    else:
        token_to_req = torch.arange(s_q, device=DEVICE).to(torch.int32)

    # block_table: per-request permutation of physical blocks (logical != physical).
    block_table = torch.stack(
        [torch.randperm(num_blocks, generator=gen, device=DEVICE) for _ in range(num_requests)]
    ).to(torch.int32)[: , :width]
    block_table = block_table.contiguous()

    # logical_indices: packed [s_q, topk+1]; trailing col = valid count.
    counts = torch.randint(1, min(topk, 64) + 1, (s_q,), generator=gen, device=DEVICE)
    if mode == "edge":
        counts[0] = 0  # fully-empty row -> output must be zero
        counts[1] = 1
        counts[2] = topk
    indices = torch.full((s_q, topk + 1), -1, dtype=torch.int32, device=DEVICE)
    for r in range(s_q):
        c = int(counts[r])
        indices[r, topk] = c  # the count column is always written (0 for empty rows)
        if c <= 0:
            continue
        toks = torch.randint(0, total_logical, (c,), generator=gen, device=DEVICE)
        if mode == "edge" and r == 3:
            # sprinkle invalid entries inside the valid range
            toks[0] = -1
            toks[1] = total_logical + 5  # out of range
        indices[r, :c] = toks.to(torch.int32)
        indices[r, topk] = c
    indices = indices.contiguous()

    return dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        logical_indices=indices,
        block_table=block_table,
        token_to_req=token_to_req,
        use_prefill_config=prefill,
    )


def torch_reference(case, output_gate=None):
    """FP32 gather-based reference for the packed QSA contract."""
    q = case["q"]
    k_cache = case["k_cache"]
    v_cache = case["v_cache"]
    logical_indices = case["logical_indices"]
    block_table = case["block_table"]
    token_to_req = case["token_to_req"]

    s_q, h_q, d = q.shape
    num_blocks, page_size, h_kv, _ = k_cache.shape
    topk = logical_indices.shape[1] - 1
    width = block_table.shape[1]
    group = h_q // h_kv
    scale = d**-0.5

    out = torch.zeros(s_q, h_q, d, dtype=torch.float32, device=q.device)
    req = token_to_req.long().clamp(0, block_table.shape[0] - 1)
    tok = logical_indices[:, :topk].long()  # [s_q, topk]
    cnt = logical_indices[:, topk].long()  # [s_q]
    col = torch.arange(topk, device=q.device).unsqueeze(0)

    valid = (tok >= 0) & (col < cnt.unsqueeze(1))
    page = torch.where(valid, tok.div(page_size, rounding_mode="floor"), torch.zeros_like(tok))
    off = torch.where(valid, tok % page_size, torch.zeros_like(tok))
    valid &= page < width
    phys = torch.where(
        valid,
        block_table[req.unsqueeze(1), page.clamp(0, width - 1)].long(),
        torch.full_like(tok, -1),
    )
    valid &= (phys >= 0) & (phys < num_blocks)
    slot = torch.where(valid, phys * page_size + off, torch.zeros_like(phys))

    flat = slot.reshape(-1)
    k_flat = k_cache.reshape(num_blocks * page_size, h_kv, d)[flat]
    v_flat = v_cache.reshape(num_blocks * page_size, h_kv, d)[flat]
    k_flat = k_flat.reshape(s_q, topk, h_kv, d).float()
    v_flat = v_flat.reshape(s_q, topk, h_kv, d).float()
    qf = q.float()

    for kv in range(h_kv):
        lo, hi = kv * group, (kv + 1) * group
        k_g = k_flat[:, :, kv]  # [s_q, topk, d]
        v_g = v_flat[:, :, kv]
        scores = torch.einsum("sgd,skd->sgk", qf[:, lo:hi], k_g) * scale
        scores = scores.masked_fill(~valid.unsqueeze(1), -float("inf"))
        p = torch.softmax(scores, dim=-1)
        p = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
        out[:, lo:hi] = torch.einsum("sgk,skd->sgd", p, v_g)

    out_bf16 = out.to(torch.bfloat16)
    if output_gate is not None:
        # Gate applied in FP32 after the BF16 attention-output rounding,
        # matching the kernel's ordering.
        out_bf16 = (
            out_bf16.to(torch.float32) * torch.sigmoid(output_gate.float())
        ).to(torch.bfloat16)
    return out_bf16


def compare(name, got, ref, tol=TOL_BF16):
    diff = (got.float() - ref.float()).abs().max().item()
    ok = diff <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: max|diff|={diff:.3e} (tol {tol:.0e})")
    return ok


def run_case(case, out=None):
    return qsa_sparse_paged_attention(
        case["q"],
        case["k_cache"],
        case["v_cache"],
        case["logical_indices"],
        case["block_table"],
        case["token_to_req"],
        case["use_prefill_config"],
        out=out,
        compress_ratio=4,
        selection_count_hint=32,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-cases", metavar="DIR", default=None,
                    help="dump case inputs/reference outputs for vendor-oracle comparison")
    args = ap.parse_args()

    print(f"device: {torch.cuda.get_device_name(0)}")
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(0)

    # name, kwargs, vendor_supported (vendor wheel: head_dim=256 only AND
    # num_heads_kv==1 only -- probed empirically), gated
    cases = [
        ("prod-decode", dict(s_q=16, h_q=16, h_kv=2, d=256, page_size=16, num_blocks=64, topk=64, prefill=False), True, False),
        ("prod-prefill", dict(s_q=64, h_q=16, h_kv=2, d=256, page_size=16, num_blocks=256, topk=2048, prefill=True), True, False),
        ("small-gqa4", dict(s_q=4, h_q=4, h_kv=1, d=64, page_size=64, num_blocks=16, topk=32, prefill=False), False, True),
        ("mha-group1", dict(s_q=8, h_q=2, h_kv=2, d=128, page_size=16, num_blocks=32, topk=16, prefill=False), False, False),
        ("edge-invalid", dict(s_q=16, h_q=16, h_kv=2, d=256, page_size=16, num_blocks=64, topk=64, prefill=False, mode="edge"), True, False),
        ("large-decode", dict(s_q=256, h_q=16, h_kv=2, d=256, page_size=16, num_blocks=512, topk=256, prefill=False), True, False),
        # Vendor-runnable shapes: h_kv==1 (vendor kernel requirement).
        ("gqa16-hkv1", dict(s_q=16, h_q=16, h_kv=1, d=256, page_size=16, num_blocks=64, topk=64, prefill=False), True, False),
        ("gqa8-hkv1", dict(s_q=32, h_q=8, h_kv=1, d=256, page_size=16, num_blocks=64, topk=128, prefill=False), True, False),
        ("edge-hkv1", dict(s_q=16, h_q=16, h_kv=1, d=256, page_size=16, num_blocks=64, topk=64, prefill=False, mode="edge"), True, False),
        ("prefill-hkv1", dict(s_q=48, h_q=16, h_kv=1, d=256, page_size=16, num_blocks=128, topk=512, prefill=True), True, False),
        # head_dim probe: vendor instantiates hdim256 only; ours must still pass.
        ("d128-probe", dict(s_q=8, h_q=8, h_kv=1, d=128, page_size=16, num_blocks=32, topk=32, prefill=False), True, False),
    ]

    all_ok = True
    dumped = []
    for name, kwargs, vendor_ok, gated in cases:
        print(f"case {name}: { {k: v for k, v in kwargs.items()} }")
        case = make_case(gen, **kwargs)
        ref = torch_reference(case)
        got = run_case(case)
        all_ok &= compare(name, got, ref)

        # Config-parity invariant: use_prefill_config flips scheduling only.
        flipped = dict(case)
        flipped["use_prefill_config"] = not case["use_prefill_config"]
        got_flip = run_case(flipped)
        all_ok &= compare(name + "/prefill-flag-invariant", got_flip, got, tol=0.0)

        # out= parameter writes into the provided buffer.
        out_buf = torch.zeros_like(case["q"])
        ret = qsa_sparse_paged_attention(
            case["q"], case["k_cache"], case["v_cache"], case["logical_indices"],
            case["block_table"], case["token_to_req"], case["use_prefill_config"],
            out=out_buf,
        )
        all_ok &= compare(name + "/out-buffer", ret, ref)
        assert ret.data_ptr() == out_buf.data_ptr(), "out= must be written in place"

        if gated:
            gate = (torch.randn_like(case["q"]) * 0.5).to(torch.bfloat16)
            from qwen_sparse_attn.qsa_kernels import qsa_fwd_paged
            got_gated = qsa_fwd_paged(
                case["q"], case["k_cache"], case["v_cache"], case["logical_indices"],
                case["block_table"], case["token_to_req"], case["use_prefill_config"],
                output_gate=gate,
            )
            ref_gated = torch_reference(case, output_gate=gate)
            all_ok &= compare(name + "/gated(ext)", got_gated, ref_gated)

        if args.dump_cases and vendor_ok:
            dumped.append((name, case, ref))

    if args.dump_cases:
        os.makedirs(args.dump_cases, exist_ok=True)
        payload = {
            name: (
                {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in case.items()}
                | {"_ref": ref.cpu()}
            )
            for name, case, ref in dumped
        }
        path = os.path.join(args.dump_cases, "qsa_cases.pt")
        torch.save(payload, path)
        print(f"dumped {len(payload)} vendor-comparable cases -> {path}")

    print("ALL PASS" if all_ok else "FAILURES PRESENT")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
