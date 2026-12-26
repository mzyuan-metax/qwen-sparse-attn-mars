#!/usr/bin/env python3
"""qwen-sparse-attn-mars perf baseline (QSA sparse paged attention latency)."""
import statistics
import time

import torch
from qwen_sparse_attn import qsa_sparse_paged_attention as f

s_q, h_q, h_kv, d, page, pages, Lsel = 1, 8, 2, 128, 64, 64, 256
DT = torch.bfloat16
q = torch.randn(s_q, h_q, d, device="cuda", dtype=DT)
k_cache = torch.randn(pages, page, h_kv, d, device="cuda", dtype=DT)
v_cache = torch.randn(pages, page, h_kv, d, device="cuda", dtype=DT)
sel = torch.randint(0, pages * page, (s_q, Lsel), device="cuda", dtype=torch.int32)
logical = torch.cat([sel, torch.full((s_q, 1), Lsel, device="cuda", dtype=torch.int32)], 1)
btable = torch.arange(pages, device="cuda", dtype=torch.int32).view(1, pages)
t2r = torch.zeros(s_q, device="cuda", dtype=torch.int32)
out = torch.empty_like(q)
f(q, k_cache, v_cache, logical, btable, t2r, True, out, 1.0, Lsel)
assert torch.isfinite(out).all()
ts = []
for _ in range(20):
    t0 = time.perf_counter()
    f(q, k_cache, v_cache, logical, btable, t2r, True, out, 1.0, Lsel)
    torch.cuda.synchronize()
    ts.append((time.perf_counter() - t0) * 1000)
print(f"qsa_paged_ms_median={statistics.median(ts):.3f} (s_q={s_q} h_q={h_q} Lsel={Lsel})")
print("QSA_PERF_OK")
