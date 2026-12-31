# qwen-sparse-attn-mars

[中文版](README_CN.md)

## 1. Overview

qwen_sparse_attn (QSA) is a sparse paged GQA attention component for Qwen4-family
models: paged BF16 K/V cache, packed top-k selection buffer, and block_table
logical-page → physical-block mapping. This repository is its source port to the
Mars HTHPCC (hpcc) stack.

1. **What it is**: the sparse paged GQA attention forward kernel used by Qwen4-family
   models (production shape head_dim=256, h_q=16, h_kv=2, BF16 — verified).
2. **This port**: keeps the API contract and algorithm dataflow, implemented as pure
   Python + Triton (hcTriton) — no native extension, no cu-bridge build; the wheel is
   `py3-none-any`.
3. **Validation**: built and functionally validated on a real Mars GPU against an FP32
   semantic reference and the vendor wheel oracle (details in [AGENTS.md](AGENTS.md)).

> This package has no public upstream repository: the ported Triton kernel comes from
> the vLLM project ([vllm-project/vllm](https://github.com/vllm-project/vllm),
> Apache-2.0, Qwen4Exp reference kernel); the API contract file inherits the
> "Adapted from deepseek-ai/FlashMLA" statement
> ([deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA), MIT).

### Version

| Branch | Version | Highlights |
|---|---|---|
| `main` | 1.0.1 | Current baseline: QSA sparse paged GQA attention (production shape + edge cases), real-card validation passed |

> The package has no public upstream, so the version column is the package's own
> version line (aligned with the vendor wheel contract); version lines and release
> identifiers are carried by [AGENTS.md](AGENTS.md) and tags.

## 2. Features

**Supported**:

1. `qsa_sparse_paged_attention` — sparse paged GQA attention forward (paged BF16 K/V
   cache + packed top-k selection buffer with last-column count semantics +
   block_table logical→physical page mapping).
2. API contract aligned with the vendor wheel reference (same parameter surface and
   assertion set; BF16; packed selection buffer semantics).
3. Any GQA group size (h_q % h_kv == 0); head_dim any power of two ≥ 16.
4. Correct masking of invalid selections (-1 / out-of-range) per contract (the vendor
   wheel does not mask and carries an out-of-bounds access risk; forensics in
   [AGENTS.md](AGENTS.md)).
5. Bitwise deterministic across processes; output bitwise invariant to
   `use_prefill_config` flips; in-place `out=` write.
6. Pure Python + Triton (hcTriton): `py3-none-any` wheel; the build needs no GPU and
   no compiler.

**Not supported / known limits**:

1. Forward only (no backward; matches the contract).
2. BF16 cache/query only; the FP8-e4m3 path is not ported (the contract does not
   support it either).
3. Output gating is a kernel-level extension of this tree (the `output_gate` of the
   internal API `qsa_kernels.qsa_fwd_paged`, validated against the FP32 reference);
   the public contract has no gate parameter — the default path is the contract
   semantics.
4. `compress_ratio` / `selection_count_hint` are accepted for API alignment but are
   no-ops (semantically neutral scheduling hints).
5. No vendor cross-benchmark comparison (functional port, correctness first; the
   vendor C++ implementation may be faster); a self-measured baseline is recorded in
   `mars/PERF.md`.
6. Triton JIT first compilation has a seconds-level overhead (warmup can be wired in
   for production integration).
7. Vendor oracle comparison only covers vendor-runnable shapes (h_kv=1 and
   head_dim=256); other shapes are validated against the FP32 reference only.

## 3. Functionality

Core capabilities:

1. Sparse paged GQA attention forward: split-K sparse GQA Triton kernel + merge
   kernel (paged BF16 K/V cache, packed selection buffer, block_table page mapping,
   invalid-item masking).
2. Optional output buffer (`out=` in-place write); any GQA group (h_q % h_kv == 0);
   head_dim a power of two ≥ 16.
3. Use case: the QSA sparse attention component of Qwen4-family models (production
   shape head_dim=256, h_q=16, h_kv=2, BF16 — verified).

Test coverage (only categories this project involves; support/not-supported lists in
`mars/reports/`, per-item data and methods in [AGENTS.md](AGENTS.md)):

| Category | Coverage conclusion | List |
|---|---|---|
| Operators | 2/2 = 100% (split-K main kernel + merge kernel; public operator 1/1); 11-shape matrix (head_dim 64/128/256 × GQA group 1–16 × decode/prefill × edge rows) × 3 checks each (numeric diff / prefill-flag invariant / out-buffer) all passed; plus gating extension and cross-process bitwise determinism | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | 7/10 = 70% (public functions 1/1, parameter surface 10/10, contract assertion set 11/11 — all 100%); not supported: backward, FP8-e4m3, public gate parameter (all contract-level gaps, reasons in the list) | [api-coverage.md](mars/reports/api-coverage.md) |

## 4. Prompt

Copy the following prompt to an AI agent (full version and constraints:
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and validate qwen-sparse-attn on a Mars HTHPCC real-card machine; execute in
order, report the result of each step, and stop on failure:
1. Check the runtime environment (GPU driver / SDK presence; idle-GPU check);
2. Get the source: git clone https://github.com/mzyuan-metax/qwen-sparse-attn-mars.git;
3. Build: python3 setup.py bdist_wheel -d dist;
4. Install: bash mars/scripts/install_deps.sh <venv-python>, then
   <venv-python>/bin/pip install --no-index --no-deps dist/qwen_sparse_attn-*.whl;
5. Run and validate: CUDA_VISIBLE_DEVICES=<gpu> bash mars/tests/run_all.sh
```

## 5. Build

```bash
python3 setup.py bdist_wheel -d dist
pip install --no-index --no-deps dist/qwen_sparse_attn-*.whl
```

> The build is pure Python (no GPU / compiler needed); the runtime needs the Mars
> platform torch and triton (hcTriton). Full build environment, dependencies and
> real-machine notes: [AGENTS.md](AGENTS.md); dependencies: section 8.

## 6. Validation

```bash
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
```

> One-shot suite: contract assertions → kernel functional (FP32 reference diff) →
> cross-process bitwise determinism → vendor wheel oracle → three-way comparison.
> Test conditions and per-item data: [AGENTS.md](AGENTS.md).

## 7. Run (Demo)

```python
from qwen_sparse_attn import qsa_sparse_paged_attention
out = qsa_sparse_paged_attention(q, k_cache, v_cache, logical_indices,
                                 block_table, token_to_req, use_prefill_config)
```

1. Demo case: `mars/tests/test_qsa_mars.py` (case generation + FP32 reference +
   invariants).
2. Model: the sparse attention component of Qwen4-family models (production shape
   head_dim=256, h_q=16, h_kv=2, BF16 — verified).
3. Performance baseline: `mars/PERF.md` (self-measured latency median 0.097 ms at
   s_q=1, Lsel=256, BF16).

## 8. Requirements

1. **Hardware**: Mars GPU.
2. **Software**: HTHPCC SDK ≥ 3.10.2.6 (minimum requirement; exact build versions in
   [AGENTS.md](AGENTS.md)); Python 3.12.
3. **Key dependencies** (Mars platform builds, not on public PyPI; exact versions in
   [mars/requirements.txt](mars/requirements.txt)):

| Dependency | Version | Notes |
|---|---|---|
| torch | 2.13 (Mars build, hcPyTorch) | runtime framework |
| triton | 3.6 (hcTriton) | kernel compilation and execution |

4. Dependency install script (offline-aware):
   [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh).

## 9. Release

1. Released as tag `v1.0.1` with a GitHub Release carrying the prebuilt pure-Python
   wheel attachment (`py3-none-any`; the wheel file name carries the release
   identifier); see the [Releases](../../releases) page.
2. License and attribution: the ported kernel comes from the vLLM project
   (Apache-2.0; SPDX headers and copyright retained); the API contract file inherits
   the "Adapted from deepseek-ai/FlashMLA" statement (FlashMLA is MIT). This tree
   introduces no private source code.

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.