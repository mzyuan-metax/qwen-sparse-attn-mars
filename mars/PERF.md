# PERF — qwen-sparse-attn-mars 性能台账（2026-12-26 优化轮 #27 续）

> 方法：`mars/benchmarks/mars_perf.py`（qsa_sparse_paged_attention 稀疏分页注意力
> 时延中位 n=20；s_q=1 h_q=8 h_kv=2 d=128 page=64 pages=64 Lsel=256 bf16；
> packed logical_indices 末列 = count 契约口径）。真机：Mars GPU0 pin，fa-venv
> （worktree dist wheel 完整包口径——docker cp312 wheel 缺 qsa_kernels 不可用）。
> 复现：`CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py`。

## 基线（2026-12-26 实测）

| 项 | 结果 |
|---|---|
| QSA 稀疏分页注意力时延中位 | **0.097 ms**（s_q=1、Lsel=256 选择、finite 自证） |

## 解读与优化结论

1. **亚 0.1 ms @ 256 选择列**——split-K 稀疏 GQA 分页核在 Mars 栈健康（triton 核
   经 hcTriton 路径）；分页 gather + 稀疏选择开销未显异常。
2. **wheel 完整性坑入档**：docker wheelhouse 的 cp312 wheel 缺 qsa_kernels.py
   （interface 引用 qsa_fwd_paged 即 AttributeError/TypeError）——完整包 = worktree
   dist py3-none-any wheel；发布/部署须以完整 wheel 为准（技能 RSI 入档）。
3. 规模扫描面（s_q/Lsel/pages 扫描的稀疏收益曲线）待后续轮补。

## 复现命令

```bash
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=<torch/lib>:/opt/hpcc/ompi/lib:...
CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py
```
