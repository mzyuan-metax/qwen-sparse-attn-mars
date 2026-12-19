# qwen-sparse-attn-mars

## 概述

qwen_sparse_attn（QSA）是稀疏分页 GQA 注意力组件：paged BF16 K/V cache + packed topk 选择缓冲 + block_table 逻辑页→物理块映射，为 Qwen4 系模型的核心稀疏注意力组件。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持 API 契约与算法数据流，完成到 hcTriton 工具链的适配（纯 Python + Triton，无 native extension），并已在真实 Mars GPU 上完成编译与功能验证。

> 本包无公开上游仓库：移植 Triton kernel 源自 vLLM 项目（[vllm-project/vllm](https://github.com/vllm-project/vllm)，Apache-2.0），API 契约文件沿承 "Adapted from deepseek-ai/FlashMLA" 声明（[deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA)，MIT）。
> **Mars 版本**：`qwen-sparse-attn1.0.1-hpcc3.10.2.6` ——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- `qsa_sparse_paged_attention`：稀疏分页 GQA 注意力（paged BF16 K/V cache + packed topk 选择缓冲 + block_table 逻辑页→物理块映射）
- API 契约与参照实现一致（同参数面与断言集；BF16、packed 选择缓冲末列计数语义）
- 任意 GQA 分组（h_q % h_kv == 0）；head_dim 为 ≥16 的任意 2 的幂
- 无效选择项（-1/越界）正确掩码（按契约；参照实现不掩码、存在越界访问风险，取证见 AGENTS.md）
- 可选输出门控（`output_gate`，默认关闭 = 契约语义；门控路径已对 FP32 参考验证）
- 跨进程逐位确定；`use_prefill_config` 翻转输出逐位不变；`out=` 原地写入
- 纯 Python + Triton（hcTriton）：wheel 为 `py3-none-any`，构建无需 GPU/编译器

**不支持 / 已知限制**：
- 仅前向（无 backward，与契约一致）
- 仅 BF16 缓存/查询；FP8-e4m3 路径未移植（契约亦不支持）
- `compress_ratio` / `selection_count_hint` 为 no-op（语义中性的调度提示，为 API 对齐而接受）
- 性能未做基准对比（功能移植、正确性优先；参照 C++ 实现可能更快）
- Triton JIT 首编译有秒级开销（生产集成如需可接 warmup）
- 参照 oracle 对比仅覆盖参照可运行形态（h_kv=1 且 head_dim=256）；其余形态仅对 FP32 参考验证

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.0.1 | 当前基线：QSA 稀疏分页 GQA 注意力（生产形态 + 边界用例），真卡验证通过 |

## 编译

前置条件：纯 Python + Triton 包，构建无需 GPU/编译器（任何有 setuptools 的机器可构建）；运行需 hpcc 平台 torch 与 triton（hcTriton）。

```bash
python3 setup.py bdist_wheel -d dist
pip install --no-index --no-deps dist/qwen_sparse_attn-*.whl
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
CUDA_VISIBLE_DEVICES=0 python tests/test_qsa_mars.py
```

测试条件：Mars GPU 真卡；稀疏分页 GQA 注意力与 FP32 语义参考在 bf16 容差内一致（覆盖生产形态与边界用例：空行/单元素/满 topk/-1/越界项；另过 prefill-flag 不变量与 out-buffer 检查）；逐项测试数据见 [AGENTS.md](AGENTS.md)。

## 运行

```python
from qwen_sparse_attn import qsa_sparse_paged_attention
out = qsa_sparse_paged_attention(q, k_cache, v_cache, logical_indices,
                                 block_table, token_to_req, use_prefill_config)
```

- Demo 案例：`tests/test_qsa_mars.py`（用例生成 + FP32 参考 + 不变量检查）
- 模型：Qwen4 系模型的稀疏注意力组件（Qwen4 生产形态 head_dim=256、h_q=16、h_kv=2、bf16 已验证）
- 算子性能：未做基准对比（正确性优先）；调优约束与取证记录见 [AGENTS.md](AGENTS.md)

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：移植 kernel 源自 vLLM 项目（Apache-2.0，SPDX 头与版权保留）；API 契约文件沿承 "Adapted from deepseek-ai/FlashMLA" 声明（FlashMLA 为 MIT）。本树不引入任何私有源码。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
