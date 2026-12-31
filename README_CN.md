# qwen-sparse-attn-mars

[English](README.md)

## 1. 概述

qwen_sparse_attn（QSA）是面向 Qwen4 系模型的稀疏分页 GQA 注意力组件：paged BF16
K/V cache + packed topk 选择缓冲 + block_table 逻辑页→物理块映射。本仓库是其在
Mars HTHPCC（hpcc）栈上的源码移植版。

1. **项目定位**：Qwen4 系模型使用的稀疏分页 GQA 注意力前向 kernel（生产形态
   head_dim=256、h_q=16、h_kv=2、BF16——已验证）。
2. **本移植**：保持 API 契约与算法数据流，以纯 Python + Triton（hcTriton）实现——
   无 native extension、无 cu-bridge 编译；wheel 为 `py3-none-any`。
3. **验证**：已在真实 Mars GPU 上完成构建与功能验证，对照 FP32 语义参考与厂商
   wheel oracle（详情见 [AGENTS.md](AGENTS.md)）。

> 本包无公开上游仓库：移植 Triton kernel 源自 vLLM 项目
> （[vllm-project/vllm](https://github.com/vllm-project/vllm)，Apache-2.0，Qwen4Exp
> 参考 kernel）；API 契约文件沿承 "Adapted from deepseek-ai/FlashMLA" 声明
> （[deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA)，MIT）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.0.1 | 当前基线：QSA 稀疏分页 GQA 注意力（生产形态 + 边界用例），真卡验证通过 |

> 本包无公开上游，版本列为包自版本线（与厂商 wheel 契约版本一致）；版本线与发布
> 标识由 [AGENTS.md](AGENTS.md) 与 tags 承载。

## 2. 特性

**支持**：

1. `qsa_sparse_paged_attention`——稀疏分页 GQA 注意力前向（paged BF16 K/V cache +
   packed topk 选择缓冲末列计数语义 + block_table 逻辑页→物理块映射）。
2. API 契约与厂商 wheel 参照一致（同参数面与断言集；BF16、packed 选择缓冲语义）。
3. 任意 GQA 分组（h_q % h_kv == 0）；head_dim 为 ≥16 的任意 2 的幂。
4. 无效选择项（-1/越界）按契约正确掩码（厂商 wheel 不掩码、存在越界访问风险，
   取证见 [AGENTS.md](AGENTS.md)）。
5. 跨进程逐位确定；`use_prefill_config` 翻转输出逐位不变；`out=` 原地写入。
6. 纯 Python + Triton（hcTriton）：`py3-none-any` wheel，构建无需 GPU/编译器。

**不支持 / 已知限制**：

1. 仅前向（无 backward，与契约一致）。
2. 仅 BF16 缓存/查询；FP8-e4m3 路径未移植（契约亦不支持）。
3. 输出门控为本树内核级扩展（内部 API `qsa_kernels.qsa_fwd_paged` 的 `output_gate`，
   已对 FP32 参考验证）；公共契约不含门控参数——默认路径即契约语义。
4. `compress_ratio` / `selection_count_hint` 为 API 对齐而接受，实为 no-op
   （语义中性的调度提示）。
5. 未做厂商交叉基准对比（功能移植、正确性优先；厂商 C++ 实现可能更快）；自测基线
   记录于 `mars/PERF.md`。
6. Triton JIT 首编译有秒级开销（生产集成如需可接 warmup）。
7. 厂商 oracle 对比仅覆盖厂商可运行形态（h_kv=1 且 head_dim=256）；其余形态仅对
   FP32 参考验证。

## 3. 功能

核心功能：

1. 稀疏分页 GQA 注意力前向：split-K 稀疏 GQA Triton kernel + merge kernel
   （paged BF16 K/V cache、packed 选择缓冲、block_table 页映射、无效项掩码）。
2. 可选输出缓冲（`out=` 原地写入）；任意 GQA 分组（h_q % h_kv == 0）；head_dim
   ≥16 的 2 的幂。
3. 使用场景：Qwen4 系模型的 QSA 稀疏注意力组件（生产形态 head_dim=256、h_q=16、
   h_kv=2、bf16 已验证）。

测试覆盖情况（只列本项目涉及的类别；支持/不支持清单见 `mars/reports/`，逐项数据与
方法见 [AGENTS.md](AGENTS.md)）：

| 类别 | 覆盖率结论 | 清单 |
|---|---|---|
| 算子 | 2/2 = 100%（split-K 主 kernel + merge kernel；公共算子 1/1）；矩阵规模：11 形状（head_dim 64/128/256 × GQA 分组 1–16 × decode/prefill × 边界行）× 每例 3 项检查（数值对拍/prefill-flag 不变量/out-buffer）全过，另过门控扩展与跨进程逐位确定性 | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 7/10 = 70%（公共函数 1/1、参数面 10/10、契约断言集 11/11 均 100%）；不支持项：backward、FP8-e4m3、公共门控参数（均为契约级缺项，原因见清单） | [api-coverage.md](mars/reports/api-coverage.md) |

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见
[mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境安装并验证 qwen-sparse-attn，按序执行、每步报告结果、失败即止：
1. 检测运行环境（GPU 驱动 / SDK 在位检查；空闲卡确认）；
2. 获取源码：git clone https://github.com/mzyuan-metax/qwen-sparse-attn-mars.git；
3. 编译：python3 setup.py bdist_wheel -d dist；
4. 安装：bash mars/scripts/install_deps.sh <venv-python>，然后
   <venv-python>/bin/pip install --no-index --no-deps dist/qwen_sparse_attn-*.whl；
5. 运行并验证：CUDA_VISIBLE_DEVICES=<gpu> bash mars/tests/run_all.sh
```

## 5. 编译

```bash
python3 setup.py bdist_wheel -d dist
pip install --no-index --no-deps dist/qwen_sparse_attn-*.whl
```

> 构建为纯 Python（无需 GPU/编译器）；运行需 Mars 平台 torch 与 triton（hcTriton）。
> 完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)；依赖见第 8 节。

## 6. 验证

```bash
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
```

> 一键套件：契约断言 → 内核功能（FP32 参考对拍）→ 跨进程逐位确定性 → 厂商 wheel
> oracle → 三方对比。测试条件与逐项数据见 [AGENTS.md](AGENTS.md)。

## 7. 运行（Demo）

```python
from qwen_sparse_attn import qsa_sparse_paged_attention
out = qsa_sparse_paged_attention(q, k_cache, v_cache, logical_indices,
                                 block_table, token_to_req, use_prefill_config)
```

1. Demo 案例：`mars/tests/test_qsa_mars.py`（用例生成 + FP32 参考 + 不变量）。
2. 模型：Qwen4 系模型的稀疏注意力组件（生产形态 head_dim=256、h_q=16、h_kv=2、
   bf16 已验证）。
3. 性能基线：`mars/PERF.md`（自测时延中位 0.097 ms，s_q=1、Lsel=256、bf16）。

## 8. Requirements

1. **硬件**：Mars GPU。
2. **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（最低版本约束；确切构建版本见
   [AGENTS.md](AGENTS.md)）；Python 3.12。
3. **关键依赖**（Mars 平台构建，非公共 PyPI；精确版本见
   [mars/requirements.txt](mars/requirements.txt)）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch | 2.13（Mars 构建，hcPyTorch） | 运行时框架 |
| triton | 3.6（hcTriton） | kernel 编译运行 |

4. 依赖安装脚本（离线感知）：
   [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)。

## 9. Release 情况

1. 以 tag `v1.0.1` 发布，GitHub Release 附预编译纯 Python wheel（`py3-none-any`；
   wheel 文件名承载发布标识）；见 [Releases](../../releases) 页。
2. 许可与引用：移植 kernel 源自 vLLM 项目（Apache-2.0，SPDX 头与版权保留）；API
   契约文件沿承 "Adapted from deepseek-ai/FlashMLA" 声明（FlashMLA 为 MIT）。本树
   不引入任何私有源码。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.