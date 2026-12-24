# PROMPT — qwen-sparse-attn-mars 构建 / 安装 / 验证 / 运行

完整提示词文档（README「提示词」节为精简入口）。纯 Python + hcTriton 包：
构建无需 GPU/编译器；运行需 Mars 平台 torch + hcTriton 与 Mars GPU。

## 1. 环境检测

```bash
# Mars GPU 空闲确认（共享机器，多项目排队）
ht-smi | tail -14

# 平台工具链与 Python 环境
ls /opt/hpcc                      # HTHPCC SDK
python3 --version                 # 验证组合为 3.12
~/venv-qsa/bin/python -c "import torch, triton; print(torch.__version__, triton.__version__)"
```

## 2. 获取源码

```bash
git clone https://github.com/mzyuan-metax/qwen-sparse-attn-mars.git
cd qwen-sparse-attn-mars
```

## 3. 构建 wheel

```bash
# 无需 GPU / 无需编译器，任何有 setuptools 的机器可构建
python3 setup.py bdist_wheel -d dist
# 产物: dist/qwen_sparse_attn-<版本>-py3-none-any.whl
```

## 4. 安装（离线真机）

```bash
# 依赖（离线感知：wheelhouse 目录存在则 --no-index --find-links 安装）
bash mars/scripts/install_deps.sh ~/venv-qsa/bin/python

# 本包
~/venv-qsa/bin/pip install --no-index --no-deps dist/qwen_sparse_attn-*.whl
```

> 不要往共享 venv 里 pip install；用独立 venv + site-packages 桥接
> （见 AGENTS.md「安装与运行」）。

## 5. 运行环境（每次运行前）

```bash
export HPCC_PATH=/opt/hpcc          # Mars torch 在 import 期读取该变量门控设备后端
export PATH=/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib:/opt/hpcc/lib64
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
```

测试脚本（`mars/tests/`）已在 import torch 之前自动 export `HPCC_PATH`，
上述变量仅为完整口径；`mars/tests/run_all.sh` 会自动完成全部环境设置。

## 6. 功能测试（一键）

```bash
# 共享 GPU 排队锁（存在时自动 flock -w 7200）+ 双 venv 编排：
#   step1 契约断言测试（CPU，无需 GPU）
#   step2 内核功能测试（vs FP32 参考 + 不变量）
#   step3 跨进程逐位确定性
#   step4 厂商 wheel oracle（vendor venv 缺失时自动跳过）
#   step5 三方对比（ours / vendor / FP32 ref）
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
```

单步运行：

```bash
# 契约断言测试（CPU，无需 GPU）
python3 mars/tests/test_contract_assertions.py
# 内核功能测试（含用例 dump，供 oracle 对比）
CUDA_VISIBLE_DEVICES=1 ~/venv-qsa/bin/python mars/tests/test_qsa_mars.py --dump-cases /tmp/qsa-cases
# 跨进程逐位确定性（两个进程，先 save 后 compare）
CUDA_VISIBLE_DEVICES=1 ~/venv-qsa/bin/python mars/tests/test_determinism.py --save /tmp/qsa-det.pt
CUDA_VISIBLE_DEVICES=1 ~/venv-qsa/bin/python mars/tests/test_determinism.py --compare /tmp/qsa-det.pt
# 厂商 oracle（vendor venv 内）
CUDA_VISIBLE_DEVICES=1 ~/venv-qsa-vendor/bin/python mars/tests/run_vendor_oracle.py /tmp/qsa-cases/qsa_cases.pt /tmp/qsa-vendor.pt
# 三方对比（ours venv 内）
CUDA_VISIBLE_DEVICES=1 ~/venv-qsa/bin/python mars/tests/compare_vendor.py /tmp/qsa-cases/qsa_cases.pt /tmp/qsa-vendor.pt
```

## 7. 运行 Demo

```python
import torch
from qwen_sparse_attn import qsa_sparse_paged_attention

# q: [s_q, h_q, d] bf16; k/v_cache: [blocks, page_size, h_kv, d] bf16;
# logical_indices: [s_q, topk+1] int32（packed：末列 = 行有效项数）;
# block_table: [num_requests, page_table_width] int32;
# token_to_req: [s_q] int32
out = qsa_sparse_paged_attention(q, k_cache, v_cache, logical_indices,
                                 block_table, token_to_req, use_prefill_config)
```

完整用例生成与 FP32 参考实现见 `mars/tests/test_qsa_mars.py`。