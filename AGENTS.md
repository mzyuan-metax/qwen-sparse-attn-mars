# AGENTS.md — qwen-sparse-attn-mars

`qwen_sparse_attn`（QSA 稀疏分页 GQA 注意力）在 **Mars X201 GPU / HTHPCC
（hpcc/mars）栈**上的源码移植树。厂商预编 wheel 为**移植目标参照**（API 契约 +
行为 oracle），非直接使用物。

- **API 契约**：与厂商 wheel `qwen_sparse_attn-1.0.1+mars3.10.2.6torch2.13`
  一致 —— `qsa_sparse_paged_attention(q, k_cache, v_cache, logical_indices,
  block_table, token_to_req, use_prefill_config, out=None, compress_ratio=None,
  selection_count_hint=None)`，BF16，packed 选择缓冲（末列=行有效项数）。
- **实现路线**：**纯 Python + Triton（hcTriton）**，移植自 vLLM-mars Qwen4Exp
  Triton 参考 kernel（`vllm_mars/models/qwen4_exp/mars/ops/qsa.py`，
  Apache-2.0）。厂商 wheel 自述其数据流 "matching the dataflow of the Triton
  qsa_sparse_paged_attention reference kernel"。**无 native extension、无
  cu-bridge 编译**，wheel 为 `py3-none-any`（~8 KB）。
- **验证环境**：Mars X201（htcore1000）真卡，HTHPCC SDK 3.10.2.6，
  torch 2.13.0+mars3.10.2.6，triton 3.6.0+mars3.10.2.6（hcTriton），Python
  3.12。真卡验证全部通过（vs FP32 PyTorch 参考语义 + vs 厂商 wheel oracle）。


> **Mars 版本**：`qwen-sparse-attn1.0.1-hpcc3.10.2.6`。

## 路线决策（A=hcTriton 移植参考 kernel）

| 路线 | 结论 | 依据 |
|---|---|---|
| **A. hcTriton 移植 Triton 参考 kernel** | **采用** | 参考 kernel 已在 vLLM-mars 树内且带 HPCC 调优（N tile≤16、M tile≥16、num_stages=1）；远端 bench 日志显示 `QWEN4_EXP_QSA_TRITON` 后端已在 X201 真卡跑过 Qwen4 基准（含 QSA indexer 与 JIT 编译记录）；flash-prefill/flash-kda A-lite 先例已证纯 Python+Triton 路线在 X201 可行 |
| B. FlashMLA 系 C++/hctlass 扩展适配 | 否决 | 厂商实现为私有树 `hcCoreModule/QwenSparseAttn`（.so 内嵌源文件名 `qsa_paged_hdim256_m16n16_bf16_*_htcore{1000,1500,1600}.cu` + `run_qsa_fwd.cpp`），**源码不可得**；.so 仅能给符号/字符串级蓝图。从零写 CuTe 稀疏分页 GQA kernel（split-K + combine + packed 索引 + 分页寻址）= 全部工作量所在，高风险长周期。hctlass 头文件虽在 SDK（`/opt/hpcc/include/hctlass`）且既有 flash-mla 移植树可构建，但 QSA kernel 本体仍需全新编写 |
| C. 不可行 | 不适用 | 路线 A 成立 |

上游核查：GitHub 无公开 `qwen_sparse_attn` / `qsa_sparse_paged_attention`
参考实现（仓库检索仅一个无关同名仓库）；Triton 参考以 vLLM-mars 树内版本为准。

## 移植范围与相对 vLLM-mars 参考 kernel 的差异

保留：split-K 稀疏 GQA kernel + merge kernel 的完整数据流、packed 选择缓冲
语义（末列计数 = tile 循环上界）、HPCC 配置表与调优约束、int64 物理页地址
防溢出、无效项掩码（`logical_token >= 0` 且 `logical_page < PAGE_TABLE_WIDTH`
且物理页在界内）。

差异（均为刻意的移植裁剪）：

1. **BF16 only**：厂商契约 "only support bf16 q/k/v for now"；FP8-e4m3 缓存
   路径（`IS_FP8`/`k_scale`/`v_scale`）未移植。
2. **输出门控可选**：厂商契约无 gate；本树以 `GATED` constexpr 保留门控能力
   （`output_gate` 可选参数，默认关闭 = 厂商语义）。门控路径已对 FP32 参考
   验证（bf16 舍入后 fp32 sigmoid，顺序与 kernel 一致）。
3. **独立包**：不依赖 vllm（参考 kernel 的 `vllm.triton_utils`/warmup 依赖剥离）。
4. `compress_ratio` / `selection_count_hint`：为 API 对齐而接受，**语义中性**
   （参考数据流中不影响输出；厂商文档自述 selection_count_hint "never
   truncates attention coverage"），本树忽略之。
5. `use_prefill_config`：仅导流配置表（与参考一致）；实测翻转该标志输出
   **逐位不变**（见验证表 prefill-flag-invariant 行）。

## 构建（wheel）

无需 GPU、无需 cu-bridge，任何有 setuptools 的机器可构建：

```bash
cd <tree-root>
python3 setup.py bdist_wheel -d dist
# 产物: dist/qwen_sparse_attn-1.0.1+mars3.10.2.6torch2.13-py3-none-any.whl
```

## 安装与运行（离线真卡机）

运行依赖 torch（hcPyTorch）与 triton（hcTriton）。**不要往共享 venv 里 pip
install**；用独立 venv + site-packages 桥接：

```bash
# 一次性：建独立 venv（基于共享 venv 的 python，桥接其 site-packages）
~/fa-venv/bin/python -m venv --system-site-packages ~/venv-qsa
echo "$HOME/fa-venv/lib/python3.12/site-packages" \
  > ~/venv-qsa/lib/python3.12/site-packages/_fa_venv.pth
~/venv-qsa/bin/pip install --no-index --no-deps \
    ~/qwen-sparse-attn-mars-src/dist/qwen_sparse_attn-*.whl

# 运行环境（triton mars driver 依赖 HPCC_PATH 定位 SDK include/lib）
export HPCC_PATH=/opt/hpcc
export PATH=/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib:/opt/hpcc/lib64
export PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
ht-smi   # 先确认目标卡空闲（多项目共享）
CUDA_VISIBLE_DEVICES=0 ~/venv-qsa/bin/python tests/test_qsa_mars.py
```

## 功能验证（真卡，全部通过）

方法（flash_kda/fa3-port 同款）：

1. **语义参考**：FP32 gather 式纯 PyTorch 实现（严格按文档契约：packed 计数
   列、block_table 逻辑页→物理块映射、GQA 头分组、无效项丢弃）。
2. **厂商 oracle 双对比**：厂商 wheel 装于隔离 venv（`~/venv-qsa-vendor`，
   只读用），同输入跑厂商 API，三方对比（ours-vs-ref / ours-vs-vendor /
   vendor-vs-ref）。判过线：bf16 max|diff| ≤ 3e-2。
3. **不变量**：`use_prefill_config` 翻转输出逐位不变；`out=` 原地写入且
   data_ptr 一致；ours 跨进程运行**逐位确定**（run-a vs run-b diff = 0）。

用例（11 个；prod-* 为 Qwen4 生产形态 head_dim=256/h_q=16/h_kv=2/bf16，
gqa*-hkv1 为厂商可运行形态 h_kv=1，edge-* 含空行/单元素/满 topk/-1/越界项）：

| case | ours-vs-ref max | ours-vs-vendor max | vendor-vs-ref max | cos(ours,ref) | 判定 |
|---|---|---|---|---|---|
| prod-decode (s_q=16, topk=64) | 3.9e-3 | N/A（厂商拒 h_kv=2） | N/A | 0.999999 | ours-PASS |
| prod-prefill (s_q=64, topk=2048) | 7.8e-3 | N/A（厂商拒 h_kv=2） | N/A | 0.999978 | ours-PASS |
| edge-invalid (h_kv=2) | 1.56e-2 | N/A（厂商拒 h_kv=2） | N/A | 0.999995 | ours-PASS |
| large-decode (s_q=256, topk=256) | 1.56e-2 | N/A（厂商拒 h_kv=2） | N/A | 0.999953 | ours-PASS |
| gqa16-hkv1 (h_q=16, h_kv=1, d=256) | 7.8e-3 | 3.9e-3 | 7.8e-3 | 1.000002 | PASS |
| gqa8-hkv1 (h_q=8, h_kv=1, d=256) | 1.56e-2 | 3.9e-3 | 1.56e-2 | 0.999996 | PASS |
| edge-hkv1（含 -1/越界/空行） | 7.8e-3 | 5.6e-1 | 5.6e-1 | 0.999996 | ours-PASS / vendor-DIVERGES（见 F3） |
| prefill-hkv1 (s_q=48, topk=512) | 7.8e-3 | 3.9e-3 | 7.8e-3 | 0.999994 | PASS |
| d128-probe (d=128) | 7.8e-3 | N/A（厂商拒 d≠256） | N/A | 1.000000 | ours-PASS |
| small-gqa4 (d=64, group=4) | 3.9e-3 | —（未 dump） | — | — | PASS |
| mha-group1 (group=1) | 7.8e-3 | —（未 dump） | — | — | PASS |
| small-gqa4/gated（扩展，门控） | 2.0e-3 | — | — | — | PASS |

每个用例另过 prefill-flag-invariant（diff=0）与 out-buffer 两项。

## 厂商 wheel 行为发现（取证记录，均为真卡可复现）

- **F1 仅支持 h_kv==1**：h_kv=2 输入报 `RuntimeError: only support num_heads
  _kv == 1 for now`（.so 内字符串同源）。厂商 kernel 无 GQA 能力；Qwen4 生产
  形态为 h_kv=2 → **厂商 wheel 不能直接服务生产 QSA 形状**（本移植树支持任意
  h_q % h_kv == 0）。
- **F2 仅支持 head_dim=256**：d=128 报 `RuntimeError: Invalid head_dim_qk:
  128`（.so 仅实例化 `qsa_paged_hdim256_*`）。本移植树支持任意 ≥16 的 2 的幂。
- **F3 不掩码无效选择项（-1/越界）→ 负偏移越界访问**：文档契约（厂商
  docstring 自述 + Triton 参考）要求无效项以 -1/越界标记并被忽略；Triton
  参考显式掩码。厂商 kernel 不掩码：含 -1 项的行产生**确定性错误输出**
  （探测行 max diff 0.56，5/5 次复现，solo/序列上下文一致；单独 -1 与单独
  越界项均触发），且在物理块为 0 时直接**设备 trap**：
  `qsa_splitkv_paged_kernel_2wave<...Arch1000>` →
  `Memory Violation(0x4): memory access offset is negative, out of bounds` →
  `cudaErrorIllegalAddress`、进程内 hcruntime 被禁用（trap 为进程域，新进程
  GPU 即恢复，已验证）。生产影响：部分填充（count<topk）的选择行按契约合法，
  厂商 wheel 对此类输入不安全；本移植树按契约正确掩码。
- **F4 环境坑（本 torch 构建）**：CPU→GPU `.cuda()` 对 4 维张量产生**非连续
  stride**（如 [64,16,2,256] → (8192,1,4096,16)）。生产路径在 device 上直接
  分配不受影响；测试/数据搬运后必须 `.contiguous()`（本树测试脚本已处理，
  违反时表现为 stride 断言失败）。

## 已知限制

- 仅前向（与厂商契约一致，无 backward）。
- 仅 BF16 缓存/查询；FP8-e4m3 路径未移植（厂商契约亦不支持）。
- `compress_ratio`/`selection_count_hint` 为 no-op（语义中性的调度提示）。
- 门控（`output_gate`）为本树扩展，非厂商契约；默认关闭。
- 性能未做基准对比（功能移植；厂商 C++/hctlass 实现可能更快——其 2-wave
  调度、m16n16 tile 为手写 kernel 优化；本树继承 vLLM-mars 的 HPCC Triton
  调优，正确性优先）。
- 厂商 oracle 对比仅覆盖厂商可运行形态（h_kv=1 且 d=256）；h_kv>1 与其他
  d 仅对 FP32 参考验证。
- Triton JIT 首编译有秒级开销（与 vLLM-mars 生产路径相同的 kernel 形态）；
  生产集成如需可接 warmup（参考树 `warmup_qsa_sparse_paged_attention` 模式）。

## 文件导览

- `qwen_sparse_attn/__init__.py` — 包入口（`__version__`、API 导出）
- `qwen_sparse_attn/qsa_interface.py` — 厂商契约 API（断言集与厂商一致；
  dispatch 至 Triton 后端）
- `qwen_sparse_attn/qsa_kernels.py` — Triton kernel（split-K 主 kernel +
  merge kernel + HPCC 配置表 + host 封装）
- `tests/test_qsa_mars.py` — 真卡功能测试（用例生成 + FP32 参考 + 不变量；
  `--dump-cases` 产出 oracle 对比输入）
- `tests/run_vendor_oracle.py` — 厂商 venv 内运行厂商 wheel（oracle）
- `tests/compare_vendor.py` — 三方对比（ours/ref/vendor）

## 许可

移植 kernel 源自 vLLM 项目（Apache-2.0，SPDX 头与版权保留）；API 契约文件沿承
厂商 wheel 的 "Adapted from deepseek-ai/FlashMLA" 声明（FlashMLA 为 MIT）。
本树不引入厂商私有源码。