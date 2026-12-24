# 算子覆盖率清单 — qwen-sparse-attn-mars

**覆盖率 = 支持数 /（支持 + 不支持）总数 = 2/2 = 100%**（算子面 = 本移植实现的 Triton kernel；
公共算子 `qsa_sparse_paged_attention` 1/1）。

验证环境：Mars GPU 真卡（htcore1000），HTHPCC SDK 3.10.2.6，torch 2.13.1+torch2.13.1.hpcc3.10.2.6，
triton 3.6.0+mars3.10.2.6（hcTriton），Python 3.12。
复现入口：`mars/tests/run_all.sh`（一键；内核部分 `mars/tests/test_qsa_mars.py`）。
判过线：vs FP32 PyTorch 参考 bf16 max|diff| ≤ 3e-2；vs 厂商 wheel oracle 同线。
本批复测：2026-12-24，真卡 GPU1，全部通过（与前批结论一致，逐位确定）。

## 支持清单（2/2）

| 算子 | 说明 | 验证方式 / 结果 |
|---|---|---|
| `_qsa_sparse_paged_gqa_splitk_kernel`（split-K 稀疏 GQA 主 kernel） | split-K 稀疏 GQA 注意力：paged BF16 K/V cache 经 block_table 逻辑页→物理块寻址；packed 选择缓冲（末列 = 行有效项数，tile 循环上界）；无效项掩码（logical_token≥0 且 logical_page<PAGE_TABLE_WIDTH 且物理页在界内）；int64 物理页地址防溢出；exp2 在线 softmax；NUM_SPLITS=1 融合直写 / >1 写 FP32 partials | 11 形状矩阵 × 3 项检查全过（FP32 参考对拍 / prefill-flag 不变量 diff=0 / out= 原地）；HPCC 调优约束（N tile≤16、M tile≥16、num_stages=1）下编译运行正常 |
| `_qsa_merge_splitk_kernel`（split-K merge kernel） | 多 split 部分和归并：FP32 partial LSE 加权合并，BF16 舍入次序与融合路径一致；GATED constexpr 门控路径（内部扩展） | 随 split>1 用例覆盖（small base_programs 配置触发 num_splits>1）；vs FP32 参考 ≤3e-2；门控扩展例对 FP32 参考验证通过 |

### 矩阵规模（11 形状，全部通过）

| 形状组 | 用例 | 关键参数 |
|---|---|---|
| 生产形态（h_kv=2，厂商拒收） | prod-decode / prod-prefill / edge-invalid / large-decode | d=256，h_q=16，s_q∈[16,256]，topk∈[64,2048]，page_size=16 |
| 厂商可运行形态（h_kv=1） | gqa16-hkv1 / gqa8-hkv1 / edge-hkv1 / prefill-hkv1 | d=256，s_q∈[16,48]，topk∈[64,512] |
| head_dim 探针 | d128-probe（d=128）、mha-group1（d=128，group=1） | 厂商仅实例化 hdim256，本树支持 ≥16 的 2 的幂 |
| 小形状/门控 | small-gqa4（d=64，group=4，gated 扩展） | 另过门控路径 FP32 参考验证 |
| 边界行 | edge-*（空行 count=0 / 单元素 / 满 topk / -1 项 / 越界项） | 空行输出为零；无效项正确掩码 |

每例另过：prefill-flag 不变量（翻转 `use_prefill_config` 输出逐位不变，diff=0）、
out-buffer 原地写入（data_ptr 一致）；另有跨进程逐位确定性检查（`mars/tests/test_determinism.py`，
两进程输出 bitwise 相同）。

### 厂商 oracle 对照（行为 oracle）

厂商可运行形态（h_kv=1 且 d=256）4 例三方对比：gqa16-hkv1 / gqa8-hkv1 / prefill-hkv1 三方
max|diff| ≤ 7.8e-3（PASS）；edge-hkv1 ours-vs-ref 7.8e-3 通过、厂商侧偏离 5.6e-1（vendor-DIVERGES，
厂商不掩码无效项的已知缺陷，取证见 AGENTS.md F3）。h_kv=2 与 d≠256 形态厂商拒收
（F1/F2，报错信息逐字复现），仅对 FP32 参考验证。

## 不支持清单（契约级缺项，不计入算子面分母；厂商契约同样不含）

| 项 | 不支持原因 |
|---|---|
| backward / 梯度 | 上游契约仅前向（厂商 wheel 亦无 backward）；有意裁剪 |
| FP8-e4m3 缓存路径（IS_FP8/k_scale/v_scale） | 厂商契约不支持（"only support bf16 q/k/v for now"）；有意裁剪 |
| 非 2 的幂 / <16 的 head_dim | 上游契约约束（head_dim ≥16 的 2 的幂），kernel tl.dot tile 约束 |

## 覆盖率结论

**算子：2/2 = 100%**（矩阵规模 11 形状 × 3 项检查 + 门控扩展 + 跨进程确定性，真卡全过）。
契约级缺项（backward / FP8-e4m3 / 非 2 的幂 head_dim）逐条含原因如上。