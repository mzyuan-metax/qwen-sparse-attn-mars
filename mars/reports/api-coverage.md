# 函数 API 覆盖率清单 — qwen-sparse-attn-mars

**覆盖率 = 支持数 /（支持 + 不支持）总数 = 7/10 = 70%**（公共函数 1/1 = 100%，
参数面 10/10 = 100%，契约断言集 11/11 = 100%；不支持项均为契约级缺项，逐条含原因）。

API 契约面 = 厂商 wheel `qwen_sparse_attn` 的公开导出面（`qsa_sparse_paged_attention`
+ 参数面 + 断言集）。验证环境：Mars GPU 真卡，复现入口 `mars/tests/run_all.sh`
（契约断言 `mars/tests/test_contract_assertions.py`，CPU 可跑）。
本批复测：2026-12-24，真卡，全部通过。

## 支持清单（7/10）

| # | API 项 | 说明 | 验证方式 / 结果 |
|---|---|---|---|
| 1 | `qsa_sparse_paged_attention` 主入口 | 签名与参数面（10 参数）与厂商契约逐字一致；BF16、packed 选择缓冲语义 | 11 形状矩阵调用全过；签名经厂商 venv 同参数调用对照（run_vendor_oracle.py 同参数面） |
| 2 | `out=` 原地输出缓冲 | 提供 `out` 时结果写入该缓冲并返回同一对象 | 每例 out-buffer 检查：data_ptr 一致 + 数值对拍通过（11/11） |
| 3 | `use_prefill_config` 调度标志 | 仅导流配置表，语义中性 | prefill-flag 不变量：翻转标志输出逐位不变（diff=0，11/11） |
| 4 | `compress_ratio` 参数 | 契约对齐接受，语义中性 no-op（参考数据流不影响输出） | 测试以 compress_ratio=4 调用，输出与 None 语义一致（11/11 通过） |
| 5 | `selection_count_hint` 参数 | 契约对齐接受，调度提示 no-op（厂商文档自述 "never truncates attention coverage"） | 测试以 selection_count_hint=32 调用，同上 |
| 6 | 契约断言集（11 项） | dtype（bf16/int32）、ndim、形状匹配、h_q % h_kv、head_dim 匹配、stride 契约 | test_contract_assertions.py 逐条触发验证 11/11 行为一致（CPU） |
| 7 | 包导出面 | `qwen_sparse_attn.__version__`、`qsa_sparse_paged_attention` 公开导出 | 导入探测（run_all.sh 环境探针）+ 全部测试经公开导出调用 |

## 不支持清单（3/10，逐条含原因）

| # | API 项 | 不支持原因 |
|---|---|---|
| 8 | backward / autograd 路径 | 上游契约仅前向（厂商 wheel 亦无）；有意裁剪 |
| 9 | FP8-e4m3 缓存输入（k_scale/v_scale） | 厂商契约不支持（"only support bf16 q/k/v for now"）；有意裁剪 |
| 10 | `output_gate`（公共入口参数） | 厂商契约无 gate 参数，公共入口不暴露以保契约一致；门控为本树内核级扩展（内部 API `qsa_kernels.qsa_fwd_paged(output_gate=...)`，GATED constexpr，已对 FP32 参考单独验证 1 例通过） |

## 覆盖率结论

**函数 API：7/10 = 70%**；其中公共函数 1/1（100%）、参数面 10/10（100%）、
契约断言集 11/11（100%）。不支持项均为契约级缺项（上游契约/厂商契约不含，
有意裁剪），非移植缺口；门控扩展在内部 API 面已验证。