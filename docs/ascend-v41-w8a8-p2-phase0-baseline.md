# P2 Phase 0：同日对称复测与基线刷新（2026-11-19）

审查对象：R1 P1 三候选动工前的前置核查。本文记录同日双引擎三轮固定负载复测、正确性门禁、serving 身份比对与刷新后的剩余预算。生产源码未改动，无热重载、无 A/B。

## 1. 结论概览

- 同日同协议（concurrency 8 / requests 16 / max_tokens 128 / stream / warmup 16×128 / repeat 3 / ignore_eos）交替驻留复测完成。
- TS 中位 **75.312 tok/s**、TPOT p50 **94.98ms**；vLLM-Ascend 中位 **215.537 tok/s**、TPOT p50 **33.46ms**。
- 吞吐比值 **TS/vLLM = 0.3494**；1.03× 目标 TS 需达 **222.00 tok/s**（TPOT 目标 **32.48ms**）；剩余 wall 步内缺口 **61.52ms/step**，TTFT 中位差 **0.701s**。
- 双侧包版本、模块解析、CANN/Torch 栈身份一致，**无版本漂移**；TS 独有 tokenspeed 源码树，vLLM 独有 vllm/vllm_ascend 源码树。
- 严格三提示门禁双侧仍未全通过（历史遗留文本退化问题，本轮未引入新退化）；bench 内 Paris 关键词冒烟双侧通过。

## 2. 同日三轮实测数据

| 指标 | TS run0 | TS run1 | TS run2 | TS 中位 | vLLM run0 | vLLM run1 | vLLM run2 | vLLM 中位 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| output tok/s | 75.312 | 73.140 | 76.228 | **75.312** | 215.537 | 217.853 | 203.525 | **215.537** |
| TPOT p50 (ms) | 94.98 | 94.21 | 95.18 | **94.98** | 31.41 | 33.46 | 33.71 | **33.46** |
| TTFT p50 (s) | 1.426 | 2.337 | 1.307 | **1.521** | 0.725 | 0.693 | 0.744 | **0.724** |

补充汇总（bench `summary`）：TS 吞吐均值 74.893、TPOT mean 92.41ms、TPOT p90 95.84ms；vLLM 吞吐均值 212.305、TPOT mean 32.64ms、TPOT p90 33.98ms。vLLM 首轮 warmup 填充轮 67.67 tok/s（冷启动），三轮 measured 均在 203–218，按协议保留不丢弃。

原始产物：
- TS：`outputs/v41-debug/20261118T144039Z-41796-cluster2/bench-p2ts1119-ts.json`、`gate-p2ts1119-ts.json`、`serving-identity-p2-ts.json`
- vLLM：`outputs/v41-debug/20261119T125614Z-36304-vllm-cluster2/bench-p2vl1119-vllm.json`、`gate-p2vl1119-vllm.json`、`serving-identity-p2-vllm.json`
- 预算汇总：`outputs/v41-debug/phase0-p2-budget.json`

## 3. 与 Phase B 基线对比

| 口径 | Phase B（11-18） | Phase 0（11-19） | 变化 |
|---|---:|---:|---:|
| TS 中位 tok/s | 68.455 | 75.312 | +10.0% |
| vLLM 中位 tok/s | 199.481 | 215.537 | +8.1% |
| TS/vLLM 比值 | 0.3432 | 0.3494 | +0.0062 |
| 剩余 wall 缺口 (ms/step) | 65.636 | 61.522 | −4.11ms |
| 目标 vLLM×1.03 (tok/s) | 205.465 | 222.003 | — |
| 目标 TPOT (ms) | 30.819 | 32.484 | — |

两轮基线同属交替驻留、同拓扑；Phase B vLLM 首轮 99.547 为冷启动轮，已按协议保留。本轮缺口仍在 61.5ms/step 量级，Phase B 账本排序结论方向未变。

## 4. Serving 身份比对（无漂移）

容器内采集（`collect_v41_runtime_identity.py`）：

| 包 | TS | vLLM | 一致 |
|---|---|---|---|
| torch | 2.10.0+cpu | 2.10.0+cpu | 是 |
| torch-npu | 2.10.0.post7 | 2.10.0.post7 | 是 |
| vllm | 0.32.0+empty | 0.32.0+empty | 是 |
| vllm-ascend | 0.19.1rc2.dev3287+ga76ae6d4b | 同左 | 是 |
| cann-ops-transformer | 1.0.0 | 1.0.0 | 是 |
| triton | 3.6.0 | 3.6.0 | 是 |
| triton-ascend | 3.6.0.post2 | 3.6.0.post2 | 是 |

- 共享模块 `torch`、`torch_npu` 解析到同一 site-packages 路径。
- `cann_ops_transformer` 的 `__file__` 前缀不同（TS 走 `ascend-toolkit/latest/...`，vLLM 走 `cann-9.2.1/...`），是 PYTHONPATH 前缀/符号链接解析差异，包版本同为 1.0.0；不构成算子库漂移。
- TS live 进程 maps：libtorch_npu、libnpu_profiler、libhccl*、libopapi_*（cv/math/nn/oam/ras/transformer），**未映射 vllm_ascend_C**；与 P0 结论一致。
- 镜像：`quay.io/ascend/vllm-ascend:nightly-releases-v0.32.0rc`；CANN 9.2.1；模型 `/mnt/weights/DeepSeek-V4.1-Flash-w8a8`。

## 5. 正确性门禁记录

### 5.1 Bench 内 Paris 关键词冒烟

双侧 `correctness.ok = true`（文本含 paris）。这只是 keyword smoke，不替代严格门禁。

### 5.2 严格三提示采集器（`check_v41_generation.py`，max_tokens 64，greedy，ignore_eos）

| 提示 | TS | vLLM |
|---|---|---|
| Paris 首都 | 失败：`Paris.` 后接 `(c)=1.0`、`[[image]]` 序号串 | 失败：`x / aches / What's burdens?` 碎片，无连贯首都回答 |
| 1..20 计数 | 失败：重复指令句 `The numbers should be separated by spaces.` | 部分：`1..18` 后回退 `17..9`，未形成干净 1..20 |
| 中文两句 | 失败：`| 1.5分 / 1.1 / 1.2` 数字与竖条碎片 | 通过：两句连贯中文，结尾轻度跑题 |

结论：文本退化是双侧共享的历史未闭合问题（见 runbook §12），本轮复测不把它当作新引入缺陷；但最终验收仍要求 correctness 全通过，门禁关闭前性能结论不构成 Go。

## 6. 现场与资源

| 项 | 值 |
|---|---|
| TS 容器（已停，未 rm） | `tokenspeed-v41-cluster2-20261118t144039z-41796`，stage `/root/gyh_dev/tokenspeed_cluster/20261118T144039Z-41796` |
| vLLM 容器（当前驻留） | `vllm-v41-cluster2-20261119t125614z-36304`，stage `/root/gyh_dev/vllm_cluster/20261119T125614Z-36304` |
| 拓扑 | DP2 / attn TP8 / dense TP8 / MoE TP1 / EP16，world_size 16，graph |
| 启动耗时 | vLLM 就绪 1092.0s（两轮节点权重加载 + graph 编译） |
| HBM 基线（停 TS 后） | 每卡约 3.46GB 占用，910B3 健康 OK |
| `/dev/shm` | 停服务后两节点均释放到 ~2–4MB；启动时按 64g shm 参数申请 |
| 磁盘 | rank0 root 243G 可用、rank1 195G 可用；`/mnt` NFS 0 可用（权重已加载，勿向 /mnt 写产物） |

## 7. 设备账本状态（暂缓刷新，纳入 Phase 1）

- P1 族级账本仍以 Phase B 双侧 `kernel_details.csv` 为引用：TS 91.25ms/step、vLLM 37.78ms/step，差额 53.48ms/step；族排序见 `outputs/v41-debug/ledger-family-gap-phaseB.json`。
- 本轮只刷新了 wall TPOT/吞吐账本；**未重新采集双侧设备 kernel CSV**。约束：vLLM 未传 `--profiler-config` 时内置 profiler 端点不可直接 attach，外部 msprof attach 此前未验证产出有效 CSV；历史 vLLM 设备账本来自一次 eager + `--profile-npu` 适配器重拉，与 graph 基线口径不完全对称。
- 新一轮同口径设备采集安排在 Phase 1 归因阶段：TS 侧用既有 `/start_profile` 带栈 profile；vLLM 侧参数 diff 优先读镜像源码，设备 profile 仅在需要核对单次调用耗时补采。

## 8. 进入 Phase 1 的门禁清单（动工前闭合）

1. **候选① metadata 合约探针**：隔离 diff 两次调用的 2048-int32 输出，判定 metadata 是否嵌入 seqused/计数/topk；确认线上 decode 走 `_launch_pa_bbnd_decode` 还是 `ascend_paged_attention_from_bf16`；核对 graph capture 下跨层存活约束。
2. **候选② elementwise/leaf 带栈归因**：远端 `with_stack` profile，把 Mul/Cast/Add/Where/Cat/Arange/Pow/Mean/DynamicQuant 及相邻 Index/Cumsum/Sort/MaskedFill 归属到 indexer topk、compressor pool/tail、cache codec、MoE dequant 链；按 ms/step 取前 2–3 条链，不预设融合目标。
3. **候选③ MoE 参数/布局 diff**：双侧核对 quant_mode、global_bs、mask、counts、comm_alg、expert_scales；先调出 #33/#51/#49 已否决组合；残余若为布局/计数而非参数，降级次候选。
4. **补入排序**：SparseFlashMla 本体 +2.35ms/step、plain matmul +1.60ms/step；保护 mHC（−1.50）、grouped/quant matmul（−3.28）、rope（−0.59）三族不回退。
5. **止损门**：归因后 top3 链路合理上界拼不出 ≥15ms/step 可信 wall 路径，按 Phase 4 双门禁（累计 ≥15ms/step 且剩余 ≥40ms/step 可解释）止损，不进入无边界手写 kernel。

## 9. 复现命令要点

- 服务切换、测试契约、严格门禁路径见 `docs/ascend-v41-w8a8-access-and-test-runbook.md` §7/§8/§9。
- bench 入口：`test/ci/npu/bench_v41_steady.py`，`--engine tokenspeed|vllm-ascend`，`--serving-identity` 传入容器内采集的 JSON。
- 身份采集器：`test/ci/npu/collect_v41_runtime_identity.py`，容器内经 `run_probe.sh` 保留镜像默认 PYTHONPATH 后执行。
