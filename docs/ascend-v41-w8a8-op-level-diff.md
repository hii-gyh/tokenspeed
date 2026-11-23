# DeepSeek-V4.1-Flash（W8A8）双引擎 op 级对照（2026-11-20）

本文件回答 P2 切场采集的两个悬空问题（Q1：TS 的三类 decode-metadata 链在 vLLM 是被融合还是
根本不存在；Q2：vLLM 的通信 kernel 为何单次约 8 µs），并据此重排剩下的可行动项。

## 0. 采集与方法

| 采集 | 引擎 | 口径 | 步数 | launches/step | 设备 ms/step |
|---|---|---|---|---|---|
| `ts-phaseB-pure-profile` | TS | ascend profiler 原生 `kernel_details`（带 `Step Id`） | 9 稳态步 | 11198 | 86.732 |
| `vllm-npu-profile` | vLLM | 同上（无 `Step Id`，按 dispatch 切步） | 2 稳态步 | 2286 | 37.994 |
| `vllm-msprof-l0`（本次新采） | vLLM | `msprof --task-time=l0 --application` | 45 步 | 2451 | 不可用于时长 |

- 切步规则：TS 用自身 `Step Id`；vLLM 每 `LAYERS` 次非 `Mc2` 的 `MoeDistributeDispatch`
  切一步；两端都丢弃窗口边缘不完整步与首个稳态步（仍付一次性初始化）。
- kernel 名归一化：剥离 `__<pid>_<idx>` 后缀（HCCL kernel 带自增 id）。
- 新采集（16:41 起、45 步）把单 task 时长放大约 11 倍（profiled 吞吐 12.79 tok/s），
  所以它**只用于 kernel 名字与次数交叉验证**；时长一律取原生 `kernel_details`。
  该采集与原生采集在名字级一致（`Sort`/`MaskedFill`/`Cumsum` 均为 0），结论互相印证。

对照脚本：`outputs/v41-debug/compare_ts_vllm_op_counts.py`，产物
`op-count-diff-native.json`（权威）与 `op-count-diff-msprof.json`（新采集交叉验证）。

## 1. Q1：三类 metadata 链在 vLLM 是被融合还是不存在

**结论：被融合，不是不存在。** vLLM 把 DSA 索引 / 压缩池 / cache block table 全部交给
vendor 侧的 lightning-indexer 家族，一套 8 个 kernel 做完每步的全部工作。

TS 侧同名族（每步，8 卡合计）：

| 语义链 | ms/step | launches/step |
|---|---|---|
| `compressor_pool_tail` | 13.041 | 3067 |
| `decode_window_meta` | 5.894 | 2445 |
| `cache_block_table` | 4.680 | — |
| `input_pack_ngram` | 3.188 | 483 |
| 合计 | **26.803** | ≈6000 |

vLLM 侧同语义工作：

| kernel | 次/step | ms/step |
|---|---|---|
| `VllmAscendQuantLightningIndexerV2` | 8 | 0.182 |
| `_prepare_indexer_indices_kernel` | 8 | 0.104 |
| `_quantize_indexer_query_kernel` | 8 | 0.052 |
| `SparseFlashMlaMetadata` | 3 | 0.525 |
| `VllmAscendQuantLightningIndexerV2Metadata` | 2 | 0.305 |
| `_pool_kernel` | 3 | 0.011 |
| `_cache_update_kernel` | 3 | 0.009 |
| 合计 | **35** | **1.188** |

逐元素证据（次/step，8 卡合计）：`Sort` TS 15 / vLLM 0、`MaskedFill` 36 / 0、
`ScatterElements` 5 / 0、`Cumsum` 41 / 0、`aclnnIndex`+`IndexCheck` 149+149 / 3+3。
TS 把同一件事用 eager 逐元素拼出来（source 层上约 767 个小 kernel/层），vLLM 用 4–8 个融合
kernel 覆盖整步。

**不是工作量差异**：模型 config 本身就限制工作层数
（`kv_source_layer_ids=[2,8,14,20]`、`index_source_layer_ids=[2,8,14,20,24,28,32,36]`），
TS 已实现 `is_kv_source` / `is_index_source`，两侧都只在 4 个 KV 源层、8 个 index 源层上做。
缺口纯粹来自**融合粒度**：差额 25.6 ms/step，占此前 48.738 缺口的 53%。

## 2. Q2：vLLM 的通信 kernel 为何单次约 8 µs

| 项 | TS | vLLM |
|---|---|---|
| `hcom_allReduce` | 41 次/step，中位 43.7 µs，合计 6.338 ms | 81 次/step，中位 8.8 µs，合计 0.712 ms |
| `hcom_allGather` | 40 次，合计 1.528 ms | 43 次，合计 0.265 ms |
| MC2 `AivKernel`（dispatch/combine 内 AIV 侧） | — | 124 次 × 7.9 µs = 0.977 ms |
| 全窗最大单次 allreduce | **2.06–7.51 ms** | 10 µs（324 次采样） |

- vLLM 的 8 µs 不是“融合掉了通信”，而是它每层做**两次更细的 allreduce**（81 ≈ 2×40+1），
  每次只搬运更小的 payload；MC2 的 AIV 侧另有 124 次 7.9 µs。
- TS 的 41 次里，**每步恰好一次是 2.06–7.51 ms 的长调用**，固定在步内第一个 allreduce
  位置（紧跟 `Embedding` gather / `MaskedFill` 之后），`Model ID` 恒为 49，`Wait Time`=0。
  去掉它之后 TS allreduce ≈ 40×43.7 µs = **1.75 ms**，与 vLLM 0.71 ms 同量级。
- 该长调用的机制是**到达偏斜**：集合点在等对端 rank。本轮只给 rank0 挂了 msprof、rank1 未挂，
  rank0 会领先到达并原地自旋等待，且时长随步序单调增大（2.06→7.51 ms），符合采集器累积开销
  的特征。**判定：疑似采集不对称造成的假象。**

因此账面 `comm_allreduce` 的 +6.96 ms 应下修约 4.5 ms；TS 的真实缺口约为 44 ms，其中
25.6 ms 属于 §1 的融合粒度。要把它定性成真实收益，必须双 rank 同时挂 msprof 再复采一次。

## 3. 逐 op 的真实缺口排序（原生采集，含次数）

| Δ ms/step | op | TS 次/step | vLLM 次/step |
|---|---|---|---|
| +3.46 | `aclnnMul` | 769 | 12 |
| +2.82 | `MoeDistributeCombineV2` | 40 | 40 |
| +2.65 | `SparseFlashMlaMetadata` | 40 | 3 |
| +2.57 | `aclnnIndex` | 149 | 3 |
| +2.54 | `aclnnMatmul_MatMulV3Common` | 80 | 0 |
| +2.40 | `Cast(InplaceCopy)` | 978 | 95 |
| +1.69 | `MoeDistributeCombineV2Mc2AicpuKernel` | 40 | 40 |
| +1.55 | `MaskedFill` | 36 | 0 |
| +1.41 | `Sort` | 15 | 0 |
| +1.38 | `Cumsum` | 41 | 0 |
| +1.26 | `hcom_allGather` | 40 | 43 |
| +1.17 | `aclnnArange` | 173 | 4 |
| +1.14 | `Cast` | 8 | 0 |
| +1.07 | `aclnnAdd` | 464 | 2 |
| +1.06 | `_mhc_combine_post_hc4_kernel` | 80 | 0 |

前 30 项合计 44.97 ms，占 48.738 的 92%——缺口是 30 多个中项，不存在“一键融合”的单点。

## 4. 修正后的可行动排序

| # | 项 | 上限 ms/step | 依据 | 成本 | 风险 |
|---|---|---|---|---|---|
| 1 | compressor/indexer/leaf 融合（移植 §1 的 5 个 kernel，或自写 1 个融合 kernel） | 25.6 | vLLM 1.188 ms 证明可达 | 2–4 天 | 中高（须逐位对齐 scores/indices） |
| 2 | `SparseFlashMlaMetadata` 跨层复用（40 → ≤4 次） | 2.1 | vLLM 3 次/step；合约探针已证明输出只吃 `cu_seqlens`+静态标量、不吃 `seqused` | 0.5 天 | 中（graph 下须保证 node 顺序） |
| 3 | rope 换 vendor `InplacePartialRotaryMul`（680 次 eager → 136 次融合） | 0.6 | vLLM 136×4.3 µs vs TS 1.173 ms | 2 小时 | 低 |
| 4 | MoE dispatch/combine 单次耗时对齐（118→47 µs 已做过两轮） | 1.5–3.7 | 两侧同 40 次/step，差在单次 | 已投入 | 中 |
| 5 | DP 步首 allreduce 气泡 | ≤4.5（**假象待证**） | 需双 rank 同挂 msprof | 2 小时 | 低（先证伪再谈收益） |

**parity 判决不变**：#1–#4 全部落地，设备侧也只能从 77.05 降到约 47 ms，wall 比值仍在
1.8–2.0×。parity（0.97–1.03×）在当前架构下不可达，与 `#70` 的结论一致；剩余价值是
“尽可能拿到收益”，不是“追平”。

## 5. 口径告警（后续采集必须遵守）

1. `msprof --task-time=l0` 的 `op_summary` 单 task 时长放大 ~11×，**只能取次数/名字**；
   时长一律用 ascend profiler 原生 `kernel_details`。
2. 单 rank 采集会把 DP 到达偏斜伪装成集合通信耗时；通信相关结论必须双 rank 同时采集。
3. 新采集的 `msprof` 原始目录 8.0 G（其中 `msprof_*.json` 1.4 G），CSV 111 MB 已留本地副本，
   远端 stage 目录需在结论固化后清理。
