# V4.1 W8A8：parity 可行性判决与下一步执行计划（P2 #70）

固定现场：双节点 16 卡，DP2 / attn TP8 / dense TP8 / MoE TP1 / EP16，world_size=16，bs8，模型 `/mnt/weights/DeepSeek-V4.1-Flash-w8a8`。
验收目标：用户已下调为 **parity（TS `output_tok_per_s` = 0.97–1.03× vLLM）**，并明确“先尽可能拿到优化收益”。
本文基于 `docs/ascend-v41-w8a8-p2-phase1-gates.md` §4 的稳态完备账本（`ledger-steady-w9.json`）。

## 1. 基线事实（稳态口径）

| 项 | TS | vLLM | 差额 |
|---|---:|---:|---:|
| 设备 ms/step | 86.732 | 37.994 | **+48.738** |
| 正向差额合计 | — | — | 54.909 |
| 保护项合计（TS 已更优） | — | — | −6.170 |
| launches/step | 11198 | 2286 | 4.9× |
| 平均单 kernel 时长 | 7.7us | 16.6us | — |
| wall TPOT p50 | 94.98ms | 33.46ms | +61.52 |
| `output_tok_per_s` | 75.31（0.349×） | 215.52 | — |

wall 与 device 的关系两侧相反：TS `wall − device ≈ 8.25ms`（纯开销，11198 次 launch 的空隙）；vLLM `device − wall ≈ 4.53ms`（**多流重叠**，设备累计时间被并行吃掉）。这一条是 parity 判决里不可忽略的第二变量。

## 1.1 口径更正（2026-11-19 复核，推翻本文初稿的 C1a）

初稿认为“层边界 norm 走三算子分解、换成 `npu_rms_norm` 可得 2.5–3.0ms”。复核源码与 profile 后**此结论错误**：

- `tokenspeed-kernel-npu/ops/layernorm.py:40` 在 `residual` 非空时直接走 `torch_npu.npu_add_rms_norm`；profile 中 boundary norm 是裸 `RmsNorm` kernel（`4,5120`，81 calls/step，合计 **0.329ms/step**），q/k norm 亦已融合（0.40ms）。层边界 norm **没有可回收的分解开销**。
- `norm_reduction` 4.315 的真实大头是**另一处 torch 分解的 norm**：形状 `4,20480`（4×5120，hc4），每层 2 次，`PowTensorScalar`+`ReduceMean`+`Rsqrt` 合计 **2.24ms/step**，归属尚未实证（形状指向 mHC/hc4 合并前 norm；即 #66 的 `norm_activation` 链）。
- 因此 `comm` 与 `norm` **不是同一条链**，§3 的 C1a 作废并重排。

修正后：`comm_allreduce` 7.936 仍是最大的单一可归因结构项；`norm` 的可动上限从 3.32 降到 **2.24 且需先定位模块**。

## 2. 算术判决

折算约定：以实测锚点（wall 94.98 / 75.31 tok/s）换算，`tok/s ≈ 7154 / wall_ms`；关闭 1ms 设备时间在开销不变时约换 1.04ms wall。

| 场景 | 设备关闭 | TS device | TS wall | tok/s | 相对 vLLM |
|---|---:|---:|---:|---:|---:|
| S0 现状 | 0 | 86.73 | 94.98 | 75.3 | 0.349× |
| S1a `[4,20480]` norm 分解融合 | 1.74 | 84.99 | 93.24 | 76.7 | 0.356× |
| S1 comm 全额重叠 + norm 融合 | 9.68 | 77.05 | 85.30 | 83.9 | 0.389× |
| S2 metadata 链全关 | 32.38 | 54.35 | 62.60 | 114.3 | 0.530× |
| S1+S2 | 42.06 | 44.67 | 52.92 | 135.2 | 0.627× |
| S1+S2+C4 | 47.28 | 39.45 | 47.70 | 150.0 | 0.696× |
| **全部正向差额关闭** | **54.91** | **31.82** | **40.07** | **178.5** | **0.828×** |
| 全关 + 开销压到 2.4ms | 54.91 | 31.82 | 34.22 | 209.1 | **0.970×（parity）** |

**判决**：

1. **parity 不能靠关闭族级差额单独达成。** 把 17 族里所有 TS 劣于 vLLM 的项（54.91ms/step）全部压到 vLLM 水平，仍只有 0.828×，缺 9.3ms wall。
2. parity 的充分条件被量化为两步同时成立：**正向差额关闭 ≥ 54.9ms/step** 且 **wall 开销从 8.25ms 压到 ≤ 2.4ms/step**（或取得 vLLM 式多流重叠 ≥ 4ms）。两者缺一不可。
3. 缺口结构决定优先级：`elementwise + leaf_index = 32.38ms` 占正向差额 **59%**；`comm + norm = 11.25ms` 占 **20%**；`moe 5.27` 占 10%；其余 4 项合计 5.22。
4. 务实交付带：若三大项按 70% 实现率落地（≈38.4ms），落在 **0.58–0.60×**区间，即相对现状 75.3 → 约 126 tok/s（**1.7×**）。这是“先拿到收益”的现实上界。

## 3. 候选排序（按收益／改动量）

| 序 | 候选 | 可关闭 | 占正向 | 依据 | 改动量 | 主要风险 |
|---:|---|---:|---:|---|---|---|
| 1 | **A. 融合 `[4,20480]` 的 mHC 混合系数 rstd**（已实施，实测净省 **8.86 ms/step** 设备时间） | ~8.9 | 15% | 归属已实证为本候选；见 §3.1 | 已完成 | 已验收（bf16 逐位相同、fp32 1 ulp） |
| 2 | **B. blocking allreduce 的粒度/重叠** | **≈1.0（已下修，原估 3–6 作废）** | 2% | §3.2：TS 41 次/step 中位 43.7us、vLLM 81 次 × 8.8us；扣除每步一次 2.06–7.51ms 的到达偏斜后 TS ≈1.75ms vs vLLM 0.71ms。账面 +6.96 有约 4.5ms 是单 rank 采集假象 | 大（异步化或 MC² 融合） | 中高；先双 rank 复采证伪再投入 |
| 3 | **C2 compressor/indexer/leaf 融合** | **25.6** | 53% | §3.2：vLLM 用 8 个 vendor kernel（35 次/step、1.188ms）覆盖同一件事；TS 同四条链 26.803ms/≈6000 launches，`Sort/MaskedFill/Cumsum/ScatterElements` 全为 0 对 15/36/41/5。工作量相同（两侧都只在 4 个 KV 源层、8 个 index 源层上做），差在融合粒度 | 大（移植 5 个 kernel 或自写 1 个融合 kernel） | 中（路径已明；须逐位对齐 scores/indices） |
| 4 | C4 `sparse_mla_metadata` + `matmul_plain` + `rope` | 5.22 | 10% | 族表；rope 实为 TS 劣势 +1.02（旧表误记为保护项） | 中 | 低中 |
| 5 | C3 MoE dispatch/combine | 5.27 | 10% | #67 已定性为布局／计数类差异，降级次候选 | 中 | 中 |

排序理由：A 是**唯一的低风险小改动**，实际收益远超原估（8.9ms 而非 1.74ms），已在现场验收；B 的收益全在“能否重叠”，不是“能否融合 norm”——层边界已经是 1 次 allreduce + 1 个融合 norm，没有可省的第 3、4 个 kernel。C2 仍是收益主体，但依赖 vLLM 带栈对照才能把差额说成“对齐”而不是“自造融合”。

## 3.1 候选 A 已落地（2026-11-19 实测）

**归属（已实证）**：`python/tokenspeed/runtime/models/deepseek_v41.py` 的 `v41_hc_mixes` NPU 回落分支——`flat = x.flatten(-2).float()` → `F.linear` → `flat.square().mean(-1)` → `+ eps` → `torch.rsqrt`。`if x.is_cuda:` 的门使 NPU 永远走不到 CUDA 侧的融合 `mhc_mixes`；`try_mhc_shifted_post_pre_norm` 因 `mega_mhc_eligible` 为 SM100-only 在 NPU 返回 None。每层 pre/post 各一次，40 层共 80 次/步/设备。

**实现（4 处）**：`tokenspeed-kernel-npu/.../ops/layernorm.py` 新增 `rms_rstd`（`torch_npu.npu_rms_norm` + 按 `(device, dtype, width)` 缓存的 ones gamma，保证图捕获静态）；`tokenspeed-kernel/.../ops/layernorm/ascend.py` re-export；`layernorm/__init__.py` NPU 条件导入 + 非 NPU 走等价 torch 定义（保持 `__all__` 平台一致）；模型 `_hc_rstd` 按 `is_npu` 分流。runtime 不直接 import `torch_npu`。

**数值**（容器内探针，`[4,20480]`）：bf16 输入与 torch fp32 参考 **逐位相同**（max_abs=0）；fp32 输入最大相对差 1.2e-7；空行返回 `(0,1)` fp32，与空 batch 合约一致。

**设备账本**（同场两臂、各 10 步 rank0 `kernel_details.csv`，`hc-rstd-ab.json`）：

| 项 | 基线臂 | 融合臂 | 变化 |
|---|---:|---:|---:|
| `Pows`+`ReduceMean`+`Rsqrt` | 11.668 ms/step（595 calls） | 0.184 ms/step（18 calls） | **−11.48** |
| `RmsNorm` | 5.212 ms/step（1190 calls） | 7.839 ms/step（1511 calls） | +2.63 |
| 净设备时间 | — | — | **−8.86 ms/step** |
| 步内设备总时长 | 82.212 ms | 77.053 ms | −5.16（两臂稳态步数 6 vs 7，样本窗不同） |
| launches/step | 10649 | 10488 | −161 |

**墙钟**：`bench_v41_steady` 单臂 5 轮内可达 66–84 tok/s 波动（同臂 20%），单次 A/B 不可用于判收益；收益以设备账本为准。

**正确性**：`test_shifted_mhc_consumes_reduced_rows_and_reuses_ffn_mixes` 8 例在**未改动代码**上同样失败（容器内既有环境问题，与本改动无关）；贪心输出 A/B 双侧均为退化文本，与基线记录一致（无新增退化）。新增 `test_hc_rstd_matches_the_mix_reference_scale` 在容器内 2/2 通过。

## 3.2 vLLM 同口径对照已闭合（2026-11-20）

切场到 vLLM 并采到同口径 profile（`20261119T163735Z-msprof`，45 步、2451 launches/step），
逐 op 对照后两个悬空问题都有硬答案。完整证据与表格见
`docs/ascend-v41-w8a8-op-level-diff.md`。

**Q1（三类 metadata 链：被融合还是不存在）→ 被融合。** vLLM 用 8 个 vendor kernel、
35 次/step、**1.188 ms** 覆盖整步：`VllmAscendQuantLightningIndexerV2`(8×0.182)、
`_prepare_indexer_indices_kernel`(8×0.104)、`_quantize_indexer_query_kernel`(8×0.052)、
`SparseFlashMlaMetadata`(3×0.525)、`…IndexerV2Metadata`(2×0.305)、`_pool_kernel`、
`_cache_update_kernel`。TS 同语义四条链 `compressor_pool_tail` 13.041(3067) +
`decode_window_meta` 5.894(2445) + `cache_block_table` 4.680 + `input_pack_ngram` 3.188(483)
= **26.803 ms / ≈6000 launches**。逐元素签名：`Sort` 15 vs 0、`MaskedFill` 36 vs 0、
`Cumsum` 41 vs 0、`ScatterElements` 5 vs 0、`aclnnIndex` 149 vs 3。
**工作量并不更多**：模型 config 的 `kv_source_layer_ids=[2,8,14,20]`、
`index_source_layer_ids=[2,8,14,20,24,28,32,36]` 把工作限制在 4/8 个源层，TS 已实现
`is_kv_source`/`is_index_source`，两侧一样；差额 25.6ms 纯粹是融合粒度。

**Q2（vLLM 通信为何单次约 8us）→ 粒度更细 + 到达无偏斜，不是 MC² 融合掉通信。**
vLLM `hcom_allReduce` 81 次/step、中位 8.8us（≈2×40+1，每层两次更小的 allreduce），
另有 MC2 内 `AivKernel` 124 次 × 7.9us。TS 41 次、中位 43.7us，但**每步恰有一次 2.06–7.51ms
的长调用**，固定在步内第一个 allreduce（紧跟 `Embedding` gather），`Model ID` 恒为 49、
`Wait Time`=0。该调用是集合点等对端 rank 的到达偏斜；本轮只给 rank0 挂 msprof，rank0 领先到达
并原地自旋，且时长随步序单调增大（2.06→7.51ms），**判定为采集不对称造成的假象**。
扣除后 TS ≈1.75ms vs vLLM 0.71ms，`comm_allreduce` 的真实差约 1.0ms，而非账面 6.96ms。

**缺口重算**：48.738 中约 4.5 属采集假象、25.6 属 C2 融合粒度，其余是 30 多个 1–3ms 的中项。
前 30 项合计 44.97（92%），不存在单点“一键融合”。**parity 判决不变**：全部可得项落地后设备侧
77.05 → 约 47，wall 仍在 1.6–1.8×。

**口径纪律**：`msprof --task-time=l0` 的 `op_summary` 单 task 时长放大 ~11×（profiled 吞吐
12.79 tok/s），只能取次数/名字；时长用原生 `kernel_details`；通信结论必须双 rank 同时采集。

**§3.2 修订（2026-11-20 晚，双 rank 同轮取证）**：`bilateral_bubble.py` 在两节点各打哨兵、
同一轮（目录时间戳 `2026111923225861x`）同时采集后，rank1（`...002`）稳态 10 步的
`hcom_allReduce` 全部为 n=41、`sum=1.45–1.62ms`、`first=0.019ms`、`median≈0.031ms`，
**没有任何一次长调用**；rank0 同轮 `first=5.6–14.6ms`（step6/7 甚至整步 `median=10.2ms`）。
结论：步首长 allreduce 是**挂 rank profiler 造成的该 rank 到达偏斜假象**，非真实缺口；
真实 TS allreduce ≈1.5ms/step（vLLM 0.712），`comm_allreduce` 真实差约 **0.8ms** 而非 6.96，
TS 真实缺口从 48.738 下修到约 **44ms**。此项从“未闭合”移出。

### 3.3 compressor tail 融合：设备侧闭合，wall 不跟随（2026-11-20）

**PoC（隔离测量，`poc_compressor_tail.py`）**：单 Triton kernel（每 token 一个 program，
只在“本 slot 最后一个 live token”时写自己的 content/scores 行）对
`compressor_tail_scatter_torch` 逐 bit 一致（`torch.equal`，T=8/128/512 全 True），
单次 **3.42ms → 0.163ms（21×）**。日志同时给出机制证据：CANN 告警
“kernel [ArgSort] can not support dtype int32 or int64 on AiCore … running on AiCpu”，
即参考实现的 `key*(count+1)+priority` 整型 argsort 只能落 AiCpu。

**落地**：`tokenspeed_kernel_npu/ops/dsv41_compressor.py::compressor_tail_scatter_fused`
（单次 launch，支持任意 strides / int32-int64 slots / 越界跳过，不支持时返回 False 回落参考），
由 `dsv41/ascend.py` 的 `ascend_dsv41_compressor_tail_scatter` 优先调用；
单测 `tokenspeed-kernel-npu/test/test_compressor_tail_fused.py`（7/7，含共享 slot 取最后 live 行、
越界跳过、channel-strided arena、回落条件）。热重载在现役服务上生效。

**A/B（同一服务、同 bench、各 5 轮，中间只换该 leaf）**

| 指标 | torch 参考臂 | 融合臂 | Δ |
|---|---:|---:|---|
| `output_tok_per_s` median | 82.98 | 83.2（最后三轮 81.9/82.6） | ~0 |
| `itl_p50`（纯 decode 步墙） | 84.0ms | 83.2ms | **−0.8ms（−1%）** |
| 设备 kernel 数/步（单卡） | 10958 | 9802 | −1156 |
| 设备 kernel 时长/步（单卡，profiled） | 80.8ms | 71.1ms | −9.5ms |

**判决：设备账本 −9.5ms 没有转成 wall（wall 仅 −1%）**。机制：单步 `Wait Time` 合计
~19-20ms（base 20.58 / fused 19.17），被删掉的叶子 kernel 原本就落在设备空闲里，
删除只是把空闲变多；步的临界路径是 attention/MatMul/MoE 串行链 + 集合通信到达，
不是这些叶子。**方法学教训（必须记住）**：同一算子同一调用数在两份采集里的单次时长差 1.29×
（`aclnnMul` 769 次：4.58µs vs 3.55µs），说明 profiler 自身有 ~2µs/task 的计量开销，
**“省 N 个 launch”类的账本差额必须用 wall 验收，不能直接当收益**。据此
`compressor_pool_tail` 13.04ms 中真正在临界路径上的部分远小于账面。

### 3.4 C2 上界消融：叶子链整体摘掉，wall 不动（2026-11-20 深夜）

**方法**：在现役 stage 给 `compress()` 加一个只在采集期存在的 marker 门
（`/logs/ts_ablate_pool` 存在则把整条 `compressor_pool` 换成同形状/同 dtype 的 zeros），
热重载 recapture 后跑同一 bench。**有效性已自证**：稳态步 launch 数 9802 → 9655（−147/步），
`_compressor_pool` kernel 每步 6 次 → 0。**步型必须先对齐**：该次采集里 step1–3 才是同口径稳态，
step7–9 属另一阶段（launch 10580），跨采集直接比对会把阶段差异误读成“消融没生效”。

| 臂 | itl_p50（reload 后第 3 轮起） | tok/s |
|---|---:|---:|
| torch 参考（#73 前） | 84.12ms | 82.98 |
| 尾写融合（#73） | 82.64ms | 81.87 |
| 尾写融合 + 池链摘掉（#76） | **82.52ms** | **82.64** |

**判决：整条 pool 摘掉只值 0.12ms（≤0.2%）。**

**累计标定（本轮最有用的结论）**：两条独立消融给出同一换算比例——
profiled 9.5ms 叶子链 → wall 1.0ms；profiled ≈3ms 叶子链 → wall 0.12ms，
即 **C2 叶子链的 wall 转化率约 4%–10%，且随规模递减**。据此 C2 账面上剩下的
25.6ms（metadata prep 的 Sort/Cumsum/MaskedFill、`cache_block_table`、`input_pack_ngram`）
**wall 上界 ≤2–3ms，不足 4%**，撑不起 parity 所需的约 44ms。
C2 路线（vLLM 形态整体移植、metadata 跨层复用、rope 融合）**判定关闭**，
不再按 profiled 账本投入；#75 降级为“可选清理项”。

**附带发现**：`bench_v41_steady.py` 的 `correctness_post` 在“pool 全零、输出必然错误”的
消融臂上仍报 `ok=true`——该字段对内容不敏感，**不能当正确性门禁**；正确性仍只能以
`check_v41_generation.py` 严格采集为准（该门禁双侧仍未通过）。

### 3.5 wall 级分段预算的尝试与结论（2026-11-20 夜，含一次现场事故）

**L1 热重载本身会让服务变慢（新事实，影响所有历史对比的口径）**：同一台机器、同一 bench，

| 服务状态 | `output_tok_per_s`（第 3 轮起） |
|---|---:|
| 全新容器（`nerdctl rm -f` + 重建，直接起服务） | **85.86 / 85.66** |
| 该容器跑过 1 次 `reload-forward` 之后 | 82.98 / 83.09 |
| 再跑若干次 reload 之后 | 82.67 |

即 **每次热重载回路会把吞吐永久性压低约 3.4%（85.7 → 82.7）**，重启容器才恢复。
历史 A/B（#71、#73、#76）都在 82.6–83.1 的退化态上测，**相对结论有效，绝对值偏低**；
**最终验收必须在新容器上做，且 A/B 两臂必须在同一会话内**。

**L2 层内分段计时器（`LayerKindTimingRecorder`）不能用于 decode 稳态**，三点限制全部实测：
1. 它的采样由 env `TOKENSPEED_LOG_LAYER_KIND_TIMING` + `step<4 或 step%100==0` 双门控，
   且模块 `tokenspeed.runtime.execution.layer_kind_timing` **不在 reload 白名单**（reload 明确返回
   “outside the forward code, restart to apply”），只能重启换 env。
2. decode 是 graph replay：capture 期插 event 会让 recapture 死锁，replay 期 python 不执行，
   因此**结构上取不到 decode 稳态的 per-scope wall 归属**。
3. **NPU 上 `torch.cuda.is_current_stream_capturing()` 返回 False**（repo 自己的
   `device_stream.is_current_stream_capturing` 才处理 NPU）。用 torch 版本做 capture 保护，
   探针会在 capture 期间往捕获流里记 event → 本次 recapture 卡死 600s、`/health` 仍 200
   但任一推理请求超时，**服务实际不可用，只能 `nerdctl rm -f` 重建容器**（重建到能推理约 4 min，
   权重走 NFS 热缓存）。这条是硬教训：**NPU 上任何 capture 期探针必须用 repo 的
   `is_current_stream_capturing`，且改完先在单卡小场景验证，不要直接上现役双节点**。

**L3 能拿到的只有 capture/warmup 的 eager 前向**（`forward_ms` 652–1100ms，首次 touch 含
tiling/alloc 开销，不是 graph 稳态），仅可读**相对比例**。bs=1、forward 652.56ms 的一份样本：

| 段 | ms | 占 forward |
|---|---:|---:|
| `layer`（整层合计） | 641.685 | 98.3% |
| `attention` | 304.715 | **46.7%** |
| `ffn` | 237.622 | **36.4%** |
| `engram` + `engram_stage` | 4.5 | 0.7% |
| `hc_post` | 0.495 | 0.08% |

attention 内部（相对 forward）：`attention_core` 11.1%、`attention_sparse_mla` 5.5%、
`attention_output_projection` 6.3%、`attention_select_prepare` 5.0%、`attention_global_write` 4.1%、
`attention_output_reduce` 3.8%、`attention_swa_prepare` 3.6%、`attention_swa_scatter` 2.7%、
`attention_q_projection` 1.8%、`attention_qkv` 1.6%、`attention_q_norm` 1.2%、`attention_indexer_projection` 1.2%。
ffn 内部：`moe_routed` 19.5%、`moe_select` 5.3%、`wide_ep_gather` 4.6%、`moe_shared` 3.1%、`wide_ep_prepare` 1.0%。

**探针自身开销**：挂上该探针后同一 bench 掉到 78.4/78.7（−8%），说明 event 采样对本步有实质扰动。

**L4 结论（已被 §3.6/§3.7 推翻，仅保留其分段事实）**：attention ≈ 47% 与 ffn ≈ 37%
量级相当，**不存在单一主导块**——这与 op-diff“逐 op 前 30 项 gap 才凑 92%、没有一键融合点”
的判断一致。此处原写“继续按块做融合不是有效路径”，**该推论建立在被 §3.6 证伪的
profiled 账本等价换算之上**：真实 wall 缺口是 52ms/step（0.41×），且 §3.7 证明缺口落在
主 stream 的 8678 个向量核上。因此**有效路径恰恰是“按 vLLM 的融合粒度把向量核并起来”**，
见 §3.8。

### 3.6 vLLM wall 吞吐实测（#78）：真实 parity 倍数是 0.41×

口径与 TS 完全同一 bench：`--concurrency 8 --requests 16 --max-tokens 128 --protocol stream
--warmup-requests 1`，同一台双节点机器，两引擎各自独立起服务、不挂任何 profiler。

| 引擎 / 服务形态 | `output_tok_per_s`（中位） | `itl_p50` | `tpot_p50` | 备注 |
|---|---:|---:|---:|---|
| TS 全新容器 | **85.66–85.86** | 83–84 ms | — | §3.5 L1 的干净态 |
| TS 热重载退化态 | 82.6–83.1 | 83–84 ms | — | 历史 A/B 都在这个态上测 |
| vLLM `--enforce-eager` | 20.63 | 385 ms | 387 ms | **不能当基准**，见下 |
| vLLM 默认（ACL graph） | **203.57**（216.8 / 203.6 / 冷启 91.1） | **30.6–31.3 ms** | 31.2 ms | 生产态 |

**判决：TS / vLLM = 83 / 30.6 ≈ 0.41×（wall 每步缺口约 52ms）。** 这与 §2 用设备账本算出的
44–48.7ms/step 缺口一致——**账本没有错，错的是此前用 §3.3/§3.4 的两条叶子链收益反推
“融合方向不值钱”的推论**。

**必须记住的一条口径陷阱**：vLLM 那个“同口径剖面”是在 `--enforce-eager` 下起的
（`switch_to_vllm.py` 的 `render()` 写死 `--enforce-eager`，为的是让 trace 可读）。
eager 态 vLLM 每步要付约 345ms 的 host/dispatch 开销（ITL 385ms vs 设备账本 37.99ms），
把它当对照会让结论完全反转（会误判成“TS 快 4 倍”）。**任何和 vLLM 的 wall 对比都必须
先确认对方没有 eager、没有挂 msprof**（`--task-time=l0` 下 `op_summary` 单 task 放大 11×，
profiled 吞吐只有 12.79 tok/s）。

**现场操作注意**：`switch_to_vllm.py` 的 `launch()` 只停 TS 容器、不清理已在跑的 vLLM 容器，
第二次起会因 8000 端口被占而让 rank0 `Exited(1)`、rank1 单独存活（本次踩到一次）。
新脚本 `vllm_wall_ab.py {launch|bench|restore}` 里 `wall_entry()` 去掉了 msprof 包裹、
`WALL_MODE=graph` 去掉 `--enforce-eager`，`restore` 用全新容器把 TS 场次拉回来。
注意 TS 的 `/health` 是网关级健康，**不代表 worker 就绪**（权重加载 + capture 期间返回 200
但推理 503），就绪要用一次真实 completion 探。

### 3.7 核间拆分：缺口落在主 stream 的向量核，不在有大量空隙的 AiCpu 链

同一批 profile 里按 `Accelerator Core` 与 `Stream ID` 重新切（`core_split.py` /
`stream_gap.py` / `name_census.py`），TS 稳态步（`profile-tail-fused`，9802–9803 launches）：

| stream | task 数 | busy | occupied | idle | avg gap | 说明 |
|---|---:|---:|---:|---:|---:|---|
| 84（主体） | 9457 | **55.82 ms** | 64.20 ms | 8.38 ms | **0.88 µs** | 8360 个 gap < 1µs，紧贴无空隙 |
| 82（AiCpu） | 80 | 7.92 ms | 59.16 ms | **51.25 ms** | 649 µs | Sort/Cumsum/MaskedFill 全在这里 |
| N/A（HCCL） | 82 | 5.93 ms | 63.94 ms | 58.01 ms | 716 µs | 集合通信 |
| 41 | 183 | 0.75 ms | 78.95 ms | 78.20 ms | 430 µs | 偶发小流 |

**这就解释了 §3.3/§3.4 两个否定结论的适用范围**：被砍掉的 1156 个 launch 和整条 pool 链
都落在 stream 82 上，而那个 stream 自身有空隙 51ms，**删它不会缩短 span**。
所以“叶子链收益 1% / 4%”只对 **AiCpu 选择链**成立，**不能外推到主 stream 上的向量链**。

每步按核类型的 busy 对比（vLLM 无 `Step Id`，按 9144 task ÷ 2286 task/步 ≈ 4 步摊平）：

| 核类型 | TS / 步 | vLLM / 步 | 差额 |
|---|---:|---:|---:|
| AI_VECTOR_CORE | 26.77 ms / **8678** task | 6.2 ms / 1306 task | **+20.6 ms** |
| AI_CPU | 17.00 ms / 246 | 7.4 ms / 340÷4 | +9.6 ms |
| MIX_AIC | 9.11 ms / 368 | 13.2 ms / 376 | −4.1 ms |
| MIX_AIV | 8.24 ms / 271 | 4.3 ms / 348÷4 | +3.9 ms |
| COMMUNICATION | 6.41 ms / 82 | 2.0 ms / 248 | +4.4 ms |
| AI_CORE | 3.68 ms / 157 | 4.7 ms / 184 | −1.0 ms |
| 合计 | 71.0 ms | 37.8 ms | +33.2 ms |

TS 的向量核平均 **3.15µs/task**、vLLM **4.7µs/task**：TS 在同样一段向量时间里塞进了 6.6 倍
的核。按名字普查（`name_census.py`），**vLLM 用了而 TS 完全没用的一批库内融合/自定义算子**：

| vLLM 算子 | 每步次数 | TS 的等价实现 |
|---|---:|---|
| `InplacePartialRotaryMul` | 136 | Polar→Sin→Cos→Complex→Mul 共 680 |
| `HcPre`（MIX_AIC，40.8µs/次） | 80 | `_mhc_collapse_pre_hc4_kernel` + 周边 Mul/Add/Cast |
| `HcPost`（向量，9.8µs/次） | 80 | `_mhc_combine_post_hc4_kernel` + 周边 Mul/Add |
| `GroupedMatmulSwigluQuantWeightNZ` | 40 | `GroupedMatmulWeightNz` + SwiGLU/Clamp/Sigmoid/DynamicQuant |
| `DequantSwigluQuant` | 40 | 同上 |
| `RmsNormCast` | 40 | `RmsNorm` 246 次（6/层）+ 独立 Cast |
| `MoeGatingTopKHash` | 40 | `TopkV2` + `Sigmoid` + `BitwiseAnd` + `FloorMod` 一串 |
| `aclnnScatterNdUpdateSk` | 52 | `Index`/`ScatterElements`/`MaskedFill` 组合 |
| `aclnnForeachAddListV2` | 40 | 逐项 `Add` |
| `aclnnTransposeBatchMatMul` | 40（2.05ms/步） | `BatchMatMul` 56 次 |

TS 侧超量最狠的几项（每步）：`Cast` **978**（vLLM 95）、`Mul` **769**（12）、`Add` **455**（2）、
`BitwiseAnd` 252、`Cat` 222、`FloorMod`+`BroadcastTo` 348、`ClampMin/Clamp` 327、
`Muls` 263、`DivMods` 244、`Sigmoid` 160、`Ge/Lt` 329、`Zero/Fill` 363。

**形状普查给出的关键事实**：这些超量核几乎全是 **1 元素或 1 token 张量**
（`"1"`、`"1,4"`、`"1,6"`、`"1,32"`、`"1,64"`、`"1,8,64"`），单次却要 2.5–3µs：
即 **TS 把标量/逐 token 的索引与缩放数学做成了设备核**（`Cast` 978 次里 188 次在 cast 一个
`int64` 标量、139 次 `ClampMin` 在夹一个标量、102 次 `LogicalAnd` 在算两个布尔标量）。
这是 graph replay 期需要数据相关整数、python 不执行的直接后果，但它被摊成了
**每 token、每层**的核，而不是 vLLM 的**每步一次向量化 metadata 核**
（`_prepare_indexer_indices_kernel` 8 次、`_pool_kernel` 3 次、`_cache_update_kernel` 3 次）。


### 3.8 接入同一份 CANN 融合算子库：rope 替换实测（2026-11-20）

§3.7 的表里，vLLM 每步都在用而 TS 一次都没用的那批算子，**全部来自同一个库**：
`/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/cann_ops_transformer`
（`import cann_ops_transformer` 才会把算子注册进 dispatcher；注册后
`torch.ops.cann_ops_transformer.*` 可枚举出 **109 条带完整参数名的 schema**，
清单见 `outputs/v41-debug/cann_ops.txt`，源码树见 `outputs/v41-debug/vendor_ops/`）。
这是**直接接入 vLLM 在用的同一份算子**，不是“看 vLLM 怎么写、自己再实现一遍”。

**首个替换：rope → `aclnnInplacePartialRotaryMul`**

- 合约（读 C++ 源码 + 实测）：`x` 必须 4D、`rotary_mode` 只支持 `"interleave"`、
  cos/sin 宽度必须等于旋转维（64）而非其一半；cos/sin 用 `repeat_interleave(2,-1)`
  交错布局时与 TS 原复数路径**逐位相等**，用 `repeat(1,2)`（tile）布局则错（max_abs 6.36）。
- TS 侧此前一个融合核都没用，原因很具体：`DeepseekV41RotaryEmbedding` 的 NPU 分支
  走 `if not x.is_cuda:` 的**纯 torch 复数路径**（`polar` + `view_as_complex` 复数乘 + `cat`），
  即每步 272 个 `Polar_Mul` + 408 个 `Sin/Cos/Complex` + 80 个 `Cat`。
- 落地：新增 `partial_rotary_mul_inplace`（`tokenspeed-kernel-npu/.../ops/rotary_embedding.py`），
  模型侧 `_apply_paired_rope` 走该算子；cos/sin 表按**服务上下文长度**（`max_model_len`）
  建而不是 `max_positions`（后者 1M 行 × 3 张表 ≈ 1.28GB，直接触发 ACL 失败）。
- 等价：模型真实 call site 形状 × 正/反向**全部 `max_abs=0.000e+00`、bitwise True**
  （`(1,8,512)`/`(8,8,512)`/`(64,8,512)`/`(8,1,512)`/`(8,4,128)`/`(1,4,128)`），
  回归为 `tokenspeed-kernel-npu/test/test_rotary_embedding_fused.py`（14 项全绿）。
- **wall 实测（同 bench 同场，观察顺序取后 3 轮中位）**：

| 臂 | `output_tok_per_s` | `itl_p50` | `tpot` |
|---|---:|---:|---:|
| 基线（本场次重启前） | 85.81 | 83.16 ms | 83.48 ms |
| rope 融合 | **88.22** | **80.35 ms** | 80.76 ms |

  **净收益 +2.8% 吞吐 / −2.8ms 每步**，且这是纯 rip-up（无新增 host 下发）。
  对照 52ms 的整步缺口，rope 一条链只值 ~5%，但它**证明“接库”这条路是通的**：
  一条链一次替换就能拿到可测量的 wall 收益，与 §3.4 那条 AiCpu 叶子链的 0.12ms 完全不同量级。

**热重载在本场次已不可用（重要现场结论）**：`ts reload-forward` 在本场次稳定报
`ACL stream synchronize failed (507035)` + `vector core exception`，且 debug 探针证明
**warm 期根本没进 rope 路径**——这是既有 reload 机制与本场次镜像的问题，不是本次改动引入。
因此后段一律按“改代码 → `restore` 起全新容器（约 35–45min 到就绪）→ 同 bench 5 轮”
推进；也顺带避免了热重载那 3.4% 的永久掉速。

**第二个替换：mHC 混合系数 → `aclnnMhcPreSinkhorn`（实测负收益，未接线）**

- 合约：`mhc_pre_sinkhorn(x[1,T,4,H], phi[24,4H], alpha[3], bias[24], hcMult=4, numIters,
  hcEps, normEps, outFlag=True)`。**3D/TND 形态在 910B3 上直接报
  `EZ1001 TND format ... only supported on Ascend950/960DT`**，必须用 4D `[B,S,HC,H]`；
  4D 下 pre/post/comb 与模型公式等价，`max_abs ≤ 1.3e-4`（纯 FP32 求和顺序差异），
  comb 的展平顺序恰好是 as-is 行主序；graph capture 可用，replay 逐位一致。
- 但**它同时算了三样模型用不上的东西**：用当前 pre 做的 collapse（`hin`）、
  以及 20 轮 Sinkhorn 的逐轮轨迹（`sumOut`/`normOut`）。模型用的是**上一层**的
  pre（delayed-pre），所以 `hin` 必须丢弃。
- **wall 实测（同 bench，后 3 轮中位）**：

| 臂 | `output_tok_per_s` | `itl_p50` |
|---|---:|---:|
| 基线 | 85.81 | 83.16 ms |
| rope 融合 | 88.22 | 80.35 ms |
| rope + mHC 融合 | 87.56 | **81.98 ms** |

  **相对 rope 臂 ITL 多 1.6 ms/step、吞吐持平**，5 轮里每一轮都更差（81.4–83.0
  vs 79.7–81.6）。结论：**这条链的分解形态本来就能被主 stream 重叠掉，融合成单核
  反而把可重叠的向量工作串到一个 MIX_AIC 核里**。模型侧接线已撤回，vendor 封装与
  8 项单测保留（`tokenspeed-kernel-npu/.../ops/mhc.py`），作为下一步整块移植的基础。

**这轮最重要的账本修正：mHC 与 MoE 双侧其实已接近同量级**。按同一账本逐项对齐：
TS 的 mHC（mixes+collapse+post）约 3.7 ms/step，vLLM 的 `HcPre`(2.66)+`HcPost`(0.78)
约 3.4 ms/step；TS 的 MoE 通信 15.6 ms/step 占其 70.8 ms 的 22%，vLLM 8.3 ms/step
也占其 37.8 ms 的 22%。**两块的占比几乎一样，差距不在“vLLM 把它们融合了”，而在
TS 把 33 ms 摊在约 6800 个 3 µs 的小向量核上**（TS 8678 个向量 task / 26.77 ms
对 vLLM 1306 / 6.2 ms，两者单核耗时 3.15 µs vs 4.7 µs）。

`Cast` 978/步的构成也印证这点：`(1,20480)` 82 次是 HC 流 FP32 往返、`(96,4608)`
40×2 次是专家 GMM 输出反量化、`(1,8,64)` 与 `(1,64)` 是注意力量化往返、
其余 600 余次是逐层 1 元素标量与 `(1,4)` 系数级转换。**因此后续方向应是
“把每层几十个 1 元素核并成 1 个”，而不是“把大块再融合一次”**。

**还剩两个“整块”候选（未评估，需要时再开）**：
`mega_mhc`（`x/residual/post_mix/fn/mix_scales/mix_bases` + 3 个可选 norm 权重 → 一次
给出 residual/输入/post/comb，源码标 `Ascend 950`，910B 可用性未验）与
`npu_mega_moe`（dispatch + 分组 GEMM + SwiGLU + combine 一次性，要求按专家拆开的
`weight1/weight2` 列表与 `ccl_buffer_size`，属 weight layout 级改造）。

## 4. 下一步执行顺序

1. **A（已完成）**：归属实证 + 融合 rstd 落地 + 同场两臂 profile 验收，净省 **8.86 ms/step** 设备时间（§3.1）。
2. **vLLM 同口径对照（已完成，§3.2 + §3.6）**：wall 倍数为 **0.41×**，缺口 52ms/step，且不再用 profiled 账本换算。
3. **C2 的适用范围已修正（§3.3 + §3.4 + §3.7）**：尾写链 / 整条 pool 链落在 AiCpu stream（自身空隙 51ms），
   wall 只降 1% / 0.12ms，**AiCpu 选择链仍关闭**；但主 stream 上的向量链不再受此结论约束。
4. **B 已证伪（§3.2 修订）**：双 rank 同轮采集证明步首长 allreduce 只是采集不对称，真实差约 0.8ms。
5. **主线改为“接入同一份 CANN 融合算子库”（§3.8）**：vLLM 的粒度优势来自
   `cann_ops_transformer` 的 109 个融合算子，TS 一个都没用。已验两条：
   rope 替换 **+2.8% 吞吐 / −2.8 ms 每步**（唯一确认正向）；mHC 系数替换
   **ITL +1.6 ms**（已撤）。**下一个靶子是“每层几十个 1 元素/1 token 小核”**，
   而不是再把大块融合一次。
6. **止损门（按 wall）**：累计关闭 ≥40ms/step 且 wall 开销 ≤4ms/step 才判定“在 parity 轨道上”；
   未达标则以 0.6–0.7× 作为务实交付并记录差距构成。

## 5. 仍未闭合

- step 0 异常（131.9ms / comm 52.7ms，单条 `hcom_allReduce__503_0_1` 49.06ms）尚未定性；只影响 TTFT，不影响 TPOT，但交付报告需说明。
- vLLM 步轴由 dispatch 计数重建（其 `kernel_details.csv` 无 `Step Id`）；2026-11-20 的新采集已补到 45 步，但 `--task-time=l0` 时长放大 ~11×，只能取次数。
- 步首 allreduce 长调用**已证伪**（§3.2 修订，双 rank 同轮）。
- 保护区 `matmul_grouped_quant` 的 −3.37 含融合口径偏置（vLLM 该族含 SwiGLU+requant），族名对族名非严格同口径。
- `[4,20480]` 那处 torch 分解 rstd 的归属**已实证**为 `v41_hc_mixes`（§3.1）；原估计的 2.24ms/step 被同场实测推翻为 11.67ms/step，说明旧账本按 `Name` 过滤时漏计了同名 kernel 的多设备实例。
- `unclassified`（TS 0.025 / vLLM 0.287）与 `hidden_activation` 未二次拆分。
- `compressor_pool_tail` 的 767 ops/源层尚未做“单链 PoC”拆分（哪些 ops 必须保留、哪些能进融合 kernel）。
- **profiled 设备账本的计量开销未标定**：同算子同调用数两份采集差 1.29×，说明 ~2µs/task 的
  采集开销会让“省 launch”类收益虚高；§3.3 已按 wall 复核出一个反例，其余链的账面值同样需要 wall 复核。
- 单步 19–20ms 的 `Wait Time` 尚未归因：目前可见包含采集期的 rank 到达偏斜（3ms 级 Clamp/allreduce
  单点），采集期外的真实构成（集合通信到达 vs host 下发间隙）需一次不带 profiler 的步内计时。
- 严格正确性门禁双侧仍未全通过，最终交付前必须关闭。
