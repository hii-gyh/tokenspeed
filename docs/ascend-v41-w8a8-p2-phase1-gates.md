# P2 Phase 1 门禁定性结论：metadata 合约 / MoE 参数 diff / 排序补齐（2026-11-19）

本文闭合 P2 Phase 1 动工前的四个定性门禁任务（#65/#66/#67/#68）。#65 metadata 输出合约、#66 elementwise/leaf 带栈归因、#67 MoE 双侧参数 diff、#68 排序表补齐均已完成；生产基线未改动，无热重载、无 A/B。

## 1. 现场与口径

- 镜像 `quay.io/ascend/vllm-ascend:nightly-releases-v0.32.0rc`，CANN 9.2.1，torch 2.10.0+cpu / torch-npu 2.10.0.post7 / cann-ops-transformer 1.0.0。
- 探针在驻留的 vLLM 容器内以系统 Python `/usr/local/python3.12.16/bin/python3` 直连 vendor 封装执行（未覆盖镜像默认 PYTHONPATH）；仅调用 `cann_ops_transformer` vendor 算子，不触及 serving 图。
- 模型 `/mnt/weights/DeepSeek-V4.1-Flash-w8a8`；拓扑 DP2 / attn TP8 / dense TP8 / MoE TP1 / EP16，world_size 16，bs8 graph decode。
- 原始探针产物：`outputs/v41-debug/metadata-probe-contract.json`；探针脚本 `outputs/v41-debug/probe_metadata_contract.py`。

## 2. #65 metadata 静态/动态输出合约探针（已闭合）

### 2.1 源码定性（先于上机）

- TS 线上 decode 只走 `ascend_paged_attention_from_bf16`（runtime `deepseek_v41.py` L2441；kernel 封装 `ascend.py` L445）。`_launch_pa_bbnd_decode`（selection 路径，`ascend.py` L233）与 `ascend_selected_attention_from_flatkv_rows`（L157，全仓库无引用）不在线上 decode 链上。
- vendor 侧 `sparse_flash_mla_metadata` 输出固定 `torch.empty({2048}, kInt32)`，由闭源 `aclnnSparseFlashMlaMetadata` 设备侧写满（`csrc/attention/sparse_flash_mla.cpp` L25/L27/L58/L75）；Python/C++ 绑定层只做张量与标量透传，源码本身无法证明哪些槽位嵌入运行期动态量，故需上机对比探针。

### 2.2 上机对比探针结果

固定 heads_q=64 / heads_kv=1 / head_dim=512 / tokens=8，在 npu:0 上各调一次 metadata，两次调用 diff 2048-int32 向量：

| 对照 | 改动的输入 | 变化槽位数 | 结论 |
|---|---|---:|---|
| A2 vs A | 同输入重复一次（确定性） | 0 | 输出确定，无未初始化槽位 |
| B vs A | 仅改 `seqused_ori_kv` / `seqused_cmp_kv` / `cmp_residual_kv`（运行期逐请求 KV 长度） | **0** | **metadata 不嵌入 seqused/计数/residual 逐请求动态量**；这些张量由 SFA 本体直接消费 |
| E vs A | 仅改 `cu_seqlens_q`（逐请求边界） | 21 | per-request 边界槽位来自 cu_seqlens_q |
| F vs A | batch_size 8→4、cu 长度同步缩短 | 16 | batch 几何槽位随 batch 变 |
| C vs A | 静态标量：cmp_ratio 2→1、cmp_topk 512→256、max_seqlen_ori/cmp 1024→512 | 16 | 静态几何/拓扑槽位随标量变 |
| D vs A | `has_cmp_kv=False`，cmp 张量 None | 16 | cmp 使能/拓扑标志槽位随配置变 |

变化槽位集中在 4,10,13,19,22,28,31,37,40,46,49,55,58（per-request 段）与 63,64,67（全局标志/几何段）；完整逐槽值见 JSON。

### 2.3 合约结论

1. metadata = **cu_seqlens_q 逐请求边界 + 静态几何/拓扑标量**（batch、cmp_ratio、has_cmp、cmp_topk、max_seqlen_ori/cmp、mask 模式、窗口、layout）；**不承载 seqused_ori/cmp、topk_length 等逐请求 KV 长度**。
2. 稳态 graph decode 下 batch=8、`cu_seqlens_q=arange(8)`、拓扑与 mask 固定；metadata 是否可跨层复用，只取决于各层静态几何是否一致（cmp_ratio 逐层 0/1/2、ori/cmp 块行数、cmp_topk 宽度）。
3. 探针未覆盖：metadata 槽位与各标量的逐槽映射闭源；graph capture 下跨层复用同一持久 int32 buffer 的存活约束，留到 Phase 1 复用设计阶段在 TS 图内核实。
4. 账本背景：metadata TS 40 次/step（2.66ms/step）vs vLLM 3 次/step（0.51ms/step），差额 **+2.15ms/step**。若逐层静态几何一致，候选形态是「按几何分组缓存 metadata buffer」，不是把 seqused 重算移出 metadata。

## 3. #67 MoE dispatch/combine 双侧参数 diff（已闭合，候选③降级次候选）

### 3.1 已对齐项（源码核实）

| 维度 | TS | vLLM-Ascend | 对齐判定 |
|---|---|---|---|
| `mc2_comm_alg` | `""`（hierarchy 默认关） | `""`；仅 `enable_mc2_hierarchy_comm=True` 才置 hierarchy（`ascend_config.py` L639/L706），本启动命令未传 additional-config | 一致 |
| dispatch 量化 mode | `quant_mode=2`（legacy int 通信量化） | W8A8 `dispatch_with_quant=True`、非 mxfp → `quant_mode=2`（`moe_quant.py` L72/L88/L97；`token_dispatcher.py` L164–172） | 一致 |
| combine 量化 mode | `comm_quant_mode=0` | 非 mxfp、`comm_quant_mode=None` → `0`（L287–298） | 一致 |
| TP 分组 | tp_world_size=1 / tp_rank_id=0 | 同 | 一致 |
| assist/recv 计数配对 | 原样透传 | 原样透传 | 一致 |
| expert_scales（combine） | f32 透传 | f32 透传 | 一致 |

### 3.2 分歧项分类

| # | 参数 | TS | vLLM | 分类 |
|---|---|---|---|---|
| 1 | `x_active_mask` / `mc2_mask` | 不传 | uniform（`global_bs=0`）路径传 `mc2_mask`（`utils.py` L1332 起：非 hierarchy、非 megamoe、非 KV consumer → `should_skip_allreduce_across_dp_group=False`，本部署无 PD transfer） | counts/mask/几何布局类 |
| 2 | `global_bs` 口径 | 按 plan 容量算（`chunk_max_tokens*ep_size` 或 global tokens，`moe.py` L640–663） | `0` uniform 模式 | 计数/缓冲区几何类 |
| 3 | `expert_token_nums_type` | 1（COUNT），与本地 GMM `group_list_type=1` 自洽 | 0（CUMSUM），与自身 GMM 布局自洽（`moe_quant`/dispatcher L60–67；仅 w4a8 per-channel gmm swiglu 例外用 COUNT） | counts 布局类；各自内部自洽，非跨侧错误 |
| 4 | zero/copy expert num | 显式传 0 | 省略（默认等价） | 默认等价 |
| 5 | `expert_shard_type=0` | 省略走默认 | 显式传 0 | 默认等价 |
| 6 | combine `ori_x` | 传 chunk_x | 不传 | **#51 A/B 已否决**（`ori_x=None` 二轮热重载 + pure-decode profile 后仅 2.214ms 名义差，graph 账本不支持 MC2 kernel 改善，拒绝） |
| 7 | dispatch `expert_scales` | 始终传 | 仅 hierarchy 传；本部署非 hierarchy 不传 | 与 comm_alg 绑定，现状一致 |

### 3.3 结论与遗留

- 残余单次调用差距（dispatch 79→59us、combine 118→47us，族级 **+5.41ms/step**）落在 counts/mask/缓冲区几何类，不是通信算法或量化 mode 分歧；按用户已接受的决策③，**MoE 候选③降级为次候选**。
- 已否决、不得重复的实验：`ori_x=None`（#51）、INT8 `comm_alg="fullmesh"`（TPOT 仅 0.064ms/step 名义改善，远低于 1.5ms 门槛，拒绝）。完整证据见 `outputs/v41-debug/stage3-mc2-20261119.md`。
- 2026-11-21 更新：CUMSUM counts 已按完整消费者合约实施并通过 off/on/off wall 门禁，详见 `outputs/v41-debug/phase3-moe-verdict.md`；uniform `global_bs=0 + mc2_mask` 因 correctness 失败被否决。上文保留为实验前参数 diff 的历史记录。
- on-device 实参 capture（mask 张量、`global_bs` 数值、counts 布局）留到 Phase 1 设备 profile 阶段，不在门禁阶段改动源码。

## 4. #68/#69 族级账本完备化（已闭合，稳态口径）

### 4.1 口径修正（推翻旧表）

旧表（P1 子串归族 + 10 步全平均）有三处失真，本节全部替换：

| # | 旧口径 | 实际 | 影响 |
|---:|---|---|---|
| 1 | 子串匹配归族 | `SparseFlashMla` 会把 `SparseFlashMlaMetadata` 重复计入 attention；`hcom_*`、`RmsNorm`/reduce/softmax、`Polar`/`Complex` 等无 hint 的整组掉出表外 | 旧 9 族合计 76.49/40.38 与 total 91.25/37.78 差 17.36ms/step 无族覆盖 |
| 2 | 10 步全平均 | TS step 0 是异常步：total **131.9ms**、comm **52.7ms**（单条 `hcom_allReduce__503_0_1` 49.06ms）；step 1–9 为 84.4–89.4ms | step 0 摊出 **4.9ms/step** 假 comm 成本；comm 差额由 +11.43 修正为 **+6.96** |
| 3 | vLLM 侧无 `Step Id` | 按 `Start Time(us)` 排序 + 每累计 40 次非 `Mc2` `MoeDistributeDispatch` 切一步，得 4 个完整步（1926/2286/2286/2286 launches）+ 1 个残段 | vLLM 稳态 total ≈ **38.0ms**、comm 0.98ms |

修正后口径：TS 取 step 1–9（9 步），vLLM 取完整步 2–3；另出同窗对照（TS step 1–4 vs 同源 vLLM）复核，差额仅相差 1.09ms（上下文增长所致）。脚本 `outputs/v41-debug/ledger_steady.py`，产物 `ledger-steady.json`、`ledger-steady-w9.json`。

### 4.2 完备族表（互斥归族，每 kernel 只进一族；双侧 `reconciles=True`）

| 族 | TS ms/step | vLLM ms/step | 差额 |
|---|---:|---:|---:|
| elementwise | 22.439 | 1.800 | **+20.640** |
| leaf_index | 13.129 | 1.394 | **+11.735** |
| comm_allreduce | 7.936 | 0.977 | **+6.959** |
| moe_dispatch_combine | 16.230 | 10.957 | **+5.273** |
| norm_reduction | 4.315 | 0.999 | **+3.316** |
| sparse_mla_metadata | 2.649 | 0.525 | **+2.124** |
| matmul_plain | 6.271 | 4.196 | **+2.075** |
| rope | 1.611 | 0.587 | **+1.024** |
| input_pack | 0.619 | 0.000 | +0.619 |
| expert_activation | 0.735 | 0.168 | +0.567 |
| router_topk | 1.133 | 0.757 | +0.376 |
| sparse_attention | 1.098 | 0.897 | +0.201 |
| matmul_grouped_quant | 6.665 | 10.037 | −3.372（保护） |
| mhc | 1.877 | 3.357 | −1.480（保护） |
| vendor_generic | 0.000 | 0.977 | −0.977 |
| unclassified | 0.025 | 0.287 | −0.262 |
| sampling | 0.000 | 0.079 | −0.079 |
| **合计** | **86.732** | **37.994** | **+48.738** |

正向差额合计 54.909、保护项合计 −6.170，净 48.739 与 total 差额吻合。launches/step：TS **11198** / vLLM **2286**（TS 设备任务数是 vLLM 的 4.9 倍，平均单 kernel 7.7us vs 16.6us）。

### 4.3 三处结构性纠正

1. **rope 保护项被推翻**：旧表写“TS 0.00 vs vLLM 0.59 → −0.59 保护”。TS 实际用 `aclnnPolar`/`aclnnComplex`/`Cos`/`Sin` 实现 rope，真实成本 1.611ms/step，**TS 在 rope 上是劣势 +1.024**。
2. **`matmul_grouped_quant` 的 −3.37 含融合口径偏置**：vLLM 的 4.53ms 来自 `GroupedMatmulSwigluQuantWeightNZ`（GMM+SwiGLU+requant 三合一，40 calls/step），把专家激活与 requant 计入该族；TS 拆成 GMM + 独立 `ClippedSwiglu`/`Swish`/`Softplus`/`RealDiv`。族名对族名的差额不是同口径对照，这正是 R1“融合粒度不一致”的量化证据。
3. **`comm_allreduce` 并非“完全不可见”，但也非旧值**：见 §4.4。

### 4.4 层边界的实际构成（纠正：norm 已融合）

- TS 稳态每步 **41 行 `hcom_*`**，其中 82 次 launch/step ≈ 40 层 × 2；单次均值约 96us，而 vLLM 124 次/step、单次约 8us。
- **层边界 norm 已经是融合的**：`tokenspeed-kernel-npu/ops/layernorm.py:40` 在 `residual` 非空时直接调 `torch_npu.npu_add_rms_norm`，profile 中呈现为裸 `RmsNorm` kernel（`4,5120` 81 calls/step，合计 **0.329ms/step**，约 4us/次）。q/k norm 同样已融合（`4,512` 41 calls 0.194ms + `4,1280` 40 calls 0.206ms）。
- 因此每层边界是「1 次 blocking `all_reduce` + 1 个融合 norm」，**不是 5 个算子**。此前“裸 allreduce + 三算子 RMSNorm”的判断有误（`_allreduce_residual_rmsnorm` 在 NPU 走 `_torch_allreduce_residual_rmsnorm`，其中 `rmsnorm(..., residual=)` 已落到融合 op）。
- `norm_reduction` 族 4.315ms/step 的真实构成：融合 norm 约 0.75（boundary 0.33 + q/k 0.40），**大头是一处 torch 分解的 rstd**——形状 `4,20480`（= 4×5120，hc4），每层 2 次，走 `PowTensorScalar`+`ReduceMean`+`Rsqrt`（沿 dim=1 归约整行 20480）。归属**已实证**为 `v41_hc_mixes` 的 NPU 回落分支（见下条），原 2.24ms/step 的估计被同场实测推翻为 **11.67ms/step**（旧表漏计同名 kernel 的多设备实例）。
- 结论修正：`comm_allreduce` 与 `norm_reduction` **不是同一条链**，只是归因位置相邻。comm 7.936 独立成立。
- **该链已于 2026-11-19 融合并验收**：新增 `rms_rstd`（`npu_rms_norm` + 缓存 ones gamma），三算子链 11.668→0.184 ms/step（595→18 calls），`RmsNorm` 5.212→7.839（+2.63），**净 −8.86 ms/step**；步内设备总时长 82.2→77.1ms，launches 10649→10488。数值：bf16 逐位相同、fp32 相对差 1.2e-7。明细见 `ascend-v41-w8a8-p2-parity-verdict.md` §3.1。

## 5. #66 elementwise/leaf 带栈归因（已闭合）

### 5.1 采集口径

- 现场：TS stage `20261119T142112Z-14352`（双节点 running，graph decode，bs8）；`/start_profile` `with_stack=true`、`record_shapes=true`、`activities=[CPU,GPU]`、`profile_by_stage=true`、`num_steps=10`。
- 归因源：rank0 tp0/dp0（容器 pid 766）大报告 10 个 decode 步；dispatch 400 次 = 10 步 × 40 层，与 step_trace 10 步自洽。小报告仅 1 步，未用于归因。
- 本地产物：`outputs/v41-debug/p266-stack-profile/tp0-dp0-decode/`（kernel/operator/op_statistic/step_trace 四个 CSV）；归因脚本 `outputs/v41-debug/attr_p266.py`；结果 `p266-stack-profile/p266-attribution.{json,md}`。
- 设备时长取 `kernel_details.csv Duration(us)` 归一化到每步；链归属取 operator 栈首个 `/ts/python` 帧。host 侧无 aten 行的设备 kernel（Sort/TopK/ArgMax/Scatter…）按源码引用归入对应链，证据列标注 `source-ref`；栈与源码都无法闭合的留在 `unclassified`。

### 5.2 族合计（rank0 tp0 单卡，每步设备时间）

| 族 | ms/step | 对照 P1 账本（Phase B TS 绝对值） |
|---|---:|---:|
| elementwise | 28.01 | 25.01 |
| index/sort leaf | 12.00 | 14.49 |
| excluded（MatMul/通信/attention 本体/rope/mhc/quant/Sigmoid/Softmax） | 74.55 | — |

本轮绝对值与 Phase B 同量级；族排序方向一致。注意：本表是**带栈 profile 的 TS 单侧绝对值**，且为 10 步全平均（含 step 0 异常），数值仅用于链内排序，**不与 vLLM 做差额**。权威族级差额以 §4.2 稳态表为准。

### 5.3 链归因表（按设备 ms/step 排序）

形状拆分：首维 96 且次维 ≥256、或次维/最大维 ≥1024 的张量归入 `hidden_activation`（MoE/隐宽张量），其余按栈归属元数据链；同名算子跨链混合时按形状与多数栈帧拆分。

| 链 | ms/step | calls/step | 主要设备 kernel（ms/step） | 归属证据 |
|---|---:|---:|---|---|
| compressor_pool_tail | 13.041 | 3067 | Mul 2.08、MaskedFill 1.50、Sort 1.41、ScatterElements 0.90、GE 0.55、FloorMod 0.50、Muls 0.49、LogicalAnd 0.48、Slice-Mul 0.46、LT 0.45 | 栈：`deepseek_v41.py _prepare_compressor`；source-ref：`compressor_torch._winning_rows` argsort/cummin、tail scatter |
| decode_window_meta | 5.894 | 2445 | Cast(InplaceCopy) 1.45、Range 1.11、Add 1.07、ClipByValueV2 0.65+0.32、Adds 0.42、Fill 0.39、Slice 0.33、ZerosLike 0.32 | 栈：`_refresh_decode_window` / `refresh_decode_metadata` |
| hidden_activation | 5.722 | 884 | Cast `4,20480` 1.51、Mul `96,4608` 1.48、ConcatD `4,5120` 0.58、Clamp `96,2304` 0.48+0.34、GatherV3 `24,4608` 0.47、ZerosLike `4,5120` 0.17 | 形状判定：隐宽/MoE 张量；栈多为通用 launch 帧 |
| cache_block_table | 4.679 | 719 | Index 2.59、SelectV2 1.02、IndexCheck 0.60、Tile 0.28、Transpose 0.10 | 栈：`scheduler_utils.packed_block_tables_from_forward_op` ← `cache_metadata.from_forward_op` |
| input_pack_ngram | 3.188 | 483 | Cumsum 1.40、ConcatD 0.57、GatherV3 0.53、`_read_index_rows_kernel` 0.42、Slice 0.28、`_apply_stop_conditions_kernel` 0.21、SearchSorted 0.20 | 栈：`input_buffer.fill_ngram_inputs / load_round_inputs` |
| unclassified | 2.587 | 223 | Cast 1.15、Greater 0.46、BitwiseOr 0.25、LeftShift 0.22、ReduceAny 0.10、ReverseV2 0.08 | 栈缺失，待二次拆分 |
| norm_activation | 2.545 | 359 | ReduceMean 1.11、Pows 1.01、ReduceMax 0.16、ReduceSum 0.14、Rsqrt 0.10 | source-ref，norm/归约链 |
| moe_expert_activation | 1.225 | 281 | ClippedSwiglu 0.35、StridedSlice 0.32、Swish 0.25、Softplus 0.08、RealDiv 0.07、Relu 0.06 | source-ref，专家激活链 |
| indexer_topk | 1.086 | 258 | ArgMaxV2 0.51、TopKV2 0.28、GatherElements 0.18、Cast 0.06+0.05 | source-ref，注意力稀疏 indexer |
| runtime_state | 0.038 | 14 | IndexCheck 0.02、IndexPutV2 0.02 | 栈：`model_executor._update_runtime_state` |

### 5.4 门禁判定与选链前提

- 按门槛（elementwise/leaf 链 ≥3ms/step）越过线的链：**compressor_pool_tail 13.04、decode_window_meta 5.89、hidden_activation 5.72、cache_block_table 4.68、input_pack_ngram 3.19**；indexer_topk 1.09 未达 leaf ≥3ms/step 门槛，norm/moe 激活为独立小链，不单列候选。
- 止损校验：前五链 TS 绝对设备时间合计 32.5ms/step，高于 ≥15ms/step 的候选上界要求；但其中可转化为 wall TPOT 收益的部分必须以 vLLM 同链对照为准——当前没有 vLLM 带栈采集，**进入 Phase 1 实施前需先补 vLLM 侧同口径带栈 profile，确认这些链在 vLLM-Ascend 中是被融合/省略还是同样存在**，否则只能做 TS 侧融合，不能宣称对齐差额。
- 遗留：`unclassified` 2.59ms/step（含 8 次/步的独立 Cast 1.15）需在二次拆分时定位；`hidden_activation` 尚未区分 MoE 专家张量与注意力隐宽张量，选链前需按栈或形状再拆。栈内同名算子存在多链混合（如 `aclnnInplaceCopy` 同时落在 compressor/window/metadata），当前按形状 + 多数栈帧归属，单 kernel 级归属误差在链级表内可接受。
- 已闭合的历史同类优化（#24/#26/#28）已消除 compressor arena 整拷贝/整重建；本链残余是逐元素元数据数学、argsort 与 tail scatter，不是整 arena 搬运。

## 6. 复现

- 探针：`outputs/v41-debug/probe_metadata_contract.py`；结果 JSON 同目录 `metadata-probe-contract.json`。
- 族级账本（权威，稳态）：`outputs/v41-debug/ledger_steady.py` → `ledger-steady-w9.json`（TS step1–9 / vLLM 完整步）与 `ledger-steady.json`（同窗 step1–4）；互斥归族基础件 `ledger_semantic_full.py` / `ledger-semantic-full.json`（10 步全平均，仅历史对照）。
- 旧账本（有缺陷，勿引用数值）：`outputs/v41-debug/ledger-family-gap-phaseB.json`、`docs/ascend-v41-w8a8-kernel-library-identity.md` §3。
- parity 判决与候选收益上界：`docs/ascend-v41-w8a8-p2-parity-verdict.md`。
- Phase 0 基线：`docs/ascend-v41-w8a8-p2-phase0-baseline.md`、`outputs/v41-debug/phase0-p2-budget.json`。
- #66 归因：`outputs/v41-debug/attr_p266.py`、`outputs/v41-debug/p266-stack-profile/p266-attribution.json` / `.md`、CSV 源 `outputs/v41-debug/p266-stack-profile/tp0-dp0-decode/`；采集驱动 `outputs/v41-debug/profile_v41_p266_stack.py`，采集结果 `outputs/v41-debug/20261119T142112Z-14352-cluster2/p266-stack-profile.json`。
