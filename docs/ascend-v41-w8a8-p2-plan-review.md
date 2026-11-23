# P2 执行计划审查：完备性与有效性（动工前）

审查对象：R1 P1 账本选出的三个候选——① SparseFlashMlaMetadata 逐层重算；② elementwise 链（aclnnMul 769 次/step 为代表）合并；③ MoE dispatch/combine 参数与布局对齐。
审查基线：Phase B 同日三轮（TS 中位 68.45 tok/s / TPOT 96.46ms，vLLM 中位 199.48 tok/s / TPOT 31.74ms），比值 0.343，目标 1.03×（205.47 tok/s，TPOT 30.82ms），剩余 **65.64ms/step wall**；设备侧账本差额 **53.48ms/step**（TS 91.25 vs vLLM 37.78）。

## 1. 总体判断

当前 P2 候选顺序（metadata → elementwise → MoE）方向正确，但**计划不完备**：三个候选里只有 metadata 具备清晰的源码落点，elementwise 缺调用栈归因，MoE 残余差额的性质尚未定性；且全部收益上界加总远不足以关闭 wall 差距。动工前必须补一个「基线刷新 + 合约探针 + 栈归因」的前置阶段，否则会在不可证语义的链路上提前投入。

### 1.1 账本口径提醒（避免高估收益）

- 账本是**设备 kernel 时间**，验收口径是 **wall TPOT**。53.48ms 设备差额与 65.64ms wall 差额之间约 12ms 是 host 调度 / 通信等待 / 流依赖空隙，P2 的算子级改动不覆盖这一段。
- 族分类是启发式归组，存在交叉（Arange/Cat 既可能进 elementwise 也可能进 leaf；DynamicQuant 挂在 MoE 链上）。账本用于排序，不用于精确分配收益。
- Phase B 是三轮；最终验收必须同日双方各 ≥5 轮，冷启动轮不丢弃。

## 2. 候选逐项审查

### 候选 ① SparseFlashMlaMetadata（账本 +2.15ms/step，TS 40 次 vs vLLM 3 次）

**源码落点（已核实）**：`tokenspeed-kernel/.../dsv41/ascend.py` 内两个调用点——`_launch_pa_bbnd_decode`（L312）与 `ascend_paged_attention_from_bf16`（L445），都在每层 attention leaf 内调用 `npu_sparse_flash_mla_metadata`；底层是 `torch.ops.cann_ops_transformer.sparse_flash_mla_metadata`（`tokenspeed-kernel-npu/.../ops/dsv41.py:48`）。

**输入中的运行期量**：`cu_seqlens_q`、`seqused_ori_kv`、`seqused_cmp_kv`、`cmp_residual_kv`、`block_rows`（逐层压缩块行数）、`cmp_topk`、`cmp_ratio`（按层取 0/1/2）、`max_seqlen_*`。

**尚未闭合的可行性门（必须先做，不改动服务）**：

1. 合约探针：同静态头参、只改 seqused/block_rows/topk，两次调用 metadata，diff 2048-int32 输出向量。
   - 若输出**不随**这些运行期量变化 → metadata 只编码 batch/head/几何界，可提到层循环外复用；
   - 若输出**嵌入** seqused/计数/topk → 不能外提，关闭该候选。
2. 确认线上 decode 走的是两个调用点中的哪一个（paged 路径还是 selected 路径），避免改到未激活分支。
3. 对照 vLLM 侧：3 次/step 是「一批一次复用」还是「metadata 只吃静态参、seqused 传给 flash_mla 本体」。这决定对齐的是调用位置还是参数拆分。
4. graph capture 约束：外提后 metadata 张量需跨层存活，确认 capture/replay 不被静态形状假设破坏。

**有效性**：上界 2.15ms 设备/step，wall 回收通常更小；改动面小、语义风险低，适合作为 P2 第一个实施对象。**状态：待合约探针定性。**

### 候选 ② elementwise 链（账本 +18.55ms/step，最大族）

**账本内 Top 项**：`aclnnMul` 769 次/3.53ms、`Cast(InplaceCopy)` 978 次/2.60ms、`aclnnAdd` 464 次/1.08ms、`SWhere` 287 次/1.02ms、`Cat` 228 次/1.00ms、`Arange` 173 次/1.19ms、`Pow`/`Mean` 各 83 次/约 1.06ms、`DynamicQuant` 208 次/0.76ms。

**计划缺口**：

- 769 次 Mul 的**调用点尚未归属到模型代码**。`kernel_details.csv` 不带 Python 栈，目前只能看到 kernel 名。动工前必须在远端跑一次带 `with_stack` 的 eager/profile，把 Mul/Add/Where/Cast/Arange/Cat 归属到具体链路（indexer topk、compressor pool/tail、cache codec、还是 MoE dequant 链）。
- 该族是异构操作集合，不是一个模块；不能按「融合 elementwise」整体立项。归因后应按 ms/step 取前 2–3 条链分别评估，每条链独立过精度门。
- 相邻的 index/sort leaf 族（+11.42ms：Index 149、Cumsum 41、Sort 15、MaskedFill 36）与 elementwise 同源的概率高，归因时应一并画出归属表，避免两条候选重复算账。

**有效性**：账面最大，但风险最高、最分散。上界不能按 18.55ms 全额预估；归因前不承诺任何收益。**状态：先归因，后选链。**

### 候选 ③ MoE dispatch/combine（账本 +5.41ms/step）

**源码落点（已核实）**：`tokenspeed-kernel-npu/.../ops/moe.py`，线上 W8A8 走 INT8 分布式路径（L953 dispatch / L977 combine）：`quant_mode=2`、`comm_alg=""`、combine `comm_quant_mode=0`；BF16 路径 `comm_alg="fullmesh"`。`global_bs` 由 `_ascend_mc2_global_bs` 计算（L640）。

**计划缺口**：

- 残余差额按调用次数看：两侧都是 40 次/step；单次 dispatch 79→59us、combine 118→47us。问题在单次耗时（参数 / 布局 / 计数长度 / mask），不在粒度。
- 历史上 #33、#51 已做过一轮 dispatch/combine 入参与通信算法对齐；需先调出当时结论，避免重复已关闭的实验（省略 expert_scales、删 TP 参数块等已否决项不重复）。
- vLLM 侧实参只能从远端 `/vllm-workspace/vllm-ascend` 当前镜像源码核；旧 v030 快照只是蓝图，不能代替版本合约。
- 这是 MC² 多 rank 算子，采集只能用 `msprof`，禁止 `msprof op`；隔离通信/计算需要 TilingData，缺数据时不臆断 bound。

**有效性**：上界 5.41ms 设备；Phase C 已证明 MoE 原生 GMM+SwiGLU+requant 融合在 bitwise 门禁下不等价而关闭，本候选只做参数/布局对齐，不重开原生融合。**状态：先做双侧参数 diff，再决定是否单变量 A/B。**

## 3. 当前计划遗漏、应补入 P2 的项

| # | 遗漏项 | 为什么必须补 | 归属 |
|---|---|---|---|
| 1 | 同日对称基线刷新（双方各 ≥3 轮 + 同口径 decode 账本） | Phase B 是历史三轮；镜像/源码可能已漂移，A/B 必须以当日基线为准 | P2 前置 |
| 2 | metadata 合约探针（静态 vs 动态输出） | 决定候选①可外提还是直接关闭 | 候选①门禁 |
| 3 | 带栈归因 profile（elementwise + leaf 族） | 没有调用点归属，融合立项无依据 | 候选②门禁 |
| 4 | vLLM 侧 dispatch/combine 实参 diff | 区分参数问题还是布局/计数问题；避免重复已关闭实验 | 候选③门禁 |
| 5 | SparseFlashMla 本体差额 +2.35ms/step（两侧都 40 次，TS 3.76 vs vLLM 1.41） | 现有三候选只覆盖 metadata，没覆盖 attention kernel 本体 | 归因后补入排序 |
| 6 | plain matmul +1.60ms/step | 账本第四正向族，当前未列候选 | 归因后评估 |
| 7 | 保护已更优的两族 | mHC −1.50ms、grouped/quant matmul −3.28ms、rope −0.59ms；任何对齐改动不得回退这三族 | 贯穿验收 |
| 8 | 线上身份核验 | 确认远端容器仍跑基线 commit `17ab80cf`、stage 名未变；manifest 已能记录 serving 身份 | P2 前置 |

## 4. 修订后的 P2 步骤（建议）

**阶段 0：前置核查（只读，不动生产源码）**

1. 远端确认服务状态、容器/stage、commit 身份；跑一次 serving-identity 采集并归档。
2. 同日对称复测 TS/vLLM 各 ≥3 轮，采同口径 pure-decode rank0 账本，刷新 wall TPOT 与设备账本；确认版本未漂移。
3. 调出 #33/#51/#49 的 MoE 对齐结论与关闭记录，列出已否决参数组合。

**阶段 1：候选门禁定性（隔离探针，不上服务）**

4. metadata 静态/动态输出探针；定性可外提 / 关闭。
5. 远端 `with_stack` profile，产出 elementwise + leaf 族的调用点归属表，按 ms/step 排序。
6. 双侧 MoE dispatch/combine 参数 diff（quant_mode、global_bs、mask、counts、comm_alg、expert_scales）。
7. 把 SparseFlashMla 本体与 plain matmul 补进排序表。

**阶段 2：单变量实施（每个候选一个回退点）**

8. 按「预期 wall 收益 ÷ 工程风险」选第一个模块；默认顺序：metadata 外提（若探针通过）→ 归因表上排名第一的 elementwise/leaf 链 → MoE 参数对齐。
9. 接入既有 registry/MoE 路径，不新增第二条执行路径；不改变 routing、topk、dispatch/combine、shared expert。
10. 精度门禁沿用既定口径：INT8 codes/scale/suffix `rtol=0, atol=0`；collapse/combine `1e-2`；Sinkhorn `1e-5/1e-6`。不自行放宽。
11. 热重载 → graph recapture 确认目标 kernel 出现 → pre/post correctness → ≥3 轮正式 A/B + 账本复核。

**阶段 3：保留/回退判定**

12. 保留门槛（wall TPOT，非设备和）：attention/metadata 类 ≥2ms/step；elementwise/leaf 链 ≥3ms/step；MoE ≥1.5ms/step。未达门槛记为次候选，不与未验证收益叠加。
13. 每完成一个模块重算预算；保护 mHC、grouped/quant matmul、rope 不回退。

## 5. 止损与有效性现实校验

- 三个候选设备上界合计约 11ms（2.15 + 3.53 Mul + 5.41 MoE）；即使 elementwise 族全额回收也只有 18.55 + 11.42 ≈ 30ms，且这是设备口径、不可能全额变成 wall 收益。相对 65.64ms/step 的 wall 缺口，P2 单项与合计都**不足以单独达到 Go**。
- 阶段 1 归因后，若 top3 链路在合理上界下拼不出 ≥15ms/step 的可信 wall 路径，按 Phase 4 双门禁（累计 ≥15ms/step 且剩余 ≥40ms/step 可解释）止损，不进入无边界手写 kernel。
- 已关闭路线不重开：MoE 原生融合（bitwise 不等价）、delayed-pre mHC（合约缺失，且 mHC 已是 TS 优势族）、`vllm_ascend_C` 复用（零算子注册）、从零手写 MC² / expert-scale Triton / 完整 compressor pool、换 vLLM 执行框架。

## 6. 待用户确认的决策点

1. 阶段 0 的同日复测需要占用双节点服务窗口（TS/vLLM 交替恢复），是否现在安排？
2. 候选②elementwise/leaf 是否接受「先归因、归因结果出来再选链」，而不是预设融合目标？
3. MoE 参数 diff 若显示残余差距是布局/计数而非参数，是否接受该候选降级为次候选？
