# DeepSeek V4.1 Flash Ascend 性能差距分析与优化实施计划（待审批）

> 状态：**计划稿，审批前不修改任何仓库代码**。本轮只完成了只读审查与
> `outputs/v41-debug/` 下的离线复算（新增分析脚本与 JSON/MD 证据，未触碰
> 任何被 git 跟踪的源码）。
> 分支：`cursor/ascend-v41-w8a8-serving`，HEAD `17ab80cf` == origin；
> 工作区含 Phase 0–4 已验收的未提交部署基线（rope 融合 +2.8% wall、
> window-metadata 批量化、mHC 融合已撤回后的状态），本计划以该工作区
> 状态为基线，不重复已判决实验。

## 0. 目标与边界

- 目标：用可复现的 A/B 证据缩小 TS 相对 vLLM-Ascend Graph 约 48 ms/step
  的差距；**不预设一定能追平**。长期目标 0.97–1.03x 只作为结论参照。
- 准入硬门槛：候选须先有 **≥3 ms/step 的可信收益预测 + 区间并集支持**，
  才进入代码实现；correctness 失败立即撤回。
- 验收硬门槛：单候选启用、off→on→off 复测且 off 恢复、≥5 轮干净固定负载
  A/B、ITL p50 改善 > 0.6 ms 噪声地板，同时检查吞吐/TTFT/correctness。
- 本地无 910B3：CPU 测试与静态检查**不构成** NPU 正确性、Graph replay
  或性能证据；只有远端设备测试通过后才接受实现。

## 1. 冻结的证据基线（本轮已复核）

原始数据在本机 `outputs/v41-debug/`（交接包 CSV 即由此派生）：

| 项 | TS（Phase 5） | vLLM Graph（Phase 5） | 来源 |
|---|---:|---:|---|
| launches/step | 9,163.444 | 2,198.111 | `ledger-phase5-ts/`（16 device）、`ledger-phase5-vllm/` |
| device busy union | 68.571 ms（66.489–70.045） | 18.034 ms | 同上 |
| device idle union | 17.168 ms（15.721–18.926） | 0.753 ms | 同上 |
| profiler wall span | 85.733 ms | 32.046 ms | `20261119T142112Z-14352-cluster2/phase5-*-ledger-analysis.md` |
| 干净 bench ITL p50 | 79.237 ms（σ0.542，交接口径） | ~30–31.5 ms | `20261119T142112Z-14352-cluster2/bench-phase5-clean-baseline.json`（10 轮逐请求 itl_p50，中位≈79.2 ms）、`phase5-vllm-graph-bench.json` |

口径约束（沿用，不放松）：

1. vLLM l0 绝对耗时受 instrumentation 放大（历史标定 ~11×），**不能**与
   TS 设备时间直接相减；79.237 − 32.046 = 47.191 ms 只是指示性差值，
   不是干净 wall 的严格配对差。
2. 族级可移除时间是**并集上界**，不是可加总收益；候选收益一律按区间并集
   计算并显式扣除重叠。
3. 同拓扑（2×8、TP8/DP2/EP16）、同 Graph 模式、同负载
   （c8×r16×128、warmup 16×128、repeat 5、ignore_eos、唯一 prompt tag）；
   干净 bench 判定最终收益，profiler 只用于归因。
4. 历史教训直接约束本计划：AiCpu 链删除 device −2.14 ms 换来 wall
   +0.21 ms（p2-parity-verdict §3.3/3.4）→ **device 收益必须经 wall A/B
   转化确认**；hot-reload 使吞吐降 3.4%（§3.5 L1）→ 最终验收在新起服务上
   做，两臂同会话交替驻留；NPU capture 探测必须用仓库
   `is_current_stream_capturing`（§3.5 L2）。

## 2. 阶段一结果：热点收敛与收益上限（本轮本地复算已完成）

复算脚本 `outputs/v41-debug/plan_candidate_attribution.py`（stdlib，只读
CSV），输出 `plan-candidate-attribution.json/.md`。16 device 中位：

| 候选/族 | 区间并集 ms/step | 范围 | 说明 |
|---|---:|---|---|
| A：indexer 链核心（形状签名+窗口内 AiCpu 回落） | **7.571** | 7.509–7.814 | 239 kernels/step，8 次调用/step |
| A：indexer 地标窗口（上界） | **10.821** | 10.739–11.082 | 投影后→attention 前整窗 |
| B：三个最大 eager 边界 gap | ≤5.550 | 2.993+1.846+0.711 | 全部 Model ID=0xFFFFFFFF（见 §4） |
| C：quant_cast 族（phase5 分类器） | 4.801 | — | 与已发布上界一致 |
| C：扣除 indexer 窗口重叠 | 3.230 | 3.182–3.307 | 重叠 ≈1.57 ms |
| C：再扣 MoE 相邻/mHC 形状 | **1.518** | 1.504–1.546 | **低于 3 ms 门槛** |
| MoE transport+compute（排除线复核） | 11.755 | 10.937–12.462 | 与历史上限 ~10.926 一致，不重复扩试 |

调用链对应（代码事实，均已在工作区核实）：

- `tokenspeed-kernel/.../ops/attention/dsv41/ascend.py:115–130`：
  `dsv41_index_topk` 注册到 `index_topk_torch`，traits
  `native_indexer=False, supports_index_query_input=False,
  index_k_format=("mxfp4","unknown"), index_shards=1`。
- `dsv41/__init__.py:768–792`：native 分支要求 `deep_gemm` 可用 +
  `query_values.is_cuda` + 32 heads → NPU 上恒走 torch 叶子。
- `indexer_torch.py`：`_logical_slots` → index cache gather/解量化 →
  `einsum` dots/relu/scores → `_pack_topk`（mask/TopK/位置序 Sort）→
  `_candidate_blocks_from_rows` / `_candidate_mask`。
- Phase 5 形状证实：T=4/rank、H=32 index heads、K=576（ratio-2 owner，
  3 次/step）与 K=1088（ratio-1 owner 20 + 4 个 reindex 复用，5 次/step）；
  gather 展平为 2304/4352 行 ×68B。
- indexer 链成本结构（代表 device，ms/step）：**AiCpu int64 回落
  ≈4.20**（MaskedFill 1.423 + Sort 1.162 + Cast 1.159 + Greater 0.458）、
  Index 0.938（FP4 lookup + candidate 展开）、ScatterElements 0.848、
  `_read_index_rows_kernel` 0.402、BatchMatMul 仅 0.151、TopK 0.059。
  即：**评分 GEMM 不是成本主体，slot/gather/打包/candidate 数学与
  AiCpu 回落才是**。
- KVP 排除确认：`server_args.py:626` `kv_parallel_size: int = 1`；
  `test/ci/npu/` 与 Phase 5 启动命令均无 `--kv-parallel-size`；
  `deepseek_v41_kvp.py:105` history_pack 另有 `cache.is_cuda` 门，
  KVP placement 在 `kvp_size==1` 时返回 None。→ `history_pack` /
  `compact_slots` **不在当前 bs8 主线候选内**；重新纳入须先证明运行
  配置实际启用 KVP。

idle 构成（17.168 ms）：三个 eager 边界 gap ≈5.55 + indexer 链内
BitwiseNot→MaskedFill(AiCpu) 等待 ≈0.90（7 次/step，与候选 A 重叠）+
其余 ~10.7 分散在 9k 次 launch 间的亚微秒级调度间隙。

## 3. 候选 A：主线 decode 原生 DSV41 indexer（优先级最高）

### 3.1 收益预测（准入依据）

- vLLM 侧整条 indexer 链（QuantLightningIndexerV2 + prepare + quantize +
  metadata 等 8 个 vendor kernel、35 calls/step）在 l0 下合计 ≈1.188
  ms/step（p2-parity-verdict §3.2）；l0 放大意味着真实成本更低，此处
  作为**保守替换成本上界**。
- 可移除设备并集预测：整体替换 ≈ 7.571 − 1.188 ≈ **6.4 ms**（核心口径）
  至 10.821 − 1.188 ≈ **9.6 ms**（窗口口径）；若 quant 变体不产
  candidate blocks、该部分（≈1.9 ms）仍留 TS 侧，则 ≈**4.5–7.6 ms**。
  两种口径均 ≥3 ms 设备门槛。
- wall 转化论证：sparse selection 是 SparseFlashMla 的前置依赖，indexer
  链在关键路径上（不同于已证无 wall 收益的 compressor pool 旁路链）；
  但按 §3.3/3.4 教训，**wall 收益预测保守取 ≥3 ms，最终以干净 A/B 为准**。

### 3.2 实施前置门（顺序执行，任一失败即停止该候选）

**A1 远端设备探测（910B3 运行时支持）**
- 静态事实：`outputs/v41-debug/cann_ops.txt` 含
  `quant_lightning_indexer`、`quant_lightning_indexer_metadata`、
  `lightning_indexer.candidate` schema；vendor 源码在
  `outputs/v41-debug/vendor_ops/ops/attention/quant_lightning_indexer_v2/`。
  **静态存在 ≠ 910B3 可执行**（身份文档已明确此点）。
- 在远端容器内用生产形状（T=4、H=32、K=576/1088、Tiling 固定值）做
  eager 单调用探测：确认算子可加载、可执行、输出形状/dtype 符合预期；
  确认 `quant_mode` 是否覆盖 TS 的 MXFP4 68B 行格式（vendor 期望的
  query/key 量化布局与 dequant scale 语义须逐项对照，不匹配则需格式
  转换层或判负）；确认 tie 处理、`mask_mode`、`cu_seqlens`/`seqused`
  可见长度语义、`cmp_residual_k`（SWA residual）行为。
- 确认 candidate-block 产出路径：quant 变体 schema 只返回 2 个 Tensor；
  candidate blocks 要么继续 TS 侧计算，要么评估 BF16
  `lightning_indexer.candidate`（4 Tensor）是否可用及其量化代价。
- Graph capture/replay 探测必须用仓库 `is_current_stream_capturing`
  路径（§3.5 L2），不得用 `torch.npu.is_current_stream_capturing`
  （恒 False，会静默 eager 回落）。

**A2 correctness 路径与参照测试（先于任何生产注册）**
- 参照实现 = 现有 `index_topk_torch`；在
  `tokenspeed-kernel/test/npu/ops/`（已有
  `test_dsv41_ascend_indexer.py` 可扩展）新增对照测试，覆盖：
  tie-heavy 分数、padding/invalid rows（INT32_MIN sentinel）、
  可见长度边界（lens=0/1/K−1/K）、candidate blocks 与 block_lens
  一致性、Graph capture/replay 下结果一致、最终 attention 输出对照。
- 严格文本门禁 `outputs/v41-debug/check_v41_generation.py`（3 个 greedy
  prompt）作为端到端 correctness；`correctness_post` 对内容损坏不敏感
  （§3.4），不得用作正确性证据。

**A3 实现（仅在 A1+A2 通过且收益预测成立后）**
- 落点：`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/ascend.py`
  （新注册 native solution）、`dsv41/__init__.py`（NPU native 分派门）、
  `tokenspeed-kernel-npu/python/tokenspeed_kernel_npu/ops/dsv41.py`
  （NPU kernel API 边界，按现有 thirdparty 注册模式）、
  `tokenspeed-kernel/test/npu/ops/`。
- 不在本地无 NPU 条件下猜测签名或开启新路径；运行时调用点
  （`backends/specific/deepseek_v41.py` 的 `index_topk` 调用）保持
  现有四元组契约（rows/lens/blocks/block_lens）不变。
- 单变量原则：一次只切换 indexer 实现，不捆绑其它改动。

**A-fallback（条件分支，非并行工作流）**：若 A1 判定 910B3 运行时不支持
或格式不兼容，则评估**torch 链内单变量 dtype 修复**（int64→int32 索引、
消除 Sort/MaskedFill/Cast/Greater 的 AiCpu 回落，≈4.2 ms 设备并集）作为
替代候选；它须独立走同一准入/验收门槛，且同样受 wall 转化约束。

## 4. 候选 B：Graph step 边界 idle（本轮已有新归因线索）

**本轮本地新发现**：三个最大 gap 的 prev/next kernel **全部**
Model ID=4294967295（eager、图外宿主提交）、AI_VECTOR_CORE：

| gap | ms/step | 边界对 | 位置 |
|---|---:|---|---|
| 1 | 2.993 | GatherV3 → Clamp | eager step 边界输入准备区 |
| 2 | 1.846 | IndexPut → Clamp | 同上（runtime 状态写回） |
| 3 | 0.711 | InplaceCopy → fused_decode_input_prep_kernel | 同上（prep 前） |

即这些空档**不是 Graph 内真实依赖**，而是 replay 之间宿主侧提交间隙，
with_stack 在该区域可用（eager 区有 Python 栈）。

实施步骤：
1. 远端对 eager 边界区做 with_stack profile（decode 稳态、同负载），
   把三个 gap 归因到具体宿主代码（input prep / runtime 状态更新 /
   `fused_decode_input_prep` 前的准备链），区分宿主计算、stream 等待
   与提交延迟。
2. 只对确认由 TokenSpeed 可控、且不改变依赖语义的边界提出改动；优先
   寻找已有融合/调度路径（如把边界准备并入既有 prep 融合核或图内），
   **不通过移除同步或跨层重用中间状态来“消除”空档**。
3. 收益口径：三个 gap 并集 ≤5.55 ms 是设备 idle 上界，**单个空档大小
   ≠ 可回收 wall 收益**（宿主间隙可能部分与设备执行重叠）；用设备
   trace + 干净 wall A/B 双重验证，wall 预测 ≥3 ms 才进入实现。

## 5. 候选 C：量化/cast 冗余（预期不准入，设硬停止）

- 本轮复算：quant_cast 族并集 4.801 ms；扣除与候选 A 的 indexer 窗口
  重叠（≈1.57 ms）后 3.230 ms；再扣除 MoE 相邻形状（96,2304 / 96,4608 /
  1,2304 / 1,5120 等）与 mHC 保护形状（4,20480 / 1,6 等）后，
  **独立可作用上界仅 1.518 ms（1.504–1.546），低于 3 ms 门槛**。
- 因此 C 只做**有界调查**：从高频 DynamicQuant/Cast/GEMM 调用点建立
  “生产者—消费者—格式”映射（远端 eager with_stack + 形状普查），确认
  是否存在重复量化/转换。若不能找到 ≥3 ms 可信预测的单变量改动，
  **停止，不做大范围重写**。
- 不将 vLLM 融合 GEMM 的耗时或调用次数直接等同于 TS 可回收收益。
- 与候选 A 重叠的 1.16 ms AiCpu Cast 归 A 处理，C 不重复计账。

## 6. 统一验收协议（每个候选逐项执行）

1. 每次只启用一个候选；先跑 A2 类 correctness（单测 + 严格文本门禁）
   与 Graph capture/replay 检查；任一失败立即撤回。
2. **off→on→off** 三段复测，确认 off 段恢复到基线（ITL p50 回到
   79.2±0.6 ms 带内），排除漂移/残留状态。
3. ≥5 轮干净固定负载 A/B：`test/ci/npu/bench_v41_steady.py`，
   c8×r16×128、warmup 16×128、repeat 5、ignore_eos、唯一 prompt tag；
   五轮全保留，不挑最好轮次。
4. 判定：ITL p50 改善 > 0.6 ms 噪声地板且达到该候选预设收益门槛；
   同时检查吞吐、TTFT 不回退，correctness 通过。
5. 最终验收数字在**新起服务**上取得（hot-reload 仅用于迭代筛选，
   其 −3.4% 吞吐惩罚不得计入收益）；TS/vLLM 两臂同会话交替驻留。
6. 保留通过项、撤回负收益/错误项；每项产出 verdict JSON
   （沿用 `phase5-candidate-verdicts.json` 模式）+ 更新账本。

## 7. 明确排除（不做）

- 不重复已 correctness 失败的 #84 跨层 metadata 复用 / uniform
  global_bs/mask 路线。
- 不继续扩展 MoE transport/combine/fullmesh 主线（并集上限 ~11.8 ms
  已复核，不足以解释 48 ms）。
- 不恢复 custom OPP、完整 vLLM import 或 arch35-only 假设。
- 不将纯静态检查、历史不同口径数据、profiler 绝对耗时当 parity 证明。
- `history_pack`/`compact_slots` 移出主线候选（KVP 未启用，§2）。
- 不把 CPU 测试/代码静态检查当 NPU 正确性或性能证据。

## 8. 交付物与结论口径

- 每候选：准入判定（含并集证据）、远端测试记录、off→on→off 与五轮
  A/B 原始 JSON、verdict。
- 汇总：剩余差距分解（busy 差 ~50.5 ms 为主、idle 差 ~16.4 ms 为辅），
  明确是否达到 0.97–1.03x 长期目标。
- **诚实预期**：即使 A（wall 乐观 ~4–8 ms）与 B（wall 未知，设备上界
  5.55 ms）全部通过，合计现实收益约 5–11 ms，剩余差距仍 ~37–43 ms；
  本阶段大概率**不能**追平，结论将如实给出剩余差距的族级分解
  （dense_gemm 12.3、attention 12.9、leaf 12.0 等 TS 劣势项与 MoE
  排除线的关系），作为下一阶段的输入。

## 9. 风险与回滚

| 风险 | 缓解 |
|---|---|
| 910B3 不支持 quant_lightning_indexer 或 MXFP4 格式不兼容 | A1 探测先行，失败即停；A-fallback 独立准入 |
| tie/mask/可见长度语义差异导致静默内容损坏 | A2 tie-heavy/sentinel 单测 + 严格文本门禁；correctness_post 不作证据 |
| device 收益不转化为 wall（AiCpu 教训重演） | 干净 wall A/B 为唯一验收；off→on→off 确认 |
| Graph capture 静默 eager 回落 | 仓库 capture 探测路径 + replay 一致性测试 |
| hot-reload 惩罚污染收益 | 最终验收新起服务、两臂同会话 |
| 远端访问不稳定（runbook 已记录） | 按 access-and-test-runbook 流程，失败重试不降级证据标准 |
| 回滚 | 每候选单变量、独立开关；撤回即恢复 off 基线并复测确认 |

## 10. 执行顺序

1. （已完成，本轮）本地账本复算与调用链对应 → 本计划。
2. **审批通过后**：A1 设备探测 → A2 参照测试 → A3 实现与验收。
3. B 的 eager 边界 with_stack 归因（可与 A1 同批远端会话采集，但
   实现与验收严格串行、单候选启用）。
4. C 有界映射调查；预期在准入门前停止。
5. 汇总结论与剩余差距分解，更新 docs 与账本。

## 附：本轮新增证据文件（均在 outputs/v41-debug/，未改仓库代码）

- `plan_candidate_attribution.py` — 复算脚本（stdlib，只读 CSV）
- `plan-candidate-attribution.json` / `.md` — 16 device 复算结果
- `plan_inspect_window.py` — indexer 时间邻域检查脚本
