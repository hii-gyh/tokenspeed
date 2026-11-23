# DeepSeek-V4.1-Flash W8A8 / Ascend 910B3 decode 性能调优 — 工作计划总结

> 本文是 `ascend-v41-perf-gap-optimization-plan.md` 的执行总结快照，供接管与回溯。
> 详细逐调用归因、探针与采集驱动位于本机 `outputs/v41-debug/`（gitignore，不入库）；
> 集群访问契约见 `ascend-v41-w8a8-access-and-test-runbook.md`，历史判决见
> `ascend-v41-w8a8-p2-parity-verdict.md`。

## 1. 目标与基线

缩小 TokenSpeed（TS）相对 vLLM-Ascend ACL graph 的 decode ITL 差距。固定拓扑：
2 节点 × 8 卡 910B3，DP2 / attention TP8 / dense TP8 / MoE TP1 / EP16，world_size=16，
40 层，max_model_len=1024，bs8。

| 指标（每步，16 device 中位） | TS（真实账本） | vLLM graph（instrumented） |
|---|---:|---:|
| device busy (ms) | 68.571 | 31.293 |
| device idle (ms) | 17.168 | 0.753 |
| wall span (ms) | 85.733 | 32.046 |
| launches | 9163 | 2198 |

干净 wall（无 profiler）：TS ITL p50 ≈79.2 ms（σ0.542，CV0.68%），vLLM ≈30.3 ms，
稳定差额 ≈48–49 ms/step，吞吐比 ≈0.36–0.37×。parity 目标 0.97–1.03× 未达成。

**瓶颈主体**：数千个未融合微 kernel（mask/index/slot 准备链 + 数据搬运 + 量化/cast）
与 graph 内 idle，而非 GEMM/attention 本体（launch 比仅 1.3–1.5×）。MoE transport/compute
并集上界 ≈10.9 ms，历史已排除为主攻方向。

## 2. 方法学与硬门槛

- 族级时间取**多流区间并集**（interval union），非 kernel sum；候选可移除上界取 TS 真实并集。
- vLLM msprof l0 每 task 膨胀（约 11×），绝对 ms 不可与 TS 直接相减；launch 计数可比。
- 噪声地板 ±0.6 ms（ITL p50 σ0.542）；候选准入需预测 ΣΔ≥3 ms/step 且 TS 并集上界≥ΣΔ。
- 验收：单候选 off→on→off（双 off 回 79.2±0.6 ms）+ ≥5 轮干净固定负载 A/B；
  correctness 失败立即撤回；严格文本门禁（3 greedy prompts）；吞吐/TTFT 不回退。
- **本地无 NPU，只认远端设备证据**；CPU 测试不得当 NPU parity 证据。
- 历史教训：AiCpu 链删除 device −2.14 ms 曾换 wall +0.21 ms → device 收益必须经干净 wall A/B 转化。

## 3. 候选判决

### 候选 A — native lightning indexer（进行中）
- indexer 链 8 调用/step，核心并集 7.571 ms，地标窗口上界 10.821 ms，239 kernels/step。
  成本主体是 **AiCpu int64 回落**（MaskedFill 1.423 + Sort 1.162 + Cast 1.159 + Greater 0.458 ≈4.2 ms），
  评分 BMM 仅 0.151 ms。
- **A1 第一轮判决**：MXFP4 QLI 在 910B3（Atlas A2）证死——
  aclnnQuantLightningIndexerV2Metadata 要求 num_heads_q=64（32 拒）、quant_mode=2/INT8（5/MXFP4 拒）。
  vLLM-Ascend 在 A2 实走 INT8（npu_quant_lightning_indexer, quant_mode=0, PA_BSND）或 BF16
  （npu_lightning_indexer）；MXFP4 DSL QLI 与 C4 均 A5-only。
- A1 第二轮（待远端执行）：INT8 quant_mode=2 Hq=64 / BF16 Hq=64&32 / candidate blocks /
  torch_npu.npu_lightning_indexer / 计时 / NPUGraph capture 六项可行性。
- A3 落点：native Hq=64 需复制 index q heads（TP all-gather [T,32,128]→[T,64,128]，~32 KB/step）；
  indexer 对 heads 加权求和后共享 topk，head-reduction 无关，无跨 rank score 通信。
- **A-fallback**（仅 native 全败时独立立项）：torch 链 int64→int32 消 AiCpu 回落，设备上界 ≈4.2 ms，
  数值精确（索引值 ≤1088 « 2^31）；wall 转化不确定，须独立干净 A/B。

### 候选 B — eager step 边界 idle 归因（驱动就绪，待采集）
- 三大图外 eager 宿主边界空档（prev/next 全 Model ID=4294967295，AI_VECTOR_CORE）：
  GatherV3→Clamp 2.993 / IndexPut→Clamp 1.846 / InplaceCopy→fused_decode_input_prep 0.711 ms/step，
  各 1 次/step；并集 ≤5.55 ms 为设备上界，单 gap≠wall 收益。
- 采集：with_stack=true + record_shapes=true，8 请求×128 tok×10 步，归因是 host launch 间隙 /
  graph 依赖 / 同步点；≥3 ms 可信收益才立项步边界融合。

### 候选 C — quant/cast 冗余（关闭，不准入）
- quant_cast 族 4.801 ms；扣 indexer 窗口 3.230；再扣 MoE/mHC 保护形状后独立上界
  **1.518 ms（1.504–1.546）< 3 ms 门槛**。
- 剩余项映射：①w8a8 必需激活量化 DynamicQuant（INT8 linear forward，每次 quant_matmul 前，不可移除）；
  ②mHC 结构拷贝（融合已撤回的已知难区）；③eager 索引 clamp/copy 小项（多与 A/B 窗口重叠，A/B 落地后被动吸收）。
- 不存在「删除即得 ≥3 ms」的冗余调用点。

## 4. 锁定排除（勿重复试错）

#83 router/topk 融合（负收益）、#84 metadata 跨层复用（correctness 失败）、uniform global_bs+mc2_mask
（correctness 失败）、#81 mHC 原生替换（负收益）、INT8 fullmesh（0.064 ms）、MoE dispatch/combine 扩试
（上界仅覆盖差额 22.6%）、custom OPP reintroduce / 完整 vllm_ascend import / arch35 RegBase/Blaze/SIMT 假设
（910B3 为 arch22/SIMD-Membase）。

## 5. 当前执行状态与阻断

- 已完成：Phase 5 数据核对与 16 device 复算、实施计划获批、候选 C 关闭、A1 第一轮判决、
  A1 第二轮探针/B 采集驱动/A-fallback 预案就绪。
- **阻断**：远端双节点集群访问中断（SSH 认证前断开，后升级为 TCP 级超时；公网 API 仅 loopback），
  用户侧亦无法登入，指向主机/网络侧故障。无远端访问则无法产出进一步有效调优证据，A1 第二轮/B 采集/A2/A3 暂停。
- 恢复后：单连接执行 A1 第二轮 + B 采集 → 据 vendor 输出布局设计 A2 参照测试
  （扩展 test_dsv41_ascend_indexer.py，rtol=0/atol=0 逐位等价 + 严格文本门禁）→ A3 实现 →
  单候选 off→on→off + ≥5 轮干净 A/B → 汇总剩余差距分解。

## 6. 诚实预期

A+B 全过也仅 ~5–11 ms，剩余 ~37–43 ms；本阶段大概率不追平 0.97–1.03×。剩余收益集中在
正确性敏感的新核开发（ascend 解补齐 dsv41 缺失融合核、graph idle 步边界融合），建议单独立项、
带完整数值回归与 off→on→off 验收。
