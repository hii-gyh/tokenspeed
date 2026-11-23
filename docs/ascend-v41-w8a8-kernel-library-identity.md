# DeepSeek-V4.1-Flash W8A8：双引擎算子库身份与族级账本（R1 P0/P1）

本文回答两个问题：vLLM-Ascend 与 TokenSpeed 是否使用同一套 Ascend C 算子库；两引擎在 decode 每步的设备时间差距分布在哪些算子族。所有数据来自同一镜像 `quay.io/ascend/vllm-ascend:nightly-releases-v0.32.0rc`、同一台双节点 910B3（DP2 / attn TP8 / dense TP8 / MoE TP1 / EP16，world_size=16，bs8）。

## 1. 结论

**底层是同一套；上层调用方式不同。**

| 层次 | vLLM-Ascend | TokenSpeed | 是否同源 |
|---|---|---|---|
| CANN 运行时与算子库（`libopapi*.so`、`libhccl.so`） | 使用 | 使用 | **同一份**（CANN 9.2.1，同一绝对路径） |
| PyTorch / torch_npu | 使用 | 使用 | **同一份**（镜像系统 site-packages） |
| CANN 融合算子 Python 绑定（`cann_ops_transformer` 1.0.0） | 间接使用 | 直接使用（仅 2 个算子） | **同一份** |
| 引擎私有扩展（`vllm_ascend_C.so`） | 在盘但不注册算子 | 不加载 | 不存在可用算子 |

关键证据：

- TokenSpeed 的 `/tmp/ts-native` 不是独立 torch 环境。`tokenspeed_kernel` 解析到 `/ts/...`，但 `torch` 解析到 `/usr/local/python3.12.16/lib/python3.12/site-packages/torch`，与容器系统 Python 同一份；`torch-npu 2.10.0.post7` 同理。
- live worker（pid 715）`/proc/715/maps` 中加载了 `libopapi.so`、`libopapi_cv/math/nn/oam/ras/transformer.so`、`libtorch_npu.so`、`libhccl*.so`（共 24 条 libopapi 映射），**没有** `vllm_ascend_C.so`。
- `import vllm_ascend.vllm_ascend_C` 成功，但 `torch.ops._C_ascend`、`torch.ops.vllm_ascend_C`、`torch.ops._C` 的 `dir()` 都只有 `["name"]`，即**没有注册任何算子**。因此“通过 `vllm_ascend_C` 复用 vLLM 融合算子”在本镜像不成立。
- 真正的融合算子入口是 `torch.ops.cann_ops_transformer`（CANN toolkit，约 90 个算子），两引擎共用同一份安装：`/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/cann_ops_transformer/__init__.py`。
- `libopapi.so`：49,775,024 bytes，sha256 `eb1c788e39b7a02f0694450e917a3771c7e65d7d8fb9ea2e03f78c4a5313c456`，路径 `/usr/local/Ascend/cann-9.2.1/lib64/libopapi.so`。

## 2. 使用差异

| 维度 | vLLM-Ascend | TokenSpeed |
|---|---|---|
| 融合算子调用方式 | 通过 vllm-ascend 的 Python op 层（`vllm_ascend/ops/*.py`）落到 CANN 算子 | 通过 `tokenspeed_kernel_npu` 直接 `torch.ops.cann_ops_transformer.<op>`，以及 `torch_npu.*` 高阶算子 |
| 已用 `cann_ops_transformer` 算子 | 以 kernel 名可见：`GroupedMatmulSwigluQuantWeightNZ`、`HcPre`/`HcPost`、`InplacePartialRotaryMul`、`TransposeBatchMatMul`、`SparseFlashMla`、`RmsNorm`、`ScatterNdUpdateSk` 等 | **仅 2 个**：`sparse_flash_mla`、`sparse_flash_mla_metadata`（`tokenspeed-kernel-npu/.../ops/dsv41.py`） |
| 自研 kernel | 无（全部走 CANN/ATB） | 有：mHC 三段 Triton（`_mhc_collapse_pre_hc4_kernel`、`_mhc_combine_post_hc4_kernel`、`_mhc_sinkhorn_hc4_kernel`）、index/compressor 相关 Triton kernel |
| 张量算子粒度 | 粗（一层一次融合算子） | 细（同一层拆成多个 aclnn 基础算子） |
| 每步 launch 数 | 2286 | 11198 |

TokenSpeed 的注册表（NPU 上实测）：`attention|torch_npu` 20 条、`attention|ascend` 3 条、`moe|torch_npu` 5 条；同时保留 `torch` REFERENCE 条目（`torch_dsv41_block_maxima`、`cache_quantize`、`compressor_pairs`、`gather_candidates`、`index_cache_gather`、`index_key_norm_rope`、`index_scores`、`sparse_scores`）。这些 REFERENCE 条目就是“未对齐 vLLM 融合粒度”的具体落点。

## 3. 族级每步账本（P1 产出，已被取代，勿引用数值）

> 本节为 P1 子串归族 + 10 步全平均的旧口径，有三处失真（子串重复计数、TS step 0 异常步、vLLM 无步轴）。**权威表见 `docs/ascend-v41-w8a8-p2-phase1-gates.md` §4.2**（互斥归族、稳态口径，净差额 48.74ms/step）。下表仅保留作为演进记录。

两次抓取的步数由 MoE dispatch 调用数反推：每次 dispatch 对应一层，40 层 ⇒ vLLM 160 次 = 4 步，TS 400 次 = 10 步。该归一化与既有对照完全一致（每步 launch 数 2286 / 11198，设备总时间 37.78 / 91.25 ms）。

| 算子族 | TS ms/step | vLLM ms/step | 差额 |
|---|---:|---:|---:|
| elementwise（Cast/Mul/Add/Where/Clamp…） | 25.01 | 6.47 | **+18.55** |
| index/sort leaf（Index/Sort/Cumsum/Arange/Gather/MaskedFill） | 14.49 | 3.07 | **+11.42** |
| MoE dispatch/combine | 16.25 | 10.84 | **+5.41** |
| sparse attention（SparseFlashMla） | 3.76 | 1.41 | +2.35 |
| SparseFlashMla metadata | 2.66 | 0.51 | +2.15 |
| plain matmul（含 BatchMatMul） | 5.79 | 4.19 | +1.60 |
| mHC（Hc/HcPre/HcPost） | 1.86 | 3.36 | **−1.50** |
| grouped/quant matmul | 6.67 | 9.94 | **−3.28** |
| rope | 0.00 | 0.59 | −0.59 |
| **合计设备时间** | **91.25** | **37.78** | **+53.48** |

三处最值得注意：

1. `aclnnMul` 单算子 TS 3.53ms/step、769 次/step，vLLM 0.07ms/step、12 次/step —— 59 倍，是 elementwise 差额的主体。
2. `SparseFlashMlaMetadata` TS 40 次/step（2.66ms），vLLM 每步 3 次（0.51ms）。metadata 被逐层重算，这是单点最干净的浪费。
3. MoE 两侧都是每步 40 次调用，但 TS 每次更慢（dispatch 79→59us、combine 118→47us），属参数/布局问题而非粒度问题。

反例同样重要：TS 的 mHC（Triton）比 vLLM 的 `HcPre`/`HcPost` 快 1.50ms，grouped/quant matmul 也快 3.28ms。**因此 R1 不能“整族照搬 vLLM”**——只能针对上表前三项正向差额做对齐，且必须保留 TS 已更优的两族。

## 4. 对 R1 的含义

- 复用 vendor 融合算子的唯一可行通道是 `torch.ops.cann_ops_transformer`，无需构建、无需第二执行框架，两引擎已经共享。候选池见 §2 与 `p0_probe_result.json`（含 `grouped_matmul_swiglu_quant`、`grouped_matmul_activation_quant`、`mhc_pre_sinkhorn`/`mhc_post`/`mega_mhc`、`key_pool`、`kv_compress_epilog`、`lightning_indexer`、`mla_prolog`、`indexer_quant_cache` 等）。
- 之前 Phase C 关闭 mHC 的依据是「缺 `aclnnHcPost` 符号」。该结论只针对 `libopapi.so` 的 aclnn 接口；`cann_ops_transformer` 已暴露 `mhc_pre_sinkhorn`/`mhc_post`/`mega_mhc`，合约是否等价需重新核对。但族级账本显示 mHC 已是 TS 的优势项（−1.50ms），**优先级应下调**。
- 下一阶段应把预算按 `+18.55 / +11.42 / +5.41 ms` 的顺序排列，而不是按“vLLM 有哪个算子”排列。

## 5. 测量身份的固化

`test/ci/npu/collect_v41_runtime_identity.py` 在容器内记录 `packages`/`modules`/`environment`/`loaded_libraries`，`bench_v41_steady.py --serving-identity` 把它并入 manifest 的 `serving` 段，与 `runtime`（benchmark 进程）并列。此前 Phase B 两份 JSON 的 `manifest.runtime.packages` 全为 null，正是因为 bench 跑在无 torch 的宿主上、只采了自己的进程；该缺陷已修复并有行为测试覆盖。

## 6. 复现

```bash
# 族级账本
python outputs/v41-debug/ledger_family_gap.py \
  --ts outputs/v41-debug/ts-phaseB-pure-profile/*/ASCEND_PROFILER_OUTPUT/kernel_details.csv \
  --vllm outputs/v41-debug/vllm-npu-profile/*/ASCEND_PROFILER_OUTPUT/kernel_details.csv \
  --out outputs/v41-debug/ledger-family-gap-phaseB.json

# 容器内身份
nerdctl exec <container> bash /logs/run_probe.sh \
  /logs/collect_v41_runtime_identity.py --out /logs/serving-identity.json
```
