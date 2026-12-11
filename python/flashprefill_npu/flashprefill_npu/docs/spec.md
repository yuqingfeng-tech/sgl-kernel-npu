# FlashPrefill V2 NPU 算子规格（Phase 1 / 2）

> 来源：腾讯文档《FlashPrefill 代码分析与 DSA 对比》第 11、12 节（基于完整算子包
> `FlashPrefillv2_welm_modeling.tar.gz` 与论文 arXiv:2608.19758 的逐条核对）。
> 目标硬件：Ascend 950PR（`dav-3510` 等价代际）。框架：SGLang `welm45-vl-flashperfill` 分支。
> 技术路线：索引阶段 Triton-Ascend 全量复刻；attention 主阶段采用 `torch_npu` FIA 按 CSR 段调用。

## 1. 规格来源与可信度

| 项 | 来自文档 | 本实现处理 |
|---|---|---|
| 索引 5 步算子链 | 11.3 / 12.1，逐行对应 Triton 源码 | 直接复刻为 Triton-Ascend kernel |
| 打分公式（exp2 + bitcast + chunk 修正） | 11.2 修正一 / 12.1 步骤3-4 | 按公式复刻；bitcast 用 `tl.int32` 复用 buffer |
| 阈值 `Ê ≥ α·max Ê` + sink/window/last 强制保留 | 12.1 步骤4 | 复刻；CSI 段布局见 §4 |
| CSR 展开 `n_sub = k_block_n/64` + tail tag | 11.3 / 12.1 步骤5 | 复刻；tail tag 用高 12 bit |
| 稀疏 attention：逆序 CSR 遍历、online softmax | 12.2 | FIA 按 CSR 段调用，段内 FIA 自带 online softmax |
| mean correction（Sol-Attn 式，log|B| shift） | 11.2 修正二 / 12.2 | 在 FIA 前后以 k_mean/v_mean 伪块补偿实现 |
| FP8 per-tensor descale | 12.2 | 通过 FIA 的 scale 参数与 pre-dequant 处理 |
| backward（bwd index + bwd kernel） | 11.4 / 12.4 | 实现 bwd 索引 + 反向稀疏 attention |
| CUDA 索引 kernel 被 `#if 0` 禁用 | 12.3 偏差3 | 不实现 CUDA 路径，只实现实际生效的 Triton 路径 |
| instantiation 门槛（mean correction 仅受限路径） | 12.3 偏差2 | 首版全路径启用（NPU 无同款门槛），后续按需收紧 |

## 2. 算子边界（与 CUDA V2 对齐的 Python API）

```
FlashPrefill(
    k_block_m=128, k_block_n=64, abs_threshold=1.0,
    attention_sink=2, window_size=4, last_n_blocks=2,
    min_sparse_q_len=0, causal=True, num_splits=1,
    use_mean_correction=False, softmax_scale=None,
    ...
)
FlashPrefill.__call__(
    q,                    # [total_q, H_q, D]
    k_cache,              # [num_pages, page_size, H_kv, D_k]
    v_cache,              # [num_pages, page_size, H_kv, D_v]
    page_table,           # [bs, max_pages] int32
    cache_seqlens,        # [bs] int32
    cu_seqlens_q,         # [bs+1] int32
    *, q_lens, max_cache_seqlen,
    k_descale, softmax_scale, attention_k_descale, v_descale, sinks,
) -> o                    # [total_q, H_q, D_v]
SparseIndex:
    block_sparse_cu, block_sparse_idx, total_q_tiles, cu_q_tiles, k_mean, v_mean
index_select(...) -> SparseIndex
block_sparse_attention(q, k_cache, v_cache, ..., index, ...) -> o
```

保持与现有 `flashprefill_npu.py` API 兼容（可直接替换 backend 里的 import）。

## 3. 索引生成（ops/index，5 步）

| 步 | kernel | 输入 → 输出 | 关键公式 / 约束 |
|---|---|---|---|
| 1 | `_fill_cu_q_tiles` | `cu_seqlens_q`, gqa_ratio → `cu_q_tiles` | `pos(r)=⌊r/g⌋`, `h(r)=h_kv·g+r mod g`；按 Q tile(128) 划分 batch 边界 |
| 2 | `_paged_k_mean` | paged K + page_table → `k_mean`（可选 `v_mean`） | 按 `k_block_n` gather 后 mean pool；FP8 时先 descale；`k_mean [bs,h_kv,n_blocks,D]` |
| 3 | `_packgqa_score_select` | `q`, `k_mean` → `chunk_max`, `count` | `s=dot(q,k_mean^T)·scale_log2`；`E=Σ exp2(s−run_max)`；**bitcast 到 int32 写入索引 buffer 暂存**；每段记 `chunk_max` |
| 4 | `cumsum`（torch） | `counts` → `cu`（CSR 行指针） | 段内 in-place 压缩，`counts` 是每段保留块数 |
| 5 | `_compact_to_csr` | 逻辑块 → `block_sparse_idx` | `n_sub=k_block_n//64`；展开 `block_id*n_sub+lanes`；尾块高 12 bit 打 `e_tail` tag；CSR 段 = `kv_head*total_q_tiles + cu_q_tiles[b] + m_block` |

阈值修正：`corr = exp2(min(m_c − run_max, 0))`；`threshold = abs_threshold * mass_max`；
`scored | sink | local(window ∪ last_n)` 后 in-place 压缩写回（写位 `count+local_offset ≤ 扫描位`）。

## 4. 稀疏 attention（ops/attention，FIA 集成）

- 对每段 CSR：`idx[n] = block_sparse_idx[cu[seg]+n]`，**逆序遍历**（匹配 dense 降序）。
- 每个逻辑块展开为 `n_sub` 个连续 64-token 物理 tile；按 `page_table + cache_seqlens` 取页号。
- Gather 选中块的 K/V 成连续 buffer，调用 `torch_npu.npu_fused_infer_attention_score`（FIA）逐段计算，
  FIA 内部完成 online softmax；段间用 log-sum-exp 归并（等价于单次 online softmax）。
- **sinks**：post-hoc，`o = (exp(s)·o_fia + sink_logits·v_sink) / (exp(s)+sink_logits)`。
- **mean correction**：未选中块的 `k_mean/v_mean` 作为伪块，score 加 `log2(k_block_n)/scale` shift，
  并入分子分母；只对完全可见块补偿，对角带留给精确路径。
- **FP8**：FIA 的 `scale` 与 `attention_k_descale/v_descale` 处理；选择阶段用标量 `k_descale`。
- **dense fallback**：`dense_mode` 或 `qlen ≤ min_sparse_q_len` 时直接走 FIA 全量。

> 已知语义偏差（文档 12.3）：`last_n_blocks` 比论文 diag 更宽；mean correction 在 NPU 无
> instantiation 门槛。这两点作为有意的功能增强记录，验收时按 V2 代码语义而非论文字面。

## 5. Backward（ops/backward）

- bwd 索引：`flash_block_sparse_bwd_index.py` 语义，从 fwd CSR 构造 bwd CSR 段。
- bwd attention：对每个 CSR 段调用 FIA 的反向（或 torch 反向等价），累加 `dq/dk/dv`。
- 首版支持 `use_mean_correction=False` 且非 FP8 的路径；其余路径给出明确 unsupported 报错。

## 6. 验收判据

| 门禁 | 判据 |
|---|---|
| 索引正确性 | 与文档 §3 公式逐项一致；`k_mean` 与 torch mean pool 最大误差 < 1e-3 (fp16) |
| 输出精度 | 对 dense fallback 的相对误差：非稀疏路径 < 1e-3；α=1.0 极稀疏路径按 V2 语义容忍 |
| 强制保留 | sink/window/last_n 块 100% 出现在 CSR 中 |
| CSR 合法性 | 尾块 tag 正确；无全无效 tile；`cu` 单调不减 |
| 端到端 | SGLang WeLM-VL 推理输出与基线一致；不引入 host sync |
| 性能 | 记录 FIA 分段调用开销；与现有 fused 实现对比（后续 Phase 4） |

## 7. 文件布局（独立算子包）

本包是 sgl-kernel-npu 仓库内的独立 Python 包 `python/flashprefill_npu/`，
与 `attentions` / `deep_ep` 平级，不依赖仓库根 `setup.py` / CMake 原生算子构建。
SGLang 侧（welm45-vl-flashperfill 分支）只做适配接入：`from flashprefill_npu import FlashPrefill`。

```
python/flashprefill_npu/
├── setup.py                      # 独立 pip 包（flashprefill_npu）
├── README.md
├── flashprefill_npu/
│   ├── __init__.py               # 导出 FlashPrefill / SparseIndex / build_block_sparse_index_fast
│   ├── prefill.py                # 顶层 FlashPrefill（对齐 CUDA V2 构造 / __call__ / index_select）
│   ├── types.py                  # SparseIndex（字段对齐 CUDA V2）
│   ├── index.py                  # 5 步索引链 + build_block_sparse_index_fast
│   ├── backward.py               # bwd 索引 + 反向 attention（torch golden）
│   ├── reference.py              # 纯 torch golden（CPU 可跑）
│   ├── backends/
│   │   ├── registry.py           # attention backend 注册表
│   │   ├── fia.py                # 默认：torch_npu FIA 分段稀疏 attention
│   │   └── ascendc.py            # 预留：Ascend C 原生 kernel 替换点
│   └── docs/spec.md              # 本文
└── tests/
    ├── verify_local.py           # CPU golden 自洽检查
    └── verify_npu.py             # 950PR 上的索引/精度验证
```

## 8. 验证状态（须如实记录）

- 全部 Python 文件通过 `py_compile` 语法检查。
- **尚未在任何 NPU 上编译或跑过数值**：开发机无 torch / CANN / torch_npu / triton。
  本实现是依据文档 11/12 节规格编写的首版，非已验证算子。
- Triton kernel 的 dtype / tile / cbuf 参数、FIA 实际调用签名需在 950PR 上实测调整；
  在服务器上 `source` CANN 环境后运行 `tests/verify_npu.py` 并把结果贴回以迭代。
