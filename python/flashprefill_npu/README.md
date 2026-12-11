# flashprefill_npu

FlashPrefill V2 块稀疏 prefill attention 的 Ascend NPU 独立算子包，复刻 H20 上 FlashPrefill V2（FA3 fork，论文 [arXiv:2608.19758](https://arxiv.org/abs/2608.19758)）的功能。

算子源码在本包内；SGLang 侧（`sglang-welm` 的 `welm45-vl-flashperfill` 分支）**只做适配接入**，无需把算子实现放进 SGLang 源码树。

## 目录与定位

本包位于 `python/flashprefill_npu/`，与仓库内 `attentions` / `deep_ep` 一样是可独立安装的 Python 包，不依赖仓库根 `setup.py` / CMake 原生算子构建。

```
flashprefill_npu/
├── flashprefill_npu/
│   ├── prefill.py       # FlashPrefill：构造 / __call__ / index_select / block_sparse_attention
│   ├── types.py         # SparseIndex（字段对齐 CUDA V2 包）
│   ├── index.py         # V2 五步索引链（Triton-Ascend）
│   ├── backends/        # eager attention backend：fia（默认）/ ascendc（预留）
│   ├── graph/           # capture-safe graph 路径：稀疏 prefill（Quest 选块 + sink）
│   │   ├── sparse.py    # welm_graph_sparse_attention：纯 device tensor，可捕获
│   │   ├── fused.py     # 可选 Triton 融合 kernel（FLASHPREFILL_FUSED=1）
│   │   └── select.py    # 可选 Triton Quest 选块 kernel（FLASHPREFILL_SELECT_FUSED=1）
│   ├── reference.py     # 纯 torch golden（CPU 可跑）
│   ├── backward.py      # 反向 golden
│   └── docs/spec.md     # 算子规格与算法链映射
└── tests/
    ├── verify_local.py  # CPU golden 自洽检查
    └── verify_npu.py    # 950PR 上的 CSR 合法性 / 精度验证
```

## 安装

在 950PR 服务器（已 source CANN 环境、装好 `torch` / `torch_npu` / `triton-ascend`）上：

```bash
cd <sgl-kernel-npu>/python/flashprefill_npu
pip install -e .
```

## 使用（SGLang 适配层只需换 import）

```python
from flashprefill_npu import FlashPrefill

attn = FlashPrefill(
    k_block_m=128, k_block_n=64,
    abs_threshold=0.1,            # 生产用论文校准值（0.08~0.18）；默认 1.0 极稀疏
    attention_sink=2, window_size=4, last_n_blocks=2,
    use_mean_correction=True,
)
out = attn(
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q,
    q_lens=q_lens, max_cache_seqlen=max_len,
    softmax_scale=layer.scaling,
    attention_k_descale=attn_k_descale, v_descale=v_descale,
    sinks=sinks,
)  # [total_q, H_q, D_v]
```

参数与字段对齐 CUDA V2 包（文档 8.1 / 8.2 / 12.4）。`index_select()` 单独返回 `SparseIndex`，`block_sparse_attention()` 消费它；`__call__` 融合两步并在短 prefill 时回退 dense。

## 算法

两阶段（与 V2 一致）：

1. **索引**：`cu_q_tiles` → paged K 池化均值 → 单次 GEMM 的 exp2 能量打分 + `α·max` 阈值 + sink/window/last 强制保留 → cumsum → CSR 紧凑化（逻辑块展开为 64-token 物理 tile）。
2. **稀疏 attention**：按 CSR 只 gather 选中块（逆序遍历，匹配 dense 顺序），每个 Q tile 一次 FIA（num_splits=1，独立 softmax）；支持 sinks、mean correction、FP8 descale、dense fallback。

attention 主循环通过 backend 注册表解耦：默认 `fia`（纯 Python + `torch_npu.npu_fused_infer_attention_score`）；`ascendc` 是为原生 Ascend C kernel 预留的替换点（选用会给出明确报错）。可用 `FlashPrefill(backend="fia")` 或环境变量 `FLASHPREFILL_NPU_BACKEND` 选择。

### Graph / cudagraph 路径

eager 路径（`FlashPrefill`）之外，包还提供 capture-safe 的 graph 稀疏 prefill：

```python
from flashprefill_npu import welm_graph_sparse_attention
# q:(T,h_q,d) k_cache:(pages,page,h_kv,d) v_cache:(pages,page,h_kv,dv)
# block_table:(Bmax,NB) seqused_q/seqused_kv:(Bmax,) 均为 device tensor
out = welm_graph_sparse_attention(
    q, k_cache, v_cache, block_table, seqused_q, seqused_kv, scale, k_eff,
    sink_logits=sink_kv, sink=2, window=4, last_n=2,
    row_tile=256, stat_chunk=128, fused=False, fused_q_block=16,
)   # -> (T, h_q, dv)；padding 行为 0
```

该路径全程 device tensor、静态形状、无 `.item()` / host sync，可在 prefill graph 内捕获重放。选块用 Quest 双向量代理，计算默认纯 torch gather，可选 `FLASHPREFILL_FUSED=1`（融合 kernel）与 `FLASHPREFILL_SELECT_FUSED=1`（融合选块）；任一失败自动降级回纯 torch 路径。sink logits 精确参与 softmax 分母但不进分子。SGLang 侧适配层（`flashprefill_backend.py::_forward_welm_flash_attention`）在 `FLASHPREFILL_PHASE2=1` 且非 SWA / 非 mirror 层、token 数达阈值时走该路径，否则继承 fallback 的 dense 实现。

## 验证

```bash
# CPU 上（无需 NPU）：golden 参考自洽检查
PYTHONPATH=. python3 tests/verify_local.py

# 950PR 上（source CANN 后）：
PYTHONPATH=. python3 tests/verify_npu.py
# 结果写入 tests/verify_npu_results.json
```

环境变量：`FLASHPREFILL_NPU_DENSE=1` 强制 dense；`FLASHPREFILL_FULL_CAUSAL_INDEX=1` 绕过索引走全量；`FLASHPREFILL_NPU_BACKEND=fia|ascendc` 切换 attention backend。graph 路径：`FLASHPREFILL_PHASE2=1` 启用、`FLASHPREFILL_P2_MIN_BUCKET=8192` token 阈值、`FLASHPREFILL_KEEP_RATIO=0.05` 选块比例、`FLASHPREFILL_FUSED=1` / `FLASHPREFILL_SELECT_FUSED=1` 启用融合 kernel。

## 已知限制与验证状态

- **尚未在 NPU 上编译 / 跑数值**：开发机无 torch / CANN / NPU。所有文件通过语法检查，但 Triton kernel 的 tile/dtype/cbuf 参数与 FIA 调用签名需在 950PR 上实测调整。这是依据规格编写的首版实现，不是已验证算子。
- `num_splits > 1`（split-K）未实现；调用会明确报错。
- backward 为非 FP8、非 mean-correction 的 torch golden 路径。
- CSR 段布局：`seg = kv_head * total_q_tiles + tile_id`，CSR 存物理 64-token tile id（高 12 bit 为 tail tag）。
