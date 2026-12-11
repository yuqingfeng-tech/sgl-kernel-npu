# FlashPrefill NPU 算子包 —— 变更说明

日期：2026-12-11
涉及仓库：`yuqingfeng-tech/sgl-kernel-npu`（分支 `flashprefill_npu`）、`yuqingfeng-tech/sglang-welm`（分支 `welm45-vl-flashperfill`）

---

## 一、背景与目标

在 H20（GPU / CUDA·CuTe）上已有 FlashPrefill V2 稀疏注意力实现（见文档《FlashPrefill 代码分析与 DSA 对比》第 11、12 节，论文 arXiv:2608.19758 Algorithm 1）。本次目标是在 Ascend NPU（950PR）上复刻同等功能的算子，并按"独立算子包 + SGLang 侧适配接入"的形态落地：

- **算子包**：放在 `sgl-kernel-npu`，与 `attentions`/`deep_ep` 平级，可独立 `pip install -e .`；
- **适配层**：只改 SGLang 侧 backend，SGLang 源码树内不再保留任何 kernel 实现。

两条执行路径都对齐 V2：

| 路径 | 入口 | 触发条件 |
|------|------|----------|
| eager extend | `flashprefill_npu.FlashPrefill` | 非 decode、非 SWA、layer ≥ `full_attention_layers`、q 长度 > `min_sparse_q_len` |
| graph / cudagraph | `flashprefill_npu.welm_graph_sparse_attention` | `FLASHPREFILL_PHASE2=1`、非 mirror、非 SWA、token 数 ≥ `FLASHPREFILL_P2_MIN_BUCKET` |

---

## 二、变更总览

### 仓库 A：sgl-kernel-npu（分支 `flashprefill_npu`）

| commit | 内容 |
|--------|------|
| `baaed95` | 新建独立包：eager 路径（索引链 + FIA backend + backward + golden + 验证脚本） |
| `ae8bdf7` | 新增 capture-safe graph 路径：`graph/` 子包（核心函数 + fused/select kernel），顶层导出，README/版本更新 |

包内结构：

```
python/flashprefill_npu/
├── setup.py
├── README.md
├── tests/
│   ├── verify_local.py          # CPU golden 自洽检查（无需 NPU）
│   ├── verify_npu.py            # 950PR：eager 路径索引合法性 / 精度
│   └── verify_graph_npu.py      # 950PR：graph 路径精度 / fused kernel（本次新增）
└── flashprefill_npu/
    ├── __init__.py              # 导出 FlashPrefill / SparseIndex / welm_graph_sparse_attention
    ├── types.py                 # SparseIndex 数据结构
    ├── prefill.py               # eager 顶层 API：构造 / __call__ / index_select / block_sparse_attention
    ├── index.py                 # V2 五步索引链 + build_block_sparse_index_fast
    ├── backends/                # eager attention backend 注册表
    │   ├── fia.py               # 默认：torch_npu.npu_fused_infer_attention_score
    │   ├── ascendc.py           # 原生 Ascend C 替换点（预留）
    │   └── registry.py
    ├── graph/                   # capture-safe graph 路径（本次新增）
    │   ├── sparse.py            # welm_graph_sparse_attention：纯 device tensor，可图捕获
    │   ├── fused.py             # 可选 Triton 融合计算 kernel
    │   └── select.py            # 可选 Triton Quest 融合选块 kernel
    ├── reference.py             # 纯 torch golden
    ├── backward.py              # 反向 golden
    └── docs/spec.md             # 算子规格与算法链映射
```

### 仓库 B：sglang-welm（分支 `welm45-vl-flashperfill`）

| commit | 内容 |
|--------|------|
| `25d00d3dc` | 回退树内 3 个算子实现，`flashprefill_backend.py` 瘦身为适配层并指向独立包（eager 路径） |
| `ea2bb3be9` | 恢复 graph 路径 override，core 计算委托独立包 `welm_graph_sparse_attention` |

备份 tag：`backup/pre-flashprefill-rollback-20261211_170010`（指向回退前 HEAD `e754c9b76`），随时可恢复。

---

## 三、SGLang 侧适配了什么、怎么适配（重点）

### 3.1 结论

**是的，已在 SGLang 代码中完成适配。** 适配方式是"厚适配层 + 薄接入"：

- 算子实现（kernel）**全部移出** SGLang 源码树，集中于 `sgl-kernel-npu` 的独立包；
- SGLang 侧保留一个 backend 适配层 `flashprefill_backend.py`，负责把 SGLang 的 ForwardBatch / layer / KV cache 结构转换成独立包要求的 device tensor 接口，并处理降级；
- 通过继承（subclass）现有 ascend fallback backend 吸收所有 SGLang 版本 API 差异。

### 3.2 逐项改动

#### 1) 删除树内算子实现（3 个文件）

从 `python/sglang/srt/layers/attention/` 移除（已移入废纸篓 `~/.Trash/sglang_flashprefill_impl_20261211_170334`，可恢复）：

| 文件 | 原行数 | 原职责 |
|------|--------|--------|
| `flashprefill_npu.py` | 347 | 树内 FlashPrefill eager 实现 |
| `flashprefill_fused.py` | 629 | graph 模式融合 Triton kernel |
| `flashprefill_select.py` | 204 | graph 模式 Quest 选块 Triton kernel |

3 个文件共 1180 行，全部删除；树内不再有 kernel 源码。

#### 2) 重写 `flashprefill_backend.py`（适配层）

结构：**继承** fallback backend（`AscendAttnBackend` 等，通过 `_resolve_fallback_cls()` 探测），只 override 必要方法；其余（decode、SWA、dense、graph Capture/Replay 机制、`get_kv_buffer` 等）全部继承 fallback。这样吸收各版本 SGLang 的 API 差异。

关键 import（唯一外部依赖，指向独立包）：

```python
from flashprefill_npu import FlashPrefill, welm_graph_sparse_attention
```

**eager 路径**（override `forward_extend`）：

- `_should_sparse()`：判断是否走稀疏——dense 模式强制关闭；非 extend 不走；SWA 层不走；layer < `full_attention_layers` 不走；q 长度 ≤ `min_sparse_q_len` 不走；
- `init_forward_metadata()`：先调 fallback 的 metadata（decode/SWA/全注意力层需要），再为 extend 构建专属 `FlashPrefillMetadata`（cache_seqlens、page_table 从 `req_to_token` 按 `page_size` 折页、`cu_seqlens_q`、`q_lens_list`）；
- `forward_extend()`：把本步 K/V 写入 paged pool，取 key/value cache，调用 `FlashPrefill(...)`，处理 MoE a2a padding 行，写回 `_attn_output`；
- 任何异常 → 打 warning 并降级 `super().forward_extend`（dense upper bound）。

**graph / cudagraph 路径**（本次新增恢复，对应 commit `ea2bb3be9`）：

- `_welm_p2_enabled()`：`FLASHPREFILL_PHASE2` 开关；
- `_forward_welm_flash_attention()`：由 `welm_prefill_graph.py:844` 调用。当满足 `graph_metadata 非 None && 非 mirror && PHASE2 开 && 非 dense 模式 && 非 SWA 层 && layer_id ≥ full_attention_layers && tokens ≥ FLASHPREFILL_P2_MIN_BUCKET` 时走 graph sparse；否则继承 fallback 的 dense；
- `_forward_welm_graph_sparse()`：纯 glue——把 graph metadata（`block_tables`、`welm_flash_seqused_q/kv`）、K/V cache view 成 `(pages, page, h_kv, d)`，从 env 读取 k_eff/sink/window/last_n/row_tile/stat_chunk/fused 等参数，调用独立包的 `welm_graph_sparse_attention(...)`，再把输出 reshape 回 `(padded_tokens, h_q*v_head_dim)`；
- 同样保留 try/except → dense 降级。

**工厂**：`create_flashprefill_backend_from_env(model_runner)` 从环境变量读参数构造 `FlashPrefillAttnBackend`（server_args.py 未改）。

### 保留的 SGLang 接入 glue（4 处，未改动）

| 文件 | 作用 |
|------|------|
| `attention_registry.py:485` | `@register_attention_backend("flashprefill")` → `create_flashprefill_backend_from_env` |
| `server_args.py:10046` | `ATTENTION_BACKEND_CHOICES.append("flashprefill")` 让 `--attention-backend flashprefill` 合法 |
| `hardware_backend/npu/utils.py:47` | NPU 默认值 pin |
| `layers/attention/hybrid_attn_backend.py` | 白名单 delegate `create_welm_prefill_graph_metadata` 等 WeLM 专属成员 |

---

## 四、可恢复性与验证状态

- 回退前备份 tag：`backup/pre-flashprefill-rollback-20261211_170010`（指向 `e754c9b76`），可随时恢复原 SGLang 树内实现；
- 被删的 3 个实现文件在 `~/.Trash/sglang_flashprefill_impl_20261211_170334`；
- 全部改动文件通过 `py_compile`；独立包无任何 sglang import；
- 提交身份均为 `Rechal_Feng <69285071+yuqingfeng-tech@users.noreply.github.com>`，无 AI 署名；
- **尚未在 NPU 上编译 / 跑数值**：开发机是 Mac，无 torch/CANN/NPU。这是依据规格编写的首版实现，Triton kernel 的 tile/dtype/cbuf 参数与 FIA 签名需在 950PR 上实测调整。

---

## 五、服务器上如何验证

### 5.1 环境准备

在 950PR 上（假设代码分别在 `<K>=sgl-kernel-npu`、`<W>=sglang-welm`）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0     # 按需选择 NPU 卡
# 确认 torch_npu / triton-ascend 可导入
python3 -c "import torch, torch_npu, triton; print(torch.__version__, torch.npu.is_available())"
```

### 5.2 安装独立包

```bash
cd <K>/python/flashprefill_npu
pip install -e .
# 或验证时直接 PYTHONPATH=. ，无需安装
```

### 5.3 第一阶段：算子级精度验证（不涉及 SGLang 服务）

```bash
cd <K>/python/flashprefill_npu

# eager 路径：索引 CSR 合法性 + sparse vs dense 精度
PYTHONPATH=. python3 tests/verify_npu.py

# graph 路径：welm_graph_sparse_attention 精度 + 形状 + padding 行
PYTHONPATH=. python3 tests/verify_graph_npu.py
```

产物：`tests/verify_npu_results.json`、`tests/verify_graph_npu_results.json`。
期望：`[PASS]` 且 `max_rel_error` 在可接受范围（fp16 通常 < 1e-2）；若报错栈，把完整输出贴回。

**可选：验证融合 kernel**（默认跳过，先跑通纯 torch 路径再开）：

```bash
FLASHPREFILL_FUSED=1 FLASHPREFILL_SELECT_FUSED=1 \
  PYTHONPATH=. python3 tests/verify_graph_npu.py
```

### 5.4 第二阶段：SGLang 服务端到端验证

```bash
# 让 SGLang 能 import 独立包（二选一）
pip install -e <K>/python/flashprefill_npu
export PYTHONPATH=<K>/python/flashprefill_npu:$PYTHONPATH

# 启动服务（用 flashprefill backend）
cd <W>
python3 -m sglang.launch_server \
  --model-path <WeLM-VL 模型路径> \
  --attention-backend flashprefill \
  --page-size 64 \
  --port 30000
```

关键日志（启动时应出现）：

```
[flashprefill-npu] fallback backend = ...
[flashprefill-npu] backend ready: ... full_attention_layers=... min_sparse_q_len=...
```

对应参数（全部通过环境变量，server_args.py 未改）：

| 变量 | 默认 | 含义 |
|------|------|------|
| `FLASHPREFILL_ATTENTION_SINK` | 2 | 强制保留的首部块数 |
| `FLASHPREFILL_WINDOW` | 4 | q 块附近的滑动窗口块数 |
| `FLASHPREFILL_LAST_N_BLOCKS` | 2 | 强制保留的尾部块数 |
| `FLASHPREFILL_ABS_THRESHOLD` | 1.0 | eager 索引阈值 α |
| `FLASHPREFILL_KEEP_RATIO` | 0.05 | graph 路径选块比例 |
| `FLASHPREFILL_FULL_ATTENTION_LAYERS` | 0 | 前 N 层走 dense |
| `FLASHPREFILL_MIN_SPARSE_Q_LEN` | 4096 | eager 稀疏触发的最小 q 长度 |
| `FLASHPREFILL_PHASE2` | 0 | 设为 1 启用 graph sparse 路径 |
| `FLASHPREFILL_P2_MIN_BUCKET` | 8192 | graph 路径触发的 token 阈值 |
| `WELM_FP_NPU_DENSE` | 0 | 设为 1 强制 dense（对照基线） |

### 5.5 第三阶段：graph 路径专项验证

```bash
export FLASHPREFILL_PHASE2=1
export FLASHPREFILL_P2_MIN_BUCKET=8192
# 重启服务，用 welm prefill graph 跑 prefill，观察日志中 graph sparse 是否激活
# 期望日志（激活时）：
#   [flashprefill-npu] graph sparse active: T=... k_eff=.../... layer=... sinks=on/off
# 若触发降级会看到：
#   [flashprefill-npu] graph sparse failed -> dense: ...
```

对照实验建议：

1. `WELM_FP_NPU_DENSE=1` 跑一遍（纯 dense 基线，记录 E2E）；
2. 默认 eager sparse 跑一遍；
3. `FLASHPREFILL_PHASE2=1` graph sparse 跑一遍；
4. 对比 GPQA / MathVision 精度（`gpqa_eval.py` / `mathvision_eval.py`）与 c=5 平均 E2E，确认 < 3000ms 目标。

### 5.6 反馈

把以下内容贴回，据此修 kernel 参数 / FIA 签名：

- `verify_npu_results.json`、`verify_graph_npu_results.json` 全文；
- 任何报错栈（尤其 Triton 编译错误含 "out of resource: shared memory / UB" 的）；
- graph 路径是否出现 "graph sparse failed -> dense" 降级日志。
