# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
#
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#     http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Capture-safe top-k sparse prefill attention for WeLM prefill CUDA graph.

This is the graph-mode counterpart of the eager ``FlashPrefill`` path. It is
entirely device-side (no ``.item()`` / host sync, static shapes) so it can be
captured inside the WeLM prefill graph and replayed. Selection uses the Quest
two-vector proxy; compute is either a pure-torch gather path (default) or an
opt-in fused Triton kernel. Sink logits compete in the softmax denominator
exactly and are excluded from the numerator.

SGLang only supplies device tensors via the backend adapter; no SGLang import
lives in this module.
"""
from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

# ---- lazy kernel loaders (avoid importing triton at package import) ----
_FUSED_FN = None
_SELECT_FN = None


def _get_fused_fn():
    global _FUSED_FN
    if _FUSED_FN is None:
        from .fused import fused_graph_sparse_attention
        _FUSED_FN = fused_graph_sparse_attention
    return _FUSED_FN


def _get_select_fn():
    global _SELECT_FN
    if _SELECT_FN is None:
        from .select import quest_select_fused
        _SELECT_FN = quest_select_fused
    return _SELECT_FN


def _select_enabled() -> bool:
    return os.environ.get("FLASHPREFILL_SELECT_FUSED", "0") == "1"


def welm_graph_sparse_attention(
    q,            # (T, h_q, d)  packed tokens incl. pad rows, request order
    k_cache,      # (pages, page, h_kv, d)
    v_cache,      # (pages, page, h_kv, dv)
    block_table,  # (Bmax, NB)  int32 device page table, in-place updated pre-replay
    seqused_q,    # (Bmax,) int32 per-request q length E_i (pad=0)
    seqused_kv,   # (Bmax,) int32 per-request kv length (pad=0)
    scale,        # float
    k_eff,        # int static topk block count (per capture bucket, replay constant)
    sink_logits=None,  # (h_kv, gqa) fp32 per-head sink logit, or None
    sink=2,       # forced head blocks
    window=4,     # sliding window (blocks) around the q block
    last_n=2,     # forced tail blocks
    row_tile=256, # q rows per tile (memory / graph-node tradeoff)
    stat_chunk=128,  # NB column chunk for block statistics gather
    fused=False,  # M4: swap the compute section, keep the Quest selection
    fused_q_block=16,
):
    """Capture-safe topk sparse prefill attention (WeLM prefill graph).

    Math: unselected-block softmax weight is exactly 0; block-level
    visibility (blk_first <= qpos and col < nb_r) + token-level visibility
    (kpos <= qpos) double-guarantee causality. Sink logits (if given) compete
    in the softmax denominator exactly and are excluded from the output,
    matching the dense sinks kernel semantics.
    All device tensors, no .item()/host sync, static shapes -> capturable.
    GQA convention (same as eager _attend_request): head = kv*gqa + g.
    Returns (T, h_q, dv), dtype = q.dtype; invalid rows output 0.
    """
    device = q.device
    T, h_q, d = q.shape
    Bmax, NB = block_table.shape
    page = k_cache.shape[1]
    h_kv = k_cache.shape[2]
    dv = v_cache.shape[-1]
    gqa = h_q // h_kv

    # ---- token -> request mapping (device side) ----
    cu_q = torch.nn.functional.pad(
        torch.cumsum(seqused_q.to(torch.int64), dim=0), (1, 0)
    )                                                  # (Bmax+1,)
    t_idx = torch.arange(T, device=device, dtype=torch.int64)
    tok_req = torch.searchsorted(cu_q[1:], t_idx, right=True)
    tok_req = tok_req.clamp(max=Bmax - 1)
    pos_in_req = t_idx - cu_q[tok_req]
    q_len_r = seqused_q.to(torch.int64)[tok_req]       # (T,)
    kv_len_r = seqused_kv.to(torch.int64)[tok_req]     # (T,)
    valid_q = (q_len_r > 0) & (pos_in_req < q_len_r)
    # absolute position of q inside its request = kv_len - q_len + pos_in_req
    qpos = kv_len_r - q_len_r + pos_in_req             # (T,)

    nb_r = (kv_len_r + page - 1) // page               # (T,)
    bt64 = block_table.to(torch.int64).clamp(min=0)    # (Bmax, NB)

    # ---- block statistics (Quest two-vector), NB chunked to bound memory ----
    # Fix (v5): v4 reduced chunks with element-wise torch.maximum, collapsing
    # all chunks into the first stat_chunk columns (shape clash "512 vs 128"
    # downstream, and silently wrong cross-chunk stats). Gather per chunk to
    # bound peak memory, amax/amin per chunk, then torch.cat back to NB cols.
    k_max_parts = []
    k_min_parts = []
    for c0 in range(0, NB, stat_chunk):
        c1 = min(c0 + stat_chunk, NB)
        pc = bt64[:, c0:c1].reshape(-1)                # (Bmax*chunk,)
        kc = k_cache[pc].reshape(Bmax, c1 - c0, page, h_kv, d)
        k_max_parts.append(kc.amax(dim=2).float())     # (Bmax, chunk, h_kv, d)
        k_min_parts.append(kc.amin(dim=2).float())
    k_max = torch.cat(k_max_parts, dim=1)              # (Bmax, NB, h_kv, d)
    k_min = torch.cat(k_min_parts, dim=1)
    km_all = k_max.permute(0, 2, 1, 3).to(q.dtype)     # (Bmax, h_kv, NB, d)
    kn_all = k_min.permute(0, 2, 1, 3).to(q.dtype)

    blk_first = torch.arange(NB, device=device, dtype=torch.int64) * page
    n_blks = torch.arange(NB, device=device, dtype=torch.int64)[None, :]
    kv_off = torch.arange(page, device=device, dtype=torch.int64)

    qg = q.view(T, h_kv, gqa, d)                       # kv-major grouping
    out = torch.empty((T, h_q, dv), dtype=q.dtype, device=device)
    select_done = False
    if fused:
        # unchanged Quest selection is handed to the fused compute kernel;
        # -1 marks slots that were not selected.
        topk_rows = torch.full(
            (T, h_kv, k_eff), -1, dtype=torch.int32, device=device
        )
        if _select_enabled():
            # Fused Quest selection kernel: replaces the torch scorer chain.
            # Any failure leaves topk_rows at -1 and falls back to the loop
            # below, so behaviour is identical to the proven torch path.
            try:
                topk_rows = _get_select_fn()(
                    q, k_cache, block_table, seqused_q, seqused_kv, k_eff,
                    sink=int(os.environ.get("FLASHPREFILL_ATTENTION_SINK", "2")),
                    window=int(os.environ.get("FLASHPREFILL_WINDOW", "4")),
                    last_n=int(os.environ.get("FLASHPREFILL_LAST_N_BLOCKS", "2")),
                )
                select_done = True
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[flashprefill-select] fused select failed -> torch: %r", e
                )

    rt = max(1, int(row_tile))
    for s in range(0, T, rt):
        if fused and select_done:
            break  # selection already produced on device by the fused kernel
        e = min(s + rt, T)
        n = e - s
        tr = tok_req[s:e]                              # (n,)
        qpr = qpos[s:e]                                # (n,)
        vqr = valid_q[s:e]
        q_t = qg[s:e]                                  # (n, h_kv, gqa, d)

        # ---- per-row request gather, then per-block proxy scores ----
        nb_row = nb_r[tr]                              # (n,)
        km_r = km_all[tr]                              # (n, h_kv, NB, d)
        kn_r = kn_all[tr]                              # (n, h_kv, NB, d)
        sc_sel = torch.einsum("nhgd,nhkd->nhkg", torch.relu(q_t), km_r)
        sc_sel = sc_sel + torch.einsum(
            "nhgd,nhkd->nhkg", torch.relu(-q_t), kn_r
        )                                              # (n, h_kv, NB, gqa)

        # ---- visibility + forced-keep blocks (block axis = dim 2) ----
        vis_blk = (qpr[:, None] >= blk_first[None, :]) & (n_blks < nb_row[:, None])
        sc_sel = sc_sel.float().masked_fill(
            ~vis_blk[:, None, :, None], float("-inf")
        )
        forced = torch.zeros((n, NB), dtype=torch.bool, device=device)
        sk = min(int(sink), NB)
        if sk > 0:
            forced[:, :sk] = True
        if int(last_n) > 0:
            lo = (nb_row - int(last_n)).clamp(min=0)[:, None]
            forced |= (n_blks >= lo) & (n_blks < nb_row[:, None])
        if int(window) > 0:
            qblk = qpr // page
            wlo = (qblk - int(window)).clamp(min=0)[:, None]
            whi = qblk + int(window)
            forced |= (n_blks >= wlo) & (n_blks <= whi[:, None]) & (
                n_blks < nb_row[:, None]
            )
        forced = forced & vis_blk                      # (n, NB)
        sc_sel = sc_sel.masked_fill(forced[:, None, :, None], 1.0e30)

        # ---- topk block selection (per kv head, gqa shared via max) ----
        sc_kv = sc_sel.max(dim=3).values               # (n, h_kv, NB)
        top_idx = torch.topk(sc_kv, k=k_eff, dim=-1).indices   # (n, h_kv, k_eff)

        if fused:
            topk_rows[s:e] = top_idx
            continue  # compute section swapped for the fused kernel

        # ---- gather selected pages (per-head correct: take the row's own
        # head from the gathered page, which carries ALL kv heads) ----
        row_bt = bt64[tr]                              # (n, NB)
        flat_idx = top_idx.reshape(n, h_kv * k_eff)
        sel_pages = torch.gather(row_bt, 1, flat_idx).reshape(n, h_kv, k_eff)
        sp = sel_pages.reshape(-1).clamp(min=0)
        # k_cache[sp] -> (n*h_kv*k_eff, page, h_kv, d); head axis j of the
        # output must read cache head j (diagonal), not broadcast all heads.
        k_full = k_cache[sp].reshape(n, h_kv, k_eff, page, h_kv, d)
        v_full = v_cache[sp].reshape(n, h_kv, k_eff, page, h_kv, dv)
        if h_kv == 1:
            # The cache contains only head 0, so the head gather is an
            # identity. Reuse the selected-page storage without a copy.
            k_sel = k_full.view(n, 1, k_eff * page, d)
            v_sel = v_full.view(n, 1, k_eff * page, dv)
        else:
            # gather(dim=4) requires index to have the SAME ndim as input (6D):
            # shape (n, h_kv, k_eff, page, 1, d) with value j along dim 4 for
            # every (n, h_kv=j, ...) -> diagonal per-head pick, then squeeze.
            j_idx = (
                torch.arange(h_kv, device=device)
                .view(1, h_kv, 1, 1, 1, 1)
                .expand(n, h_kv, k_eff, page, 1, d)
            )
            k_sel = k_full.gather(4, j_idx).squeeze(4).reshape(n, h_kv, k_eff * page, d)
            j_idx_v = j_idx[..., :dv]
            v_sel = v_full.gather(4, j_idx_v).squeeze(4).reshape(n, h_kv, k_eff * page, dv)

        # ---- token-level causal visibility ----
        # top_idx (n,h_kv,k_eff) -> unsqueeze to (n,h_kv,k_eff,1); kv_off
        # (page,) broadcasts on the last axis -> (n,h_kv,k_eff,page)
        kpos = top_idx.unsqueeze(-1) * page + kv_off
        vis_tok = (kpos <= qpr[:, None, None, None]).reshape(n, h_kv, 1, k_eff * page)

        # ---- attention over selected blocks (+ exact sink in denominator) ----
        sc2 = torch.einsum("nhgd,nhkd->nhgk", q_t, k_sel).float() * scale
        sc2 = sc2.masked_fill(~vis_tok, float("-inf"))
        if sink_logits is not None:
            sl = sink_logits[None, :, :, None]         # (1, h_kv, gqa, 1)
            lse = torch.logsumexp(sc2, dim=-1, keepdim=True)
            lse = torch.logaddexp(lse, sl)
            probs = torch.exp(sc2 - lse)
        else:
            probs = torch.softmax(sc2, dim=-1)
        probs = probs.to(q.dtype)
        o = torch.einsum("nhgk,nhkd->nhgd", probs, v_sel)   # (n, h_kv, gqa, dv)
        o = o.reshape(n, h_q, dv)
        out[s:e] = torch.where(
            vqr[:, None, None], o, torch.zeros_like(o)
        )
    if fused:
        # The v5 gather + torch attention block was skipped above; run the
        # fused Triton kernel on the exact same topk indices instead.
        out = _get_fused_fn()(
            q,
            k_cache,
            v_cache,
            block_table,
            seqused_q,
            seqused_kv,
            topk_rows,
            scale,
            sink_logits=sink_logits,
            q_block=fused_q_block,
        )
    return out

__all__ = ["welm_graph_sparse_attention"]
