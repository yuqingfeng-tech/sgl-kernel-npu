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

"""Backward path for FlashPrefill V2 block-sparse attention.

V2 keeps a separate backward index (``bwd_block_sparse_cu/idx``,
``flash_block_sparse_bwd_index.py``) and a dedicated bwd kernel.  This module
provides a torch golden backward that mirrors the forward gather and is used
both as the correctness reference and as the fallback until a fused NPU bwd
kernel lands (the ``ascendc`` backend slot).

Scope: non-FP8, non-mean-correction path.  Unsupported combinations should be
rejected by the caller rather than silently degrading.
"""
from __future__ import annotations

import torch

NEG_INF = -1.0e30
TAG_MASK = (1 << 20) - 1


def build_bwd_index(fwd_cu, fwd_idx):
    """Derive the backward CSR from the forward CSR (same selected blocks)."""
    return fwd_cu.clone(), fwd_idx.clone()


def sparse_attention_backward(
    grad_out, q,
    k_cache, v_cache, page_table, cache_seqlens,
    csr_cu, csr_idx, q_tile_bounds, total_q_tiles,
    n_sub, page_size, h_kv, scale, causal=True,
):
    """Compute dq / dk / dv over CSR-selected blocks (torch golden / fallback).

    ``q_tile_bounds``: list of ``(q_start, q_end, tile_id, req, qpos0)`` (same as
    the forward backend).  ``csr_cu`` uses ``seg = kh*total_q_tiles + tile_id``.
    """
    total_q, h_q, d = q.shape
    gqa = h_q // h_kv
    dv = v_cache.shape[-1]
    dev = q.device
    dq = torch.zeros_like(q)
    max_kv = int(cache_seqlens.max()) if cache_seqlens.numel() else 0
    dk = torch.zeros((max_kv, h_kv, d), dtype=q.dtype, device=dev)
    dv_out = torch.zeros((max_kv, h_kv, dv), dtype=q.dtype, device=dev)

    for q_start, q_end, tile_id, req, qpos0 in q_tile_bounds:
        q_tile = q[q_start:q_end]
        go_tile = grad_out[q_start:q_end]
        kv_len = int(cache_seqlens[req])
        table_row = page_table[req].long()

        for kh in range(h_kv):
            seg = kh * total_q_tiles + tile_id
            lo, hi = int(csr_cu[seg]), int(csr_cu[seg + 1])
            ids = (csr_idx[lo:hi].long() & TAG_MASK)
            ids = torch.unique(ids)
            if ids.numel() == 0:
                continue
            tok = (ids[:, None] * 64 + torch.arange(64, device=dev)[None, :]).reshape(-1)
            tok = tok[tok < kv_len]
            if tok.numel() == 0:
                continue
            page_idx = tok // page_size
            token_off = tok % page_size
            phys = table_row[page_idx].clamp(min=0)
            ks = k_cache[phys, token_off, :, :]   # [n, h_kv, d]
            vs = v_cache[phys, token_off, :, :]   # [n, h_kv, dv]

            q_kh = q_tile[:, kh * gqa:(kh + 1) * gqa, :].float()
            go_kh = go_tile[:, kh * gqa:(kh + 1) * gqa, :].float()
            ks_f = ks[:, kh:kh + 1, :].float().repeat_interleave(gqa, dim=1)
            vs_f = vs[:, kh:kh + 1, :].float().repeat_interleave(gqa, dim=1)
            scores = torch.einsum("qhd,lhd->hql", q_kh, ks_f) * scale
            if causal:
                k_abs = tok
                vis = k_abs[None, :] <= (int(qpos0) + torch.arange(q_end - q_start, device=dev))[:, None]
                scores = scores.masked_fill(~vis[None, :, :], NEG_INF)
            probs = torch.softmax(scores, dim=-1)

            dP = torch.einsum("qhd,lhd->hql", go_kh, vs_f)
            dS = probs * (dP - (probs * dP).sum(dim=-1, keepdim=True)) * scale
            dq_kh = torch.einsum("hql,lhd->qhd", dS, ks_f)
            dks = torch.einsum("hql,qhd->lhd", dS, q_kh)
            dvs = torch.einsum("hqp,qhd->lhd", probs, go_kh)

            dq[q_start:q_end, kh * gqa:(kh + 1) * gqa, :] += dq_kh.to(q.dtype)
            dk.index_add_(0, tok, dks.to(q.dtype)[:, kh:kh + 1, :].expand(-1, h_kv, -1) / h_kv)
            dv_out.index_add_(0, tok, dvs.to(q.dtype)[:, kh:kh + 1, :].expand(-1, h_kv, -1) / h_kv)

    return dq, dk, dv_out


__all__ = ["build_bwd_index", "sparse_attention_backward"]
