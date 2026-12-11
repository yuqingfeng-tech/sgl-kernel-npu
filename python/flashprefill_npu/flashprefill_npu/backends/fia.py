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

"""FIA (torch_npu fused infer attention) backend for block-sparse prefill.

Semantics (FlashPrefill V2, arXiv:2608.19758, num_splits=1):

  Each Q tile is one independent softmax over its CSR-selected K blocks.  For a
  (Q tile, KV head) pair we gather only the selected physical K/V pages into a
  compact contiguous buffer and issue ONE FIA call.  This preserves the V2
  "physical jump" (unselected blocks are never read) without a cross-tile LSE
  merge, which would only be needed for split-K (num_splits > 1).

The CSR holds logical 64-token tile ids (tail length in high bits).  A tile id
maps to KV tokens ``[tile_id*64, tile_id*64 + 64)``; the physical page is
resolved through ``page_table[req, token // page_size]``.  Causal visibility is
enforced with an explicit token-level attention mask built from absolute
positions -- no host sync, no reliance on the index stage's coarse block mask.
"""
from __future__ import annotations

import math

import torch

try:
    import torch_npu  # noqa: F401

    _HAS_TORCH_NPU = True
except ImportError:
    _HAS_TORCH_NPU = False

from .registry import register_backend

NEG_INF = -1.0e30
TAG_MASK = (1 << 20) - 1
PHYSICAL_TILE = 64  # V2 physical tile size (tokens), independent of k_block_n


def _run_fia(q, k, v, scale, atten_mask, num_heads, num_kv_heads):
    """FIA on contiguous K/V in TND layout -> [q_len, num_heads, dv]."""
    if not _HAS_TORCH_NPU:
        # CPU golden path (used by local correctness tests on dev machines).
        scores = torch.einsum("qhd,lhd->hql", q.float(), k.float()) * scale
        if atten_mask is not None:
            scores = scores.masked_fill(~atten_mask[None, :, :], NEG_INF)
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("hql,lhd->qhd", probs, v.float()).to(q.dtype)

    kwargs = dict(
        query=q,
        key=k,
        value=v,
        scale=scale,
        num_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        input_layout="TND",
        sparse_mode=0,
    )
    if atten_mask is not None:
        kwargs["atten_mask"] = atten_mask
        kwargs["sparse_mode"] = 2  # explicit mask
    return torch_npu.npu_fused_infer_attention_score(**kwargs)[0]


def _gather_selected_kv(k_cache, v_cache, page_table_row, req, tile_ids, kv_len):
    """Gather CSR-selected tiles -> contiguous K/V + absolute token positions.

    Returns ``(k, v, k_abs)`` with k/v of shape ``[n_tiles*64, H_kv, D]`` and
    k_abs ``[n_tiles*64]``.  Tokens beyond ``kv_len`` are zeroed and given a
    sentinel position so the causal mask always excludes them.
    """
    device = k_cache.device
    page_size = k_cache.shape[1]
    h_kv = k_cache.shape[2]
    d_k = k_cache.shape[-1]
    d_v = v_cache.shape[-1]

    empty_k = torch.empty((0, h_kv, d_k), device=device, dtype=k_cache.dtype)
    empty_v = torch.empty((0, h_kv, d_v), device=device, dtype=v_cache.dtype)
    empty_abs = torch.empty((0,), device=device, dtype=torch.int64)
    if tile_ids.numel() == 0:
        return empty_k, empty_v, empty_abs

    ids = torch.flip(tile_ids.long() & TAG_MASK, dims=(0,))
    token_starts = ids * PHYSICAL_TILE
    valid_tile = token_starts < kv_len
    if not bool(valid_tile.any()):
        return empty_k, empty_v, empty_abs
    token_starts = token_starts[valid_tile]

    off = torch.arange(PHYSICAL_TILE, device=device, dtype=torch.int64)
    tok = token_starts[:, None] + off[None, :]  # [n_tiles, 64]
    valid_tok = tok < kv_len
    tok_clamped = tok.clamp(max=kv_len - 1)
    page_idx = tok_clamped // page_size
    token_off = tok_clamped % page_size
    phys = page_table_row[page_idx].to(torch.int64).clamp(min=0)

    k = k_cache[phys, token_off, :, :]  # [n_tiles, 64, H_kv, D_k]
    v = v_cache[phys, token_off, :, :]  # [n_tiles, 64, H_kv, D_v]
    mask = valid_tok[:, :, None, None]
    k = torch.where(mask, k, torch.zeros_like(k))
    v = torch.where(mask, v, torch.zeros_like(v))

    k_abs = tok.masked_fill(~valid_tok, torch.iinfo(torch.int64).max)
    return (
        k.reshape(-1, h_kv, d_k),
        v.reshape(-1, h_kv, d_v),
        k_abs.reshape(-1),
    )


def _mean_correction(q_tile, k_mean_unsel, v_mean_unsel, scale, k_block_n, h_kv, gqa):
    """Sol-Attn pseudo-block for unselected blocks (V2 docs 11.2 / 12.2).

    ``k_mean_unsel`` / ``v_mean_unsel``: ``[h_kv, n_unsel, D]``.  One mean vector
    represents a whole block; logit shift is log2(k_block_n)/scale.  Returns
    (numerator, denominator) shaped ``[h_kv, t*gqa, D]`` / ``[h_kv, t*gqa, 1]``.
    """
    if k_mean_unsel is None or k_mean_unsel.shape[1] == 0:
        return None, None
    t, h_q, d = q_tile.shape
    q_pack = q_tile.reshape(t, h_kv, gqa, d).permute(1, 0, 2, 3).reshape(h_kv, t * gqa, d)
    shift = math.log2(k_block_n) / scale
    logits = torch.einsum("hrd,hnd->hrn", q_pack.float(), k_mean_unsel.float()) * scale + shift
    m = logits.amax(dim=-1, keepdim=True)
    w = torch.exp(logits - m)
    num = torch.einsum("hrn,hnd->hrd", w, v_mean_unsel.float())
    den = w.sum(dim=-1, keepdim=True)
    return num, den


def sparse_attention(
    q, k_cache, v_cache, page_table, cache_seqlens,
    csr_cu, csr_idx, q_tile_bounds, total_q_tiles,
    n_sub, page_size, h_kv, scale, *,
    sinks=None, sink_logits=None, k_mean=None, v_mean=None,
    k_descale=1.0, v_descale=1.0,
    use_mean_correction=False, causal=True, k_block_n=64,
):
    """Sparse attention for all requests (num_splits=1).

    ``q_tile_bounds``: list of ``(q_start, q_end, tile_id, req, qpos0)``.
    ``csr_cu``: ``[h_kv * total_q_tiles + 1]`` CSR row pointers.
    ``csr_idx``: packed logical tile ids (tail length in high bits).
    """
    total_q, h_q, d = q.shape
    if h_q % h_kv != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    gqa = h_q // h_kv
    dv = v_cache.shape[-1]
    dev = q.device
    out = torch.empty((total_q, h_q, dv), dtype=q.dtype, device=dev)

    for q_start, q_end, tile_id, req, qpos0 in q_tile_bounds:
        q_tile = q[q_start:q_end]
        tlen = q_end - q_start
        kv_len = int(cache_seqlens[req])
        merged = torch.zeros((tlen, h_q, dv), dtype=torch.float32, device=dev)
        den = torch.zeros((tlen, h_q, 1), dtype=torch.float32, device=dev)
        any_kv = False

        for kh in range(h_kv):
            seg = kh * total_q_tiles + tile_id
            lo, hi = int(csr_cu[seg]), int(csr_cu[seg + 1])
            k, v, k_abs = _gather_selected_kv(
                k_cache, v_cache, page_table[req], req, csr_idx[lo:hi], kv_len
            )
            if k.shape[0] == 0:
                continue
            if k_descale != 1.0:
                k = k * float(k_descale)
            if v_descale != 1.0:
                v = v * float(v_descale)

            atten_mask = None
            if causal:
                pos_q = torch.arange(tlen, device=dev, dtype=torch.int64) + int(qpos0)
                atten_mask = k_abs[None, :] <= pos_q[:, None]  # [t, k]

            q_kh = q_tile[:, kh * gqa:(kh + 1) * gqa, :]
            o = _run_fia(
                q_kh, k[:, kh:kh + 1, :], v[:, kh:kh + 1, :],
                scale, atten_mask, gqa, 1,
            )
            merged[:, kh * gqa:(kh + 1) * gqa, :] = o.float()
            den[:, kh * gqa:(kh + 1) * gqa, :] = 1.0
            any_kv = True

        if sinks is not None and sink_logits is not None:
            s = torch.sigmoid(sink_logits).reshape(1, h_q, 1).float()
            merged = merged + s * sinks[:tlen].float()
            den = den + s

        if use_mean_correction and k_mean is not None and v_mean is not None:
            num, cden = _mean_correction(
                q_tile, k_mean, v_mean, scale, k_block_n, h_kv, gqa
            )
            if num is not None:
                num_t = num.reshape(h_kv, tlen, gqa, dv).permute(1, 0, 2, 3).reshape(tlen, h_q, dv)
                cden_t = cden.reshape(h_kv, tlen, gqa, 1).permute(1, 0, 2, 3).reshape(tlen, h_q, 1)
                merged = merged + num_t
                den = den + cden_t

        if any_kv or sinks is not None:
            out[q_start:q_end] = (merged / den.clamp(min=1e-6)).to(q.dtype)

    return out


def dense_attention(q, k, v, scale, causal, num_heads, num_kv_heads):
    """Dense fallback using FIA over contiguous K/V (no index)."""
    atten_mask = None
    if causal:
        s = q.shape[0]
        l = k.shape[0]
        atten_mask = (
            torch.arange(l, device=q.device)[None, :]
            <= torch.arange(s, device=q.device)[:, None]
        )
    return _run_fia(q, k, v, scale, atten_mask, num_heads, num_kv_heads)


register_backend("fia", sparse_attention=sparse_attention, dense_attention=dense_attention)

__all__ = ["sparse_attention", "dense_attention"]
