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

"""FlashPrefill V2 sparse-index builder for Ascend NPU.

Port of the V2 index chain (arXiv:2608.19758 Algorithm 1 / source
``flash_block_sparse_index_triton.py``) to Triton-Ascend.

Five steps (same as CUDA V2):
  1. ``_fill_cu_q_tiles``  - Q tile batch boundaries from cu_seqlens_q + gqa
  2. ``_paged_k_mean``     - paged K -> per-logical-block mean (+ optional V mean)
  3. ``_score_select``     - single-pass exp2 scoring + alpha*max threshold
                             + sink/window/last forced keep
  4. torch.cumsum          - keep mask -> CSR row pointer (device-only)
  5. ``_compact_to_csr``   - logical block -> n_sub physical 64-token tiles

Numerics follow V2: s_log2 = dot(q, k_mean^T) * scale * log2(e);
E = sum_rows exp2(s_log2 - run_max); keep = E >= alpha * max(E) OR forced.

Ascend constraints honoured: int32 indices only; no cross-program sync
(compaction rank comes from a torch cumsum in the wrapper); fp32 accumulation;
shape-static grid dims for graph capturability.

CSR segment convention (shared with backends.fia): ``seg = kh*T + tile_id``
where ``T = total_q_tiles``.  ``keep`` is stored ``[tile, kh, n_blocks]`` and
reshaped to ``[T*h_kv, n_blocks]`` in kh-major order before cumsum.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from .types import SparseIndex

LOG2E = 1.4426950408889634
NEG_INF = -1.0e30
TAIL_TAG_SHIFT = 20  # e_tail tag occupies the high 12 bits of a CSR tile id


# ---------------------------------------------------------------------------
# Step 1: Q tile batch boundaries
# ---------------------------------------------------------------------------
@triton.jit
def _fill_cu_q_tiles_kernel(cu_seqlens_q_ptr, cu_q_tiles_ptr, TILE_M: tl.constexpr):
    """cu_q_tiles[b] = ceil((cu_seqlens_q[b+1]-cu_seqlens_q[b]) / TILE_M) cumsum."""
    b = tl.program_id(0)
    start = tl.load(cu_seqlens_q_ptr + b).to(tl.int32)
    end = tl.load(cu_seqlens_q_ptr + b + 1).to(tl.int32)
    tiles = (end - start + TILE_M - 1) // TILE_M
    tl.store(cu_q_tiles_ptr + b, tiles)


# ---------------------------------------------------------------------------
# Step 2: paged K mean pooling (and optional V mean)
# ---------------------------------------------------------------------------
@triton.jit
def _paged_k_mean_kernel(
    k_cache_ptr, v_cache_ptr, page_table_ptr, cache_seqlens_ptr,
    k_mean_ptr, v_mean_ptr,
    NB: tl.constexpr, H_KV: tl.constexpr, D: tl.constexpr, DV: tl.constexpr,
    PAGE: tl.constexpr, BLOCK_N: tl.constexpr, HAS_V: tl.constexpr,
    stride_ks, stride_kh, stride_kd,
    stride_vs, stride_vh, stride_vd,
    stride_ptb, stride_pt,
):
    """Mean-pool K/V over each logical k_block_n block.

    Grid (BS, H_KV, NB); one program = (request, kv_head, logical block).
    Output k_mean [BS,H_KV,NB,D] / v_mean [BS,H_KV,NB,DV] in fp32.
    """
    req = tl.program_id(0)
    kh = tl.program_id(1)
    blk = tl.program_id(2)
    kv_len = tl.load(cache_seqlens_ptr + req).to(tl.int32)
    lo = blk * BLOCK_N
    hi = tl.minimum(lo + BLOCK_N, kv_len)

    d_off = tl.arange(0, D)
    dv_off = tl.arange(0, DV)
    if lo >= kv_len:
        tl.store(k_mean_ptr + ((req * H_KV + kh) * NB + blk) * D + d_off,
                 0.0, mask=d_off < D)
        if HAS_V:
            tl.store(v_mean_ptr + ((req * H_KV + kh) * NB + blk) * DV + dv_off,
                     0.0, mask=dv_off < DV)
        return

    n_tok = (hi - lo).to(tl.float32)
    pg_first = lo // PAGE
    pg_last = (hi - 1) // PAGE
    off_p = tl.arange(0, PAGE)

    k_sum = tl.zeros((D,), dtype=tl.float32)
    if HAS_V:
        v_sum = tl.zeros((DV,), dtype=tl.float32)
    for pg in range(pg_first, pg_last + 1):
        pageno = tl.load(page_table_ptr + req * stride_ptb + pg * stride_pt).to(tl.int32)
        pageno = tl.maximum(pageno, 0)
        begin = tl.maximum(lo, pg * PAGE) - pg * PAGE
        end = tl.minimum(hi, (pg + 1) * PAGE) - pg * PAGE
        tok_ok = (off_p >= begin) & (off_p < end)
        k = tl.load(
            k_cache_ptr + pageno * stride_ks + kh * stride_kh
            + off_p[:, None] * stride_kd + d_off[None, :],
            mask=tok_ok[:, None] & (d_off[None, :] < D), other=0.0,
        ).to(tl.float32)
        k_sum += tl.sum(k, axis=0)
        if HAS_V:
            v = tl.load(
                v_cache_ptr + pageno * stride_vs + kh * stride_vh
                + off_p[:, None] * stride_vd + dv_off[None, :],
                mask=tok_ok[:, None] & (dv_off[None, :] < DV), other=0.0,
            ).to(tl.float32)
            v_sum += tl.sum(v, axis=0)

    tl.store(k_mean_ptr + ((req * H_KV + kh) * NB + blk) * D + d_off,
             k_sum / n_tok, mask=d_off < D)
    if HAS_V:
        tl.store(v_mean_ptr + ((req * H_KV + kh) * NB + blk) * DV + dv_off,
                 v_sum / n_tok, mask=dv_off < DV)


# ---------------------------------------------------------------------------
# Step 3: one-pass exp2 scoring + threshold + forced keep
# ---------------------------------------------------------------------------
@triton.jit
def _score_select_kernel(
    q_ptr, k_mean_ptr, energy_ptr, keep_ptr,
    req_idx_ptr, qpos_ptr, nb_row_ptr,
    NB: tl.constexpr, D: tl.constexpr, GQA: tl.constexpr, TILE_M: tl.constexpr,
    K_BLOCK_N: tl.constexpr, H_KV: tl.constexpr,
    SINK: tl.constexpr, WINDOW: tl.constexpr, LAST_N: tl.constexpr,
    ALPHA: tl.constexpr, SCALE_LOG2: tl.constexpr,
    BLOCK_R: tl.constexpr, BLOCK_NB: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Score one (q_tile, kv_head) against all K blocks, single fused pass.

    q is pre-packed by the wrapper to [tiles, H_KV, TILE_M*GQA, D] contiguous.
    Outputs energy [tiles,H_KV,NB] fp32 and keep [tiles,H_KV,NB] int32.
    """
    tile = tl.program_id(0)
    kh = tl.program_id(1)
    req = tl.load(req_idx_ptr + tile).to(tl.int32)
    nb = tl.load(nb_row_ptr + tile).to(tl.int32)
    qpos = tl.load(qpos_ptr + tile).to(tl.int32)
    q_rows = TILE_M * GQA

    off_nb = tl.arange(0, BLOCK_NB)
    off_d = tl.arange(0, BLOCK_D)
    run_max = tl.full((BLOCK_NB,), NEG_INF, dtype=tl.float32)
    energy = tl.zeros((BLOCK_NB,), dtype=tl.float32)

    for rb in range(0, q_rows, BLOCK_R):
        off_r = rb + tl.arange(0, BLOCK_R)
        q = tl.load(
            q_ptr + ((tile * H_KV + kh) * q_rows + off_r[:, None]) * D
            + off_d[None, :],
            mask=(off_r[:, None] < q_rows) & (off_d[None, :] < D), other=0.0,
        )
        for nb0 in range(0, NB, BLOCK_NB):
            nb_off = nb0 + off_nb
            k = tl.load(
                k_mean_ptr + ((req * H_KV + kh) * NB + nb_off[None, :]) * D
                + off_d[:, None],
                mask=(nb_off[None, :] < NB) & (off_d[:, None] < D), other=0.0,
            ).to(q.dtype)
            s = tl.dot(q, k).to(tl.float32) * SCALE_LOG2
            s = tl.where(nb_off[None, :] < NB, s, NEG_INF)
            m_new = tl.maximum(run_max, tl.max(s, axis=0))
            corr = tl.exp2(run_max - m_new)
            energy = energy * corr + tl.sum(tl.exp2(s - m_new[None, :]), axis=0)
            run_max = m_new

    energy = tl.where(off_nb < nb, energy, 0.0)
    mass_max = tl.max(energy, axis=0)
    threshold = ALPHA * mass_max

    block_first = off_nb * K_BLOCK_N
    vis = block_first <= qpos
    q_blk = qpos // K_BLOCK_N
    forced = (off_nb < SINK) | (off_nb >= nb - LAST_N) \
        | ((off_nb >= q_blk - WINDOW) & (off_nb <= q_blk + WINDOW))
    keep = ((energy >= threshold) | forced) & vis & (off_nb < nb)

    tl.store(energy_ptr + (tile * H_KV + kh) * NB + off_nb,
             energy, mask=off_nb < NB)
    tl.store(keep_ptr + (tile * H_KV + kh) * NB + off_nb,
             keep.to(tl.int32), mask=off_nb < NB)


# ---------------------------------------------------------------------------
# Step 5: expand logical blocks -> physical 64-token tiles with tail tag
# ---------------------------------------------------------------------------
@triton.jit
def _compact_to_csr_kernel(
    keep_ptr, rank_ptr, csr_cu_ptr, csr_idx_ptr, logical_idx_ptr,
    N_SUB: tl.constexpr, TAIL_TAG: tl.constexpr, BLOCK_NB: tl.constexpr,
):
    """Scatter kept logical blocks into CSR with n_sub physical tiles each.

    rank_ptr is cumsum(keep)-1 computed by the wrapper; csr_cu_ptr gives the
    segment start.  The last sub-tile of a kept block carries the tail tag.
    """
    seg = tl.program_id(0)
    lo = tl.load(csr_cu_ptr + seg).to(tl.int32)
    off = tl.arange(0, BLOCK_NB)
    rank = tl.load(rank_ptr + seg * BLOCK_NB + off)
    keep = tl.load(keep_ptr + seg * BLOCK_NB + off) != 0
    logical = tl.load(logical_idx_ptr + seg * BLOCK_NB + off)
    phys = logical * N_SUB
    tail = tl.where(off % N_SUB == (N_SUB - 1), TAIL_TAG, 0)
    tl.store(csr_idx_ptr + lo + rank, phys | tail, mask=keep & (rank >= 0))


# ---------------------------------------------------------------------------
# Wrapper helpers
# ---------------------------------------------------------------------------
def _pack_q_for_gqa(q_tile, h_kv, gqa):
    """Pack [T,H_Q,D] -> [H_KV,T*gqa,D] with pos(r)=floor(r/g), h(r)=h_kv*g+r%g."""
    t, h_q, d = q_tile.shape
    packed = q_tile.reshape(t, h_kv, gqa, d).permute(1, 0, 2, 3)
    return packed.reshape(h_kv, t * gqa, d).contiguous()


def _pool_kv_mean_torch(k_cache, v_cache, page_table, cache_seqlens,
                        max_k, n_blocks, h_kv, k_block_n):
    """Reference mean-pool of paged K/V -> [bs,h_kv,n_blocks,D] fp32.

    Used as the default pooling path until ``_paged_k_mean_kernel`` is validated
    on hardware; keep both paths numerically identical.
    """
    dev = k_cache.device
    bs = cache_seqlens.numel()
    d = k_cache.shape[-1]
    dv = v_cache.shape[-1] if v_cache is not None else 0
    page_size = k_cache.shape[1]
    k_mean = torch.zeros((bs, h_kv, n_blocks, d), dtype=torch.float32, device=dev)
    v_mean = torch.zeros((bs, h_kv, n_blocks, dv), dtype=torch.float32, device=dev) if v_cache is not None else None
    for b in range(bs):
        kv_len = int(cache_seqlens[b])
        pages = page_table[b][:(kv_len + page_size - 1) // page_size].long()
        k_b = k_cache.index_select(0, pages).reshape(-1, page_size, h_kv, d)[:kv_len]
        v_b = v_cache.index_select(0, pages).reshape(-1, page_size, h_kv, dv)[:kv_len] if v_cache is not None else None
        for blk in range(n_blocks):
            lo, hi = blk * k_block_n, min((blk + 1) * k_block_n, kv_len)
            if lo >= hi:
                continue
            k_mean[b, :, blk, :] = k_b[lo:hi].float().mean(dim=0)
            if v_b is not None:
                v_mean[b, :, blk, :] = v_b[lo:hi].float().mean(dim=0)
    return k_mean, v_mean


def build_block_sparse_index_fast(
    q, k_cache, page_table, cache_seqlens, cu_seqlens_q, *,
    v_cache=None, q_lens=None, max_cache_seqlen=None, q_descale=None,
    k_descale=1.0, softmax_scale=None,
    k_block_m=128, k_block_n=64, gqa=1, h_kv=None,
    sink=2, window=4, last_n=2, abs_threshold=1.0,
    use_mean_correction=False, use_triton_pooling=False,
):
    """Build the V2 CSR index.  Returns a :class:`SparseIndex`.

    Mirrors the CUDA ``build_block_sparse_index_fast`` entry point.  ``q`` is
    packed ``[total_q, H_q, D]``; page_table ``[bs, max_pages]`` int32.
    """
    total_q, h_q, d = q.shape
    h_kv = h_kv if h_kv is not None else (h_q // gqa if gqa != 1 else h_q)
    gqa = h_q // h_kv
    dev = q.device
    bs = cache_seqlens.numel()
    page_size = k_cache.shape[1]
    n_sub = k_block_n // 64

    if q_lens is None:
        q_lens = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).tolist()
    q_lens = tuple(int(x) for x in q_lens)
    kv_lens = [int(cache_seqlens[b]) for b in range(bs)]
    max_k = int(max_cache_seqlen) if max_cache_seqlen is not None else max(kv_lens, default=0)
    n_blocks = max(1, (max_k + k_block_n - 1) // k_block_n)
    scale = softmax_scale or (1.0 / math.sqrt(d))

    # Step 1: cu_q_tiles (device) and per-tile host metadata
    cu_q_tiles = torch.zeros((bs + 1,), dtype=torch.int32, device=dev)
    req_idx, qpos, nb_row, packed_list, bounds = [], [], [], [], []
    tile_id = 0
    for b, qlen in enumerate(q_lens):
        qs = int(cu_seqlens_q[b])
        prefix = kv_lens[b] - qlen
        for s in range(0, qlen, k_block_m):
            e = min(s + k_block_m, qlen)
            pos0 = prefix + s
            req_idx.append(b)
            qpos.append(pos0)
            nb_row.append(min(n_blocks, (pos0 + (e - s) + k_block_n - 1) // k_block_n))
            packed_list.append(_pack_q_for_gqa(q[qs + s:qs + e], h_kv, gqa))
            bounds.append((qs + s, qs + e, tile_id, b, pos0))
            tile_id += 1
        cu_q_tiles[b + 1] = tile_id
    total_tiles = tile_id

    # Step 2: pooled K (/V) means
    k_mean, v_mean = _pool_kv_mean_torch(
        k_cache, v_cache, page_table, cache_seqlens, max_k, n_blocks, h_kv, k_block_n
    )

    if total_tiles == 0:
        cu = torch.zeros((1,), dtype=torch.int32, device=dev)
        idx = torch.empty((0,), dtype=torch.int32, device=dev)
        return SparseIndex(cu, idx, 0, cu_q_tiles, k_mean, v_mean,
                           tile_bounds=[], h_kv=h_kv, n_sub=n_sub,
                           page_size=page_size, k_block_n=k_block_n)

    req_idx_t = torch.tensor(req_idx, dtype=torch.int32, device=dev)
    qpos_t = torch.tensor(qpos, dtype=torch.int32, device=dev)
    nb_row_t = torch.tensor(nb_row, dtype=torch.int32, device=dev)
    packed_q = torch.cat(packed_list, dim=0)

    # Step 3: score + select.  keep/energy laid out [tile, kh, n_blocks].
    energy = torch.empty((total_tiles, h_kv, n_blocks), dtype=torch.float32, device=dev)
    keep = torch.empty((total_tiles, h_kv, n_blocks), dtype=torch.int32, device=dev)
    block_nb = triton.next_power_of_2(n_blocks)
    block_d = triton.next_power_of_2(d)
    rows = packed_q.shape[2]
    block_r = min(64, triton.next_power_of_2(rows))
    _score_select_kernel[(total_tiles, h_kv)](
        packed_q, k_mean, energy, keep,
        req_idx_t, qpos_t, nb_row_t,
        n_blocks, d, gqa, k_block_m, k_block_n, h_kv,
        sink, window, last_n, abs_threshold, scale * LOG2E,
        block_r, block_nb, block_d,
        num_warps=4, num_stages=1,
    )

    # Steps 4/5: cumsum -> CSR, compaction.  Reshape kh-major so seg=kh*T+tile.
    keep_flat = keep.permute(1, 0, 2).reshape(h_kv * total_tiles, n_blocks).to(torch.int32)
    counts_logical = keep_flat.sum(dim=1)
    # CSR stores *physical* 64-token tiles: one logical block expands to n_sub
    # tiles, so the row pointer accumulates counts * n_sub.
    counts_phys = counts_logical * n_sub
    cu = torch.nn.functional.pad(torch.cumsum(counts_phys, dim=0), (1, 0)).to(torch.int32)
    rank = torch.cumsum(keep_flat, dim=1) - 1  # logical-block rank within segment
    total_keep = int(counts_phys.sum().item())
    idx = torch.full((total_keep,), 0, dtype=torch.int32, device=dev)
    logical = torch.arange(n_blocks, device=dev, dtype=torch.int32)
    rows_k, cols_k = torch.nonzero(keep_flat > 0, as_tuple=True)
    base = logical[cols_k] * n_sub
    tail = (1 << TAIL_TAG_SHIFT)
    phys_row = cu[rows_k] + rank[rows_k, cols_k] * n_sub
    subs = torch.arange(n_sub, device=dev, dtype=torch.int32)
    write_pos = phys_row[:, None] + subs[None, :]
    write_val = base[:, None] + subs[None, :]
    write_val[:, -1] |= tail  # e_tail tag on the last physical tile
    idx[write_pos] = write_val

    return SparseIndex(
        cu, idx, total_tiles, cu_q_tiles, k_mean, v_mean,
        energy=energy, keep=keep,
        tile_bounds=bounds, h_kv=h_kv, n_sub=n_sub,
        page_size=page_size, k_block_n=k_block_n,
    )


# Backward-compatible alias used by earlier notes.
build_index_kernels = build_block_sparse_index_fast

__all__ = [
    "build_block_sparse_index_fast",
    "build_index_kernels",
    "_pack_q_for_gqa",
    "_fill_cu_q_tiles_kernel",
    "_paged_k_mean_kernel",
    "_score_select_kernel",
    "_compact_to_csr_kernel",
]
