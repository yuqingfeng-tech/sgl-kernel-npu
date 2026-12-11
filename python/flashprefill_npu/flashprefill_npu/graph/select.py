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

"""
Fused Quest block selection for WeLMv4 graph-mode flashprefill.

Numerically equivalent to the pure-torch selection in
``welm_graph_sparse_attention`` (graph/sparse.py, torch path):

  1. per (request, kv_head, KV block) statistics: amax/amin over the page
     dimension of the paged K cache (Quest two-vector);
  2. per query row: score[b] = max_g( relu(q_g) . k_max[b] + relu(-q_g) . k_min[b] );
  3. block visibility + forced-keep (sink / last_n / local window);
  4. top-k_eff over the block axis.

Two kernels replace the torch chain: ``_quest_stats_kernel`` and
``_quest_select_kernel``.  Both are device-only and shape-static so they are
safe to capture in the WeLM prefill graph.  This module is opt-in via
FLASHPREFILL_SELECT_FUSED=1; any failure falls back to the torch path.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _quest_stats_kernel(
    k_cache_ptr, block_table_ptr, seqused_kv_ptr, kmax_ptr, kmin_ptr,
    max_slots, NB: tl.constexpr, h_kv: tl.constexpr, d: tl.constexpr,
    page: tl.constexpr, stride_ks, stride_kh, stride_kd, stride_btb, stride_bt,
    BLOCK_PAGE: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Per (req, kv_head, block): amax/amin over the page of K.

    Output layout is (Bmax, h_kv, NB, d) contiguous, matching km_all/kn_all
    in the torch path after its permute.  Invalid/overshoot tokens are masked
    to zero; downstream visibility masking removes those blocks anyway.
    """
    req = tl.program_id(0)
    kh = tl.program_id(1)
    blk = tl.program_id(2)
    pageno = tl.load(block_table_ptr + req * stride_btb + blk * stride_bt).to(tl.int64)
    # v5 gathers with bt64 = block_table.clamp(min=0); -1 entries must read
    # page 0 instead of going out of bounds.
    pageno = tl.maximum(pageno, 0)
    off_p = tl.arange(0, BLOCK_PAGE)
    off_d = tl.arange(0, BLOCK_D)
    # v5 computes kc.amax/amin over the WHOLE page (no kv_len truncation),
    # so match that exactly: mask only the page padding, not the tail token.
    tok_ok = off_p < page
    k = tl.load(
        k_cache_ptr + pageno * stride_ks + kh * stride_kh
        + off_p[:, None] * stride_kd + off_d[None, :],
        mask=tok_ok[:, None] & (off_d[None, :] < d), other=0.0,
    ).to(tl.float32)
    # For amin, padding rows must not win the min: replace them with +inf.
    # For amax, padding zeros are harmless only if real values can be >= 0;
    # replace with -inf too so an all-negative page is not lifted by padding.
    k_for_max = tl.where(tok_ok[:, None], k, -1.0e30)
    k_for_min = tl.where(tok_ok[:, None], k, 1.0e30)
    kmax = tl.max(k_for_max, axis=0)
    kmin = tl.min(k_for_min, axis=0)
    base = ((req * h_kv + kh) * NB + blk) * d + off_d
    tl.store(kmax_ptr + base, kmax.to(kmax_ptr.dtype.element_ty), mask=off_d < d)
    tl.store(kmin_ptr + base, kmin.to(kmin_ptr.dtype.element_ty), mask=off_d < d)


@triton.jit
def _quest_select_kernel(
    q_ptr, kmax_ptr, kmin_ptr, req_idx_ptr, qpos_ptr, nb_row_ptr,
    out_ptr,
    NB: tl.constexpr, h_kv: tl.constexpr, d: tl.constexpr, gqa: tl.constexpr,
    k_eff: tl.constexpr, page: tl.constexpr, sink: tl.constexpr,
    window: tl.constexpr, last_n: tl.constexpr,
    stride_qn, stride_qh, stride_qd, stride_mm_b, stride_mm_h, stride_mm_n,
    stride_mm_d, stride_out_r, stride_out_h, stride_out_t,
    BLOCK_GQA: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_NB: tl.constexpr,
):
    """Per (query row, kv head): Quest score -> mask -> topk_eff block ids.

    One program handles one (row, kv_head).  d is accumulated in BLOCK_D
    slices to keep the (BLOCK_NB, BLOCK_D) tile within UB.  topk is done by
    k_eff iterative argmax steps with the picked slot masked to -inf.
    """
    row = tl.program_id(0)
    kh = tl.program_id(1)
    req = tl.load(req_idx_ptr + row)
    qpos = tl.load(qpos_ptr + row).to(tl.int32)
    nb_row = tl.load(nb_row_ptr + row).to(tl.int32)

    off_b = tl.arange(0, BLOCK_NB)
    off_g = tl.arange(0, BLOCK_GQA)
    score = tl.full((BLOCK_NB,), 0.0, dtype=tl.float32)
    for dc in range(0, d, BLOCK_D):
        off_d = dc + tl.arange(0, BLOCK_D)
        d_ok = off_d < d
        q = tl.load(
            q_ptr + row * stride_qn + (kh * gqa + off_g[:, None]) * stride_qh
            + off_d[None, :] * stride_qd,
            mask=(off_g[:, None] < gqa) & d_ok[None, :], other=0.0,
        ).to(tl.float32)
        kbase = ((req * h_kv + kh) * NB + off_b[None, :]) * stride_mm_n \
            + off_d[:, None] * stride_mm_d
        kmask = (off_b[None, :] < NB) & d_ok[:, None]
        km = tl.load(kmax_ptr + kbase, mask=kmask, other=0.0).to(tl.float32)
        kn = tl.load(kmin_ptr + kbase, mask=kmask, other=0.0).to(tl.float32)
        s = tl.dot(tl.maximum(q, 0.0), km) + tl.dot(tl.maximum(-q, 0.0), kn)
        s = tl.where((off_g[:, None] < gqa), s, -1.0e30)
        score += tl.max(s, axis=0)

    vis = (qpos >= off_b * page) & (off_b < nb_row)
    score = tl.where(vis & (off_b < NB), score, -1.0e30)

    qblk = qpos // page
    forced = (off_b < sink) | (off_b >= nb_row - last_n) \
        | ((off_b >= qblk - window) & (off_b <= qblk + window))
    forced = forced & vis & (off_b < NB)
    score = tl.where(forced, 1.0e30, score)

    for t in range(k_eff):
        idx = tl.argmax(score, axis=0)
        tl.store(
            out_ptr + row * stride_out_r + kh * stride_out_h + t * stride_out_t,
            idx.to(tl.int32),
        )
        score = tl.where(off_b == idx, -1.0e30, score)


def quest_select_fused(
    q, k_cache, block_table, seqused_q, seqused_kv, k_eff,
    sink=2, window=4, last_n=2,
):
    """Return topk_rows (T, h_kv, k_eff) int32, equivalent to the torch scorer."""
    device = q.device
    T, h_q, d = q.shape
    Bmax, NB = block_table.shape
    page = int(k_cache.shape[1])
    h_kv = int(k_cache.shape[2])
    gqa = h_q // h_kv

    # per-request bookkeeping (lightweight, same formulas as the torch path)
    cu_q = torch.nn.functional.pad(
        torch.cumsum(seqused_q.to(torch.int64), dim=0), (1, 0)
    )
    t_idx = torch.arange(T, device=device, dtype=torch.int64)
    tok_req = torch.searchsorted(cu_q[1:], t_idx, right=True).clamp(max=Bmax - 1)
    pos_in_req = t_idx - cu_q[tok_req]
    q_len_r = seqused_q.to(torch.int64)[tok_req]
    kv_len_r = seqused_kv.to(torch.int64)[tok_req]
    qpos = kv_len_r - q_len_r + pos_in_req
    nb_row = (kv_len_r + page - 1) // page

    km = torch.empty((Bmax, h_kv, NB, d), dtype=q.dtype, device=device)
    kn = torch.empty((Bmax, h_kv, NB, d), dtype=q.dtype, device=device)
    max_slots = int(k_cache.shape[0])
    BLOCK_PAGE = triton.next_power_of_2(page)
    # Stats kernel has no tl.dot: keep the full d tile so one program reduces
    # the entire head dimension and no cross-slice min/max merge is needed.
    BLOCK_D_STATS = triton.next_power_of_2(d)
    _quest_stats_kernel[(Bmax, h_kv, NB)](
        k_cache, block_table, seqused_kv, km, kn,
        max_slots, NB, h_kv, d, page,
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        block_table.stride(0), block_table.stride(1),
        BLOCK_PAGE=BLOCK_PAGE, BLOCK_D=BLOCK_D_STATS,
        num_warps=4, num_stages=1,
    )

    out = torch.full((T, h_kv, k_eff), -1, dtype=torch.int32, device=device)
    BLOCK_NB = triton.next_power_of_2(NB)
    BLOCK_GQA = max(16, triton.next_power_of_2(gqa))
    # Select kernel feeds (BLOCK_D, BLOCK_NB) f32 tiles into two tl.dot calls.
    # A full d tile (256 or 512) with BLOCK_NB=512 needs ~2MB of cbuf and
    # fails BiShengIR with "cbuf overflow, requires 17301504 bits while
    # 4194304 bits available". Slice d to a small tile so each dot operand
    # is at most 64*512*4=128KB, well under the 512KB cbudget. Contributions
    # from all d slices are accumulated into `score`, so this is numerically
    # identical to the full-tile einsum.
    # Overridable for on-site tuning: 32 -> ~256KB cbuf, 16 -> ~128KB.
    d_block_cfg = os.environ.get("FLASHPREFILL_SELECT_D_BLOCK", "32").strip()
    try:
        d_block = int(d_block_cfg)
    except ValueError:
        d_block = 32
    if d_block not in (16, 32, 64, 128, 256):
        d_block = 32
    BLOCK_D_SELECT = min(d_block, triton.next_power_of_2(d))
    _quest_select_kernel[(T, h_kv)](
        q, km, kn, tok_req.to(torch.int32), qpos.to(torch.int32),
        nb_row.to(torch.int32), out,
        NB, h_kv, d, gqa, k_eff, page, sink, window, last_n,
        q.stride(0), q.stride(1), q.stride(2),
        km.stride(0), km.stride(1), km.stride(2), km.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        BLOCK_GQA=BLOCK_GQA, BLOCK_D=BLOCK_D_SELECT, BLOCK_NB=BLOCK_NB,
        num_warps=4, num_stages=1,
    )
    return out


def select_enabled() -> bool:
    return os.environ.get("FLASHPREFILL_SELECT_FUSED", "0") == "1"
