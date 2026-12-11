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
flashprefill_fused.py -- opt-in Triton fused sparse prefill for WeLMv4 graph mode.

The math and kernel structure are borrowed from the repo's own
``sglang.kernels.ops.attention.minimax_sparse.prefill.topk_sparse``
(``_gqa_share_sparse_fwd_kernel``).  WeLMv4 differs from MiniMax in two ways
that are handled here:

  * sinks are ONE scalar logit per Q head, not a per-head value vector, so the
    sink term is loaded as a scalar and folded into the online-softmax
    denominator exactly like the v2/v5 pure-torch path (sink never contributes
    to the numerator);
  * all bookkeeping (req_to_token, cu_seqblocks, slot ids) is rebuilt from the
    existing device-side block_tables, with fixed shapes and no host sync, so
    the kernel can be captured inside the WeLM prefill CUDA graph.

There is deliberately no ``@triton.autotune`` here: autotuning during graph
capture is not safe.  A fixed launch config is used instead.

This module is imported lazily and is a no-op unless FLASHPREFILL_FUSED=1.
Any failure is caught by the caller and falls back to the v5 pure-torch path.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_LAST_DEBUG = None


@triton.heuristics(
    {
        "BLOCK_SIZE_KD": lambda args: triton.next_power_of_2(args["qk_head_dim"]),
        "BLOCK_SIZE_VD": lambda args: triton.next_power_of_2(args["v_head_dim"]),
        "BLOCK_SIZE_H": lambda args: triton.next_power_of_2(
            max(
                16 // args["BLOCK_SIZE_Q"],
                triton.next_power_of_2(args["gqa_group_size"]),
            )
        ),
        "BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["max_topk"]),
        "BLOCK_SIZE_QH": lambda args: args["BLOCK_SIZE_Q"] * args["BLOCK_SIZE_H"],
        "HAS_SINK": lambda args: args["sink_logits_ptr"] is not None,
        "DEBUG": lambda args: args["debug_ptr"] is not None,
    }
)
@triton.jit
def _welm_fused_sparse_fwd_kernel(
    q_ptr,  # (total_q, h_q, d) BSHD, packed tokens (pad rows included)
    k_cache_ptr,  # (max_slots, h_kv, d), flat paged slots
    v_cache_ptr,  # (max_slots, h_kv, dv)
    sink_logits_ptr,  # (h_q,) fp32 NATURAL-log sink logits, or None
    t_ptr,  # topk_idx: (h_kv, n_q_blocks, topk) int32, -1 padded
    o_ptr,  # (total_q, h_q, dv)
    req_to_token_ptr,  # (max_reqs, max_kv_len) int32: pos -> flat slot
    cu_seqlens_q,
    cu_seqblocks_q,
    seq_lens,
    prefix_lens,
    slot_ids,
    max_slots,
    num_kv_heads,
    gqa_group_size,
    qk_head_dim,
    v_head_dim,
    max_topk,
    num_q_loop,
    sm_scale,
    k_scale,
    v_scale,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_th,
    stride_tn,
    stride_tk,
    stride_on,
    stride_oh,
    stride_od,
    stride_r2t_b,
    debug_ptr,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_KD: tl.constexpr,
    BLOCK_SIZE_VD: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_QH: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IS_FP8: tl.constexpr,
    DEBUG: tl.constexpr,
):
    """Online softmax over the selected K blocks; kv-major GQA group shared.

    Identical to the upstream minimax kernel except for the sink term: WeLMv4
    carries a scalar logit per head, so ``qsink`` is a broadcast scalar in
    log2 space instead of ``dot(q, sink_vector)``.  This keeps the sink in the
    softmax denominator while excluding it from the output numerator.
    """
    sm_scale_log2e = sm_scale * 1.4426950409
    pid_q = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_h = pid_kh * gqa_group_size
    # torch.cumsum on integer tensors promotes to int64 on some backends;
    # Triton block pointers only accept 32-bit shape/strides/offsets.
    q_start = tl.load(cu_seqlens_q + pid_b).to(tl.int32)
    q_len = (tl.load(cu_seqlens_q + pid_b + 1) - q_start).to(tl.int32)
    q_block_start = tl.load(cu_seqblocks_q + pid_b).to(tl.int32)
    q_block_len = (tl.load(cu_seqblocks_q + pid_b + 1) - q_block_start).to(tl.int32)
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)
    sid = (
        tl.load(slot_ids + pid_b).to(tl.int64) + max_slots
    ) % max_slots
    if pid_q * num_q_loop >= q_block_len:
        return
    real_q_loop = min(num_q_loop, q_block_len - pid_q * num_q_loop)
    if HAS_SINK:
        # natural-log -> log2; ONE scalar per Q head (not per kv-head group)
        off_sink_h = tl.arange(0, BLOCK_SIZE_H)
        sink_log2 = (
            tl.load(
                sink_logits_ptr + pid_h + off_sink_h,
                mask=off_sink_h < gqa_group_size,
                other=0.0,
            ).to(tl.float32)
            * 1.4426950409
        )
    off_n = tl.arange(0, BLOCK_SIZE_K)
    off_kd = tl.arange(0, BLOCK_SIZE_KD)
    off_vd = tl.arange(0, BLOCK_SIZE_VD)
    kd_mask = off_kd < qk_head_dim
    vd_mask = off_vd < v_head_dim
    for j in range(real_q_loop):
        pid_q_j = pid_q * num_q_loop + j
        t_ptr_j = t_ptr + (q_block_start + pid_q_j) * stride_tn + pid_kh * stride_th
        off_t = tl.arange(0, BLOCK_SIZE_T)
        topk_idx = tl.load(t_ptr_j + off_t * stride_tk, mask=off_t < max_topk, other=-1)
        valid_idx = tl.where(topk_idx >= 0, off_t, -1)
        # Ascend infers tl.sum over a boolean tensor as int1.  The loop
        # bound must be a real integer count, otherwise the sparse K loop
        # can be skipped even when valid top-k entries are present.
        real_topk = tl.sum((valid_idx != -1).to(tl.int32), axis=0)
        q_ptrs = tl.make_block_ptr(
            base=q_ptr + q_start * stride_qn + pid_h * stride_qh,
            shape=(q_len, gqa_group_size, qk_head_dim),
            strides=(stride_qn, stride_qh, stride_qd),
            offsets=(pid_q_j * BLOCK_SIZE_Q, 0, 0),
            block_shape=(BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_KD),
            order=(2, 1, 0),
        )
        q = tl.load(q_ptrs, boundary_check=(0, 1, 2), padding_option="zero")
        off_q_k = (
            tl.arange(0, BLOCK_SIZE_Q)[:, None]
            + pid_q_j * BLOCK_SIZE_Q
            + prefix_len
            - tl.arange(0, BLOCK_SIZE_K)[None, :]
        )
        if HAS_SINK:
            m_i = tl.zeros((BLOCK_SIZE_Q, BLOCK_SIZE_H), dtype=tl.float32)
            lse_i = tl.zeros((BLOCK_SIZE_Q, BLOCK_SIZE_H), dtype=tl.float32)
            qsink = tl.broadcast_to(
                sink_log2[None, :], (BLOCK_SIZE_Q, BLOCK_SIZE_H)
            )
            m_i += qsink
            lse_i += qsink
            m_i = tl.reshape(m_i, BLOCK_SIZE_QH)
            lse_i = tl.reshape(lse_i, BLOCK_SIZE_QH)
        else:
            # m_i is the running maximum; lse_i is the running log2
            # denominator and must start at zero.  Initializing lse_i to
            # -inf (or a finite stand-in) feeds an extreme value through
            # exp2 on the first iteration, which is not reliable on Ascend.
            m_i = tl.full((BLOCK_SIZE_QH,), -1.0e30, dtype=tl.float32)
            lse_i = tl.zeros((BLOCK_SIZE_QH,), dtype=tl.float32)
        acc_o = tl.full((BLOCK_SIZE_QH, BLOCK_SIZE_VD), 0, dtype=tl.float32)
        q = tl.reshape(q, BLOCK_SIZE_QH, BLOCK_SIZE_KD)
        dbg_topk = tl.full((), 0, dtype=tl.int32)
        dbg_q = tl.full((), 0, dtype=tl.float32)
        dbg_qk = tl.full((), 0, dtype=tl.float32)
        dbg_p = tl.full((), 0, dtype=tl.float32)
        dbg_acc = tl.full((), 0, dtype=tl.float32)
        for i in range(real_topk):
            dbg_topk = real_topk
            dbg_q = tl.sum(q.to(tl.float32), axis=1)
            dbg_q = tl.sum(dbg_q, axis=0)
            c = tl.load(t_ptr_j).to(tl.int32) * BLOCK_SIZE_K
            t_ptr_j = t_ptr_j + stride_tk
            pos = c + off_n
            pos_mask = pos < seq_len
            slots = tl.load(
                req_to_token_ptr + sid * stride_r2t_b + pos,
                mask=pos_mask,
                other=0,
            ).to(tl.int64)
            slots = (slots + max_slots) % max_slots
            k = tl.load(
                k_cache_ptr
                + slots[None, :] * stride_ks
                + pid_kh * stride_kh
                + off_kd[:, None] * stride_kd,
                mask=kd_mask[:, None] & pos_mask[None, :],
                other=0.0,
            )
            if IS_FP8:
                k = k.to(q.dtype)
            qk = tl.zeros((BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_K), dtype=tl.float32)
            qk += tl.where(off_q_k[:, None, :] >= c, 0, -1.0e30)
            qk = tl.reshape(qk, BLOCK_SIZE_QH, BLOCK_SIZE_K)
            qk += tl.dot(q, k) * (sm_scale_log2e * k_scale)
            qk += tl.where(pos_mask[None, :], 0, -1.0e30)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            # NOTE: keep the exact upstream online-softmax form here.  An
            # earlier version guarded fully-masked rows with
            # ``m_ij > float("-inf")``; on Ascend that comparison against the
            # -inf constant evaluated False for every row, so ``p`` was zeroed
            # by tl.where and the whole output became all-zero.
            p = tl.exp2(qk - m_ij[:, None])
            dbg_qk = tl.sum(qk, axis=1)
            dbg_qk = tl.sum(dbg_qk, axis=0)
            dbg_p = tl.sum(p, axis=1)
            dbg_p = tl.sum(dbg_p, axis=0)
            l_ij = tl.sum(p, axis=1)
            acc_o_scale = tl.exp2(m_i - m_ij)
            acc_o = acc_o * acc_o_scale[:, None]
            v = tl.load(
                v_cache_ptr
                + slots[:, None] * stride_vs
                + pid_kh * stride_vh
                + off_vd[None, :] * stride_vd,
                mask=pos_mask[:, None] & vd_mask[None, :],
                other=0.0,
            )
            if IS_FP8:
                v = v.to(q.dtype)
            p = p.to(v.dtype)
            acc_o += tl.dot(p, v) * v_scale
            dbg_acc = tl.sum(acc_o, axis=1)
            dbg_acc = tl.sum(dbg_acc, axis=0)
            m_i = m_ij
            lse_i = m_ij + tl.log2(tl.exp2(lse_i - m_ij) + l_ij)
        acc_o = acc_o * tl.exp2(m_i - lse_i)[:, None]
        if DEBUG:
            dbg_base = debug_ptr + (pid_b * h_q + pid_h) * 16
            tl.store(dbg_base + 0, dbg_topk)
            tl.store(dbg_base + 1, dbg_q)
            tl.store(dbg_base + 2, dbg_qk)
            tl.store(dbg_base + 3, dbg_p)
            tl.store(dbg_base + 4, dbg_acc)
            tl.store(dbg_base + 5, tl.sum(m_i, axis=0))
            tl.store(dbg_base + 6, tl.sum(lse_i, axis=0))
            tl.store(dbg_base + 7, tl.sum(tl.sum(acc_o, axis=1), axis=0))
            tl.store(dbg_base + 8, tl.sum(tl.exp2(m_i - lse_i), axis=0))
        acc_o = tl.reshape(acc_o, BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_VD)
        o_ptrs = tl.make_block_ptr(
            base=o_ptr + q_start * stride_on + pid_h * stride_oh,
            shape=(q_len, gqa_group_size, v_head_dim),
            strides=(stride_on, stride_oh, stride_od),
            offsets=(pid_q_j * BLOCK_SIZE_Q, 0, 0),
            block_shape=(BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_VD),
            order=(2, 1, 0),
        )
        tl.store(o_ptrs, acc_o.to(o_ptr.dtype.element_ty), boundary_check=(0, 1, 2))


@triton.heuristics(
    {
        "BLOCK_SIZE_KD": lambda args: triton.next_power_of_2(args["qk_head_dim"]),
        "BLOCK_SIZE_VD": lambda args: triton.next_power_of_2(args["v_head_dim"]),
        "BLOCK_SIZE_H": lambda args: triton.next_power_of_2(
            max(16 // args["BLOCK_SIZE_Q"], triton.next_power_of_2(args["gqa_group_size"]))
        ),
        "BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["max_topk"]),
        "BLOCK_SIZE_QH": lambda args: args["BLOCK_SIZE_Q"] * args["BLOCK_SIZE_H"],
        "HAS_SINK": lambda args: args["sink_logits_ptr"] is not None,
        "DEBUG": lambda args: args["debug_ptr"] is not None,
    }
)
@triton.jit
def _welm_fused_sparse_fwd_kernel_vc(
    q_ptr, k_cache_ptr, v_cache_ptr, sink_logits_ptr, t_ptr, o_ptr,
    req_to_token_ptr, cu_seqlens_q, cu_seqblocks_q, seq_lens, prefix_lens,
    slot_ids, max_slots, num_kv_heads, gqa_group_size, qk_head_dim,
    v_head_dim, max_topk, num_q_loop, sm_scale, k_scale, v_scale,
    stride_qn, stride_qh, stride_qd, stride_ks, stride_kh, stride_kd,
    stride_vs, stride_vh, stride_vd, stride_th, stride_tn, stride_tk,
    stride_on, stride_oh, stride_od, stride_r2t_b, debug_ptr,
    BLOCK_SIZE_Q: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_KD: tl.constexpr, BLOCK_SIZE_VD: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr, BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_QH: tl.constexpr, V_CHUNK: tl.constexpr,
    HAS_SINK: tl.constexpr, IS_FP8: tl.constexpr, DEBUG: tl.constexpr,
    KD_CHUNK: tl.constexpr,
):
    """V-dimension-chunked variant.

    Same online-softmax math as the base kernel, but ``acc_o`` is accumulated
    one V_CHUNK-wide column slice at a time.  Only a (BLOCK_SIZE_QH, V_CHUNK)
    f32 tile is live, which cuts the peak UB footprint that triggered
    ``ub overflow, requires 4892160 bits while 1769472 bits available``.
    m/lse are recomputed per slice but stay bit-identical because qk does not
    depend on V.  With V_CHUNK >= v_head_dim this degenerates to the base path.

    The K side is chunked along D as well: the gather index for a full
    (256 x 128) K tile as int64 alone occupied 256KB of UB.  Accumulating qk
    over KD_CHUNK-wide D slices keeps only a (KD_CHUNK x BLOCK_SIZE_K) index,
    and using int32 slots halves it again.  KD_CHUNK >= qk_head_dim restores
    the unchunked K path.
    """
    sm_scale_log2e = sm_scale * 1.4426950409
    pid_q = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_h = pid_kh * gqa_group_size
    q_start = tl.load(cu_seqlens_q + pid_b).to(tl.int32)
    q_len = (tl.load(cu_seqlens_q + pid_b + 1) - q_start).to(tl.int32)
    q_block_start = tl.load(cu_seqblocks_q + pid_b).to(tl.int32)
    q_block_len = (tl.load(cu_seqblocks_q + pid_b + 1) - q_block_start).to(tl.int32)
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)
    sid = (tl.load(slot_ids + pid_b).to(tl.int64) + max_slots) % max_slots
    if pid_q * num_q_loop >= q_block_len:
        return
    real_q_loop = min(num_q_loop, q_block_len - pid_q * num_q_loop)
    if HAS_SINK:
        off_sink_h = tl.arange(0, BLOCK_SIZE_H)
        sink_log2 = (
            tl.load(sink_logits_ptr + pid_h + off_sink_h,
                    mask=off_sink_h < gqa_group_size, other=0.0).to(tl.float32)
            * 1.4426950409
        )
    off_n = tl.arange(0, BLOCK_SIZE_K)
    off_vc = tl.arange(0, V_CHUNK)

    for vc_base in range(0, v_head_dim, V_CHUNK):
        vc_mask = (vc_base + off_vc) < v_head_dim
        for j in range(real_q_loop):
            pid_q_j = pid_q * num_q_loop + j
            t_ptr_j = t_ptr + (q_block_start + pid_q_j) * stride_tn + pid_kh * stride_th
            off_t = tl.arange(0, BLOCK_SIZE_T)
            topk_idx = tl.load(t_ptr_j + off_t * stride_tk, mask=off_t < max_topk, other=-1)
            valid_idx = tl.where(topk_idx >= 0, off_t, -1)
            real_topk = tl.sum((valid_idx != -1).to(tl.int32), axis=0)
            off_q_k = (
                tl.arange(0, BLOCK_SIZE_Q)[:, None]
                + pid_q_j * BLOCK_SIZE_Q + prefix_len
                - tl.arange(0, BLOCK_SIZE_K)[None, :]
            )
            if HAS_SINK:
                m_i = tl.zeros((BLOCK_SIZE_Q, BLOCK_SIZE_H), dtype=tl.float32)
                lse_i = tl.zeros((BLOCK_SIZE_Q, BLOCK_SIZE_H), dtype=tl.float32)
                qsink = tl.broadcast_to(sink_log2[None, :], (BLOCK_SIZE_Q, BLOCK_SIZE_H))
                m_i += qsink
                lse_i += qsink
                m_i = tl.reshape(m_i, BLOCK_SIZE_QH)
                lse_i = tl.reshape(lse_i, BLOCK_SIZE_QH)
            else:
                m_i = tl.full((BLOCK_SIZE_QH,), -1.0e30, dtype=tl.float32)
                lse_i = tl.zeros((BLOCK_SIZE_QH,), dtype=tl.float32)
            acc_o = tl.full((BLOCK_SIZE_QH, V_CHUNK), 0, dtype=tl.float32)
            off_q_row = pid_q_j * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)
            off_q_h = tl.arange(0, BLOCK_SIZE_H)
            for i in range(real_topk):
                c = tl.load(t_ptr_j).to(tl.int32) * BLOCK_SIZE_K
                t_ptr_j = t_ptr_j + stride_tk
                pos = c + off_n
                pos_mask = pos < seq_len
                # int32 slots: the (KD_CHUNK, K) gather index is 4 bytes/elem
                # instead of 8, halving the single biggest UB allocation.
                slots = tl.load(
                    req_to_token_ptr + sid * stride_r2t_b + pos,
                    mask=pos_mask, other=0,
                ).to(tl.int32)
                slots = (slots + max_slots) % max_slots
                qk = tl.zeros((BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_K), dtype=tl.float32)
                qk += tl.where(off_q_k[:, None, :] >= c, 0, -1.0e30)
                qk = tl.reshape(qk, BLOCK_SIZE_QH, BLOCK_SIZE_K)
                for kd_base in range(0, BLOCK_SIZE_KD, KD_CHUNK):
                    off_kd_c = kd_base + tl.arange(0, KD_CHUNK)
                    kd_mask_c = off_kd_c < qk_head_dim
                    q_c = tl.load(
                        q_ptr + (q_start + off_q_row[:, None, None]) * stride_qn
                        + (pid_h + off_q_h[None, :, None]) * stride_qh
                        + off_kd_c[None, None, :] * stride_qd,
                        mask=(off_q_row[:, None, None] < q_len)
                        & (off_q_h[None, :, None] < gqa_group_size)
                        & kd_mask_c[None, None, :],
                        other=0.0,
                    )
                    q_c = tl.reshape(q_c, BLOCK_SIZE_QH, KD_CHUNK)
                    k_c = tl.load(
                        k_cache_ptr + slots[None, :] * stride_ks
                        + pid_kh * stride_kh + off_kd_c[:, None] * stride_kd,
                        mask=kd_mask_c[:, None] & pos_mask[None, :], other=0.0,
                    )
                    if IS_FP8:
                        q_c = q_c.to(q_ptr.dtype.element_ty)
                        k_c = k_c.to(q_ptr.dtype.element_ty)
                    qk += tl.dot(q_c, k_c) * (sm_scale_log2e * k_scale)
                qk += tl.where(pos_mask[None, :], 0, -1.0e30)
                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                p = tl.exp2(qk - m_ij[:, None])
                l_ij = tl.sum(p, axis=1)
                acc_o_scale = tl.exp2(m_i - m_ij)
                acc_o = acc_o * acc_o_scale[:, None]
                v = tl.load(
                    v_cache_ptr + slots[:, None] * stride_vs
                    + pid_kh * stride_vh + (vc_base + off_vc)[None, :] * stride_vd,
                    mask=pos_mask[:, None] & vc_mask[None, :], other=0.0,
                )
                if IS_FP8:
                    v = v.to(q_ptr.dtype.element_ty)
                p = p.to(v.dtype)
                acc_o += tl.dot(p, v) * v_scale
                m_i = m_ij
                lse_i = m_ij + tl.log2(tl.exp2(lse_i - m_ij) + l_ij)
            acc_o = acc_o * tl.exp2(m_i - lse_i)[:, None]
            acc_o = tl.reshape(acc_o, BLOCK_SIZE_Q, BLOCK_SIZE_H, V_CHUNK)
            off_q_out = tl.arange(0, BLOCK_SIZE_Q)
            off_h_out = tl.arange(0, BLOCK_SIZE_H)
            out_ptrs = (
                o_ptr
                + (q_start + pid_q_j * BLOCK_SIZE_Q + off_q_out[:, None, None]) * stride_on
                + (pid_h + off_h_out[None, :, None]) * stride_oh
                + (vc_base + off_vc[None, None, :]) * stride_od
            )
            out_mask = (
                (off_q_out[:, None, None] < q_len)
                & (off_h_out[None, :, None] < gqa_group_size)
                & vc_mask[None, None, :]
            )
            tl.store(out_ptrs, acc_o.to(o_ptr.dtype.element_ty), mask=out_mask)


def fused_graph_sparse_attention(
    q,
    k_cache,
    v_cache,
    block_table,
    seqused_q,
    seqused_kv,
    topk_rows,
    scale,
    sink_logits=None,
    q_block=16,
    num_warps=8,
    num_stages=2,
):
    """Capture-safe fused counterpart of the compute section of v5.

    Selection is NOT redone here: ``topk_rows`` is the (T, h_kv, k_eff) int32
    block index tensor produced by the unchanged Quest scorer in the v5 path.
    Everything below is device-only and shape-static.

    Returns a (T, h_q, dv) tensor; padding rows are zero.
    """
    device = q.device
    T, h_q, d = q.shape
    Bmax, NB = block_table.shape
    page = int(k_cache.shape[1])
    h_kv = int(k_cache.shape[2])
    dv = int(v_cache.shape[-1])
    k_eff = int(topk_rows.shape[-1])
    if h_q % h_kv != 0:
        raise ValueError("[flashprefill-fused] h_q not divisible by h_kv")
    gqa = h_q // h_kv
    if page not in (16, 32, 64, 128):
        raise ValueError(f"[flashprefill-fused] unsupported page={page}")
    bq = int(q_block)
    if bq not in (1, 2, 4, 8, 16, 32, 64) or gqa * bq > 128:
        # keep the upstream kernel's BLOCK_SIZE_QH <= 128 contract
        bq = 128 // gqa
        bq = 1 << (bq.bit_length() - 1)
        bq = min(bq, 64)
    if bq < 1 or gqa * bq > 128:
        raise ValueError("[flashprefill-fused] gqa too large for fused kernel")

    # ---- paged cache -> flat slots + device-built req_to_token ----
    k_flat = k_cache.reshape(-1, h_kv, d)
    v_flat = v_cache.reshape(-1, h_kv, dv)
    max_slots = int(k_flat.shape[0])
    pos = torch.arange(NB * page, device=device, dtype=torch.int64)
    req_to_token = (
        block_table.to(torch.int64).clamp(min=0)[:, pos // page] * page
        + (pos % page)
    ).to(torch.int32)

    # ---- sequence bookkeeping, all device tensors, fixed shapes ----
    seq_q = seqused_q.to(torch.int32)
    seq_kv = seqused_kv.to(torch.int32)
    # torch.cumsum promotes integer inputs to int64 on NPU, but the Triton
    # kernel loads these pointers and uses them as block-pointer shapes.  The
    # Ascend backend only handles 32-bit block-pointer shapes reliably, so keep
    # them int32 here (same dtype the verified upstream kernel path receives).
    cu_q = torch.nn.functional.pad(
        torch.cumsum(seq_q, dim=0).to(torch.int32), (1, 0)
    )
    prefix_lens = (seq_kv - seq_q).clamp(min=0)
    cu_sb = torch.nn.functional.pad(
        torch.cumsum((seq_q + bq - 1) // bq, dim=0).to(torch.int32), (1, 0)
    )
    slot_ids = torch.arange(Bmax, device=device, dtype=torch.int32)

    # ---- scatter per-row topk into per-q-block topk (kv-major), no host sync ----
    # Each q block shares ONE topk row (the last token in the block).  Do NOT
    # reduce with amax over the block's rows: topk indices are ordered by
    # score, so taking the max at each slot drops low-index blocks entirely
    # (e.g. with k_eff=NB every row selects all NB blocks, but amax collapses
    # them onto the highest-index block).  A plain scatter keeps the selected
    # set intact, which is what the kernel's causal/slot math assumes.
    cap = (T + bq - 1) // bq + Bmax
    topk_idx = torch.full(
        (h_kv, cap, k_eff), -1, dtype=torch.int32, device=device
    )
    t = torch.arange(T, device=device, dtype=torch.int64)
    cu_q64 = cu_q.to(torch.int64)
    tok_req = torch.searchsorted(cu_q64[1:], t, right=True).clamp(max=Bmax - 1)
    pos_in_req = t - cu_q64[tok_req]
    flat_block = cu_sb.to(torch.int64)[tok_req] + pos_in_req // bq
    # pad rows can have pos_in_req beyond their request length; clamp keeps
    # the scatter in-bounds.  They land in trailing slots the kernel never
    # reads (q_block_len stops at the request's real block count).
    scatter_idx = flat_block.clamp(max=cap - 1)[:, None].expand(T, k_eff)
    for j in range(h_kv):
        topk_idx[j].scatter_(0, scatter_idx, topk_rows[:, j, :])

    out = torch.zeros((T, h_q, dv), dtype=q.dtype, device=device)
    sink_arg = None
    if sink_logits is not None:
        sink_arg = sink_logits.reshape(-1).contiguous().to(torch.float32)
        if sink_arg.numel() != h_q:
            raise ValueError(
                f"[flashprefill-fused] sink numel={sink_arg.numel()} != h_q={h_q}"
            )

    global _LAST_DEBUG
    debug = None
    if os.environ.get("FLASHPREFILL_FUSED_DEBUG") == "1":
        debug = torch.zeros((Bmax, h_q, 16), dtype=torch.float32, device=device)
        _LAST_DEBUG = debug
    grid = (triton.cdiv(T, bq), h_kv, Bmax)
    # V-chunked kernel is the default: it keeps only a (QH, V_CHUNK) f32 tile
    # live and avoids the 4892160-bit UB overflow of the full (QH, VD) path.
    # Set FLASHPREFILL_FUSED_VCHUNK=0 to fall back to the original kernel.
    use_vchunk = os.environ.get("FLASHPREFILL_FUSED_VCHUNK", "1") != "0"
    v_chunk = int(os.environ.get("FLASHPREFILL_FUSED_VCHUNK_SIZE", "64"))
    if v_chunk not in (16, 32, 64, 128, 256):
        v_chunk = 64
    v_chunk = min(v_chunk, triton.next_power_of_2(dv))
    # The full (QH=128, VD=256) tile overflowed UB by 2.76x.  With the
    # V-chunked kernel the live f32 tile is (QH, V_CHUNK); to stay under the
    # 216KB UB we also need QH<=64 (bq<=8) and stages=1.  Clip bq here so the
    # default launch is compilable even if the caller leaves q_block=16.
    if use_vchunk and gqa * bq > 64:
        bq = max(1, 64 // gqa)
        bq = min(bq, 16)
    if use_vchunk:
        num_stages = 1
    # K-side D chunk: caps the (KD_CHUNK x BLOCK_SIZE_K) int32 gather index.
    # 32 -> index 32x128xi32 = 16KB (was 256KB as a 256x128 int64 tile).
    # Tunable 16/32/64/128/256; lower means smaller UB but more dot iterations.
    kd_chunk = int(os.environ.get("FLASHPREFILL_FUSED_KD_CHUNK", "32"))
    if kd_chunk not in (16, 32, 64, 128, 256):
        kd_chunk = 32
    kd_chunk = min(kd_chunk, triton.next_power_of_2(d))
    kernel = (
        _welm_fused_sparse_fwd_kernel_vc if use_vchunk
        else _welm_fused_sparse_fwd_kernel
    )
    extra = {"V_CHUNK": v_chunk, "KD_CHUNK": kd_chunk} if use_vchunk else {}
    kernel[grid](
        q,
        k_flat,
        v_flat,
        sink_arg,
        topk_idx,
        out,
        req_to_token,
        cu_q,
        cu_sb,
        seq_kv,
        prefix_lens,
        slot_ids,
        max_slots,
        h_kv,
        gqa,
        d,
        dv,
        k_eff,
        1,
        float(scale),
        1.0,
        1.0,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_flat.stride(0),
        k_flat.stride(1),
        k_flat.stride(2),
        v_flat.stride(0),
        v_flat.stride(1),
        v_flat.stride(2),
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_idx.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        req_to_token.stride(0),
        debug,
        BLOCK_SIZE_Q=bq,
        BLOCK_SIZE_K=page,
        **extra,
        num_warps=int(num_warps),
        num_stages=int(num_stages),
        IS_FP8=False,
    )
    return out
