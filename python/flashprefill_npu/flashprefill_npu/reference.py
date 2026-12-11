# FlashPrefill V2 NPU - pure-torch golden reference (CPU runnable)
"""
Golden reference of the V2 index + sparse attention, structured exactly as
arXiv:2608.19758 Algorithm 1.  Runs on CPU (no torch_npu / triton needed) so the
algorithm can be validated locally before the Triton/FIA accelerated path is
taken to the NPU.

This is the Phase-1 golden used by tests/verify_index.py and
tests/verify_attention.py.
"""
from __future__ import annotations

import math

import torch


NEG_INF = -1.0e30


def v2_index_reference(
    q, k, cu_seqlens_q, cache_seqlens,
    k_block_m=128, k_block_n=64, abs_threshold=1.0,
    attention_sink=2, window_size=4, last_n_blocks=2,
    scale=None, causal=True,
):
    """V2 index (Algorithm 1) in pure torch over contiguous K per request.

    q : [total_q, H_q, D]  (packed, already sliced to new tokens)
    k : list of [kv_len, H_kv, D] tensors, one per request (contiguous K)
    returns: list of (q_start, q_end, keep_mask[H_kv, n_tiles, n_blocks])
    """
    total_q, h_q, d = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(d)
    bs = len(cache_seqlens)
    out = []
    for b in range(bs):
        qs, qe = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1])
        qlen = qe - qs
        if qlen == 0:
            continue
        kb = k[b]
        kv_len = kb.shape[0]
        h_kv = kb.shape[1]
        gqa = h_q // h_kv
        prefix = kv_len - qlen
        n_blocks = (kv_len + k_block_n - 1) // k_block_n

        # Step 2: pooled k_mean [H_kv, n_blocks, D]
        k_mean = torch.zeros((h_kv, n_blocks, d), dtype=torch.float32)
        for blk in range(n_blocks):
            lo, hi = blk * k_block_n, min((blk + 1) * k_block_n, kv_len)
            if hi > lo:
                k_mean[:, blk, :] = kb[lo:hi].float().mean(dim=0)

        keep_tiles = []
        for s in range(0, qlen, k_block_m):
            e = min(s + k_block_m, qlen)
            q_tile = q[qs + s:qs + e]
            rows = e - s
            q_pack = q_tile.reshape(rows, h_kv, gqa, d).permute(1, 0, 2, 3).reshape(
                h_kv, rows * gqa, d).float()

            # Step 3: exp2 scoring with log2(e) scale (V2 Algorithm 1 step 3)
            s_log2 = torch.einsum("hrd,hnd->hrn", q_pack, k_mean) * (scale * math.log2(math.e))
            run_max = s_log2.amax(dim=-1, keepdim=True)
            run_max = torch.nan_to_num(run_max, neginf=0.0)
            energy = torch.exp2(s_log2 - run_max).sum(dim=1)  # [H_kv, n_blocks]

            # Step 4: threshold + forced keep
            mass_max = energy.amax(dim=-1, keepdim=True)
            threshold = abs_threshold * mass_max
            qpos = prefix + s + torch.arange(rows) // gqa  # [rows]
            blk_first = torch.arange(n_blocks) * k_block_n
            vis = blk_first[None, :] <= qpos[:, None].amax(dim=0, keepdim=True)
            keep = energy >= threshold
            sink_mask = torch.zeros(n_blocks, dtype=torch.bool)
            sink_mask[: min(attention_sink, n_blocks)] = True
            last_mask = torch.zeros(n_blocks, dtype=torch.bool)
            last_mask[max(0, n_blocks - last_n_blocks):] = True
            q_blk = int(qpos.max().item()) // k_block_n
            win_lo = max(0, q_blk - window_size)
            win_hi = min(n_blocks, q_blk + window_size + 1)
            win_mask = torch.zeros(n_blocks, dtype=torch.bool)
            win_mask[win_lo:win_hi] = True
            forced = (sink_mask | last_mask | win_mask) & vis[0]
            keep = keep | forced[None, :]
            keep = keep & vis
            keep_tiles.append(keep)

        out.append((qs, qe, torch.stack(keep_tiles, dim=0)))
    return out


def v2_sparse_attention_reference(q, k, v, keep_per_tile, cu_seqlens_q, cache_seqlens,
                                  k_block_n=64, scale=None, causal=True):
    """Dense-softmax over selected blocks (golden correctness target).

    k / v are lists of per-request contiguous tensors [kv_len, H_kv, D].
    """
    total_q, h_q, d = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(d)
    dv = v[0].shape[-1]
    out = torch.zeros((total_q, h_q, dv), dtype=q.dtype)
    for b, (qs, qe, keep) in enumerate(keep_per_tile):
        kb, vb = k[b], v[b]
        kv_len = kb.shape[0]
        h_kv = kb.shape[1]
        gqa = h_q // h_kv
        kv_pos = torch.arange(kv_len)
        tile_idx = 0
        for s in range(0, qe - qs, 128):
            q_start = qs + s
            q_end = min(q_start + 128, qe)
            q_tile = q[q_start:q_end].float()
            tile_keep = keep[tile_idx]  # [H_kv, n_blocks]
            selected = torch.nonzero(tile_keep.any(dim=0)).flatten()
            if selected.numel() == 0:
                tile_idx += 1
                continue
            tok_sel = torch.cat([
                torch.arange(i * k_block_n, min((i + 1) * k_block_n, kv_len))
                for i in selected.tolist()
            ])
            k_sel = kb.index_select(0, tok_sel).float().repeat_interleave(gqa, dim=1)
            v_sel = vb.index_select(0, tok_sel).float().repeat_interleave(gqa, dim=1)
            scores = torch.einsum("qhd,lhd->hql", q_tile, k_sel) * scale
            q_abs = torch.arange(q_start, q_end)
            k_abs = tok_sel
            if causal:
                vis = k_abs[None, :] <= q_abs[:, None]
                scores = scores.masked_fill(~vis[None, :, :], NEG_INF)
            probs = torch.softmax(scores, dim=-1)
            o = torch.einsum("hql,lhd->qhd", probs, v_sel)
            out[q_start:q_end] = o.to(q.dtype)
            tile_idx += 1
    return out


__all__ = ["v2_index_reference", "v2_sparse_attention_reference"]
