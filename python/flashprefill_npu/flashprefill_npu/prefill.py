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

"""FlashPrefill V2 top-level API for Ascend NPU.

Drop-in ``FlashPrefill`` compatible with the CUDA flashprefill package: an
SGLang backend only needs to swap the import.  The constructor / ``__call__``
signatures and ``SparseIndex`` fields mirror the V2 package (docs 8.1 / 8.2 /
12.4).

Algorithm (arXiv:2608.19758): block-sparse prefill attention --
  1. cheap single-pass index (pooled-K scoring, exp2 energy, alpha*max
     threshold, forced sink/window/last blocks) -> CSR,
  2. sparse attention reading only CSR-selected KV blocks.

This port keeps the index in Triton-Ascend and dispatches the attention main
loop through a pluggable backend (default: torch_npu FIA; reserved slot for a
native Ascend C kernel).
"""
from __future__ import annotations

import math
import os

import torch

from .backends import get_backend, resolve_backend_name
from .index import build_block_sparse_index_fast
from .types import SparseIndex


def _env(name, default=False):
    v = os.environ.get(name, "").strip().lower()
    if default:
        return v not in {"0", "false", "no", "off"}
    return v in {"1", "true", "yes", "on"}


class FlashPrefill:
    """V2 block-sparse prefill attention for Ascend NPU (API-compatible)."""

    def __init__(
        self,
        *,
        k_block_m: int = 128,
        k_block_n: int = 64,
        abs_threshold: float = 1.0,
        attention_sink: int = 2,
        window_size: int = 4,
        last_n_blocks: int = 2,
        min_sparse_q_len: int = 0,
        causal: bool = True,
        softmax_scale: float | None = None,
        num_splits: int = 1,
        use_mean_correction: bool = False,
        backend: str | None = None,
        **kwargs,
    ):
        if k_block_n % 64 != 0:
            raise ValueError("k_block_n must be a multiple of 64")
        if num_splits != 1:
            raise NotImplementedError(
                "split-K (num_splits>1) is not supported in this NPU port yet"
            )
        self.k_block_m = k_block_m
        self.k_block_n = k_block_n
        self.n_sub = k_block_n // 64
        self.abs_threshold = abs_threshold
        self.attention_sink = attention_sink
        self.window_size = window_size
        self.last_n_blocks = last_n_blocks
        self.min_sparse_q_len = min_sparse_q_len
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.num_splits = num_splits
        self.use_mean_correction = use_mean_correction
        self.backend_name = resolve_backend_name(backend)
        self._backend = get_backend(self.backend_name)

    def index_select(
        self, q, k_cache, page_table, cache_seqlens, cu_seqlens_q, *,
        v_cache=None, q_lens=None, max_cache_seqlen=None,
        q_descale=None, k_descale=1.0, softmax_scale=None,
        **kwargs,
    ) -> SparseIndex:
        """Build the V2 sparse index.  Returns a single SparseIndex (CUDA-compatible)."""
        total_q, h_q, d = q.shape
        h_kv = kwargs.get("h_kv", h_q)
        gqa = h_q // h_kv
        scale = softmax_scale or self.softmax_scale or 1.0 / math.sqrt(d)
        return build_block_sparse_index_fast(
            q, k_cache, page_table, cache_seqlens, cu_seqlens_q,
            v_cache=v_cache, q_lens=q_lens,
            max_cache_seqlen=max_cache_seqlen, q_descale=q_descale,
            k_descale=k_descale, softmax_scale=scale,
            k_block_m=self.k_block_m, k_block_n=self.k_block_n,
            gqa=gqa, h_kv=h_kv,
            sink=self.attention_sink, window=self.window_size,
            last_n=self.last_n_blocks, abs_threshold=self.abs_threshold,
            use_mean_correction=self.use_mean_correction,
        )

    def block_sparse_attention(
        self, q, k_cache, v_cache, page_table, cache_seqlens,
        cu_seqlens_q, index: SparseIndex, *,
        softmax_scale=None, sinks=None, attention_k_descale=None,
        v_descale=None, k_descale=1.0, **kwargs,
    ):
        """Sparse attention driven by a precomputed SparseIndex."""
        total_q, h_q, d = q.shape
        scale = softmax_scale or self.softmax_scale or 1.0 / math.sqrt(d)
        sink_logits = kwargs.get("sink_logits", None)
        return self._backend["sparse_attention"](
            q, k_cache, v_cache, page_table, cache_seqlens,
            index.block_sparse_cu, index.block_sparse_idx,
            index.tile_bounds, index.total_q_tiles,
            index.n_sub, index.page_size, index.h_kv, scale,
            sinks=sinks, sink_logits=sink_logits,
            k_mean=index.k_mean, v_mean=index.v_mean,
            k_descale=float(k_descale),
            v_descale=float(v_descale) if v_descale is not None else 1.0,
            use_mean_correction=self.use_mean_correction,
            causal=self.causal, k_block_n=index.k_block_n,
        )

    def __call__(
        self, q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, *,
        q_lens=None, max_cache_seqlen=None,
        q_descale=None, k_descale=1.0, softmax_scale=None,
        attention_k_descale=None, v_descale=None, sinks=None,
        h_kv=None, **attention_kwargs,
    ):
        """Full fused prefill: index + sparse attention (dense fallback for short q)."""
        total_q, h_q, d = q.shape
        if h_kv is None:
            h_kv = attention_kwargs.get("h_kv", h_q)
        scale = softmax_scale or self.softmax_scale or 1.0 / math.sqrt(d)

        if q_lens is None:
            q_lens = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).tolist()
        q_lens = tuple(int(x) for x in q_lens)

        dense_mode = _env("FLASHPREFILL_NPU_DENSE")
        force_full = _env("FLASHPREFILL_FULL_CAUSAL_INDEX")
        if dense_mode or force_full or any(l <= self.min_sparse_q_len for l in q_lens):
            return self._dense_fallback(
                q, k_cache, v_cache, page_table, cache_seqlens,
                cu_seqlens_q, q_lens, scale, h_q, h_kv,
            )

        index = self.index_select(
            q, k_cache, page_table, cache_seqlens, cu_seqlens_q,
            v_cache=v_cache, q_lens=q_lens,
            max_cache_seqlen=max_cache_seqlen, q_descale=q_descale,
            k_descale=k_descale, softmax_scale=scale, h_kv=h_kv,
        )
        return self.block_sparse_attention(
            q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q,
            index, softmax_scale=scale, sinks=sinks,
            attention_k_descale=attention_k_descale, v_descale=v_descale,
            k_descale=k_descale,
        )

    def _dense_fallback(self, q, k_cache, v_cache, page_table, cache_seqlens,
                        cu_seqlens_q, q_lens, scale, h_q, h_kv_hint):
        """Per-request dense attention via the backend over gathered contiguous K/V."""
        outs = []
        dv = v_cache.shape[-1]
        for b, qlen in enumerate(q_lens):
            qs, qe = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1])
            kv_len = int(cache_seqlens[b])
            page_size = k_cache.shape[1]
            pages = page_table[b][:(kv_len + page_size - 1) // page_size].long()
            kb = k_cache.index_select(0, pages).reshape(-1, page_size, -1, k_cache.shape[-1])[:kv_len]
            vb = v_cache.index_select(0, pages).reshape(-1, page_size, -1, dv)[:kv_len]
            h_kv_b = kb.shape[1]
            outs.append(self._backend["dense_attention"](
                q[qs:qe].contiguous(), kb.contiguous(), vb.contiguous(),
                scale, self.causal, h_q, h_kv_b,
            ))
        return torch.cat(outs, dim=0) if outs else q.new_empty((0, h_q, dv))


__all__ = ["FlashPrefill", "SparseIndex"]
