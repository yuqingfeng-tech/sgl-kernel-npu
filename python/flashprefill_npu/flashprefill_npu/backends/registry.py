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

"""Backend registry for the sparse-attention main loop.

A backend must expose::

    def sparse_attention(q, k_cache, v_cache, csr_cu, csr_idx,
                         q_tile_bounds, cu_q_tiles, n_sub, page_size, h_kv,
                         scale, *, sinks, sink_logits, k_mean, v_mean,
                         k_descale, v_descale, use_mean_correction, causal,
                         k_block_n) -> Tensor   # [total_q, h_q, dv]

    def dense_attention(q, k, v, scale, causal, num_heads, num_kv_heads) -> Tensor

Registering a native Ascend C implementation therefore only requires providing
these two callables and calling :func:`register_backend`.
"""
from __future__ import annotations

import os

_REGISTRY = {}


def register_backend(name: str, sparse_attention=None, dense_attention=None):
    """Register (or replace) an attention backend by name."""
    _REGISTRY[name] = {
        "sparse_attention": sparse_attention,
        "dense_attention": dense_attention,
    }
    return _REGISTRY[name]


def get_backend(name: str):
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown flashprefill attention backend '{name}'. "
            f"Available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]


def resolve_backend_name(explicit=None) -> str:
    if explicit is not None:
        return explicit
    return os.environ.get("FLASHPREFILL_NPU_BACKEND", "fia").strip().lower()


def AVAILABLE_BACKENDS():
    return tuple(sorted(_REGISTRY))


def _load_default_backends():
    # Imports register themselves; keep this lazy to avoid importing torch_npu
    # at package import time on machines that only inspect the API.
    from . import fia as _fia  # noqa: F401
    from . import ascendc as _ascendc  # noqa: F401


_load_default_backends()
