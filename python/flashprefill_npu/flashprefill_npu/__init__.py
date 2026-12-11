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

"""flashprefill_npu -- FlashPrefill V2 block-sparse prefill attention for Ascend NPU.

SGLang integration: the adapter only imports ``FlashPrefill`` / ``SparseIndex``
from this package; no operator source lives in the SGLang tree.

    from flashprefill_npu import FlashPrefill

    attn = FlashPrefill(k_block_m=128, k_block_n=64, abs_threshold=0.1,
                        use_mean_correction=True)
    out = attn(q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q,
               q_lens=q_lens, max_cache_seqlen=max_len)
"""
from .prefill import FlashPrefill
from .index import build_block_sparse_index_fast
from .types import SparseIndex
from .graph import welm_graph_sparse_attention

__version__ = "0.1.1"

__all__ = [
    "FlashPrefill",
    "SparseIndex",
    "build_block_sparse_index_fast",
    "welm_graph_sparse_attention",
    "__version__",
]
