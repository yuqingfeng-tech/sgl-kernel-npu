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

"""Public data types of the flashprefill_npu package."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import torch


@dataclass
class SparseIndex:
    """V2 block-sparse index (CSR), matching the CUDA flashprefill package.

    Required fields mirror the CUDA ``SparseIndex``.  Extra fields are
    NPU-port internals used by the attention backend; they default to None so
    the object stays interchangeable with a CUDA-built index.

    CSR layout (this port): one segment per ``(kv_head, q_tile)`` pair,
    ``seg = kv_head * total_q_tiles + tile_id``.  ``block_sparse_cu`` has
    ``h_kv * total_q_tiles + 1`` entries; ``block_sparse_idx`` stores logical
    64-token tile ids with a tail-length tag in the high 12 bits.
    """

    block_sparse_cu: torch.Tensor
    block_sparse_idx: torch.Tensor
    total_q_tiles: int
    cu_q_tiles: torch.Tensor
    k_mean: Optional[torch.Tensor] = None
    v_mean: Optional[torch.Tensor] = None
    energy: Optional[torch.Tensor] = None
    keep: Optional[torch.Tensor] = None
    # NPU backend internals
    tile_bounds: List[Tuple[int, int, int, int, int]] = field(default_factory=list)
    # (q_start, q_end, tile_id, req_index, qpos0)
    h_kv: Optional[int] = None
    n_sub: int = 1
    page_size: int = 64
    k_block_n: int = 64
    extra: Any = None


__all__ = ["SparseIndex"]
