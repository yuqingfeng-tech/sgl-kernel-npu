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

"""Reserved slot for a native Ascend C sparse-attention main loop.

The H20 V2 attention main loop is a FA3 fork written in CUDA/CuTe (warp
specialized TMA + GMMA, reverse CSR traversal).  The NPU equivalent is an
Ascend C kernel using ``AscendC::Reg`` on 950PR.  This module reserves the
backend slot and documents the exact contract so the pure-Python FIA backend
can be replaced without touching ``FlashPrefill`` or the SGLang adapter.

To implement:
  1. Add the Ascend C host/kernel sources under ``csrc/flashprefill/`` and
     register the aclnn entry point following the repository's native operator
     conventions (``contrib`` / ``csrc`` layout).
  2. Expose a torch binding, e.g. ``torch.ops.flashprefill_npu.block_sparse_attention``.
  3. Fill in ``sparse_attention`` / ``dense_attention`` below and call
     :func:`register_backend` (they are already registered at import time with
     these stubs, so just replace their bodies).
"""
from __future__ import annotations

from .registry import register_backend

_NOT_IMPLEMENTED = (
    "The 'ascendc' flashprefill attention backend is reserved but not yet "
    "implemented. Use backend='fia' (default, torch_npu FIA based) for now, "
    "or implement the Ascend C kernel described in this module's docstring."
)


def sparse_attention(*_args, **_kwargs):
    raise NotImplementedError(_NOT_IMPLEMENTED)


def dense_attention(*_args, **_kwargs):
    raise NotImplementedError(_NOT_IMPLEMENTED)


register_backend("ascendc", sparse_attention, dense_attention)
