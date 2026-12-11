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

"""Attention backend abstraction.

The sparse attention main loop is behind a small registry so the attention
kernel can be swapped without touching the FlashPrefill API.  Two backends ship:

  * ``fia`` (default)  - torch_npu.npu_fused_infer_attention_score over
    CSR-gathered K/V blocks.  Pure Python, works on current CANN.
  * ``ascendc``        - placeholder for a future native Ascend C kernel
    (the V2 CuTe mainloop equivalent).  Selecting it before it is implemented
    raises an explicit, actionable error.

Select via ``backend="fia"|"ascendc"`` on ``FlashPrefill`` or the environment
variable ``FLASHPREFILL_NPU_BACKEND``.
"""
from .registry import (
    AVAILABLE_BACKENDS,
    get_backend,
    register_backend,
    resolve_backend_name,
)

__all__ = ["AVAILABLE_BACKENDS", "get_backend", "register_backend", "resolve_backend_name"]
