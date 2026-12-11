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

"""Capture-safe graph-mode sparse prefill attention.

Public entry point :func:`welm_graph_sparse_attention` takes only device
tensors and static scalars, and is safe to call inside a captured prefill
graph. Optional fused kernels (``fused.py`` / ``select.py``) are imported
lazily and enabled via environment flags; any failure degrades to the
pure-torch compute path.
"""
from .sparse import welm_graph_sparse_attention

__all__ = ["welm_graph_sparse_attention"]
