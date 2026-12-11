#!/usr/bin/env python
# coding=utf-8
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

"""Packaging for the flashprefill_npu operator package.

This is an independent, importable Python package (like ``attentions`` and
``deep_ep``): SGLang consumes it via ``from flashprefill_npu import FlashPrefill``
and only owns the backend adaptation layer.  It is intentionally independent of
the repository's root ``setup.py`` / CMake native operator build so that it can
be installed and iterated on its own.
"""

from setuptools import find_packages, setup

if __name__ == "__main__":
    setup(
        name="flashprefill_npu",
        version="0.1.0",
        description="FlashPrefill V2 block-sparse prefill attention for Ascend NPU",
        install_requires=["torch", "torch_npu", "triton"],
        zip_safe=False,
        python_requires=">=3.10",
        include_package_data=True,
        packages=find_packages(),
    )
