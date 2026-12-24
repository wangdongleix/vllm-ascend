#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import contextlib
import ctypes
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch


def test_copy_kernel_tensor_preserves_mxfp4_nz_via_acl_d2d():
    import vllm_ascend.patch.worker.patch_layerwise_reload as reload_patch

    src = torch.arange(24, dtype=torch.uint8).reshape(2, 3, 4)
    dst = torch.zeros_like(src)

    class _FakeNPUTensor:
        def __init__(self, inner: torch.Tensor):
            self._inner = inner
            self.device = SimpleNamespace(type="npu")
            self.dtype = inner.dtype
            self.ndim = inner.ndim
            self.shape = inner.shape
            self.nbytes = inner.nbytes

        def stride(self):
            return self._inner.stride()

        def storage_offset(self):
            return self._inner.storage_offset()

        def untyped_storage(self):
            return self._inner.untyped_storage()

        def data_ptr(self):
            return self._inner.data_ptr()

    fake_dst = _FakeNPUTensor(dst)
    fake_src = _FakeNPUTensor(src)
    fake_src.device = fake_dst.device

    sync_mock = MagicMock()

    def fake_memcpy(dst_ptr, dst_size, src_ptr, src_size, kind):
        assert kind == 3
        assert dst_size == src_size == dst.untyped_storage().nbytes()
        ctypes.memmove(dst_ptr, src_ptr, src_size)
        return 0

    fake_npu = SimpleNamespace(
        device=lambda _d: contextlib.nullcontext(),
        current_stream=lambda: SimpleNamespace(synchronize=sync_mock),
    )

    with (
        patch.object(reload_patch.torch_npu, "get_npu_format", return_value=50),
        patch.object(reload_patch.acl.rt, "memcpy", side_effect=fake_memcpy),
        patch.object(torch, "npu", fake_npu, create=True),
    ):
        out = reload_patch._copy_kernel_tensor("w13_weight_packed", fake_dst, fake_src)

    assert out is fake_dst
    sync_mock.assert_called_once()
    assert torch.equal(dst, src)


def test_copy_kernel_tensor_falls_back_for_other_params():
    import vllm_ascend.patch.worker.patch_layerwise_reload as reload_patch

    src = torch.tensor([1, 2, 3], dtype=torch.int32)
    dst = torch.zeros_like(src)
    out = reload_patch._copy_kernel_tensor("other_weight", dst, src)
    assert out is dst
    assert torch.equal(dst, src)


def test_copy_kernel_tensor_rejects_unexpected_format():
    import vllm_ascend.patch.worker.patch_layerwise_reload as reload_patch

    fake_t = SimpleNamespace(device=SimpleNamespace(type="npu"))
    with (
        patch.object(reload_patch.torch_npu, "get_npu_format", side_effect=[50, 2]),
        pytest.raises(ValueError, match="Unexpected NPU format"),
    ):
        reload_patch._copy_kernel_tensor("w2_weight_packed", fake_t, fake_t)
