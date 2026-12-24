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

import ctypes
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch

import vllm_ascend.envs as envs


def test_sleep_backup_envs_defaults(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_SLEEP_BACKUP_DIR", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_SLEEP_BACKUP_PIN_MEMORY", raising=False)
    assert envs.VLLM_ASCEND_SLEEP_BACKUP_DIR == ""
    assert envs.VLLM_ASCEND_SLEEP_BACKUP_PIN_MEMORY is True


def test_camem_file_backup_roundtrip_and_cleanup(tmp_path, monkeypatch):
    import vllm_ascend.device_allocator.camem as camem

    backup_dir = tmp_path / "sleep_backup"
    monkeypatch.setenv("VLLM_ASCEND_SLEEP_BACKUP_DIR", str(backup_dir))
    monkeypatch.setenv("VLLM_ASCEND_SLEEP_BACKUP_PIN_MEMORY", "0")

    # Allocate a CPU tensor to emulate device backing memory for D2H / H2D copies.
    src_payload = torch.arange(128, dtype=torch.uint8)
    dev_buf = src_payload.clone()
    dev_ptr = dev_buf.data_ptr()

    def fake_memcpy(dst_ptr, _dst_max, src_ptr, nbytes, _kind):
        ctypes.memmove(dst_ptr, src_ptr, nbytes)
        return 0

    alloc = camem.CaMemAllocator.__new__(camem.CaMemAllocator)
    alloc.pointer_to_data = {dev_ptr: camem.AllocationData((0, dev_buf.numel(), dev_ptr, 1), "weights")}
    alloc.current_tag = camem.CaMemAllocator.default_tag
    alloc.allocator_and_pools = {}
    alloc._sleep_backup_auto_mode = None

    fake_npu = SimpleNamespace(empty_cache=lambda: None, is_initialized=lambda: False)
    with (
        patch.object(camem, "memcpy", side_effect=fake_memcpy),
        patch.object(camem, "unmap_and_release"),
        patch.object(camem, "create_and_map"),
        patch.object(camem, "_SLEEP_BACKUP_CHUNK_BYTES", 32),
        patch.object(torch, "npu", fake_npu, create=True),
    ):
        alloc.sleep(offload_tags=("weights",))
        backup_meta = alloc.pointer_to_data[dev_ptr].cpu_backup_tensor
        assert isinstance(backup_meta, tuple)
        assert backup_meta[0] == camem._SLEEP_BACKUP_FILE_TAG
        assert os.path.isfile(backup_meta[1])

        # Zero device buffer while asleep and restore on wake_up.
        dev_buf.zero_()
        alloc.wake_up(tags=["weights"])
        assert torch.equal(dev_buf, src_payload)
        assert not os.path.exists(backup_meta[1])
        assert alloc.pointer_to_data[dev_ptr].cpu_backup_tensor is None
