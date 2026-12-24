#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Protect deferred layerwise weights from Verl's reusable IPC buffer."""

from collections.abc import Callable
from functools import wraps

import acl
import torch
import torch_npu
from vllm.model_executor.model_loader.reload import layerwise as layerwise_reload

_make_online_process_loader = layerwise_reload.make_online_process_loader
_ACL_MEMCPY_DEVICE_TO_DEVICE = 3
_NPU_FORMAT_ND = 2
_NPU_FORMAT_FRACTAL_NZ_MXFP4 = 50
_MXFP4_NZ_PACKED_PARAMS = ("w13_weight_packed", "w2_weight_packed")


def _copy_kernel_tensor(name: str, dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Copy reloaded kernel tensors into graph-bound storage, preserving MXFP4 NZ layout.

    When reloading processed uint8 MXFP4 MoE packed weights that are already in
    Ascend FRACTAL_NZ format (format 50), perform a synchronous raw device-to-device
    copy so original tensor objects, addresses, and NZ descriptors remain intact for
    captured ACL graphs.
    """
    if name not in _MXFP4_NZ_PACKED_PARAMS or dst.device.type != "npu":
        return dst.copy_(src)
    dst_format = torch_npu.get_npu_format(dst)
    src_format = torch_npu.get_npu_format(src)
    if dst_format == src_format == _NPU_FORMAT_ND:
        return dst.copy_(src)
    if dst_format != _NPU_FORMAT_FRACTAL_NZ_MXFP4 or src_format != _NPU_FORMAT_FRACTAL_NZ_MXFP4:
        raise ValueError(f"Unexpected NPU format during MXFP4 reload for {name}: dst={dst_format}, src={src_format}")
    if (
        dst.dtype != torch.uint8
        or src.dtype != torch.uint8
        or dst.device != src.device
        or dst.ndim != 3
        or dst.shape != src.shape
        or dst.stride() != src.stride()
        or dst.storage_offset() != 0
        or src.storage_offset() != 0
    ):
        raise ValueError(f"Incompatible MXFP4 NZ tensors during reload for {name}")
    size = dst.untyped_storage().nbytes()
    if (
        size != src.untyped_storage().nbytes()
        or size < dst.nbytes
        or size <= 0
        or dst.data_ptr() != dst.untyped_storage().data_ptr()
        or src.data_ptr() != src.untyped_storage().data_ptr()
    ):
        raise ValueError(f"Incompatible MXFP4 NZ storage layout during reload for {name}")
    with torch.npu.device(dst.device):
        torch.npu.current_stream().synchronize()
        rc = acl.rt.memcpy(dst.data_ptr(), size, src.data_ptr(), size, _ACL_MEMCPY_DEVICE_TO_DEVICE)
    if rc != 0:
        raise RuntimeError(f"MXFP4 NZ physical D2D copy failed: {name}, bytes={size}, ACL={rc}")
    return dst


def _copy_and_restore_kernel_tensors(layer: torch.nn.Module, info) -> None:
    """Copy processed values into original kernel tensor storage and restore references."""
    assert info.kernel_tensors is not None
    parameters, buffers = info.kernel_tensors
    non_persistent = info.kernel_non_persistent_buffers
    loaded_tensor_names = {name for name, _ in info.loaded_weights}
    for name, param in parameters.items():
        _copy_kernel_tensor(name, param.data, getattr(layer, name))
    for name, buffer in buffers.items():
        if name not in layer._buffers:
            continue
        if name in non_persistent and name not in loaded_tensor_names:
            continue
        buffer.data.copy_(getattr(layer, name))

    layerwise_reload._place_kernel_tensors(layer, info)


def _wrap_parameters_weight_loader(layer: torch.nn.Module) -> None:
    """Wrap partial and other callable loaders without assuming __name__."""
    for name, tensor in layerwise_reload.get_layer_tensors(layer).items():
        if name in layerwise_reload.SKIP_TENSORS:
            continue
        loader = layerwise_reload._get_weight_loader(tensor)
        if getattr(loader, "__name__", None) != "online_process_loader":
            tensor.weight_loader = layerwise_reload.make_online_process_loader(layer, name)


def _get_original_loader(tensor: torch.Tensor) -> Callable:
    """Remove layerwise wrappers from an arbitrary callable loader."""
    loader = layerwise_reload._get_weight_loader(tensor)
    while getattr(loader, "__name__", None) == "online_process_loader":
        loader = loader.__wrapped__
    return loader


def _make_online_process_loader_with_owned_tensors(
    layer: torch.nn.Module,
    param_name: str,
) -> Callable:
    """Own source tensors that vLLM defers beyond one reload call.

    Verl receives each weight bucket as views into one reusable IPC buffer.
    vLLM's layerwise loader may retain a shard until later shards arrive in a
    subsequent bucket, so keeping the view would let the sender overwrite it.
    Clone only calls that remain deferred; completed parameters are processed
    and released by the upstream loader before this wrapper returns.
    """
    loader = _make_online_process_loader(layer, param_name)

    @wraps(loader)
    def online_process_loader(*args, **kwargs):
        info = layerwise_reload.get_layerwise_info(layer)
        loaded_before = info.load_numel if info.can_load() else None
        result = loader(*args, **kwargs)
        info = layerwise_reload.get_layerwise_info(layer)
        if not info.can_load() or not info.loaded_weights:
            return result
        if loaded_before is None or info.load_numel <= loaded_before:
            return result

        loaded_name, bound_args = info.loaded_weights[-1]
        if loaded_name != param_name:
            return result
        for name, value in bound_args.arguments.items():
            if name != "param" and isinstance(value, torch.Tensor) and value.device.type != "meta":
                bound_args.arguments[name] = value.detach().clone()
        return result

    return online_process_loader


layerwise_reload._wrap_parameters_weight_loader = _wrap_parameters_weight_loader
layerwise_reload._get_original_loader = _get_original_loader
layerwise_reload.make_online_process_loader = _make_online_process_loader_with_owned_tensors
layerwise_reload._copy_and_restore_kernel_tensors = _copy_and_restore_kernel_tensors
