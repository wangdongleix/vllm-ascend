#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.

"""Opt-in 0-ULP train-infer parity dispatch helpers for Kimi K3 on Ascend 950DT.

All helpers in this module are strictly gated behind
``VLLM_ASCEND_ENABLE_TRAIN_INFER_PARITY=1`` (default ``0``). When disabled,
standard pure-inference paths execute untouched with zero additional overhead.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from vllm_ascend import envs


def is_train_infer_parity_enabled() -> bool:
    """Return True only when strict Kimi K3 train-infer parity mode is opted in."""
    return bool(envs.VLLM_ASCEND_ENABLE_TRAIN_INFER_PARITY)


def is_m1_pad_enabled() -> bool:
    """Return True when M==1 -> M==2 selective padding is opted in for parity mode."""
    return bool(envs.VLLM_ASCEND_PARITY_M1_PAD)


def _load_mindspeed_parity_ops() -> Any:
    """Lazily import MindSpeed-Ops Ascend 950DT parity wrappers only when opted in."""
    from mindspeed_ops.arch35 import kimi_parity_ops

    return kimi_parity_ops


def parity_block_attnres(
    blocks: torch.Tensor,
    prefix: torch.Tensor,
    norm_weight: torch.Tensor,
    proj_weight: torch.Tensor,
    eps: float = 1e-6,
    fallback: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Dispatch Block-AttnRes to P1 M-invariant kernel when parity mode is enabled.

    Optionally pads single-token decode (``M == 1``) to ``M == 2`` when
    ``VLLM_ASCEND_PARITY_M1_PAD=1`` so decode matches Actor prefill reduction
    boundaries before slicing back to row 0.
    """
    if not is_train_infer_parity_enabled():
        if fallback is not None:
            return fallback(blocks, prefix, norm_weight, proj_weight, eps)
        rows = torch.cat((blocks, prefix.unsqueeze(-2)), dim=-2).float()
        normed = rows * torch.rsqrt(rows.square().mean(dim=-1, keepdim=True) + eps)
        w = norm_weight.float() * proj_weight.reshape(-1).float()
        scores = (normed * w).sum(dim=-1)
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs.unsqueeze(-2), rows).squeeze(-2).to(prefix.dtype)

    ops = _load_mindspeed_parity_ops()
    padded = False
    if is_m1_pad_enabled() and prefix.ndim >= 2 and prefix.shape[0] == 1:
        blocks = torch.cat((blocks, blocks), dim=0)
        prefix = torch.cat((prefix, prefix), dim=0)
        padded = True
    out = ops.npu_kimi_block_attnres(blocks, prefix, norm_weight, proj_weight, float(eps))
    return out[:1] if padded else out


def parity_linear_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch BF16 linear projection to P4 batch-invariant Cube GEMM when opted in."""
    if not is_train_infer_parity_enabled() or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return F.linear(x, weight, bias)

    ops = _load_mindspeed_parity_ops()
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    w_2d = weight.contiguous()
    out = ops.npu_kimi_minvariant_gemm_bf16(x_2d, w_2d).reshape(*orig_shape[:-1], w_2d.shape[0])
    return out if bias is None else out + bias


def parity_oproj_fp32_reduce(
    x: torch.Tensor,
    weight: torch.Tensor,
    all_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute P6 BF16->FP32 o_proj GEMM and perform TP all-reduce in FP32 before BF16 cast."""
    if not is_train_infer_parity_enabled():
        out = F.linear(x, weight)
        return all_reduce_fn(out) if all_reduce_fn is not None else out

    ops = _load_mindspeed_parity_ops()
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    w_2d = weight.contiguous()
    out_fp32 = ops.npu_kimi_minvariant_gemm_bf16_to_fp32(x_2d, w_2d).reshape(*orig_shape[:-1], w_2d.shape[0])
    if all_reduce_fn is not None:
        out_fp32 = all_reduce_fn(out_fp32)
    return out_fp32.to(x.dtype)


def parity_causal_softmax_fp32_(scores: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Apply P7-V3 64-lane deterministic in-place causal softmax when parity mode is enabled."""
    if not is_train_infer_parity_enabled():
        if scale != 1.0:
            scores.mul_(scale)
        return torch.softmax(scores, dim=-1, out=scores)

    ops = _load_mindspeed_parity_ops()
    return ops.npu_kimi_causal_softmax_fp32_(scores, float(scale))


def parity_kda_norm_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    fallback: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Dispatch KDA RMSNormGated to P11 dual-side deterministic kernel when opted in."""
    if not is_train_infer_parity_enabled():
        if fallback is not None:
            return fallback(x, gate, weight, eps)
        normed = x.float()
        normed = normed * torch.rsqrt(normed.square().mean(dim=-1, keepdim=True) + eps)
        return (normed * weight.float() * torch.sigmoid(gate.float())).to(x.dtype)

    ops = _load_mindspeed_parity_ops()
    return ops.npu_kimi_kda_norm_gate_bf16(x, gate, weight, float(eps))


def parity_moe_order_invariant_combine(
    expert_outputs: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Combine routed MoE expert outputs in canonical ascending expert-ID order in FP32.

    Eliminates floating-point non-associativity differences between EP/TP
    rollout scheduling order and Megatron Actor combine order.
    Input shapes:
      - ``expert_outputs``: ``[T, K, H]``
      - ``topk_weights``: ``[T, K]``
      - ``topk_ids``: ``[T, K]``
    """
    if not is_train_infer_parity_enabled():
        return (expert_outputs.float() * topk_weights.float().unsqueeze(-1)).sum(dim=1).to(expert_outputs.dtype)

    order = torch.argsort(topk_ids, dim=1, stable=True)
    gather_out_idx = order.unsqueeze(-1).expand_as(expert_outputs)
    sorted_outputs = torch.gather(expert_outputs, dim=1, index=gather_out_idx).float()
    sorted_weights = torch.gather(topk_weights, dim=1, index=order).float().unsqueeze(-1)
    acc = torch.zeros(
        (expert_outputs.shape[0], expert_outputs.shape[2]),
        dtype=torch.float32,
        device=expert_outputs.device,
    )
    for k_idx in range(sorted_outputs.shape[1]):
        acc = acc + sorted_outputs[:, k_idx, :] * sorted_weights[:, k_idx, :]
    return acc.to(expert_outputs.dtype)
