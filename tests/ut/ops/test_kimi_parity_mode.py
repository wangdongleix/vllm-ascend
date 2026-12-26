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

"""Unit tests for Kimi K3 opt-in 0-ULP train-infer parity mode helpers."""

from __future__ import annotations

import types

import pytest
import torch

from vllm_ascend.ops import kimi_parity_mode


def test_default_off_zero_overhead(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_ASCEND_ENABLE_TRAIN_INFER_PARITY", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_PARITY_M1_PAD", raising=False)
    assert kimi_parity_mode.is_train_infer_parity_enabled() is False
    assert kimi_parity_mode.is_m1_pad_enabled() is False

    def _forbid_import():
        raise AssertionError("mindspeed_ops must not be imported when parity mode is OFF")

    monkeypatch.setattr(kimi_parity_mode, "_load_mindspeed_parity_ops", _forbid_import)

    x = torch.randn(4, 16, dtype=torch.bfloat16)
    w = torch.randn(8, 16, dtype=torch.bfloat16)
    out = kimi_parity_mode.parity_linear_bf16(x, w)
    assert torch.equal(out, torch.nn.functional.linear(x, w))


def test_opt_in_dispatches_to_mindspeed_parity_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TRAIN_INFER_PARITY", "1")
    monkeypatch.setenv("VLLM_ASCEND_PARITY_M1_PAD", "1")
    assert kimi_parity_mode.is_train_infer_parity_enabled() is True
    assert kimi_parity_mode.is_m1_pad_enabled() is True

    calls: dict[str, tuple] = {}

    def _fake_attnres(blocks, prefix, nw, pw, eps):
        calls["p1"] = (tuple(blocks.shape), tuple(prefix.shape), eps)
        return prefix.clone()

    def _fake_p4(a, b):
        calls["p4"] = (tuple(a.shape), tuple(b.shape))
        return torch.nn.functional.linear(a, b)

    def _fake_p6(a, b):
        calls["p6"] = (tuple(a.shape), tuple(b.shape))
        return torch.nn.functional.linear(a.float(), b.float())

    def _fake_p7(scores, scale):
        calls["p7"] = (tuple(scores.shape), scale)
        scores.mul_(scale)
        return torch.softmax(scores, dim=-1, out=scores)

    def _fake_p11(x, gate, weight, eps):
        calls["p11"] = (tuple(x.shape), eps)
        return x.clone()

    fake_ops = types.SimpleNamespace(
        npu_kimi_block_attnres=_fake_attnres,
        npu_kimi_minvariant_gemm_bf16=_fake_p4,
        npu_kimi_minvariant_gemm_bf16_to_fp32=_fake_p6,
        npu_kimi_causal_softmax_fp32_=_fake_p7,
        npu_kimi_kda_norm_gate_bf16=_fake_p11,
    )
    monkeypatch.setattr(kimi_parity_mode, "_load_mindspeed_parity_ops", lambda: fake_ops)

    # P1 with M==1 -> M==2 selective pad and slice back to M==1
    blocks = torch.randn(1, 3, 16, dtype=torch.bfloat16)
    prefix = torch.randn(1, 16, dtype=torch.bfloat16)
    nw = torch.ones(16, dtype=torch.bfloat16)
    pw = torch.ones(1, 16, dtype=torch.bfloat16)
    y_p1 = kimi_parity_mode.parity_block_attnres(blocks, prefix, nw, pw, eps=1e-6)
    assert y_p1.shape == (1, 16)
    assert calls["p1"][0] == (2, 3, 16)
    assert calls["p1"][1] == (2, 16)

    # P4 batch-invariant GEMM
    x = torch.randn(2, 3, 16, dtype=torch.bfloat16)
    w = torch.randn(8, 16, dtype=torch.bfloat16)
    y_p4 = kimi_parity_mode.parity_linear_bf16(x, w)
    assert y_p4.shape == (2, 3, 8)
    assert calls["p4"] == ((6, 16), (8, 16))

    # P6 FP32 reduction boundary before BF16 cast
    reduced_dtypes: list[torch.dtype] = []

    def _record_reduce(t: torch.Tensor) -> torch.Tensor:
        reduced_dtypes.append(t.dtype)
        return t * 2.0

    y_p6 = kimi_parity_mode.parity_oproj_fp32_reduce(x, w, all_reduce_fn=_record_reduce)
    assert y_p6.dtype == torch.bfloat16
    assert reduced_dtypes == [torch.float32]
    assert calls["p6"] == ((6, 16), (8, 16))

    # P7-V3 causal softmax
    scores = torch.randn(2, 4, 8, dtype=torch.float32)
    y_p7 = kimi_parity_mode.parity_causal_softmax_fp32_(scores, scale=0.5)
    assert y_p7.shape == (2, 4, 8)
    assert calls["p7"] == ((2, 4, 8), 0.5)

    # P11 KDA norm gate
    y_p11 = kimi_parity_mode.parity_kda_norm_gate(
        torch.randn(2, 16, dtype=torch.bfloat16),
        torch.randn(2, 16, dtype=torch.bfloat16),
        torch.ones(16, dtype=torch.bfloat16),
        eps=1e-5,
    )
    assert y_p11.shape == (2, 16)
    assert calls["p11"] == ((2, 16), 1e-5)


def test_moe_order_invariant_combine_is_bit_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TRAIN_INFER_PARITY", "1")
    torch.manual_seed(42)
    # Use extreme dynamic range so floating-point addition order matters
    outs = torch.tensor(
        [[[1e3, -1e3, 1.0, 1e-2], [1e-4, 1e-4, 1e-4, 1e-4], [-1e3, 1e3, -1.0, 1e-2], [2.5, -2.5, 0.25, -0.5]]],
        dtype=torch.bfloat16,
    )
    weights = torch.tensor([[0.31, 0.27, 0.22, 0.20]], dtype=torch.float32)
    ids = torch.tensor([[11, 2, 15, 5]], dtype=torch.int64)

    perm = torch.tensor([2, 0, 3, 1])
    y_orig = kimi_parity_mode.parity_moe_order_invariant_combine(outs, weights, ids)
    y_perm = kimi_parity_mode.parity_moe_order_invariant_combine(outs[:, perm, :], weights[:, perm], ids[:, perm])
    assert torch.equal(y_orig, y_perm)
