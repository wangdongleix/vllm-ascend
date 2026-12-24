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

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention, _KimiGDNMergedColumnParallelLinear

from vllm_ascend.ops.kimi_kda import AscendKimiK3DeltaAttention, _KimiTrainingInputMethod


@pytest.mark.parametrize("reduce_results", [False, True])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_output_projection_retains_fp32_until_reduction(reduce_results, tp_size):
    attention = AscendKimiK3DeltaAttention.__new__(AscendKimiK3DeltaAttention)
    nn.Module.__init__(attention)
    attention.uses_mixed_projection = False
    attention.qkv_layout = None
    attention.pcp_size = 1
    attention.tp_size = tp_size
    config = SimpleNamespace(
        kimi_training_backend=None, kimi_training_causal_conv1d=False, kimi_kda_oproj_fp32_reduce=True
    )
    with (
        patch("vllm.distributed.parallel_state._TP", SimpleNamespace(world_size=tp_size, rank_in_group=0)),
        patch("vllm_ascend.ops.kimi_kda.get_ascend_config", return_value=config),
    ):
        layer = RowParallelLinear(
            2 * tp_size, 1, bias=False, params_dtype=torch.bfloat16, reduce_results=reduce_results
        )
        layer.weight.data.fill_(1)
        attention.o_proj = layer
        attention._init_training_projections(None)
    hidden_states = torch.tensor([[1, 1 / 256]], dtype=torch.bfloat16)
    with (
        patch.object(KimiK3DeltaAttention, "forward", side_effect=lambda x, positions: layer(x)[0]),
        patch(
            "vllm.model_executor.layers.linear.tensor_model_parallel_all_reduce",
            side_effect=lambda partial: partial - 1,
        ) as all_reduce,
    ):
        output = attention._forward_projections(hidden_states, None)
    assert attention.o_proj is layer
    assert all_reduce.call_count == int(reduce_results and tp_size > 1)
    if tp_size == 1:
        assert output.dtype == torch.bfloat16 and output.item() == 1
    elif reduce_results:
        assert output.dtype == torch.bfloat16 and output.item() == 1 / 256
    else:
        assert output.dtype == torch.float32 and output.item() == 1 + 1 / 256


def test_padded_tp_projection_reuses_shards_across_weight_updates():
    tp_size, tp_rank, hidden_size, padding = 8, 3, 8, 15
    checkpoint_sizes = [16, 16, 16, 16, 8, 8]
    with patch("vllm.distributed.parallel_state._TP", SimpleNamespace(world_size=tp_size, rank_in_group=tp_rank)):
        layer = _KimiGDNMergedColumnParallelLinear(
            hidden_size,
            checkpoint_sizes + [padding * tp_size],
            replicated_shard_id=4,
            tp_size=tp_size,
            padding_size=padding,
            bias=False,
            params_dtype=torch.float32,
        )
    layer.quant_method = _KimiTrainingInputMethod()
    pointer = layer.weight.data_ptr()
    for version in (0, 1):
        expected = []
        for shard_id, rows in enumerate(checkpoint_sizes):
            source = torch.arange(rows * hidden_size, dtype=torch.float32).view(rows, hidden_size)
            source += version * 1000 + shard_id * 100
            local_rows = rows if shard_id == 4 else rows // tp_size
            offset = 0 if shard_id == 4 else tp_rank * local_rows
            expected.append(source[offset : offset + local_rows].clone())
            layer.weight.weight_loader(layer.weight, source, shard_id)
            source.fill_(-999)  # The IPC bucket may be reused immediately.
        assert layer.weight.data_ptr() == pointer
        expected.append(torch.zeros(padding, hidden_size))
        torch.testing.assert_close(layer.weight, torch.cat(expected), rtol=0, atol=0)
        output, _ = layer(torch.eye(hidden_size))
        torch.testing.assert_close(output, torch.cat(expected).T, rtol=0, atol=0)
