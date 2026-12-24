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

import pytest
import torch
import torch.nn.functional as F
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.models.kimi_k25_vit import MoonVision3dPatchEmbed

from vllm_ascend.models.kimi_k3.kimi_k3 import KimiTrainingPatchEmbed
from vllm_ascend.ops.kimi_pixel_norm import KimiPixelNormLut


@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("device_normalize", [False, True])
def test_patch_projection_matches_actor_fp32_linear_and_retains_names(monkeypatch, use_bias, device_normalize):
    with set_current_vllm_config(VllmConfig()):
        original = MoonVision3dPatchEmbed(
            out_dim=4, patch_size=2, pos_emb_height=1, pos_emb_width=5, patch_embed_proj_bias=use_bias
        ).to(torch.bfloat16)
    x = torch.randn(5, 3, 2, 2)
    pixels = x.flatten(1)
    if device_normalize:
        lut = (torch.arange(256) / 127.5 - 1).unsqueeze(1).expand(-1, 3)
        original.input_norm = KimiPixelNormLut(lut, dtype=original.proj.weight.dtype, device=x.device)
        monkeypatch.setattr(
            torch.ops.vllm, "kimi_pixel_norm_lut", lambda raw, table, cores: table[raw.long()], raising=False
        )
        x = torch.randint(256, x.shape, dtype=torch.uint8)
        pixels = lut[:, 0].bfloat16()[x.flatten(1).long()].float()
    patch = KimiTrainingPatchEmbed(original)
    grid = [[1, 1, 5]]
    pos = original.pos_emb.get_pos_embeds(grid)
    bias = original.proj.bias.float() if use_bias else None
    expected = F.linear(pixels, original.proj.weight.flatten(1).float(), bias).to(torch.bfloat16) + pos
    torch.testing.assert_close(patch(x, grid), expected, rtol=0, atol=0)
    torch.testing.assert_close(patch(x, grid, pos_embeds=pos), expected, rtol=0, atol=0)
    assert patch.state_dict().keys() == original.state_dict().keys()
    assert patch.proj.weight is original.proj.weight
