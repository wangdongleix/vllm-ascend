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

"""Exercise native vLLM prompt updates without device kernels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from vllm.models.kimi_k3.common.mm_preprocess import navit_resize_image
from vllm.multimodal.parse import ImageProcessorItems, MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing.processor import _apply_token_matches_with_placeholders

from vllm_ascend.models.kimi_k3.kimi_k3 import AscendKimiK3MultiModalProcessor


@pytest.fixture
def processor():
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "image": 1, "56x28": 2, "28x28": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        additional_special_tokens=[
            "<|kimi_image_placeholder|>",
            "<|media_begin|>",
            "<|media_content|>",
            "<|media_pad|>",
            "<|media_end|>",
        ],
    )

    def feature_count(media):
        return navit_resize_image(*media["image"].size, 14, 2, 64, 8, None)["num_tokens"]

    info = SimpleNamespace(
        ctx=SimpleNamespace(tokenizer=tokenizer, call_hf_processor=lambda proc, data, kwargs: (data, kwargs)),
        media_token_id=tokenizer.convert_tokens_to_ids("<|media_pad|>"),
        media_token="<|media_pad|>",
        get_hf_config=lambda: SimpleNamespace(image_placeholder="<|kimi_image_placeholder|>"),
        get_tokenizer=lambda: tokenizer,
        get_data_parser=MultiModalDataParser,
        get_hf_processor=lambda **kwargs: None,
        media_tokens_calculator=feature_count,
    )
    return AscendKimiK3MultiModalProcessor(info, dummy_inputs=None)


@pytest.mark.parametrize(
    "count,prompt_format",
    [(0, "native"), (1, "native"), (1, "hf"), (2, "native"), (2, "hf"), (1, "expanded"), (2, "expanded")],
)
def test_native_prompt_updates_accept_raw_or_checkpoint_media_blocks(processor, prompt_format, count):
    tokenizer = processor.info.get_tokenizer()
    images = [Image.new("RGB", size) for size in [(56, 28), (28, 28)][:count]]

    def make_image_prompt(width, height, pads=1):
        return f"<|media_begin|>image {width}x{height}<|media_content|>" + "<|media_pad|>" * pads + "<|media_end|>"

    items = MultiModalDataItems({"image": ImageProcessorItems(images)} if images else {})
    updates = processor._get_mm_prompt_updates(items, {}, {})
    prompt = "".join(
        "<|kimi_image_placeholder|>"
        if prompt_format == "native"
        else make_image_prompt(*image.size, pads=(2, 1)[index] if prompt_format == "expanded" else 1)
        for index, image in enumerate(images)
    )
    original = tokenizer.encode(prompt + " image", add_special_tokens=False)
    expected = [token for targets in updates["image"] for token in targets[0].content.full] + [1]
    result, matches, placeholders = _apply_token_matches_with_placeholders(original, updates)
    expected_matches = [0 if prompt_format == "native" else 1] * count
    if prompt_format == "expanded":
        expected_matches = [2, 1][:count]
        assert result == original
    assert matches == {"image": expected_matches}
    assert [int(item.is_embed.sum()) for item in placeholders["image"]] == [2, 1][:count]
    assert result == expected
    assert result.count(processor.info.media_token_id) == (0, 2, 3)[count]
    assert original == tokenizer.encode(prompt + " image", add_special_tokens=False)


@pytest.mark.parametrize(
    "kwargs", [{}, {"images_kwargs": {}}, {"return_tensors": "pt", "truncation": False, "padding": False}]
)
def test_native_image_boundary_preserves_framework_kwargs(processor, kwargs):
    data = {"images": [Image.new("RGB", (56, 28))]}
    result = processor._call_hf_processor(data, kwargs)
    assert result[0] is data and result[1] is kwargs


@pytest.mark.parametrize(
    "kwargs",
    [
        {"images_kwargs": {"size": {"width": 28, "height": 28}}},
        {"size": {"width": 28, "height": 28}},
        {"in_patch_limit": 16},
    ],
)
def test_native_image_boundary_rejects_ignored_resize_overrides(processor, kwargs):
    with pytest.raises(TypeError, match="does not support image preprocessing overrides"):
        processor._call_hf_processor({"images": [Image.new("RGB", (56, 28))]}, kwargs)
