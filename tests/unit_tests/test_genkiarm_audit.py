# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""LoRA provenance must prove frozen VLM bases and a dense action expert."""

import json

import pytest
import torch


def _leaf(root, name, size, trainable):
    parent = root
    parts = name.split(".")
    for part in parts[:-1]:
        if not hasattr(parent, part):
            parent.add_module(part, torch.nn.Module())
        parent = getattr(parent, part)
    parameter = torch.nn.Parameter(torch.ones(size))
    parameter.requires_grad = trainable
    parent.register_parameter(parts[-1], parameter)


def _lora_policy():
    model = torch.nn.Module()
    _leaf(
        model,
        "paligemma_with_expert.paligemma.model.q_proj.weight",
        8,
        False,
    )
    _leaf(
        model,
        "paligemma_with_expert.paligemma.model.q_proj.lora_A.default.weight",
        2,
        True,
    )
    _leaf(
        model,
        "paligemma_with_expert.paligemma.model.q_proj.lora_B.default.weight",
        2,
        True,
    )
    _leaf(model, "paligemma_with_expert.gemma_expert.layer.weight", 5, True)
    _leaf(model, "action_in_proj.weight", 3, True)
    _leaf(model, "action_out_proj.weight", 3, True)
    return model


def test_post_lora_scope_is_frozen_vlm_plus_adapters_and_dense_expert(tmp_path):
    from rlinf.models.embodiment.openpi.genkiarm_audit import (
        record_post_lora_parameters,
    )

    record_post_lora_parameters(_lora_policy(), str(tmp_path))
    payload = json.loads((tmp_path / "lora_parameters.json").read_text())
    assert payload["mode"] == "vlm_lora_plus_dense_action_expert"
    assert payload["lora_numel"] == 4
    assert payload["expert_numel"] == 5
    assert payload["trainable_numel"] == 15
    assert payload["frozen_numel"] == 8


def test_post_lora_audit_rejects_trainable_base_vlm(tmp_path):
    from rlinf.models.embodiment.openpi.genkiarm_audit import (
        record_post_lora_parameters,
    )

    model = _lora_policy()
    model.get_parameter(
        "paligemma_with_expert.paligemma.model.q_proj.weight"
    ).requires_grad = True
    with pytest.raises(ValueError, match="base VLM"):
        record_post_lora_parameters(model, str(tmp_path))
