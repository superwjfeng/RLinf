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
"""Public base loading must restore only a proven tied embedding alias."""

import pytest
import torch

CANONICAL = "paligemma_with_expert.paligemma.lm_head.weight"
ALIAS = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"


def loader():
    try:
        from rlinf.models.embodiment.openpi.genkiarm_weights import (
            load_genkiarm_weights,
        )
    except ImportError as exc:
        if "genkiarm_weights" in str(exc):
            pytest.fail(
                "Strict GenkiArm weights loader is not implemented", pytrace=False
            )
        raise
    return load_genkiarm_weights


def policy(tied=True):
    result = torch.nn.Module()
    for name in [CANONICAL, ALIAS]:
        parent = result
        for part in name.split(".")[:-1]:
            if not hasattr(parent, part):
                parent.add_module(part, torch.nn.Module())
            parent = getattr(parent, part)
        parent.register_parameter("weight", torch.nn.Parameter(torch.zeros(4, 3)))
    if tied:
        result.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight = result.get_parameter(
            CANONICAL
        )
    result.register_parameter("projection", torch.nn.Parameter(torch.zeros(3)))
    return result


def test_public_base_alias_restored_without_mutating_source():
    model = policy()
    source = {CANONICAL: torch.arange(12.0).reshape(4, 3), "projection": torch.ones(3)}
    loader()(model, source)
    assert ALIAS not in source
    assert model.get_parameter(ALIAS) is model.get_parameter(CANONICAL)
    torch.testing.assert_close(model.get_parameter(ALIAS), source[CANONICAL])


def test_non_alias_missing_tensor_is_fatal():
    with pytest.raises(RuntimeError, match="projection"):
        loader()(policy(), {CANONICAL: torch.ones(4, 3)})


def test_alias_requires_actual_parameter_sharing():
    with pytest.raises(ValueError, match="tied"):
        loader()(
            policy(tied=False),
            {CANONICAL: torch.ones(4, 3), "projection": torch.ones(3)},
        )
