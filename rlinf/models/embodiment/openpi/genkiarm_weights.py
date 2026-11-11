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
# openpi model configs

"""Strict loading for the public pi05 base and GenkiArm checkpoints."""

from collections.abc import Mapping

import torch

_CANONICAL_EMBEDDING = "paligemma_with_expert.paligemma.lm_head.weight"
_TIED_EMBEDDING_ALIAS = (
    "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
)


def load_genkiarm_weights(
    model: torch.nn.Module, state_dict: Mapping[str, torch.Tensor]
) -> None:
    """Restore the one shared embedding omitted by SafeTensors, then load strictly."""
    resolved = dict(state_dict)
    if _TIED_EMBEDDING_ALIAS not in resolved and _CANONICAL_EMBEDDING in resolved:
        if model.get_parameter(_TIED_EMBEDDING_ALIAS) is not model.get_parameter(
            _CANONICAL_EMBEDDING
        ):
            raise ValueError("The public base embedding alias must be a tied parameter")
        resolved[_TIED_EMBEDDING_ALIAS] = resolved[_CANONICAL_EMBEDDING]
    model.load_state_dict(resolved, strict=True)
