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
"""GenkiArm must supervise all ten native six-axis targets only."""

from contextlib import nullcontext
from types import SimpleNamespace
import torch
from omegaconf import OmegaConf


def test_genkiarm_sft_requests_valid_coordinate_loss():
    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    def forward(**kwargs):
        assert kwargs.get("use_action_chunk_loss") is True
        return torch.tensor(2.0)

    worker = SimpleNamespace(
        cfg=OmegaConf.create(
            {"actor": {"model": {"openpi": {"config_name": "pi05_genkiarm_joint"}}}}
        ),
        amp_context=nullcontext(),
        model=forward,
    )
    loss, metrics = FSDPVlaSftWorker.get_train_model_output(worker, object())
    assert loss.item() == metrics["loss"] == 2.0
