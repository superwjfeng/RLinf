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
"""LeRobot transforms for absolute-position GenkiArm demonstrations."""

import dataclasses
import pathlib

import openpi.models.model as _model
import openpi.transforms as _transforms
from openpi.training.config import DataConfig

from rlinf.models.embodiment.openpi.dataconfig.libero_dataconfig import (
    LeRobotLiberoDataConfig,
)
from rlinf.models.embodiment.openpi.policies import genkiarm_policy


@dataclasses.dataclass(frozen=True)
class LeRobotGenkiArmDataConfig(LeRobotLiberoDataConfig):
    """Use native LeRobot v3 names with two cameras and six-axis targets."""

    def create(
        self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig
    ) -> DataConfig:
        if self.extra_delta_transform:
            raise ValueError(
                "GenkiArm uses absolute native positions; extra delta transforms are forbidden"
            )
        config = super().create(assets_dirs, model_config)
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "observation.images.global",
                        "observation/wrist_image": "observation.images.wrist",
                        "observation/state": "observation.state",
                        "actions": "action",
                        "prompt": "task",
                    }
                )
            ]
        )
        return dataclasses.replace(
            config,
            repack_transforms=repack_transform,
            use_quantile_norm=True,
            action_sequence_keys=("actions",),
            data_transforms=_transforms.Group(
                inputs=[
                    genkiarm_policy.GenkiArmInputs(model_type=model_config.model_type)
                ],
                outputs=[genkiarm_policy.GenkiArmOutputs()],
            ),
        )
