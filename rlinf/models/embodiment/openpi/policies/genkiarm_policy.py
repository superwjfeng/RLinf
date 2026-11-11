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
"""Native six-joint GenkiArm policy inputs and outputs."""

import dataclasses

import numpy as np

from rlinf.models.embodiment.openpi.policies.libero_policy import LiberoInputs


def _native_vector(value: object, name: str, rank: int) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != rank or array.shape[-1] != 6:
        raise ValueError(
            f"{name} must have rank {rank} and native width 6; got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    return array


@dataclasses.dataclass(frozen=True)
class GenkiArmInputs(LiberoInputs):
    """Preserve absolute native joint positions and the continuous gripper."""

    def __call__(self, data: dict) -> dict:
        _native_vector(data["observation/state"], "state", rank=1)
        if "actions" in data:
            _native_vector(data["actions"], "actions", rank=2)
        return super().__call__(data)


@dataclasses.dataclass(frozen=True)
class GenkiArmOutputs:
    """Remove the model's padded coordinates without changing native units."""

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        if actions.ndim != 2 or actions.shape[-1] < 6:
            raise ValueError(
                f"Model actions must have rank 2 and at least 6 coordinates; got {actions.shape}"
            )
        if not np.isfinite(actions).all():
            raise ValueError("Model actions must contain finite values")
        return {"actions": actions[:, :6]}
