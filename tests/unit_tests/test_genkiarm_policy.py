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
"""Contracts for the GenkiArm absolute joint-position policy adapter."""

import numpy as np
import pytest


def policy_classes():
    try:
        from rlinf.models.embodiment.openpi.policies.genkiarm_policy import (
            GenkiArmInputs,
            GenkiArmOutputs,
        )
    except ImportError as exc:
        if "genkiarm_policy" in str(exc):
            pytest.fail("GenkiArm policy adapter is not implemented", pytrace=False)
        raise
    from openpi.models.model import ModelType

    return GenkiArmInputs, GenkiArmOutputs, ModelType


def example():
    return {
        "observation/state": np.array(
            [1.0, -2.0, 3.0, 4.0, 5.0, 23.5], dtype=np.float32
        ),
        "observation/image": np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3),
        "observation/wrist_image": np.full((8, 8, 3), 77, dtype=np.uint8),
        "actions": np.tile(
            np.array([2.0, -1.0, 4.0, 3.0, 6.0, 37.2], dtype=np.float32), (10, 1)
        ),
        "prompt": "Move the Chinese chess piece according to ICCS notation: e3e4.",
    }


def test_inputs_preserve_native_positions_gripper_and_camera_orientation():
    inputs, _, types = policy_classes()
    sample = example()
    result = inputs(model_type=types.PI0)(sample)
    np.testing.assert_array_equal(result["state"], sample["observation/state"])
    np.testing.assert_array_equal(result["actions"], sample["actions"])
    np.testing.assert_array_equal(
        result["image"]["base_0_rgb"], sample["observation/image"]
    )
    np.testing.assert_array_equal(
        result["image"]["left_wrist_0_rgb"], sample["observation/wrist_image"]
    )
    assert not result["image_mask"]["right_wrist_0_rgb"]
    assert result["prompt"] == sample["prompt"]


@pytest.mark.parametrize("key", ["observation/state", "actions"])
def test_inputs_reject_wrong_native_width(key):
    inputs, _, types = policy_classes()
    sample = example()
    sample[key] = np.zeros(
        7 if key == "observation/state" else (10, 7), dtype=np.float32
    )
    with pytest.raises(ValueError, match="6"):
        inputs(model_type=types.PI0)(sample)


def test_inputs_reject_nonfinite_state():
    inputs, _, types = policy_classes()
    sample = example()
    sample["observation/state"][2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        inputs(model_type=types.PI0)(sample)


def test_outputs_trim_model_padding_without_changing_native_values():
    _, outputs, _ = policy_classes()
    values = np.arange(10 * 32, dtype=np.float32).reshape(10, 32)
    result = outputs()({"actions": values})["actions"]
    assert result.shape == (10, 6)
    np.testing.assert_array_equal(result, values[:, :6])


def test_outputs_reject_truncated_action_vectors():
    _, outputs, _ = policy_classes()
    with pytest.raises(ValueError, match="6"):
        outputs()({"actions": np.zeros((10, 5), dtype=np.float32)})
