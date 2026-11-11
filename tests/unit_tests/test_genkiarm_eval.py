# Copyright 2026 The RLinf Authors.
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

"""Genki validation uses per-start draws and instruction-balanced six-axis loss."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rlinf.workers.sft.genkiarm_eval import evaluate_genkiarm_flow_loss


class Loader:
    def __init__(self, task_ids):
        self.genkiarm_validation_metadata = [
            {
                "task_index": task,
                "prompt": f"task-{task}",
                "source_episode_index": i,
                "source_frame_index": 3,
            }
            for i, task in enumerate(task_ids)
        ]
        self.batches = [
            {"actions": torch.zeros(1, 10, 32), "value": float(task * 10)}
            for task in task_ids
        ]

    def __iter__(self):
        return iter(self.batches)


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.frozen = torch.nn.Sequential(torch.nn.Dropout(), torch.nn.Linear(1, 1))
        self.calls = []

    def forward(
        self, *, forward_type, data, genki_validation=False, noise=None, time=None
    ):
        assert genki_validation
        assert not any(module.training for module in self.modules())
        assert not torch.is_grad_enabled()
        assert noise.shape == data["actions"].shape
        assert time.shape == (1,)
        self.calls.append((noise.clone(), time.clone()))
        torch.rand(2)
        random.random()
        np.random.random()
        loss = torch.full((1, 10, 32), 1000000.0)
        loss[:, :, :6] = data["value"] + torch.arange(1.0, 7.0)
        return loss


def test_primary_score_balances_instructions_and_ignores_26_padded_axes():
    model = Policy()
    loader = Loader([0] + [1] * 2 + [2] * 3 + [3] * 4 + [4] * 5)
    report = evaluate_genkiarm_flow_loss(model, loader, num_batches=15, seed=42)
    assert report["val_loss"] == pytest.approx(23.5)
    assert report["val_loss_frame_weighted"] == pytest.approx(30.1666666667)
    assert report["validation_samples"] == 15
    for task in range(5):
        assert report[f"validation/task_{task}/sample_count"] == task + 1
        assert report[f"validation/task_{task}/loss"] == pytest.approx(task * 10 + 3.5)
        for axis in range(6):
            assert (
                report[f"validation/task_{task}/axis_{axis}_loss"]
                == task * 10 + axis + 1
            )
    for axis in range(6):
        assert report[f"validation/axis_{axis}_loss"] == axis + 21


def test_per_start_draws_repeat_after_reordering_and_restore_every_module_and_rng():
    model = Policy().train()
    model.frozen.eval()
    loader = Loader(range(5))
    modes = [m.training for m in model.modules()]
    cpu_rng = torch.random.get_rng_state().clone()
    py_rng = random.getstate()
    np_rng = np.random.get_state()
    first = evaluate_genkiarm_flow_loss(model, loader, num_batches=5, seed=42)
    assert modes == [m.training for m in model.modules()]
    assert torch.equal(cpu_rng, torch.random.get_rng_state())
    assert py_rng == random.getstate()
    assert np.array_equal(np_rng[1], np.random.get_state()[1])
    second = evaluate_genkiarm_flow_loss(model, loader, num_batches=5, seed=42)
    assert first == second
    for a, b in zip(model.calls[:5], model.calls[5:], strict=True):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    loader.batches.reverse()
    loader.genkiarm_validation_metadata.reverse()
    evaluate_genkiarm_flow_loss(model, loader, num_batches=5, seed=42)
    for a, b in zip(model.calls[:5], reversed(model.calls[10:]), strict=True):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_missing_instruction_is_rejected_and_modes_restored_on_error():
    model = Policy().train()
    model.frozen.eval()
    modes = [m.training for m in model.modules()]
    with pytest.raises(ValueError, match="instruction"):
        evaluate_genkiarm_flow_loss(model, Loader([0, 1]), num_batches=2, seed=42)
    assert modes == [m.training for m in model.modules()]


def test_empty_validation_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        evaluate_genkiarm_flow_loss(Policy(), Loader([]), num_batches=0, seed=42)


def test_nonfinite_valid_axis_rejected_but_padded_nonfinite_ignored():
    class Nonfinite(Policy):
        def forward(self, **kwargs):
            loss = super().forward(**kwargs)
            loss[:, :, 6:] = float("nan")
            if kwargs["data"]["value"] == 40:
                loss[:, :, 0] = float("nan")
            return loss

    with pytest.raises(ValueError, match="finite"):
        evaluate_genkiarm_flow_loss(
            Nonfinite(), Loader(range(5)), num_batches=5, seed=42
        )


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        q_proj = torch.nn.Linear(2, 2)
        self.paligemma = SimpleNamespace(
            language_model=SimpleNamespace(
                layers=[SimpleNamespace(self_attn=SimpleNamespace(q_proj=q_proj))]
            )
        )

    def forward(self, **kwargs):
        return (None, kwargs["inputs_embeds"][1]), None


class TinyFlow(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.config = SimpleNamespace(
            action_horizon=10,
            action_chunk=10,
            action_env_dim=6,
            config_name="pi05_genkiarm_joint",
            use_rlt=False,
        )
        self.paligemma_with_expert = Backbone()
        self.action_out_proj = torch.nn.Linear(2, 32, bias=False)
        torch.nn.init.zeros_(self.action_out_proj.weight)
        self.preprocess_train = []

    def _preprocess_observation(self, observation, train):
        self.preprocess_train.append(train)
        return None, None, None, None, observation["state"]

    def embed_prefix(self, *args):
        return (
            torch.zeros(1, 1, 2),
            torch.ones(1, 1, dtype=torch.bool),
            torch.zeros(1, 1, dtype=torch.bool),
        )

    def embed_suffix(self, state, x_t, time):
        self.seen_time = time.clone()
        return (
            torch.zeros(1, 10, 2),
            torch.ones(1, 10, dtype=torch.bool),
            torch.ones(1, 10, dtype=torch.bool),
            None,
        )

    def _prepare_attention_masks_4d(self, mask):
        return mask[:, None]


def test_pure_forward_disables_augmentation_and_uses_explicit_noise_time():
    from rlinf.workers.sft.genkiarm_eval import genkiarm_forward_loss

    model = TinyFlow().eval()
    actions = torch.ones(1, 10, 32)
    noise = torch.full_like(actions, 3.0)
    time = torch.tensor([0.25])
    with torch.no_grad():
        loss = genkiarm_forward_loss(
            model,
            {"observation": {"state": torch.zeros(1, 32)}, "actions": actions},
            noise=noise,
            time=time,
        )
    assert model.preprocess_train == [False]
    assert torch.equal(model.seen_time, time)
    assert loss.shape == (1, 10, 32)
    assert torch.equal(loss, torch.full_like(loss, 4.0))


def test_padded_nonfinite_axes_do_not_enter_validation_metric():
    class PaddedNan(Policy):
        def forward(self, **kwargs):
            loss = super().forward(**kwargs)
            loss[:, :, 6:] = float("nan")
            return loss

    report = evaluate_genkiarm_flow_loss(
        PaddedNan(), Loader(range(5)), num_batches=5, seed=42
    )
    assert report["val_loss"] == 23.5


def test_exception_restores_mixed_module_modes_and_training_rng():
    class Failing(Policy):
        def forward(self, **kwargs):
            super().forward(**kwargs)
            raise RuntimeError("test forward failure")

    model = Failing().train()
    model.frozen.eval()
    modes = [m.training for m in model.modules()]
    state = torch.random.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="test forward failure"):
        evaluate_genkiarm_flow_loss(model, Loader(range(5)), num_batches=5, seed=42)
    assert modes == [m.training for m in model.modules()]
    assert torch.equal(state, torch.random.get_rng_state())


def test_real_sft_dispatch_routes_genki_validation_before_training_mutations():
    from rlinf.models.embodiment.openpi.openpi_action_model import (
        OpenPi0ForRLActionPrediction,
    )

    model = TinyFlow().eval()
    data = {
        "observation": {"state": torch.zeros(1, 32)},
        "actions": torch.ones(1, 10, 32),
    }
    with torch.no_grad():
        loss = OpenPi0ForRLActionPrediction.sft_forward(
            model,
            data,
            genki_validation=True,
            noise=torch.zeros(1, 10, 32),
            time=torch.tensor([0.5]),
        )
    assert loss.shape == (1, 10, 32)
    assert torch.equal(loss, torch.ones_like(loss))
    assert model.preprocess_train == [False]


def test_worker_get_eval_requires_explicit_draws_and_routes_normal_model_forward():
    from contextlib import nullcontext

    from omegaconf import OmegaConf

    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    worker = SimpleNamespace(
        cfg=OmegaConf.create(
            {"actor": {"model": {"openpi": {"config_name": "pi05_genkiarm_joint"}}}}
        ),
        model=Policy().eval(),
        amp_context=nullcontext(),
    )
    batch = Loader([0]).batches[0]
    with torch.no_grad():
        result = FSDPVlaSftWorker.get_eval_model_output(
            worker, batch, noise=torch.zeros(1, 10, 32), time=torch.tensor([0.5])
        )
    assert result.shape == (1, 10, 32)
    with pytest.raises(ValueError, match="explicit"):
        FSDPVlaSftWorker.get_eval_model_output(worker, batch)


class WrappedLoader:
    def __init__(self, count=6):
        self.genkiarm_validation_metadata = Loader(
            [task for task in range(5) for _ in range(count)]
        ).genkiarm_validation_metadata
        data = [
            {"actions": torch.zeros(10, 32), "value": float(task * 10)}
            for task in range(5)
            for _ in range(count)
        ]
        self._data_loader = SimpleNamespace(
            torch_loader=torch.utils.data.DataLoader(data, batch_size=1),
            _num_batches=len(data),
        )

    def __iter__(self):
        return iter(self._data_loader.torch_loader)


def test_probe_is_stable_balanced_and_only_reads_selected_samples():
    from rlinf.workers.sft.genkiarm_eval import build_genkiarm_probe_loader

    loader = WrappedLoader()
    probe = build_genkiarm_probe_loader(loader, per_instruction=2, seed=42)
    assert len(list(probe)) == 10
    assert len(list(loader)) == 30
    assert [m["task_index"] for m in probe.genkiarm_validation_metadata].count(4) == 2
    again = build_genkiarm_probe_loader(loader, per_instruction=2, seed=42)
    assert probe.genkiarm_validation_metadata == again.genkiarm_validation_metadata
    result = evaluate_genkiarm_flow_loss(Policy(), probe, num_batches=10, seed=42)
    assert result["val_loss"] == 23.5


def test_worker_probe_never_emits_full_val_loss_or_changes_training_iterator():
    from contextlib import nullcontext

    from omegaconf import OmegaConf

    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    cursor = iter(["next-train-batch", "second-train-batch"])
    cfg = OmegaConf.create(
        {
            "actor": {"model": {"openpi": {"config_name": "pi05_genkiarm_joint"}}},
            "data": {"validation_seed": 42, "validation_probe_per_instruction": 2},
        }
    )
    worker = SimpleNamespace(
        cfg=cfg,
        model=Policy(),
        amp_context=nullcontext(),
        worker_timer=nullcontext,
        eval_data_loader=WrappedLoader(),
        eval_batch_size=1,
        _world_size=1,
        data_iter=cursor,
    )
    worker.get_eval_model_output = lambda batch, **kwargs: (
        FSDPVlaSftWorker.get_eval_model_output(worker, batch, **kwargs)
    )
    probe = FSDPVlaSftWorker.run_eval(worker, mode="probe")
    assert probe["probe_loss"] == 23.5 and "val_loss" not in probe
    assert probe["probe_samples"] == 10
    full = FSDPVlaSftWorker.run_eval(worker, mode="full")
    assert full["val_loss"] == 23.5 and full["validation_samples"] == 30
    assert worker.data_iter is cursor
    assert next(worker.data_iter) == "next-train-batch"


def test_musa_validation_restores_cpu_and_device_rng_and_repeats_draws():
    import torch_musa  # noqa: F401

    if not torch.musa.is_available():
        pytest.skip("Requires the separately reserved MUSA test GPU")

    class MusaPolicy(Policy):
        def forward(self, **kwargs):
            result = super().forward(**kwargs)
            torch.rand(3, device=self.weight.device)
            return result.to(self.weight.device)

    model = MusaPolicy().to("musa:0").train()
    model.frozen.eval()
    cpu = torch.random.get_rng_state().clone()
    musa = torch.musa.get_rng_state(0).clone()
    first = evaluate_genkiarm_flow_loss(model, Loader(range(5)), num_batches=5, seed=42)
    assert torch.equal(cpu, torch.random.get_rng_state())
    assert torch.equal(musa, torch.musa.get_rng_state(0))
    second = evaluate_genkiarm_flow_loss(
        model, Loader(range(5)), num_batches=5, seed=42
    )
    assert first == second
    assert torch.equal(musa, torch.musa.get_rng_state(0))
    assert model.training and not model.frozen.training


def test_eight_rank_shards_partition_validation_without_padding():
    from rlinf.workers.sft.genkiarm_eval import build_genkiarm_sharded_loader

    loader = WrappedLoader()
    shards = [
        build_genkiarm_sharded_loader(loader, rank=rank, world_size=8)
        for rank in range(8)
    ]
    identities = [
        [m["source_episode_index"] for m in shard.genkiarm_validation_metadata]
        for shard in shards
    ]
    flattened = [identity for group in identities for identity in group]
    assert len(flattened) == len(loader.genkiarm_validation_metadata)
    assert len(set(flattened)) == len(flattened)
    assert sorted(flattened) == sorted(
        m["source_episode_index"] for m in loader.genkiarm_validation_metadata
    )
    assert [len(group) for group in identities] == [4, 4, 4, 4, 4, 4, 3, 3]
    assert all(shard.genkiarm_full_sample_count == 30 for shard in shards)


def test_rank_local_metric_aggregation_matches_single_rank_evaluation():
    from rlinf.workers.sft.genkiarm_eval import (
        aggregate_genkiarm_validation_metrics,
    )

    full = evaluate_genkiarm_flow_loss(
        Policy(), Loader([0, 0, 1, 2, 3, 4, 4]), num_batches=7, seed=42
    )
    local = [
        evaluate_genkiarm_flow_loss(
            Policy(),
            Loader(task_ids),
            num_batches=len(task_ids),
            seed=42,
            require_all_tasks=False,
        )
        for task_ids in ([0, 0, 1], [2, 3, 4, 4])
    ]
    merged = aggregate_genkiarm_validation_metrics(local)
    assert merged["validation/ranks"] == 2
    assert merged["validation_samples"] == full["validation_samples"]
    assert merged["val_loss"] == pytest.approx(full["val_loss"])
    assert merged["val_loss_frame_weighted"] == pytest.approx(
        full["val_loss_frame_weighted"]
    )
    for task in range(5):
        assert (
            merged[f"validation/task_{task}/sample_count"]
            == full[f"validation/task_{task}/sample_count"]
        )
        assert merged[f"validation/task_{task}/loss"] == pytest.approx(
            full[f"validation/task_{task}/loss"]
        )
