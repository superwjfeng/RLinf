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
"""A restored loader must continue the same shuffled epoch and training RNG."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf


def functions():
    try:
        from rlinf.workers.sft.genkiarm_resume import (
            capture_genkiarm_data_state,
            restore_genkiarm_data_state,
        )
    except ImportError as exc:
        if "genkiarm_resume" in str(exc):
            pytest.fail(
                "GenkiArm cursor/RNG checkpoint support is not implemented",
                pytrace=False,
            )
        raise
    return capture_genkiarm_data_state, restore_genkiarm_data_state


class Loader:
    def __init__(self):
        self.sampler = torch.utils.data.distributed.DistributedSampler(
            list(range(20)), num_replicas=1, rank=0, seed=20261109, shuffle=True
        )
        inner = torch.utils.data.DataLoader(
            list(range(20)),
            batch_size=1,
            sampler=self.sampler,
            generator=torch.Generator().manual_seed(42),
        )
        self._data_loader = SimpleNamespace(_data_loader=inner)
        self.genkiarm_row_indices = tuple(range(20))

    def __iter__(self):
        return iter(self._data_loader._data_loader)


def worker(tmp_path):
    for name in ("split.json", "norm.json"):
        p = tmp_path / name
        if not p.exists():
            p.write_text("{}")
    cfg = OmegaConf.create(
        {
            "data": {"num_workers": 0, "split_manifest": str(tmp_path / "split.json")},
            "actor": {
                "seed": 20261109,
                "micro_batch_size": 1,
                "global_batch_size": 8,
                "model": {
                    "openpi_data": {"norm_stats_path": str(tmp_path / "norm.json")}
                },
            },
        }
    )
    result = SimpleNamespace(
        cfg=cfg,
        data_loader=Loader(),
        _data_epoch=2,
        _data_iter_offset=0,
        _world_size=1,
        _rank=0,
        optimizer_steps=3,
    )
    result.data_loader.sampler.set_epoch(2)
    result.data_iter = iter(result.data_loader)
    return result


def take(w, count):
    out = []
    for _ in range(count):
        out.append(
            (next(w.data_iter).item(), torch.randn(()).item(), np.random.random())
        )
        w._data_iter_offset += 1
    return out


def test_resume_matches_next_batches_and_cpu_numpy_rng(tmp_path):
    capture, restore = functions()
    torch.manual_seed(7)
    np.random.seed(8)
    original = worker(tmp_path)
    take(original, 3)
    state = capture(original, step=25)
    expected = take(original, 4)
    restored = worker(tmp_path)
    restore(restored, state)
    assert take(restored, 4) == expected
    assert restored._data_epoch == 2
    assert restored.global_step == 25


def test_changed_training_split_is_rejected(tmp_path):
    capture, restore = functions()
    state = capture(worker(tmp_path), step=25)
    (tmp_path / "split.json").write_text("changed")
    with pytest.raises(ValueError, match="identity"):
        restore(worker(tmp_path), state)


def test_unsupported_prefetch_workers_are_rejected(tmp_path):
    capture, _ = functions()
    w = worker(tmp_path)
    w.cfg.data.num_workers = 2
    with pytest.raises(ValueError, match="num_workers=0"):
        capture(w, step=25)
