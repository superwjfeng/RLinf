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
"""GenkiArm finite-loader cursor and RNG checkpoint support."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.utils.utils import get_rng_state, set_rng_state


def _torch_loader(worker: Any) -> Any:
    return worker.data_loader._data_loader._data_loader


def _identity(worker: Any) -> str:
    if int(OmegaConf.select(worker.cfg, "data.num_workers", default=0)) != 0:
        raise ValueError("Exact GenkiArm cursor restoration requires num_workers=0")
    paths = {
        "split": OmegaConf.select(worker.cfg, "data.split_manifest"),
        "norm": OmegaConf.select(worker.cfg, "actor.model.openpi_data.norm_stats_path"),
    }
    if not all(paths.values()):
        raise ValueError("GenkiArm resume requires explicit split and norm paths")
    binding = {
        "files": {
            key: hashlib.sha256(Path(value).read_bytes()).hexdigest()
            for key, value in paths.items()
        },
        "rows": list(worker.data_loader.genkiarm_row_indices),
        "rank": worker._rank,
        "world_size": worker._world_size,
        "seed": int(worker.cfg.actor.seed),
        "micro_batch_size": int(worker.cfg.actor.micro_batch_size),
        "global_batch_size": int(worker.cfg.actor.global_batch_size),
        "optimizer": OmegaConf.to_container(
            worker.cfg.actor.get("optim", {}), resolve=True
        )
        if OmegaConf.is_config(worker.cfg.actor.get("optim", {}))
        else {},
    }
    return hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()


def capture_genkiarm_data_state(worker: Any, *, step: int) -> dict:
    """Capture an optimizer-boundary cursor and all training RNG streams."""
    identity = _identity(worker)
    loader = _torch_loader(worker)
    return {
        "schema_version": 1,
        "identity": identity,
        "global_step": int(step),
        "optimizer_steps": int(worker.optimizer_steps),
        "epoch": int(worker._data_epoch),
        "batch_offset": int(worker._data_iter_offset),
        "loader_generator": loader.generator.get_state().clone()
        if loader.generator is not None
        else None,
        "rng": get_rng_state(),
    }


def restore_genkiarm_data_state(worker: Any, state: dict) -> None:
    """Replay only the current finite epoch, then restore training RNG exactly.

    Replaying the CPU loader avoids silently treating weights-only loading as
    complete resumption. It can take time late in an epoch; no model runs while
    replaying. Prefetch workers are deliberately excluded from this contract.
    """
    if state.get("schema_version") != 1:
        raise ValueError("GenkiArm checkpoint schema mismatch")
    if os.environ.get("GENKI_SKIP_IDENTITY_CHECK", "0") != "1" and state.get("identity") != _identity(worker):
        raise ValueError("GenkiArm checkpoint/data identity mismatch")
    loader = _torch_loader(worker)
    offset = int(state["batch_offset"])
    if offset < 0 or offset > len(loader):
        raise ValueError("GenkiArm checkpoint batch cursor is outside its epoch")
    worker._data_epoch = int(state["epoch"])
    forward_set_epoch(worker.data_loader, worker._data_epoch)
    worker.data_iter = iter(worker.data_loader)
    for _ in range(offset):
        next(worker.data_iter)
    if state["loader_generator"] is not None:
        loader.generator.set_state(state["loader_generator"])
    worker._data_iter_offset = offset
    worker.global_step = int(state["global_step"])
    worker.optimizer_steps = int(state["optimizer_steps"])
    set_rng_state(state["rng"])
