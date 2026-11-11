# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.data.datasets.openpi_rlinf import official_sft_data_loader as loader


@dataclasses.dataclass
class Config:
    model: object
    data: object
    batch_size: int = 2
    num_workers: int = 8
    seed: int = 0
    assets_dirs: tuple = ()


class NativeRows(torch.utils.data.Dataset):
    def __len__(self):
        return 23

    def __getitem__(self, index):
        return {
            "state": np.arange(6, dtype=np.float32),
            "actions": np.full((10, 6), index, dtype=np.float32),
            "row": np.int64(index),
        }


@pytest.fixture
def setup_data(tmp_path, monkeypatch):
    import openpi.training.data_loader as official

    import rlinf.models.embodiment.openpi.dataconfig as dataconfig

    root = tmp_path / "canonical"
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    eps = [
        {"episode_index": 0, "source_episode_index": 20, "length": 12},
        {"episode_index": 1, "source_episode_index": 30, "length": 11},
    ]
    (root / "meta/episodes.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in eps)
    )
    rows = [
        {"episode_index": i, "frame_index": j, "index": offset + j, "task_index": i}
        for i, offset, n in [(0, 0, 12), (1, 12, 11)]
        for j in range(n)
    ]
    pq.write_table(
        pa.Table.from_pylist(rows), root / "data/chunk-000/episode_000000.parquet"
    )
    (root / "meta/tasks.jsonl").write_text(
        "".join(
            json.dumps({"task_index": i, "task": f"task{i}"}) + "\n" for i in range(2)
        )
    )
    manifest = tmp_path / "split.json"
    manifest.write_text(
        json.dumps(
            {
                "train_episode_ids": [20],
                "validation_episode_ids": [30],
                "source_to_target_episode": {"20": 0, "30": 1},
            }
        )
    )
    cfg = OmegaConf.create(
        {
            "actor": {
                "seed": 321,
                "micro_batch_size": 2,
                "eval_batch_size": 100,
                "model": {
                    "model_type": "openpi_rlinf",
                    "model_path": "unused",
                    "num_action_chunks": 10,
                    "action_dim": 6,
                    "openpi": {
                        "config_name": "pi05_genkiarm_joint",
                        "model_action_dim": 32,
                    },
                },
            },
            "data": {
                "split_manifest": str(manifest),
                "action_drop_small": 0.9,
                "carry_low_boost": 99,
            },
        }
    )
    data_config = SimpleNamespace(norm_stats={"train_only": True}, rlds_data_dir=None)
    config = Config(
        model=SimpleNamespace(action_horizon=10, action_dim=32),
        data=SimpleNamespace(create=lambda *a: data_config),
    )
    calls = []
    monkeypatch.setattr(dataconfig, "get_openpi_config", lambda *a, **kw: config)
    monkeypatch.setattr(official, "create_torch_dataset", lambda *a, **kw: NativeRows())
    monkeypatch.setattr(
        official,
        "transform_dataset",
        lambda dataset, dc, **kw: calls.append(dc) or dataset,
    )
    monkeypatch.setattr(
        loader,
        "_apply_action_frame_oversampling",
        lambda *a, **kw: pytest.fail("Panda heuristics called for Genki"),
    )
    return cfg, str(root), calls


def test_real_subset_finite_training_epoch_seed_and_native_width(setup_data):
    cfg, root, calls = setup_data
    result, dc = loader.build_official_openpi_sft_dataloader(
        cfg, world_size=1, rank=0, data_paths=root
    )
    inner = result._data_loader._data_loader
    assert inner.dataset.indices == [0, 1, 2]
    assert inner.num_workers == 0
    assert isinstance(inner.sampler, torch.utils.data.DistributedSampler)
    assert inner.sampler.seed == 321
    assert loader.get_official_openpi_sft_num_batches(result) == 1
    batches = list(result._data_loader)
    assert len(batches) == 1
    assert batches[0]["actions"].shape == (2, 10, 6)
    assert batches[0]["state"].shape == (2, 6)
    assert calls == [dc]
    assert len(list(result._data_loader)) == 1


def test_validation_every_complete_start_exactly_once_and_deterministic(setup_data):
    cfg, root, _ = setup_data
    result, _ = loader.build_official_openpi_sft_dataloader(
        cfg, 1, 0, root, eval_dataset=True
    )
    inner = result._data_loader._data_loader
    assert inner.dataset.indices == [12, 13]
    assert [x["source_episode_index"] for x in result.genkiarm_validation_metadata] == [
        30,
        30,
    ]
    assert [x["source_frame_index"] for x in result.genkiarm_validation_metadata] == [
        0,
        1,
    ]
    assert [x["task_index"] for x in result.genkiarm_validation_metadata] == [1, 1]
    assert [x["prompt"] for x in result.genkiarm_validation_metadata] == [
        "task1",
        "task1",
    ]
    assert inner.batch_size == 1
    assert isinstance(inner.sampler, torch.utils.data.SequentialSampler)
    assert loader.get_official_openpi_sft_num_batches(result) == 2
    assert [int(b["row"][0]) for b in result._data_loader] == [12, 13]
    assert [int(b["row"][0]) for b in result._data_loader] == [12, 13]


@pytest.mark.parametrize(
    "field,value",
    [
        ("data.split_manifest", None),
        ("actor.model.action_dim", 7),
        ("actor.model.num_action_chunks", 9),
    ],
)
def test_genki_requires_manifest_and_native_shape(setup_data, field, value):
    cfg, root, _ = setup_data
    OmegaConf.update(cfg, field, value)
    with pytest.raises(ValueError):
        loader.build_official_openpi_sft_dataloader(cfg, 1, 0, root)


def test_non_genki_keeps_official_creation_and_existing_heuristics(
    setup_data, monkeypatch
):
    import openpi.training.data_loader as official

    cfg, root, _ = setup_data
    cfg.actor.model.openpi.config_name = "pi05_panda_existing"
    data = SimpleNamespace()
    result = SimpleNamespace(data_config=lambda: data)
    seen = []
    monkeypatch.setattr(
        official,
        "create_data_loader",
        lambda *a, **kw: seen.append("official") or result,
    )
    monkeypatch.setattr(
        loader,
        "_apply_action_frame_oversampling",
        lambda *a, **kw: seen.append("panda") or result,
    )
    actual, dc = loader.build_official_openpi_sft_dataloader(cfg, 1, 0, root)
    assert actual is result and dc is data
    assert seen == ["official", "panda"]


def test_worker_epoch_api_changes_training_order_and_restores_same_epoch(setup_data):
    from rlinf.data.datasets.common.epoch import forward_set_epoch

    cfg, root, _ = setup_data
    result, _ = loader.build_official_openpi_sft_dataloader(cfg, 1, 0, root)
    assert result.genkiarm_row_indices == (0, 1, 2)
    assert result.genkiarm_dataset_root == str(Path(root).resolve())
    assert result.genkiarm_split_manifest == str(
        Path(cfg.data.split_manifest).resolve()
    )
    assert len(result.genkiarm_row_order_sha256) == 64
    forward_set_epoch(result, 0)
    first = [int(x) for batch in result._data_loader for x in batch["row"]]
    forward_set_epoch(result, 1)
    second = [int(x) for batch in result._data_loader for x in batch["row"]]
    forward_set_epoch(result, 0)
    repeated = [int(x) for batch in result._data_loader for x in batch["row"]]
    assert first != second
    assert first == repeated


def test_genki_pytorch_loader_avoids_jax_backend_initialization(
    setup_data, monkeypatch
):
    import openpi.training.data_loader as official

    cfg, root, _ = setup_data

    def fail_process_count():
        raise AssertionError("JAX backend must not initialize in PyTorch Genki mode")

    monkeypatch.setattr(official.jax, "process_count", fail_process_count)
    result, _ = loader.build_official_openpi_sft_dataloader(
        cfg, world_size=1, rank=0, data_paths=root
    )
    assert official.jax.process_count is fail_process_count
    assert loader.get_official_openpi_sft_num_batches(result) == 1


def test_sharded_loader_supports_read_only_openpi_torch_loader_property(setup_data):
    from rlinf.data.datasets.openpi_rlinf import official_sft_data_loader as loader
    from rlinf.workers.sft.genkiarm_eval import build_genkiarm_sharded_loader

    cfg, root, _ = setup_data
    full, _ = loader.build_official_openpi_sft_dataloader(
        cfg, world_size=1, rank=0, data_paths=root, eval_dataset=True
    )
    shard = build_genkiarm_sharded_loader(full, rank=0, world_size=1)
    assert loader.get_official_openpi_sft_num_batches(shard) == (
        loader.get_official_openpi_sft_num_batches(full)
    )
    assert shard.genkiarm_row_indices == full.genkiarm_row_indices
    assert shard.genkiarm_validation_metadata == full.genkiarm_validation_metadata
