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

import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

MODULE = (
    Path(__file__).resolve().parents[2]
    / "rlinf/data/datasets/openpi_rlinf/genkiarm_split.py"
)


def selector():
    spec = importlib.util.spec_from_file_location("genkiarm_split", MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.select_genkiarm_rows


def make_dataset(tmp_path, permutation=False):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    episodes = [
        {"episode_index": 0, "source_episode_index": 20, "length": 12},
        {"episode_index": 1, "source_episode_index": 30, "length": 11},
    ]
    (root / "meta/episodes.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in episodes)
    )
    rows = [
        {
            "episode_index": e["episode_index"],
            "frame_index": j,
            "index": sum(x["length"] for x in episodes[:i]) + j,
        }
        for i, e in enumerate(episodes)
        for j in range(e["length"])
    ]
    pq.write_table(
        pa.Table.from_pylist(rows), root / "data/chunk-000/episode_000000.parquet"
    )
    manifest = {
        "train_episode_ids": [20],
        "validation_episode_ids": [30],
        "source_to_target_episode": {"20": 0, "30": 1},
    }
    mp = tmp_path / "split.json"
    mp.write_text(json.dumps(manifest))
    return root, mp, rows, manifest


def test_complete_chunks_source_mapping_and_no_leak(tmp_path):
    root, mp, _, _ = make_dataset(tmp_path)
    f = selector()
    assert f(str(root), str(mp), "train", 10) == [0, 1, 2]
    assert f(str(root), str(mp), "val", 10) == [12, 13]
    assert not set(f(str(root), str(mp), "train", 10)) & set(
        f(str(root), str(mp), "val", 10)
    )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda m: m["validation_episode_ids"].append(20),
        lambda m: m["train_episode_ids"].append(99),
        lambda m: m["source_to_target_episode"].update({"30": 0}),
        lambda m: m["source_to_target_episode"].update({"20": 1, "30": 0}),
    ],
)
def test_reject_bad_split_and_mapping(tmp_path, mutation):
    root, mp, _, m = make_dataset(tmp_path)
    mutation(m)
    mp.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        selector()(str(root), str(mp), "train", 10)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r[3].update(frame_index=4),
        lambda r: r[3].update(index=2),
        lambda r: r[3].update(episode_index=1),
        lambda r: r.pop(),
    ],
)
def test_reject_actual_parquet_frame_length_or_order_gaps(tmp_path, mutation):
    root, mp, rows, _ = make_dataset(tmp_path)
    mutation(rows)
    pq.write_table(
        pa.Table.from_pylist(rows), root / "data/chunk-000/episode_000000.parquet"
    )
    with pytest.raises(ValueError):
        selector()(str(root), str(mp), "train", 10)


def test_source_alias_schema_and_invalid_arguments(tmp_path):
    root, mp, _, m = make_dataset(tmp_path)
    m["train_ids"] = m.pop("train_episode_ids")
    m["val_ids"] = m.pop("validation_episode_ids")
    mp.write_text(json.dumps(m))
    f = selector()
    assert f(str(root), str(mp), "train", 12) == [0]
    assert f(str(root), str(mp), "val", 12) == []
    for horizon in [0, -1, True, 1.5]:
        with pytest.raises(ValueError):
            f(str(root), str(mp), "train", horizon)
    with pytest.raises(ValueError):
        f(str(root), str(mp), "validation", 10)
