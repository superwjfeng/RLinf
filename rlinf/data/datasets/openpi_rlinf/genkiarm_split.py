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

"""Select complete Genki chunks by source episode, validating physical row order."""

import json
from pathlib import Path
from typing import Any


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _loads(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_unique_object)


def _ids(manifest: dict, names: tuple[str, ...]) -> list[int]:
    values = [manifest[name] for name in names if name in manifest]
    if not values or any(value != values[0] for value in values):
        raise ValueError(f"Missing or contradictory split fields {names}")
    if not isinstance(values[0], list):
        raise ValueError(f"Split field {names[0]} must be a list")
    result = [_integer(value, names[0]) for value in values[0]]
    if len(set(result)) != len(result):
        raise ValueError(f"Duplicate episode ID in {names[0]}")
    return result


def select_genkiarm_rows(
    root: str, manifest_path: str, split: str, horizon: int
) -> list[int]:
    """Return physical dataset rows that start complete, same-episode chunks.

    Manifest IDs identify source episodes. ``source_to_target_episode`` maps
    decimal source IDs to canonical episode IDs; without it IDs are identity.
    Both preferred ``train_episode_ids``/``validation_episode_ids`` and export
    ``train_ids``/``val_ids`` schemas are supported. All source IDs, including
    the unselected split, are validated before selecting any rows.

    Parquet files are read in lexicographic relative-path order. Their physical
    row order must exactly match contiguous global ``index`` values from zero,
    and each episode must contain frames ``0..length-1`` in one continuous run.
    Returned positions therefore index that actual row order, independent of
    train/validation IDs. Native state and action columns are never read or
    changed. An episode shorter than the requested horizon has no valid starts.

    Args:
        root: Canonical LeRobot v2.1 dataset directory.
        manifest_path: JSON split manifest path.
        split: Either ``train`` or ``val``.
        horizon: Positive number of real target frames in each chunk.

    Raises:
        ValueError: Split, mapping, metadata, or physical row order is invalid.
        FileNotFoundError: Required metadata or Parquet input does not exist.
    """
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    dataset_root = Path(root)
    manifest = _loads(Path(manifest_path).read_text())
    train = _ids(manifest, ("train_episode_ids", "train_ids"))
    val = _ids(manifest, ("validation_episode_ids", "val_ids"))
    if set(train) & set(val):
        raise ValueError("Train and validation episodes overlap")
    episodes: dict[int, dict] = {}
    for line in (dataset_root / "meta/episodes.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        episode = _loads(line)
        target = _integer(episode["episode_index"], "episode_index")
        length = _integer(episode["length"], "length")
        if target in episodes or length == 0:
            raise ValueError("Duplicate canonical episode or zero episode length")
        if "source_episode_index" in episode:
            _integer(episode["source_episode_index"], "source_episode_index")
        episodes[target] = episode
    if not episodes:
        raise ValueError("No canonical episodes are available")
    raw_mapping = manifest.get("source_to_target_episode")
    if raw_mapping is None:
        mapping = {target: target for target in episodes}
    else:
        if not isinstance(raw_mapping, dict):
            raise ValueError("source_to_target_episode must be an object")
        mapping = {}
        for source_key, target in raw_mapping.items():
            try:
                source = int(source_key)
            except (ValueError, TypeError) as error:
                raise ValueError("Source mapping keys must be decimal IDs") from error
            if str(source) != source_key or source < 0:
                raise ValueError("Ambiguous source mapping key")
            mapping[source] = _integer(target, "target episode mapping")
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("Source mapping targets must be unique")
        if set(mapping.values()) != set(episodes):
            raise ValueError("Source mapping must exactly cover canonical episodes")
    for source, target in mapping.items():
        declared = episodes[target].get("source_episode_index", source)
        if declared != source:
            raise ValueError("Source mapping disagrees with canonical source metadata")
    if not set(train + val).issubset(mapping):
        raise ValueError("Split references an unknown source episode")
    parquet_files = sorted((dataset_root / "data").rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError("No canonical data Parquet files are available")
    import pyarrow.parquet as pq

    counts = dict.fromkeys(episodes, 0)
    starts: dict[int, int] = {}
    finished: set[int] = set()
    previous = None
    row_position = 0
    for path in parquet_files:
        columns = pq.read_table(path, columns=["episode_index", "frame_index", "index"])
        for row in columns.to_pylist():
            target = _integer(row["episode_index"], "Parquet episode_index")
            if target not in episodes:
                raise ValueError("Parquet references an unknown canonical episode")
            if _integer(row["index"], "Parquet index") != row_position:
                raise ValueError(
                    "Physical Parquet row order disagrees with global index"
                )
            if target != previous:
                if target in finished:
                    raise ValueError("Episode rows are not in one contiguous interval")
                if previous is not None:
                    finished.add(previous)
                starts[target] = row_position
                previous = target
            if _integer(row["frame_index"], "Parquet frame_index") != counts[target]:
                raise ValueError("Episode frame indices contain a gap or duplicate")
            counts[target] += 1
            row_position += 1
    for target, episode in episodes.items():
        if counts[target] != episode["length"]:
            raise ValueError(
                "Canonical episode length disagrees with actual Parquet rows"
            )
    selected = {mapping[source] for source in (train if split == "train" else val)}
    result = []
    for target in sorted(selected, key=lambda key: starts[key]):
        result.extend(
            range(starts[target], starts[target] + max(0, counts[target] - horizon + 1))
        )
    return result
