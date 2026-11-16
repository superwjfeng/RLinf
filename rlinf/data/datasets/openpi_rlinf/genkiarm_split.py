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

import dataclasses
import json
import math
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


@dataclasses.dataclass(frozen=True)
class GenkiArmV3Selection:
    """Episode and row selection from one pinned LeRobot v3 dataset."""

    repo_id: str
    revision: str
    episode_ids: tuple[int, ...]
    absolute_start_indices: tuple[int, ...]
    usable_lengths: tuple[int, ...]


def _scalar_float(value: Any, label: str) -> float:
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"{label} must be scalar")
        value = value[0]
    elif hasattr(value, "tolist"):
        value = value.tolist()
        if isinstance(value, list):
            if len(value) != 1:
                raise ValueError(f"{label} must be scalar")
            value = value[0]
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be numeric") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def normalize_lerobot_tasks(tasks: Any) -> dict[int, str]:
    """Normalize LeRobot task metadata across v2 mappings and v3 DataFrames."""
    if isinstance(tasks, dict):
        if all(isinstance(key, int) for key in tasks):
            return {int(key): str(value) for key, value in tasks.items()}
        if all(isinstance(value, int) for value in tasks.values()):
            return {int(index): str(task) for task, index in tasks.items()}
        raise ValueError("Task mapping must contain integer indexes")

    columns = getattr(tasks, "columns", None)
    if columns is None or "task_index" not in columns:
        raise TypeError("Task metadata must be a mapping or a task_index DataFrame")
    if "task" in columns:
        pairs = zip(tasks["task"], tasks["task_index"], strict=True)
    else:
        pairs = ((task, index) for task, index in tasks["task_index"].items())
    result: dict[int, str] = {}
    for task, index in pairs:
        task_index = _integer(int(index), "task_index")
        if task_index in result:
            raise ValueError("Task metadata contains duplicate task_index values")
        result[task_index] = str(task)
    return result


def _v3_video_length(episode: dict, video_key: str, fps: float) -> int:
    prefix = f"videos/{video_key}/"
    start = _scalar_float(episode[prefix + "from_timestamp"], prefix + "from_timestamp")
    end = _scalar_float(episode[prefix + "to_timestamp"], prefix + "to_timestamp")
    duration_frames = (end - start) * fps
    length = round(duration_frames)
    if length < 0 or not math.isclose(duration_frames, length, abs_tol=1e-3):
        raise ValueError(f"{video_key} duration is not an integral frame count")
    return int(length)


def select_genkiarm_v3_rows(
    metadata: Any, manifest_path: str, split: str, horizon: int
) -> GenkiArmV3Selection:
    """Return safe v3 start rows without manufacturing missing observations.

    H10 actions may extend beyond the available video tail because only the
    current frame is observed. A start is rejected only when its current frame
    is absent from either camera or its complete action horizon crosses the
    episode boundary.
    """
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")

    manifest = _loads(Path(manifest_path).read_text())
    train = _ids(manifest, ("train_episode_ids", "train_ids"))
    val = _ids(manifest, ("validation_episode_ids", "val_ids"))
    if set(train) & set(val):
        raise ValueError("Train and validation episodes overlap")

    info = metadata.info
    if info.get("codebase_version") != "v3.0":
        raise ValueError("GenkiArm v3 loader requires codebase_version='v3.0'")
    if manifest.get("codebase_version") != "v3.0":
        raise ValueError("GenkiArm manifest requires codebase_version='v3.0'")
    repo_id = manifest.get("repo_id")
    revision = manifest.get("revision")
    if not isinstance(repo_id, str) or not repo_id:
        raise ValueError("GenkiArm manifest requires repo_id")
    if not isinstance(revision, str) or len(revision) < 7:
        raise ValueError("GenkiArm manifest requires a pinned revision")
    if manifest.get("rate_hz") != int(metadata.fps):
        raise ValueError("GenkiArm manifest fps disagrees with dataset metadata")
    if int(manifest.get("action_horizon", -1)) != horizon:
        raise ValueError("GenkiArm manifest action horizon disagrees with loader")

    episodes = list(metadata.episodes or [])
    if not episodes:
        raise ValueError("No LeRobot v3 episodes are available")
    by_id: dict[int, dict] = {}
    position = 0
    for episode in episodes:
        episode_index = _integer(int(episode["episode_index"]), "episode_index")
        length = _integer(int(episode["length"]), "length")
        start = _integer(int(episode["dataset_from_index"]), "dataset_from_index")
        end = _integer(int(episode["dataset_to_index"]), "dataset_to_index")
        if episode_index in by_id or length == 0:
            raise ValueError("Duplicate or empty episode metadata")
        if start != position or end != start + length:
            raise ValueError("LeRobot v3 episode boundaries are not contiguous")
        by_id[episode_index] = episode
        position = end
    if set(by_id) != set(range(int(metadata.total_episodes))):
        raise ValueError("LeRobot v3 episode indexes must be contiguous from zero")
    if position != int(metadata.total_frames):
        raise ValueError("LeRobot v3 metadata total_frames disagrees with episodes")

    expected = manifest.get("expected", {})
    if expected:
        if int(expected.get("episodes", -1)) != int(metadata.total_episodes):
            raise ValueError("GenkiArm manifest expected episode count changed")
        if int(expected.get("source_frames", -1)) != int(metadata.total_frames):
            raise ValueError("GenkiArm manifest expected source frame count changed")

    selected_ids = train if split == "train" else val
    if not set(selected_ids).issubset(by_id):
        raise ValueError("Split references an unknown source episode")
    ordered_ids = sorted(
        selected_ids,
        key=lambda episode_index: int(by_id[episode_index]["dataset_from_index"]),
    )
    video_keys = tuple(sorted(metadata.video_keys))
    if not video_keys:
        raise ValueError("LeRobot v3 dataset has no video observations")
    expected_gaps = manifest.get("trailing_wrist_frame_gaps")
    if expected_gaps is not None:
        wrist_key = "observation.images.wrist"
        if wrist_key not in video_keys:
            raise ValueError("GenkiArm wrist video is missing")
        actual_gaps = {}
        for gap_episode_index, gap_episode in by_id.items():
            wrist_length = _v3_video_length(gap_episode, wrist_key, metadata.fps)
            gap = int(gap_episode["length"]) - wrist_length
            if gap:
                actual_gaps[str(gap_episode_index)] = gap
        normalized_expected = {
            str(_integer(int(index), "trailing wrist gap episode")): _integer(
                int(gap), "trailing wrist gap"
            )
            for index, gap in expected_gaps.items()
        }
        if actual_gaps != normalized_expected:
            raise ValueError(
                "GenkiArm trailing wrist gaps changed: "
                f"expected {normalized_expected}, got {actual_gaps}"
            )
    starts: list[int] = []
    usable_lengths: list[int] = []
    for episode_index in ordered_ids:
        episode = by_id[episode_index]
        length = int(episode["length"])
        video_lengths = [
            _v3_video_length(episode, key, metadata.fps) for key in video_keys
        ]
        usable_length = min([length, *video_lengths])
        last_start = min(usable_length - 1, length - horizon)
        count = max(0, last_start + 1)
        episode_from = int(episode["dataset_from_index"])
        starts.extend(range(episode_from, episode_from + count))
        usable_lengths.append(usable_length)

    if expected:
        count_key = f"complete_horizon_{horizon}_starts"
        expected_split = expected.get("train" if split == "train" else "validation", {})
        if count_key in expected_split:
            expected_count = int(expected_split[count_key])
            if len(starts) != expected_count:
                raise ValueError(
                    f"GenkiArm {split} expected {expected_count} complete H{horizon} "
                    f"starts, got {len(starts)}"
                )

    return GenkiArmV3Selection(
        repo_id=repo_id,
        revision=revision,
        episode_ids=tuple(ordered_ids),
        absolute_start_indices=tuple(starts),
        usable_lengths=tuple(usable_lengths),
    )


def absolute_to_relative_indices(
    dataset: Any, absolute_indices: tuple[int, ...]
) -> tuple[int, ...]:
    """Translate source-global row indexes to a filtered LeRobotDataset subset."""
    mapping = getattr(dataset, "_absolute_to_relative_idx", None)
    if mapping is None:
        absolute_column = getattr(dataset, "hf_dataset", {})["index"]
        mapping = {
            int(absolute.item() if hasattr(absolute, "item") else absolute): relative
            for relative, absolute in enumerate(absolute_column)
        }
    result = []
    for absolute in absolute_indices:
        try:
            result.append(int(mapping[absolute]))
        except KeyError as error:
            raise ValueError(
                f"Selected row {absolute} is absent from filtered dataset"
            ) from error
    return tuple(result)
