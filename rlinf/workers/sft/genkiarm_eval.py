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

"""Deterministic, instruction-balanced validation for the Genki six-axis policy."""

import copy
import hashlib
import json
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils._pytree import tree_map

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.pytree import register_pytree_dataclasses


def genkiarm_forward_loss(model, data, *, noise, time):
    """Run the installed PI0 flow objective with train=False preprocessing.

    This Genki-only route mirrors rlinf-openpi 0.1.1 PI0Pytorch.forward while
    bypassing its hardcoded train=True augmentation and training checkpointing.
    It returns unreduced B x H x 32 losses through the normal FSDP forward hook.
    """
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    config = model.config
    if (
        config.config_name != "pi05_genkiarm_joint"
        or config.action_env_dim != 6
        or config.action_chunk != 10
        or config.action_horizon != 10
        or config.use_rlt
    ):
        raise ValueError(
            "Genki validation requires pi05_genkiarm_joint, native6, H10, no RLT"
        )
    if torch.is_grad_enabled() or any(module.training for module in model.modules()):
        raise ValueError(
            "Genki validation requires no_grad and every module in eval mode"
        )
    observation, actions = (
        data if isinstance(data, tuple) else (data["observation"], data["actions"])
    )
    device = next(model.parameters()).device
    register_pytree_dataclasses(observation)
    observation = tree_map(
        lambda x: (
            torch.as_tensor(x, device=device).contiguous().clone()
            if x is not None
            else x
        ),
        observation,
    )
    actions = torch.as_tensor(actions, device=device, dtype=torch.float32)
    if actions.shape != (1, 10, 32):
        raise ValueError("Genki validation actions must have shape (1, 10, 32)")
    if (
        noise is None
        or time is None
        or noise.shape != actions.shape
        or time.shape != (1,)
    ):
        raise ValueError(
            "Genki validation requires explicit full 32-axis noise and time"
        )
    noise, time = noise.to(device=device), time.to(device=device)
    if (
        not torch.isfinite(noise).all()
        or not torch.isfinite(time).all()
        or not ((time > 0) & (time < 1)).all()
    ):
        raise ValueError("Validation noise/time must be finite with 0 < time < 1")
    images, image_masks, tokens, token_masks, state = model._preprocess_observation(
        observation, train=False
    )
    x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
    u_t = noise - actions
    prefix, prefix_pad, prefix_att = model.embed_prefix(
        images, image_masks, tokens, token_masks
    )
    suffix, suffix_pad, suffix_att, adarms = model.embed_suffix(state, x_t, time)
    if (
        model.paligemma_with_expert.paligemma.language_model.layers[
            0
        ].self_attn.q_proj.weight.dtype
        == torch.bfloat16
    ):
        prefix, suffix = prefix.to(torch.bfloat16), suffix.to(torch.bfloat16)
    pad = torch.cat([prefix_pad, suffix_pad], dim=1)
    att = torch.cat([prefix_att, suffix_att], dim=1)
    mask = model._prepare_attention_masks_4d(make_att_2d_masks(pad, att))
    (_, suffix_out), _ = model.paligemma_with_expert(
        attention_mask=mask,
        position_ids=torch.cumsum(pad, dim=1) - 1,
        past_key_values=None,
        inputs_embeds=[prefix, suffix],
        use_cache=False,
        adarms_cond=[None, adarms],
    )
    velocity = model.action_out_proj(suffix_out[:, -10:].to(torch.float32))
    return F.mse_loss(u_t, velocity, reduction="none")


def _fixed_inputs(actions, metadata, seed, device):
    """Generate independent CPU draws keyed by immutable source episode/frame."""
    identity = (
        f"{seed}:{metadata['source_episode_index']}:{metadata['source_frame_index']}"
    )
    draw_seed = int.from_bytes(
        hashlib.sha256(identity.encode()).digest()[:8], "big"
    ) % (2**63)
    generator = torch.Generator(device="cpu").manual_seed(draw_seed)
    noise = torch.randn(tuple(actions.shape), generator=generator, dtype=torch.float32)
    # Inverse CDF for Beta(1.5, 1), matching PI0's time distribution.
    time = torch.rand((1,), generator=generator).pow(2 / 3) * 0.999 + 0.001
    return noise.to(device), time.to(device)


def evaluate_genkiarm_flow_loss(
    model,
    data_loader: Any,
    *,
    num_batches: int,
    seed: int,
    expected_task_ids=(0, 1, 2, 3, 4),
    forward_fn=None,
    require_all_tasks: bool = True,
) -> dict[str, float]:
    """Evaluate each valid start once; restore all module modes and training RNG.

    Only the separate finite validation iterator is traversed. Per-start noise
    and time depend on source identity, never batch order or training RNG.
    val_loss is the equal-weight mean of instruction means over valid H10 x 6.
    """
    if num_batches <= 0:
        raise ValueError("Validation num_batches must be positive")
    metadata = getattr(data_loader, "genkiarm_validation_metadata", None)
    if metadata is None or len(metadata) < num_batches:
        raise ValueError(
            "Validation requires source identity and instruction metadata for every start"
        )
    modes = [(module, module.training) for module in model.modules()]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    device = next(model.parameters()).device
    devices = [] if device.type == "cpu" else [device.index or 0]
    task_sums, counts, prompts, seen = {}, {}, {}, set()
    try:
        model.eval()
        with (
            torch.random.fork_rng(devices=devices, device_type=device.type),
            torch.no_grad(),
        ):
            iterator = iter(data_loader)
            for index in range(num_batches):
                row = metadata[index]
                identity = (
                    int(row["source_episode_index"]),
                    int(row["source_frame_index"]),
                )
                if identity in seen:
                    raise ValueError("Validation source start must occur exactly once")
                seen.add(identity)
                task = int(row["task_index"])
                prompt = str(row["prompt"])
                if task in prompts and prompts[task] != prompt:
                    raise ValueError("An instruction ID maps to inconsistent prompts")
                prompts[task] = prompt
                batch = next(iterator)
                actions = batch[1] if isinstance(batch, tuple) else batch["actions"]
                if tuple(actions.shape) != (1, 10, 32):
                    raise ValueError(
                        "Validation requires batch size 1, horizon 10 and 32 internal axes"
                    )
                noise, time = _fixed_inputs(actions, row, seed, device)
                if forward_fn is None:
                    loss = model(
                        forward_type=ForwardType.SFT,
                        data=batch,
                        genki_validation=True,
                        noise=noise,
                        time=time,
                    )
                else:
                    loss = forward_fn(batch, noise=noise, time=time)
                if not torch.is_tensor(loss) or tuple(loss.shape) != (1, 10, 32):
                    raise ValueError(
                        "Validation requires unreduced per-element (1, 10, 32) loss"
                    )
                valid = loss[:, :, :6].detach().float().cpu().double()
                if not torch.isfinite(valid).all():
                    raise ValueError("Validation valid-six loss must be finite")
                per_axis = valid.mean(dim=(0, 1)).cpu()
                task_sums[task] = (
                    task_sums.get(task, torch.zeros(6, dtype=torch.float64)) + per_axis
                )
                counts[task] = counts.get(task, 0) + 1
    finally:
        for module, training in modes:
            module.training = training
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    expected = {int(task) for task in expected_task_ids}
    unexpected = set(counts) - expected
    if unexpected:
        raise ValueError(
            f"Validation contains unexpected instruction IDs: {sorted(unexpected)}"
        )
    if require_all_tasks and set(counts) != expected:
        raise ValueError(
            f"Validation instruction coverage mismatch: got {sorted(counts)}, expected {list(expected_task_ids)}"
        )
    means = {task: task_sums[task] / counts[task] for task in counts}
    macro_axes = torch.stack(list(means.values())).mean(dim=0)
    frame_axes = torch.stack(list(task_sums.values())).sum(dim=0) / sum(counts.values())
    report = {
        "val_loss": macro_axes.mean().item(),
        "val_loss_frame_weighted": frame_axes.mean().item(),
        "validation_batches": float(num_batches),
        "validation_samples": float(sum(counts.values())),
        "validation/instruction_count": float(len(counts)),
        "validation/seed": float(seed),
        "validation/horizon": 10.0,
        "validation/action_dims": 6.0,
    }
    for axis in range(6):
        report[f"validation/axis_{axis}_loss"] = macro_axes[axis].item()
        report[f"validation/frame_weighted_axis_{axis}_loss"] = frame_axes[axis].item()
    for task in sorted(counts):
        report[f"validation/task_{task}/loss"] = means[task].mean().item()
        report[f"validation/task_{task}/sample_count"] = float(counts[task])
        for axis in range(6):
            report[f"validation/task_{task}/axis_{axis}_loss"] = means[task][
                axis
            ].item()
    return report


def _subset_genkiarm_validation_loader(data_loader, indices, *, seed):
    """Clone finite validation wrappers over local dataset indices."""
    indices = list(indices)
    if not indices:
        raise ValueError("Genki validation shard must contain at least one start")
    metadata = data_loader.genkiarm_validation_metadata
    original_inner = data_loader._data_loader
    original_torch = getattr(original_inner, "torch_loader", None)
    if original_torch is None:
        original_torch = getattr(original_inner, "_data_loader", None)
    if not isinstance(original_torch, torch.utils.data.DataLoader):
        raise TypeError("Genki validation requires the finite torch DataLoader")
    subset = torch.utils.data.Subset(original_torch.dataset, indices)
    torch_loader = torch.utils.data.DataLoader(
        subset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=original_torch.collate_fn,
        pin_memory=original_torch.pin_memory,
        generator=torch.Generator(device="cpu").manual_seed(seed),
    )
    result, inner = copy.copy(data_loader), copy.copy(original_inner)
    if hasattr(inner, "_data_loader"):
        inner._data_loader = torch_loader
    else:
        inner.torch_loader = torch_loader
    inner._num_batches = len(indices)
    result._data_loader = inner
    result.genkiarm_validation_metadata = [metadata[index] for index in indices]
    result.dataset, result.sampler = subset, torch_loader.sampler
    rows = getattr(data_loader, "genkiarm_row_indices", tuple(range(len(metadata))))
    result.genkiarm_row_indices = tuple(rows[index] for index in indices)
    result.genkiarm_row_order_sha256 = hashlib.sha256(
        json.dumps(result.genkiarm_row_indices, separators=(",", ":")).encode()
    ).hexdigest()
    return result


def build_genkiarm_probe_loader(
    data_loader, *, per_instruction: int, seed: int, expected_task_ids=(0, 1, 2, 3, 4)
):
    """Clone validation wrappers over a fixed, globally instruction-balanced subset."""
    if per_instruction <= 0:
        raise ValueError("Probe samples per instruction must be positive")
    metadata = data_loader.genkiarm_validation_metadata
    groups = {}
    for index, row in enumerate(metadata):
        identity = f"{seed}:{row['source_episode_index']}:{row['source_frame_index']}"
        groups.setdefault(int(row["task_index"]), []).append(
            (hashlib.sha256(identity.encode()).digest(), index)
        )
    expected = {int(task) for task in expected_task_ids}
    if set(groups) != expected:
        raise ValueError(
            f"Probe instruction coverage mismatch: got {sorted(groups)}, "
            f"expected {sorted(expected)}"
        )
    indices = sorted(
        index
        for group in groups.values()
        for _, index in sorted(group)[:per_instruction]
    )
    return _subset_genkiarm_validation_loader(data_loader, indices, seed=seed)


def build_genkiarm_sharded_loader(data_loader, *, rank: int, world_size: int):
    """Round-robin the already selected validation starts without padding duplicates."""
    if world_size < 1 or rank < 0 or rank >= world_size:
        raise ValueError("Genki validation rank/world_size is invalid")
    metadata = getattr(data_loader, "genkiarm_validation_metadata", None)
    if metadata is None:
        raise ValueError("Genki validation sharding requires source metadata")
    indices = list(range(rank, len(metadata), world_size))
    result = _subset_genkiarm_validation_loader(data_loader, indices, seed=int(rank))
    result.genkiarm_shard_rank = int(rank)
    result.genkiarm_shard_world_size = int(world_size)
    result.genkiarm_full_sample_count = int(len(metadata))
    return result


def aggregate_genkiarm_validation_metrics(
    reports, *, expected_task_ids=(0, 1, 2, 3, 4)
):
    """Merge disjoint rank reports into the same instruction-balanced metric."""
    reports = list(reports)
    if not reports:
        raise ValueError("Genki metric aggregation requires at least one rank report")
    expected = tuple(int(task) for task in expected_task_ids)
    action_dims = int(reports[0]["validation/action_dims"])
    seed = reports[0]["validation/seed"]
    horizon = reports[0]["validation/horizon"]
    for report in reports:
        if report["validation/action_dims"] != action_dims:
            raise ValueError("Validation ranks disagree on action dimensions")
        if report["validation/seed"] != seed:
            raise ValueError("Validation ranks disagree on seed")
        if report["validation/horizon"] != horizon:
            raise ValueError("Validation ranks disagree on horizon")
        if float(report["validation_samples"]) <= 0:
            raise ValueError("Every validation rank must process at least one sample")
    task_counts = dict.fromkeys(expected, 0)
    task_axis_sums = {
        task: torch.zeros(action_dims, dtype=torch.float64) for task in expected
    }
    for report in reports:
        for task in expected:
            count_key = f"validation/task_{task}/sample_count"
            if count_key not in report:
                continue
            count = int(report[count_key])
            task_counts[task] += count
            task_axis_sums[task] += count * torch.tensor(
                [
                    report[f"validation/task_{task}/axis_{axis}_loss"]
                    for axis in range(action_dims)
                ],
                dtype=torch.float64,
            )
    missing = [task for task, count in task_counts.items() if count == 0]
    if missing:
        raise ValueError(f"Aggregated validation is missing instructions: {missing}")
    task_axes = {task: task_axis_sums[task] / task_counts[task] for task in expected}
    macro_axes = torch.stack([task_axes[task] for task in expected]).mean(dim=0)
    frame_axes = torch.stack([task_axis_sums[task] for task in expected]).sum(
        dim=0
    ) / sum(task_counts.values())
    total = sum(task_counts.values())
    result = {
        "val_loss": macro_axes.mean().item(),
        "val_loss_frame_weighted": frame_axes.mean().item(),
        "validation_batches": float(
            sum(report["validation_batches"] for report in reports)
        ),
        "validation_samples": float(total),
        "validation/instruction_count": float(len(expected)),
        "validation/seed": float(seed),
        "validation/horizon": float(horizon),
        "validation/action_dims": float(action_dims),
        "validation/ranks": float(len(reports)),
    }
    for axis in range(action_dims):
        result[f"validation/axis_{axis}_loss"] = macro_axes[axis].item()
        result[f"validation/frame_weighted_axis_{axis}_loss"] = frame_axes[axis].item()
    for task in expected:
        result[f"validation/task_{task}/loss"] = task_axes[task].mean().item()
        result[f"validation/task_{task}/sample_count"] = float(task_counts[task])
        for axis in range(action_dims):
            result[f"validation/task_{task}/axis_{axis}_loss"] = task_axes[task][
                axis
            ].item()
    return result


def distributed_aggregate_genkiarm_validation_metrics(
    local_report, *, expected_task_ids=(0, 1, 2, 3, 4), process_group=None
):
    """All-gather small metric reports, then aggregate identically on every rank."""
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        raise RuntimeError("Distributed Genki validation requires a process group")
    world_size = torch.distributed.get_world_size(group=process_group)
    reports = [None] * world_size
    torch.distributed.all_gather_object(reports, local_report, group=process_group)
    return aggregate_genkiarm_validation_metrics(
        reports, expected_task_ids=expected_task_ids
    )
