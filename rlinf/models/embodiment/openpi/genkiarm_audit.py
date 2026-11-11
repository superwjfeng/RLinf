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
"""Parameter provenance for verifying the intended SFT update scope."""

import hashlib
import json
import os
from pathlib import Path

import torch

_VLM_PREFIX = "paligemma_with_expert.paligemma."
_EXPERT_PREFIX = "paligemma_with_expert.gemma_expert."


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Hash dtype-preserving contiguous tensor bytes on the CPU."""
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw.reshape(-1))).hexdigest()


def _parameter_rows(model: torch.nn.Module) -> list[dict]:
    rows = []
    for name, parameter in model.named_parameters():
        rows.append(
            {
                "name": name,
                "shape": list(parameter.shape),
                "dtype": str(parameter.dtype),
                "numel": parameter.numel(),
                "trainable": parameter.requires_grad,
                "sha256": tensor_sha256(parameter),
            }
        )
    return rows


def _process_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    for key in ("RANK", "RLINF_RANK", "LOCAL_RANK"):
        value = os.environ.get(key)
        if value is not None:
            return int(value)
    return 0


def _write_scope(rows: list[dict], output_dir: str, filename: str, **extra) -> None:
    result = {
        "parameters": rows,
        "trainable_numel": sum(row["numel"] for row in rows if row["trainable"]),
        "frozen_numel": sum(row["numel"] for row in rows if not row["trainable"]),
        "writer_rank": _process_rank(),
        **extra,
    }
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    try:
        with target.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")
    except FileExistsError:
        # The first rank owns provenance. Other ranks must train the same model.
        return


def record_initial_parameters(model: torch.nn.Module, output_dir: str) -> None:
    """Record post-cast, pre-FSDP weights and the dense base update scope."""
    rows = _parameter_rows(model)
    if any(
        name.startswith(_VLM_PREFIX) and parameter.requires_grad
        for name, parameter in model.named_parameters()
    ):
        raise ValueError("GenkiArm base VLM must be frozen before dense SFT")
    if not any(row["trainable"] and _EXPERT_PREFIX in row["name"] for row in rows):
        raise ValueError("GenkiArm action expert has no trainable parameters")
    for projection in ("action_in_proj.weight", "action_out_proj.weight"):
        if not any(row["name"] == projection and row["trainable"] for row in rows):
            raise ValueError(
                f"GenkiArm action projection must be trainable: {projection}"
            )
    _write_scope(rows, output_dir, "initial_parameters.json", mode="dense_sft")


def record_post_lora_parameters(model: torch.nn.Module, output_dir: str) -> None:
    """Prove that PEFT trained VLM adapters while preserving the dense expert path."""
    rows = _parameter_rows(model)
    lora_rows = [row for row in rows if row["trainable"] and "lora_" in row["name"]]
    base_vlm_rows = [
        row
        for row in rows
        if row["trainable"]
        and row["name"].startswith(_VLM_PREFIX)
        and "lora_" not in row["name"]
    ]
    expert_rows = [
        row
        for row in rows
        if row["trainable"] and row["name"].startswith(_EXPERT_PREFIX)
    ]
    if not lora_rows:
        raise ValueError("GenkiArm LoRA run has no trainable VLM adapter parameters")
    if base_vlm_rows:
        examples = ", ".join(row["name"] for row in base_vlm_rows[:8])
        raise ValueError(
            f"GenkiArm LoRA run leaves base VLM weights trainable: {examples}"
        )
    if not expert_rows:
        raise ValueError("GenkiArm LoRA run has no trainable action expert parameters")
    for projection in ("action_in_proj.weight", "action_out_proj.weight"):
        if not any(row["name"] == projection and row["trainable"] for row in rows):
            raise ValueError(
                f"GenkiArm action projection must be trainable: {projection}"
            )
    _write_scope(
        rows,
        output_dir,
        "lora_parameters.json",
        mode="vlm_lora_plus_dense_action_expert",
        lora_parameter_names=[row["name"] for row in lora_rows],
        lora_numel=sum(row["numel"] for row in lora_rows),
        expert_numel=sum(row["numel"] for row in expert_rows),
    )
