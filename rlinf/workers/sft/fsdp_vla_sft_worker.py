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
import os
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.config import SupportedModel
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.utils import get_rng_state, set_rng_state
from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker


class FSDPVlaSftWorker(FSDPSftWorker):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

    def build_dataloader(self, data_paths: Any, eval_dataset: bool = False):
        model_type = SupportedModel(self.cfg.actor.model.model_type)
        if model_type == SupportedModel.OPENPI_RLINF:
            from rlinf.data.datasets.openpi_rlinf import (
                build_openpi_rlinf_sft_dataloader,
            )

            return build_openpi_rlinf_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        elif model_type == SupportedModel.OPENPI:
            from rlinf.data.datasets.openpi_rlinf import (
                build_official_openpi_sft_dataloader,
            )

            return build_official_openpi_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        elif model_type == SupportedModel.LINGBOTVLA:
            from rlinf.models.embodiment.lingbotvla.sft_builder import (
                build_lingbot_sft_dataloader,
            )

            return build_lingbot_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths
            )
        elif model_type == SupportedModel.DREAMZERO:
            from rlinf.data.datasets.dreamzero import (
                build_dreamzero_sft_dataloader,
            )

            return build_dreamzero_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        elif model_type == SupportedModel.COSMOS3:
            from rlinf.data.datasets.cosmos3 import (
                build_cosmos3_sft_dataloader,
            )

            return build_cosmos3_sft_dataloader(self.cfg, data_paths, eval_dataset)
        elif model_type == SupportedModel.EVO1:
            from rlinf.models.embodiment.evo1.sft_builder import (
                build_evo1_sft_dataloader,
            )

            return build_evo1_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths
            )
        elif model_type == SupportedModel.FASTWAM:
            from rlinf.data.datasets.fastwam import build_fastwam_sft_dataloader

            return build_fastwam_sft_dataloader(
                self.cfg, self._world_size, self._rank, data_paths, eval_dataset
            )
        else:
            raise KeyError(
                f"not support such model type {self.cfg.actor.model.model_type} for SFT right now."
            )

    def get_eval_model_output(self, batch: Any, *, noise=None, time=None):
        if (
            OmegaConf.select(self.cfg, "actor.model.openpi.config_name")
            != "pi05_genkiarm_joint"
        ):
            raise NotImplementedError(
                "eval is not supported for embodied sft right now."
            )
        if noise is None or time is None:
            raise ValueError("Genki validation requires explicit per-start noise/time")
        with self.amp_context:
            return self.model(
                forward_type=ForwardType.SFT,
                data=batch,
                genki_validation=True,
                noise=noise,
                time=time,
            )

    def get_train_model_output(self, batch: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        model_kwargs = {}
        if (
            OmegaConf.select(self.cfg, "actor.model.openpi.config_name")
            == "pi05_genkiarm_joint"
        ):
            model_kwargs["use_action_chunk_loss"] = True
        with self.amp_context:
            output = self.model(
                forward_type=ForwardType.SFT, data=batch, **model_kwargs
            )

        if isinstance(output, torch.Tensor):
            loss = output
        else:
            loss = output["loss"]

        if (
            OmegaConf.select(self.cfg, "actor.model.openpi.config_name")
            == "pi05_genkiarm_joint"
        ):
            if not torch.isfinite(loss).all():
                raise FloatingPointError("GenkiArm training loss is non-finite")
        step_metrics = {"loss": loss.detach().item()}
        if isinstance(output, dict):
            for key, value in output.items():
                if key == "loss":
                    continue
                if torch.is_tensor(value):
                    if value.numel() == 1:
                        step_metrics[key] = value.detach().item()
                elif isinstance(value, (float, int)):
                    step_metrics[key] = value
        return loss, step_metrics

    def optimizer_step(self):
        grad_norm, learning_rates = super().optimizer_step()
        if (
            OmegaConf.select(self.cfg, "actor.model.openpi.config_name")
            == "pi05_genkiarm_joint"
        ):
            if not torch.isfinite(torch.as_tensor(grad_norm)).all():
                raise FloatingPointError(
                    "GenkiArm optimizer gradient norm is non-finite"
                )
        return grad_norm, learning_rates

    def run_eval(self, mode: str = "full"):
        if (
            OmegaConf.select(self.cfg, "actor.model.openpi.config_name")
            != "pi05_genkiarm_joint"
        ):
            return super().run_eval()
        if self.eval_data_loader is None:
            raise ValueError("GenkiArm validation requires data.val_data_paths")
        if self.eval_batch_size != 1:
            raise ValueError("GenkiArm validation requires actor.eval_batch_size=1")
        from rlinf.data.datasets.openpi_rlinf import get_official_openpi_sft_num_batches
        from rlinf.workers.sft.genkiarm_eval import (
            build_genkiarm_probe_loader,
            build_genkiarm_sharded_loader,
            distributed_aggregate_genkiarm_validation_metrics,
            evaluate_genkiarm_flow_loss,
        )

        if mode not in ("full", "probe"):
            raise ValueError("Genki validation mode must be full or probe")
        loader = self.eval_data_loader
        metadata = getattr(loader, "genkiarm_validation_metadata", None)
        if not metadata:
            raise ValueError("Genki validation requires global instruction metadata")
        # Preserve the full task set before selecting a probe or rank-local shard.
        expected_task_ids = tuple(sorted({int(row["task_index"]) for row in metadata}))
        seed = int(OmegaConf.select(self.cfg, "data.validation_seed", default=12345))
        if mode == "probe":
            loader = build_genkiarm_probe_loader(
                loader,
                per_instruction=int(
                    OmegaConf.select(
                        self.cfg, "data.validation_probe_per_instruction", default=16
                    )
                ),
                seed=seed,
                expected_task_ids=expected_task_ids,
            )
        distributed = self._world_size > 1
        if distributed:
            loader = build_genkiarm_sharded_loader(
                loader, rank=self._rank, world_size=self._world_size
            )
        batches = get_official_openpi_sft_num_batches(loader)
        with self.worker_timer():
            metrics = evaluate_genkiarm_flow_loss(
                self.model,
                loader,
                num_batches=batches,
                seed=seed,
                expected_task_ids=expected_task_ids,
                forward_fn=self.get_eval_model_output,
                require_all_tasks=not distributed,
            )
            if distributed:
                metrics = distributed_aggregate_genkiarm_validation_metrics(
                    metrics, expected_task_ids=expected_task_ids
                )
        if mode == "probe":
            metrics = {
                key.replace("val_loss", "probe_loss").replace(
                    "validation", "probe"
                ): value
                for key, value in metrics.items()
            }
        return metrics

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        super().save_checkpoint(save_path, step)

        if (
            OmegaConf.select(self.cfg, "actor.model.openpi.config_name")
            == "pi05_genkiarm_joint"
        ):
            from rlinf.workers.sft.genkiarm_resume import capture_genkiarm_data_state

            state = capture_genkiarm_data_state(self, step=step)
            all_states = [None] * self._world_size
            torch.distributed.all_gather_object(all_states, state)
            if self._rank == 0:
                path = os.path.join(save_path, "genki_resume.pt")
                torch.save(all_states, path + ".tmp")
                os.replace(path + ".tmp", path)
            torch.distributed.barrier()
            return

        if isinstance(self.data_loader, StatefulDataLoader):
            state = self.data_loader.state_dict()

            all_states = [None] * self._world_size
            torch.distributed.all_gather_object(all_states, state)

            if self._rank == 0:
                torch.save(all_states, os.path.join(save_path, "data.pt"))

            torch.distributed.barrier()

            rng_state = get_rng_state()
            all_rng_states = [None] * self._world_size
            torch.distributed.all_gather_object(all_rng_states, rng_state)
            if self._rank == 0:
                torch.save(all_rng_states, os.path.join(save_path, "rng.pt"))

            torch.distributed.barrier()

    def load_checkpoint(self, load_path: str) -> None:
        super().load_checkpoint(load_path)

        if (
            OmegaConf.select(self.cfg, "actor.model.openpi.config_name")
            == "pi05_genkiarm_joint"
        ):
            from rlinf.workers.sft.genkiarm_resume import restore_genkiarm_data_state

            state_path = os.path.join(load_path, "genki_resume.pt")
            if not os.path.isfile(state_path):
                raise ValueError("GenkiArm checkpoint is missing cursor and RNG state")
            states = torch.load(state_path, map_location="cpu", weights_only=False)
            if len(states) != self._world_size:
                raise ValueError("GenkiArm checkpoint world size mismatch")
            restore_genkiarm_data_state(self, states[self._rank])
            torch.distributed.barrier()
            return

        if isinstance(self.data_loader, StatefulDataLoader):
            all_states = torch.load(
                os.path.join(load_path, "data.pt"), weights_only=False
            )
            state = all_states[self._rank]
            self.data_loader.load_state_dict(state)
            self.data_iter = iter(self.data_loader)

            rng_path = os.path.join(load_path, "rng.pt")
            if os.path.exists(rng_path):
                all_rng_states = torch.load(rng_path, weights_only=False)
                set_rng_state(all_rng_states[self._rank])

            torch.distributed.barrier()

    def get_max_steps_per_epoch(self):
        if self.data_loader is None:
            return 0
        model_type = SupportedModel(self.cfg.actor.model.model_type)
        if model_type in (SupportedModel.OPENPI_RLINF, SupportedModel.OPENPI):
            if model_type == SupportedModel.OPENPI_RLINF:
                from rlinf.data.datasets.openpi_rlinf import (
                    get_official_openpi_sft_num_batches,
                    is_official_openpi_sft_dataloader,
                )

                num_batches = (
                    get_official_openpi_sft_num_batches(self.data_loader)
                    if is_official_openpi_sft_dataloader(self.data_loader)
                    else len(self.data_loader)
                )
            else:
                from rlinf.data.datasets.openpi_rlinf import (
                    get_official_openpi_sft_num_batches,
                )

                num_batches = get_official_openpi_sft_num_batches(self.data_loader)
        else:
            return super().get_max_steps_per_epoch()
        return max(1, num_batches // self.gradient_accumulation)
