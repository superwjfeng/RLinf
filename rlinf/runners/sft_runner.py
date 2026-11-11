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

import logging
import os
from typing import TYPE_CHECKING, Optional, Union

from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig
from tqdm import tqdm

from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.utils.checkpoint import parse_global_step_from_checkpoint_path
from rlinf.utils.distributed import ScopedTimer
from rlinf.utils.metric_logger import MetricLogger
from rlinf.utils.runner_utils import EarlyStopController, check_progress

if TYPE_CHECKING:
    from rlinf.workers.reward.reward_worker import FSDPRewardWorker
    from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker

logger = logging.getLogger(__name__)


class SFTRunner:
    def __init__(
        self,
        cfg: DictConfig,
        actor: Union["FSDPSftWorker", "FSDPRewardWorker"],
        run_timer: Optional[ScopedTimer] = None,
    ) -> None:
        self.cfg = cfg
        self.actor = actor

        # this timer checks if we should stop training
        self.run_timer = run_timer

        self.consumed_samples = 0
        # the step here is GRPO step
        self.global_step = 0
        early_stop_cfg = cfg.runner.get("early_stop", None)
        self.early_stop = (
            EarlyStopController(early_stop_cfg) if early_stop_cfg is not None else None
        )

        # compute `max_steps`
        self.set_max_steps()

        self.timer = ScopedTimer(reduction="max", sync_cuda=False)

        self.metric_logger = MetricLogger(cfg)

    def init_workers(self) -> None:
        if self._uses_genki_progress():
            self._init_genki_progress(validate_resume=True)

        # create worker in order to decrease the maximum memory usage
        self.actor.init_worker().wait()

        resume_dir = self.cfg.runner.get("resume_dir", None)
        if resume_dir is None:
            return

        self.global_step = parse_global_step_from_checkpoint_path(resume_dir)
        actor_checkpoint_path = os.path.join(resume_dir, "actor")
        assert os.path.exists(actor_checkpoint_path), (
            f"resume_dir {actor_checkpoint_path} does not exist."
        )
        self.actor.load_checkpoint(actor_checkpoint_path).wait()

    def run(self) -> None:
        if self._uses_genki_progress():
            self._run_genki()
            return

        start_step = self.global_step
        global_pbar = tqdm(
            initial=start_step,
            total=self.max_steps,
            desc="Global Step",
            ncols=800,
        )
        for _step in range(start_step, self.max_steps):
            if hasattr(self.actor, "set_global_step"):
                # set global step
                self.actor.set_global_step(self.global_step)

            with self.timer("step"):
                actor_handle: Handle = self.actor.run_training()
                actor_metrics = actor_handle.wait()

                self.global_step += 1

                eval_model, save_model, _ = check_progress(
                    self.global_step,
                    self.max_steps,
                    self.cfg.runner.val_check_interval,
                    self.cfg.runner.save_interval,
                    1.0,
                    run_time_exceeded=False,
                )

                if save_model:
                    self._save_checkpoint()

                should_stop = False
                if eval_model:
                    eval_handle: Handle = self.actor.run_eval()
                    eval_metrics = eval_handle.wait()

                    if self.early_stop is not None:
                        should_stop, best_val_acc_improved = self.early_stop.update(
                            eval_metrics[0]
                        )
                        if best_val_acc_improved:
                            self._save_checkpoint(is_best=True)

            time_metrics = self.timer.consume_durations()
            time_metrics["training"] = actor_handle.consume_duration()
            if eval_model:
                time_metrics["evaluate"] = eval_handle.consume_duration()
            time_metrics = {f"time/{k}": v for k, v in time_metrics.items()}
            merged_actor_metrics = {}
            # get the merged actor metrics from all ranks
            for metrics in actor_metrics:
                for k, v in metrics.items():
                    if k not in merged_actor_metrics:
                        merged_actor_metrics[k] = v
            training_metrics = {
                f"train/{k}": v for k, v in merged_actor_metrics.items()
            }
            self.metric_logger.log(time_metrics, _step)
            self.metric_logger.log(training_metrics, _step)

            logging_metrics = time_metrics
            logging_metrics.update(training_metrics)

            if eval_model:
                evaluate_metrics = {f"eval/{k}": v for k, v in eval_metrics[0].items()}
                logging_metrics.update(evaluate_metrics)
                self.metric_logger.log(evaluate_metrics, _step)

            global_pbar.set_postfix(logging_metrics, refresh=False)
            global_pbar.update(1)
            if should_stop:
                break

        if self.early_stop is not None and self.early_stop.best_val_acc > 0:
            logger.info(
                f"Early stopping triggered! Best val_acc: {self.early_stop.best_val_acc:.4f}"
            )
        self.metric_logger.finish()

    def _uses_genki_progress(self) -> bool:
        return (
            OmegaConf.select(self.cfg, "actor.model.openpi.config_name")
            == "pi05_genkiarm_joint"
        )

    def _init_genki_progress(self, *, validate_resume: bool = False) -> None:
        from rlinf.runners.genkiarm_progress import GenkiProgress

        if OmegaConf.select(self.cfg, "runner.genkiarm") is None:
            raise ValueError("Genki SFT requires explicit runner.genkiarm settings")
        if not hasattr(self, "genki_progress"):
            checkpoint_root = os.path.join(
                self.cfg.runner.logger.log_path,
                self.cfg.runner.logger.experiment_name,
            )
            self.genki_progress = GenkiProgress(
                checkpoint_root, OmegaConf.to_container(self.cfg, resolve=True)
            )
        resume_dir = self.cfg.runner.get("resume_dir", None)
        if validate_resume and resume_dir is not None:
            # Validate identity and completed files before loading any actor state.
            self.genki_progress.resume(resume_dir)

    def _run_genki(self) -> None:
        self._init_genki_progress()
        progress = self.genki_progress
        if progress.state["last_step"] != self.global_step:
            raise ValueError("Genki actor step and restored progress step differ")
        settings = progress.settings
        if (
            settings.get("baseline_eval", False)
            and self.global_step == 0
            and progress.state["base"] is None
        ):
            base = self.actor.run_eval(mode="full").wait()[0]
            progress.record_base(base)
            self.metric_logger.log(
                {f"base/{key}": value for key, value in base.items()}, 0
            )

        with tqdm(
            initial=self.global_step, total=self.max_steps, desc="Genki optimizer step"
        ) as bar:
            while self.global_step < self.max_steps and not progress.should_stop:
                if hasattr(self.actor, "set_global_step"):
                    self.actor.set_global_step(self.global_step)
                with self.timer("step"):
                    handle = self.actor.run_training()
                    actor_metrics = handle.wait()
                    self.global_step += 1
                    mode = progress.evaluation_mode(self.global_step, self.max_steps)
                    validation = None
                    if mode is not None:
                        result = self.actor.run_eval(mode=mode).wait()[0]
                        if mode == "full":
                            validation = result
                            namespace = "eval"
                        else:
                            progress.record_probe(self.global_step, result)
                            namespace = "probe"
                        self.metric_logger.log(
                            {
                                f"{namespace}/{key}": value
                                for key, value in result.items()
                            },
                            self.global_step,
                        )
                    save_interval = int(self.cfg.runner.get("save_interval", -1))
                    save_due = (
                        save_interval > 0 and self.global_step % save_interval == 0
                    )
                    if mode == "full" or save_due or self.global_step == self.max_steps:

                        def save_actor(checkpoint):
                            actor_path = checkpoint / "actor"
                            actor_path.mkdir(parents=True, exist_ok=True)
                            self.actor.save_checkpoint(
                                str(actor_path), self.global_step
                            ).wait()

                        progress.save(self.global_step, validation, save_actor)
                training = {}
                for rank_metrics in actor_metrics:
                    for key, value in rank_metrics.items():
                        training.setdefault(f"train/{key}", value)
                timing = {
                    f"time/{key}": value
                    for key, value in self.timer.consume_durations().items()
                }
                timing["time/training"] = handle.consume_duration()
                self.metric_logger.log(training, self.global_step)
                self.metric_logger.log(timing, self.global_step)
                bar.set_postfix(training, refresh=False)
                bar.update(1)
        self.metric_logger.finish()

    def run_eval(self) -> None:
        with self.timer("evaluate"):
            eval_handle: Handle = self.actor.run_eval()
            eval_metrics = eval_handle.wait()

        time_metrics = self.timer.consume_durations()
        time_metrics["evaluate"] = eval_handle.consume_duration()
        time_metrics = {f"time/{k}": v for k, v in time_metrics.items()}

        raw_eval = (
            eval_metrics[0]
            if isinstance(eval_metrics, (list, tuple)) and len(eval_metrics) > 0
            else {}
        )
        evaluate_metrics = {f"eval/{k}": v for k, v in raw_eval.items()}

        logging_metrics = {}
        logging_metrics.update(time_metrics)
        logging_metrics.update(evaluate_metrics)

        logger.info(f"Eval metrics: {evaluate_metrics}")
        self.metric_logger.finish()

    def _save_checkpoint(self, is_best: bool = False) -> None:
        checkpoint_root = os.path.join(
            self.cfg.runner.logger.log_path,
            self.cfg.runner.logger.experiment_name,
        )
        if is_best:
            base_output_dir = os.path.join(checkpoint_root, "checkpoints/best_model")
        else:
            base_output_dir = os.path.join(
                checkpoint_root,
                f"checkpoints/global_step_{self.global_step}",
            )
        actor_save_path = os.path.join(base_output_dir, "actor")
        os.makedirs(actor_save_path, exist_ok=True)
        self.actor.save_checkpoint(actor_save_path, self.global_step).wait()
        if is_best and self.early_stop is not None:
            logger.info(
                f"Saved best model (val_acc={self.early_stop.best_val_acc:.4f}) to {base_output_dir}"
            )

    def set_max_steps(self) -> None:
        self.num_steps_per_epoch = self.actor.get_max_steps_per_epoch().wait()[0]
        max_epochs = self.cfg.runner.get("max_epochs", -1)
        max_steps = self.cfg.runner.get("max_steps", -1)

        step_limits = []
        if max_epochs > 0:
            step_limits.append(self.num_steps_per_epoch * max_epochs)
        if max_steps >= 0:
            step_limits.append(max_steps)

        # If both limits are configured, stop at whichever one is reached first.
        # If neither is configured, keep the historical default of one epoch.
        self.max_steps = min(step_limits) if step_limits else self.num_steps_per_epoch

    @property
    def epoch(self) -> int:
        return self.global_step // self.num_steps_per_epoch
