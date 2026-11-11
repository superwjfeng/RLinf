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
"""Genki checkpoint selection must separate numeric best from early-stop anchor."""

import importlib
import json
from pathlib import Path
import pytest


def progress_type():
    try:
        return importlib.import_module("rlinf.runners.genkiarm_progress").GenkiProgress
    except ModuleNotFoundError:
        pytest.fail("Genki progress controller is not implemented", pytrace=False)


def cfg(stage="formal"):
    return {
        "actor": {"seed": 7, "optim": {"total_training_steps": 50}},
        "runner": {
            "max_steps": 50,
            "resume_dir": None,
            "logger": {"log_path": "runs", "experiment_name": "formal"},
            "genkiarm": {
                "stage": stage,
                "baseline_eval": True,
                "probe_interval": 100,
                "full_validation_interval": 500,
                "early_stop": True,
            },
        },
    }


def saver(path):
    p = Path(path) / "actor/model_state_dict"
    p.mkdir(parents=True)
    (p / "full_weights.pt").write_bytes(b"actual model")
    shard = Path(path) / "actor/local_shard_checkpoint"
    shard.mkdir()
    (shard / "checkpoint_rank_0.pt").write_bytes(b"optimizer scheduler rng")
    (Path(path) / "actor/genki_cursor.pt").write_bytes(b"sampler cursor")


def test_base_is_separate_numeric_best_tie_and_relative_anchor(tmp_path):
    p = progress_type()(tmp_path / "runs/formal", cfg())
    p.record_base({"val_loss": 0.01})
    assert not (p.run_dir / "best.json").exists()
    for step, score in [(500, 1.0), (1000, 0.995), (1500, 0.994), (2000, 0.993)]:
        p.save(step, {"val_loss": score}, saver)
    assert p.state["best_step"] == 2000
    assert (
        p.state["anchor"] == 1.0
        and p.state["bad_full_validations"] == 3
        and p.should_stop
    )
    assert json.loads((p.run_dir / "best.json").read_text())["step"] == 2000
    assert (
        json.loads((p.run_dir / "base.json").read_text())["metrics"]["val_loss"] == 0.01
    )


def test_significant_improvement_resets_patience_and_tie_keeps_earlier(tmp_path):
    p = progress_type()(tmp_path / "runs/formal", cfg())
    for step, score in [(500, 1.0), (1000, 0.995), (1500, 0.99), (2000, 0.99)]:
        p.save(step, {"val_loss": score}, saver)
    assert p.state["anchor"] == 0.99 and p.state["bad_full_validations"] == 1
    assert p.state["best_step"] == 1500
    assert json.loads((p.run_dir / "last.json").read_text())["step"] == 2000


def test_schedule_full_end_and_probe_does_not_select_best(tmp_path):
    p = progress_type()(tmp_path / "runs/formal", cfg())
    assert p.evaluation_mode(100, 600) == "probe"
    assert p.evaluation_mode(500, 600) == "full"
    assert p.evaluation_mode(600, 600) == "full"
    assert p.evaluation_mode(25, 50) is None
    p.record_probe(100, {"probe_loss": 0.001})
    assert not (p.run_dir / "best.json").exists()
    c = cfg("smoke")
    c["runner"]["genkiarm"].update(
        baseline_eval=False,
        probe_interval=-1,
        full_validation_interval=-1,
        early_stop=False,
    )
    p = progress_type()(tmp_path / "runs/smoke", c)
    assert p.evaluation_mode(50, 50) is None
    p.save(25, None, saver)
    assert p.state["best_step"] is None
    assert json.loads((p.run_dir / "last.json").read_text())["step"] == 25


def test_nonfinite_and_failed_save_publish_nothing(tmp_path):
    p = progress_type()(tmp_path / "runs/formal", cfg())
    with pytest.raises(ValueError, match="finite"):
        p.save(500, {"val_loss": float("nan")}, saver)
    assert not (p.run_dir / "last.json").exists()

    def failed(path):
        saver(path)
        raise RuntimeError("disk failure")

    with pytest.raises(RuntimeError, match="disk failure"):
        p.save(500, {"val_loss": 1.0}, failed)
    assert not (p.run_dir / "last.json").exists() and p.state["best_step"] is None


def test_resume_restores_anchor_and_verifies_identity_and_state(tmp_path):
    c = cfg()
    run = tmp_path / "runs/formal"
    p = progress_type()(run, c)
    p.save(500, {"val_loss": 1.0}, saver)
    p.save(1000, {"val_loss": 0.995}, saver)
    path = run / "checkpoints/global_step_1000"
    q = progress_type()(run, c)
    q.resume(path)
    assert q.state == p.state
    bad = cfg()
    bad["actor"]["seed"] = 8
    with pytest.raises(ValueError, match="identity"):
        progress_type()(run, bad).resume(path)
    (path / "actor/genki_cursor.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        progress_type()(run, c).resume(path)


def test_resume_separate_smoke_run_requires_explicit_source(tmp_path):
    c = cfg("smoke")
    a = tmp_path / "runs/smoke"
    p = progress_type()(a, c)
    p.save(25, None, saver)
    b = tmp_path / "runs/smoke-resume"
    d = cfg("smoke")
    d["runner"]["max_steps"] = 30
    d["runner"]["logger"]["experiment_name"] = "smoke-resume"
    checkpoint = a / "checkpoints/global_step_25"
    with pytest.raises(ValueError, match="run"):
        progress_type()(b, d).resume(checkpoint)
    d["runner"]["genkiarm"]["resume_source_run"] = str(a)
    q = progress_type()(b, d)
    q.resume(checkpoint)
    assert q.state["last_step"] == 25


def test_checkpoint_pointer_hashes_are_published_after_complete_save(tmp_path):
    p = progress_type()(tmp_path / "runs/formal", cfg())

    def checked(path):
        assert not (p.run_dir / "last.json").exists()
        saver(path)

    p.save(500, {"val_loss": 1.0}, checked)
    last = json.loads((p.run_dir / "last.json").read_text())
    assert len(last["checkpoint_sha256"]) == 64 and len(last["config_sha256"]) == 64
    assert len(last["progress_sha256"]) == 64 and last["training_stage"] == "formal"
    assert last["val_loss"] == 1.0 and last["step"] == 500
    assert (Path(last["checkpoint"]) / "genki_progress.json").is_file()


def test_genki_runner_schedules_full_probe_and_stops_after_three_small_gains(tmp_path):
    from contextlib import nullcontext
    from omegaconf import OmegaConf
    from rlinf.runners.sft_runner import SFTRunner

    class Handle:
        def __init__(self, value=None):
            self.value = value

        def wait(self):
            return self.value

        def consume_duration(self):
            return 0.0

    class Actor:
        def __init__(self):
            self.updates = 0
            self.evaluations = []
            self.full = iter([0.01, 1.0, 0.995, 0.994, 0.993])

        def set_global_step(self, step):
            pass

        def run_training(self):
            self.updates += 1
            return Handle([{"loss": 1.0}])

        def run_eval(self, mode="full"):
            self.evaluations.append((self.updates, mode))
            return Handle(
                [
                    {"val_loss": next(self.full)}
                    if mode == "full"
                    else {"probe_loss": 0.1}
                ]
            )

        def save_checkpoint(self, path, step):
            saver(Path(path).parent)
            return Handle()

    class Timer:
        def __call__(self, *args):
            return nullcontext()

        def consume_durations(self):
            return {}

    class Metrics:
        def __init__(self):
            self.events = []

        def log(self, metrics, step):
            self.events.append((step, metrics))

        def finish(self):
            pass

    c = cfg()
    c["actor"]["model"] = {"openpi": {"config_name": "pi05_genkiarm_joint"}}
    c["runner"]["logger"].update(
        log_path=str(tmp_path / "runs"), experiment_name="formal"
    )
    c["runner"].update(max_steps=10, save_interval=2, val_check_interval=-1)
    c["runner"]["genkiarm"].update(full_validation_interval=2, probe_interval=1)
    r = object.__new__(SFTRunner)
    r.cfg = OmegaConf.create(c)
    r.actor = Actor()
    r.global_step = 0
    r.max_steps = 10
    r.timer = Timer()
    r.metric_logger = Metrics()
    r.early_stop = None
    r.run()
    assert r.actor.updates == 8
    assert r.actor.evaluations == [
        (0, "full"),
        (1, "probe"),
        (2, "full"),
        (3, "probe"),
        (4, "full"),
        (5, "probe"),
        (6, "full"),
        (7, "probe"),
        (8, "full"),
    ]
    run = tmp_path / "runs/formal"
    assert json.loads((run / "best.json").read_text())["step"] == 8
    assert json.loads((run / "base.json").read_text())["metrics"]["val_loss"] == 0.01


def test_corrupt_progress_state_is_rejected_and_formal_cannot_change_run(tmp_path):
    c = cfg()
    a = tmp_path / "runs/formal"
    p = progress_type()(a, c)
    p.save(500, {"val_loss": 1.0}, saver)
    checkpoint = a / "checkpoints/global_step_500"
    d = cfg()
    d["runner"]["genkiarm"]["resume_source_run"] = str(a)
    with pytest.raises(ValueError, match="formal"):
        progress_type()(tmp_path / "runs/other-formal", d).resume(checkpoint)
    path = checkpoint / "genki_progress.json"
    data = json.loads(path.read_text())
    data["state"]["anchor"] = 0.1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="progress SHA256"):
        progress_type()(a, c).resume(checkpoint)


def test_non_genki_uses_the_existing_runner_loop(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from omegaconf import OmegaConf
    import rlinf.runners.sft_runner as module

    class Handle:
        def wait(self):
            return [{"loss": 1.0}]

        def consume_duration(self):
            return 0.0

    class Actor:
        def run_training(self):
            return Handle()

    class Timer:
        def __call__(self, *args):
            return nullcontext()

        def consume_durations(self):
            return {}

    class Logger:
        def log(self, *args):
            pass

        def finish(self):
            pass

    c = cfg()
    c["actor"]["model"] = {"openpi": {"config_name": "pi05_other"}}
    c["runner"].update(val_check_interval=-1, save_interval=-1)
    r = object.__new__(module.SFTRunner)
    r.cfg = OmegaConf.create(c)
    r.actor = Actor()
    r.timer = Timer()
    r.metric_logger = Logger()
    r.global_step = 0
    r.max_steps = 1
    r.early_stop = None
    monkeypatch.setattr(module, "check_progress", lambda *a, **kw: (False, False, None))
    monkeypatch.setattr(
        r, "_run_genki", lambda: pytest.fail("non-Genki entered Genki branch")
    )
    r.run()
    assert r.global_step == 1


def test_dcp_checkpoint_layout_is_complete(tmp_path):
    p = progress_type()(tmp_path / "runs/formal", cfg())

    def dcp_saver(path):
        weights = Path(path) / "actor/model_state_dict"
        weights.mkdir(parents=True)
        (weights / "full_weights.pt").write_bytes(b"actual model")
        dcp = Path(path) / "actor/dcp_checkpoint"
        dcp.mkdir()
        (dcp / ".metadata").write_bytes(b"metadata")
        (dcp / "__0_0.distcp").write_bytes(b"optimizer scheduler rng")
        (Path(path) / "actor/genki_resume.pt").write_bytes(b"sampler cursor")

    p.save(500, {"val_loss": 1.0}, dcp_saver)
    assert json.loads((p.run_dir / "last.json").read_text())["step"] == 500


def test_checkpoint_without_resume_state_is_rejected(tmp_path):
    p = progress_type()(tmp_path / "runs/formal", cfg())

    def weights_only(path):
        weights = Path(path) / "actor/model_state_dict"
        weights.mkdir(parents=True)
        (weights / "full_weights.pt").write_bytes(b"actual model")

    with pytest.raises(ValueError, match="optimizer/scheduler/RNG"):
        p.save(500, {"val_loss": 1.0}, weights_only)
    assert not (p.run_dir / "last.json").exists()
