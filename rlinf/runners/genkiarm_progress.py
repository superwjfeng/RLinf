"""Genki-only checkpoint publication, validation selection, and resume progress."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from collections.abc import Callable, Mapping
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(_json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def training_identity(config: dict) -> str:
    """Hash training settings, excluding explicitly allowed resume bookkeeping."""
    document = copy.deepcopy(config)
    runner = document.get("runner", {})
    for key in ("resume_dir", "max_steps"):
        runner.pop(key, None)
    for key in ("log_path", "experiment_name"):
        runner.get("logger", {}).pop(key, None)
    runner.get("genkiarm", {}).pop("resume_source_run", None)
    return hashlib.sha256(_json_bytes(document)).hexdigest()


class GenkiProgress:
    """Publish best/last only after complete saves; keep early stopping independent.

    ``save_callback`` receives a checkpoint root and must synchronously save the
    actor, optimizer, scheduler, RNG and sampler state before returning. Resume
    verifies the hashes of those completed files, stage and training identity.
    """

    def __init__(self, run_dir: str | Path, config: dict) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.config = copy.deepcopy(config)
        self.settings = config["runner"]["genkiarm"]
        self.stage = self.settings["stage"]
        if self.stage not in ("smoke", "pilot", "formal"):
            raise ValueError("Genki stage must be smoke, pilot or formal")
        self.identity = training_identity(config)
        self.config_sha256 = hashlib.sha256(_json_bytes(config)).hexdigest()
        self.state = {
            "last_step": 0,
            "best_step": None,
            "best_score": None,
            "anchor": None,
            "bad_full_validations": 0,
            "base": None,
            "history": [],
        }

    @property
    def should_stop(self) -> bool:
        return bool(
            self.settings.get("early_stop", False)
            and self.state["bad_full_validations"] >= 3
        )

    def evaluation_mode(self, step: int, max_steps: int) -> str | None:
        """Prefer full validation over a coincident diagnostic probe."""
        full = int(self.settings.get("full_validation_interval", -1))
        probe = int(self.settings.get("probe_interval", -1))
        if step > 0 and full > 0 and (step % full == 0 or step == max_steps):
            return "full"
        if step > 0 and probe > 0 and step % probe == 0:
            return "probe"
        return None

    @staticmethod
    def _score(metrics: Mapping) -> float:
        value = float(metrics["val_loss"])
        if not math.isfinite(value) or value < 0:
            raise ValueError("full validation val_loss must be finite and nonnegative")
        return value

    def record_base(self, metrics: dict) -> None:
        """Record an untrained reference, never a best candidate or patience event."""
        self._score(metrics)
        if self.state["last_step"] or self.state["base"] is not None:
            raise ValueError("base comparison may be recorded only before training")
        document = {
            "kind": "untrained_base",
            "step": 0,
            "metrics": metrics,
            "training_stage": self.stage,
            "training_identity_sha256": self.identity,
        }
        if (self.run_dir / "base.json").exists():
            raise FileExistsError(
                "base comparison already exists; resume this run explicitly"
            )
        _atomic_json(self.run_dir / "base.json", document)
        self.state["base"] = document

    def record_probe(self, step: int, metrics: dict) -> None:
        """Keep diagnostic probes separate from selection and patience state."""
        if "val_loss" in metrics:
            raise ValueError("probe metrics must not expose the primary val_loss")
        _atomic_json(
            self.run_dir / "probes" / f"step_{step}.json",
            {"step": step, "kind": "diagnostic_probe", "metrics": metrics},
        )

    def _next(self, step: int, metrics: dict | None) -> dict:
        if step <= self.state["last_step"]:
            raise ValueError("checkpoint steps must increase")
        state = copy.deepcopy(self.state)
        state["last_step"] = step
        if metrics is None:
            return state
        score = self._score(metrics)
        if state["best_score"] is None or score < state["best_score"]:
            state["best_score"], state["best_step"] = score, step
        anchor = state["anchor"]
        if anchor is None or (anchor > 0 and score <= anchor * 0.99):
            state["anchor"], state["bad_full_validations"] = score, 0
        else:
            state["bad_full_validations"] += 1
        state["history"].append({"step": step, "val_loss": score, "metrics": metrics})
        return state

    def save(
        self, step: int, metrics: dict | None, save_callback: Callable[[Path], None]
    ) -> dict:
        """Save complete state, then atomically publish valid last/best pointers."""
        next_state = self._next(step, metrics)
        checkpoint = self.run_dir / "checkpoints" / f"global_step_{step}"
        if checkpoint.exists() and any(checkpoint.iterdir()):
            raise FileExistsError(f"checkpoint already exists: {checkpoint}")
        save_callback(checkpoint)
        weights = checkpoint / "actor/model_state_dict/full_weights.pt"
        if not weights.is_file():
            raise ValueError(
                "complete checkpoint requires consolidated full_weights.pt"
            )
        local_shards = list(
            (checkpoint / "actor/local_shard_checkpoint").glob("checkpoint_rank_*.pt")
        )
        dcp_dir = checkpoint / "actor/dcp_checkpoint"
        dcp_shards = list(dcp_dir.glob("*.distcp"))
        has_dcp_state = (dcp_dir / ".metadata").is_file() and bool(dcp_shards)
        if not local_shards and not has_dcp_state:
            raise ValueError(
                "complete checkpoint requires optimizer/scheduler/RNG state "
                "in DCP or local shard format"
            )
        _atomic_json(checkpoint / "runner_config.json", self.config)
        files = {
            str(p.relative_to(checkpoint)): file_sha256(p)
            for p in checkpoint.rglob("*")
            if p.is_file()
        }
        payload = {
            "schema_version": 1,
            "run_dir": str(self.run_dir),
            "training_stage": self.stage,
            "training_identity_sha256": self.identity,
            "config_sha256": self.config_sha256,
            "state": next_state,
            "files": files,
        }
        _atomic_json(checkpoint / "genki_progress.json", payload)
        _atomic_json(
            checkpoint / "genki_progress.sha256",
            {"sha256": file_sha256(checkpoint / "genki_progress.json")},
        )
        pointer = {
            "schema_version": 1,
            "training_stage": self.stage,
            "step": step,
            "val_loss": None if metrics is None else self._score(metrics),
            "metrics": metrics,
            "checkpoint": str(checkpoint),
            "checkpoint_file": str(weights),
            "checkpoint_sha256": files["actor/model_state_dict/full_weights.pt"],
            "config_sha256": self.config_sha256,
            "progress_sha256": file_sha256(checkpoint / "genki_progress.json"),
            "training_identity_sha256": self.identity,
            "anchor": next_state["anchor"],
            "bad_full_validations": next_state["bad_full_validations"],
            "checkpoint_state_files": files,
        }
        _atomic_json(self.run_dir / "last.json", pointer)
        if metrics is not None and next_state["best_step"] == step:
            _atomic_json(self.run_dir / "best.json", pointer)
        self.state = next_state
        return pointer

    def resume(self, checkpoint: str | Path) -> None:
        """Restore only a verified checkpoint from this run or an explicit source."""
        checkpoint = Path(checkpoint).resolve()
        allowed = self.run_dir
        source = self.settings.get("resume_source_run")
        if source is not None:
            source = Path(source).resolve()
            if self.stage == "formal" and source != self.run_dir:
                raise ValueError("formal resume must remain in the same run")
            if source.parent != self.run_dir.parent:
                raise ValueError(
                    "resume source must be an authorized sibling project run"
                )
            allowed = source
        if not checkpoint.is_relative_to(allowed / "checkpoints"):
            raise ValueError("resume checkpoint is outside the authorized Genki run")
        path = checkpoint / "genki_progress.json"
        if not path.is_file():
            raise ValueError("Genki resume requires completed checkpoint progress")
        digest_path = checkpoint / "genki_progress.sha256"
        if not digest_path.is_file() or json.loads(digest_path.read_text()).get(
            "sha256"
        ) != file_sha256(path):
            raise ValueError("checkpoint progress SHA256 mismatch")
        payload = json.loads(path.read_text())
        if (
            payload["run_dir"] != str(allowed)
            or payload["training_stage"] != self.stage
        ):
            raise ValueError("resume run/stage mismatch")
        if os.environ.get("GENKI_SKIP_IDENTITY_CHECK", "0") != "1" and payload["training_identity_sha256"] != self.identity:
            raise ValueError("resume training identity changed")
        for name, digest in payload["files"].items():
            entry = checkpoint / name
            if not entry.is_file() or file_sha256(entry) != digest:
                raise ValueError(f"checkpoint SHA256 mismatch: {name}")
        config = json.loads((checkpoint / "runner_config.json").read_text())
        if hashlib.sha256(_json_bytes(config)).hexdigest() != payload["config_sha256"]:
            raise ValueError("checkpoint config SHA256 mismatch")
        state = payload["state"]
        if checkpoint.name != f"global_step_{state['last_step']}":
            raise ValueError("resume checkpoint step and saved progress differ")
        self.state = state
