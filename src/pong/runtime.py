"""Atomic runtime state and live controls for local DQN dashboards."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from uuid import uuid4


_AGENT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_RUNTIME_VERSION = 2


@dataclass(frozen=True)
class EvaluationControls:
    active: bool
    interval_decisions: int
    episodes: int
    watch: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.active, bool):
            raise ValueError("evaluation.active must be a boolean")
        if not isinstance(self.watch, bool):
            raise ValueError("evaluation.watch must be a boolean")
        if (
            isinstance(self.interval_decisions, bool)
            or not isinstance(self.interval_decisions, int)
            or self.interval_decisions <= 0
        ):
            raise ValueError("evaluation.interval_decisions must be a positive integer")
        if isinstance(self.episodes, bool) or not isinstance(self.episodes, int) or self.episodes <= 0:
            raise ValueError("evaluation.episodes must be a positive integer")


def runtime_paths(agent_name: str) -> tuple[Path, Path]:
    _validate_agent_name(agent_name)
    root = Path("runtime")
    return (
        root / f"{agent_name}-status.json",
        root / f"{agent_name}-controls.json",
    )


def read_runtime_status(agent_name: str) -> dict[str, Any] | None:
    status_path, _ = runtime_paths(agent_name)
    try:
        with status_path.open(encoding="utf-8") as file:
            status = json.load(file)
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    return status if isinstance(status, dict) else None


def write_runtime_controls(
    agent_name: str,
    run_id: str,
    controls: EvaluationControls,
) -> None:
    _validate_agent_name(agent_name)
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string")
    _, controls_path = runtime_paths(agent_name)
    _atomic_json_write(
        controls_path,
        {
            "version": _RUNTIME_VERSION,
            "run_id": run_id,
            "evaluation": asdict(controls),
        },
    )


class RuntimeController:
    """Owns one trainer's runtime state and its transient dashboard controls."""

    def __init__(
        self,
        agent_name: str,
        *,
        configured_decisions: int,
        controls: EvaluationControls,
    ) -> None:
        if (
            isinstance(configured_decisions, bool)
            or not isinstance(configured_decisions, int)
            or configured_decisions <= 0
        ):
            raise ValueError("configured_decisions must be a positive integer")
        self.agent_name = agent_name
        self.status_path, self.controls_path = runtime_paths(agent_name)
        self.run_id = str(uuid4())
        self.started_at = _timestamp()
        self.controls = controls
        self.status: dict[str, Any] = {
            "version": _RUNTIME_VERSION,
            "run_id": self.run_id,
            "agent_name": agent_name,
            "state": "running",
            "started_at": self.started_at,
            "updated_at": self.started_at,
            "configured_decisions": configured_decisions,
            "completed_decisions": 0,
            "completed_episodes": 0,
            "training_batches": 0,
            "optimizer_steps": 0,
            "epsilon": None,
            "last_episode": None,
            "evaluation": asdict(controls),
            "control_error": None,
        }

    def start(self) -> None:
        """Start a new run, deliberately replacing stale transient controls."""
        write_runtime_controls(self.agent_name, self.run_id, self.controls)
        self._write_status()

    def poll_controls(self) -> EvaluationControls:
        try:
            with self.controls_path.open(encoding="utf-8") as file:
                raw = json.load(file)
            controls = _parse_controls(raw, expected_run_id=self.run_id)
            if (
                controls.active != self.controls.active
                or controls.interval_decisions != self.controls.interval_decisions
                or controls.episodes != self.controls.episodes
            ):
                raise ValueError(
                    "evaluation activation, interval, and game count are fixed by the protocol"
                )
        except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError) as error:
            self.status["control_error"] = f"Ignoring evaluation controls: {error}"
            self._write_status()
            return self.controls

        self.controls = controls
        self.status["evaluation"] = asdict(controls)
        self.status["control_error"] = None
        self._write_status()
        return controls

    def update_progress(
        self,
        *,
        completed_decisions: int,
        completed_episodes: int,
        training_batches: int,
        optimizer_steps: int,
        epsilon: float | None,
        steps: int,
        reward: float,
        loss: float | None,
        episode_complete: bool,
    ) -> None:
        self.status.update(
            {
                "completed_decisions": completed_decisions,
                "completed_episodes": completed_episodes,
                "training_batches": training_batches,
                "optimizer_steps": optimizer_steps,
                "epsilon": epsilon,
                "last_episode": {
                    "steps": steps,
                    "reward": reward,
                    "loss": loss,
                    "complete": episode_complete,
                },
                "evaluation": asdict(self.controls),
            }
        )
        self._write_status()

    def complete(self) -> None:
        self.status["state"] = "completed"
        self.status["error"] = None
        self._write_status()

    def fail(self, error: BaseException) -> None:
        self.status["state"] = "failed"
        self.status["error"] = f"{type(error).__name__}: {error}"
        self._write_status()

    def _write_status(self) -> None:
        self.status["updated_at"] = _timestamp()
        _atomic_json_write(self.status_path, self.status)


def _parse_controls(raw: Any, *, expected_run_id: str) -> EvaluationControls:
    if not isinstance(raw, dict):
        raise ValueError("control file must contain an object")
    if set(raw) != {"version", "run_id", "evaluation"}:
        raise ValueError("control file has an invalid schema")
    if raw["version"] != _RUNTIME_VERSION:
        raise ValueError("control file has an unsupported version")
    if raw["run_id"] != expected_run_id:
        raise ValueError("control file belongs to a different run")
    evaluation = raw["evaluation"]
    if not isinstance(evaluation, dict) or set(evaluation) != {
        "active",
        "interval_decisions",
        "episodes",
        "watch",
    }:
        raise ValueError("evaluation controls have an invalid schema")
    return EvaluationControls(**evaluation)


def _atomic_json_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = file.name
            json.dump(value, file, sort_keys=True)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            Path(temporary_path).unlink(missing_ok=True)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_agent_name(agent_name: str) -> None:
    if not isinstance(agent_name, str) or not _AGENT_NAME_PATTERN.fullmatch(agent_name):
        raise ValueError("agent_name may contain only letters, digits, underscores, and hyphens")
