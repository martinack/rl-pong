from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import re
from typing import Any

import numpy as np
import torch
import yaml


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


_AGENT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


@dataclass(frozen=True)
class RunConfig:
    decisions: int


@dataclass(frozen=True)
class EnvironmentConfig:
    env_id: str
    max_steps: int
    render_mode: str
    frame_delay: float
    obs_type: str


@dataclass(frozen=True)
class EvaluationConfig:
    active: bool
    interval_decisions: int
    episodes: int


@dataclass(frozen=True)
class DashboardConfig:
    baseline_agent: str | None = None


@dataclass(frozen=True)
class DQNConfig:
    memory_capacity: int
    gradient_steps_per_train: int
    training_interval_decisions: int
    mini_batch_size: int
    warmup_size: int
    epsilon_decay_decisions: int
    sampling_strategy: str
    priority_alpha: float
    importance_beta_start: float
    importance_beta_end: float
    target_sync_interval: int
    gamma: float
    epsilon_start: float
    epsilon_end: float
    learning_rate: float
    max_grad_norm: float
    diagnostics: bool = False

    def agent_kwargs(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentConfig:
    agent_name: str
    reset: bool
    seed: int
    run: RunConfig
    environment: EnvironmentConfig
    evaluation: EvaluationConfig
    dqn: DQNConfig
    dashboard: DashboardConfig

    def training_signature(self) -> dict[str, Any]:
        """Fields that must remain compatible when resuming a checkpoint."""
        dqn = asdict(self.dqn)
        dqn.pop("diagnostics")
        return {
            "dqn": dqn,
            "environment": {
                "env_id": self.environment.env_id,
                "max_steps": self.environment.max_steps,
                "obs_type": self.environment.obs_type,
            },
        }


def seed_experiment(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    raw = _load_raw_config(config_path)
    return _parse_experiment_config(raw)


def _load_raw_config(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix not in {".json", ".yaml", ".yml"}:
        raise ConfigError("config file must use .json, .yaml, or .yml")

    try:
        with path.open(encoding="utf-8") as config_file:
            raw = json.load(config_file) if suffix == ".json" else yaml.safe_load(config_file)
    except FileNotFoundError as error:
        raise ConfigError(f"config file does not exist: {path}") from error
    except OSError as error:
        raise ConfigError(f"could not read config file: {path}") from error
    except (json.JSONDecodeError, yaml.YAMLError) as error:
        raise ConfigError(f"invalid {suffix[1:].upper()} configuration: {error}") from error

    return _mapping(raw, "root")


def _parse_experiment_config(raw: dict[str, Any]) -> ExperimentConfig:
    _require_keys(
        raw,
        {"agent_name", "reset", "seed", "run", "environment", "evaluation", "dqn"},
        "root",
        optional={"dashboard"},
    )

    agent_name = _string(raw["agent_name"], "agent_name")
    if not _AGENT_NAME_PATTERN.fullmatch(agent_name):
        raise ConfigError("agent_name may contain only letters, digits, underscores, and hyphens")

    reset = _bool(raw["reset"], "reset")
    seed = _integer(raw["seed"], "seed", minimum=0)

    run_raw = _mapping(raw["run"], "run")
    _require_keys(run_raw, {"decisions"}, "run")
    run = RunConfig(
        decisions=_integer(run_raw["decisions"], "run.decisions", minimum=1)
    )

    environment_raw = _mapping(raw["environment"], "environment")
    _require_keys(
        environment_raw,
        {"env_id", "max_steps", "render_mode", "frame_delay", "obs_type"},
        "environment",
    )
    render_mode = _string(environment_raw["render_mode"], "environment.render_mode")
    if render_mode not in {"human", "rgb_array"}:
        raise ConfigError("environment.render_mode must be 'human' or 'rgb_array'")
    obs_type = _string(environment_raw["obs_type"], "environment.obs_type")
    if obs_type not in {"grayscale", "rgb"}:
        raise ConfigError("environment.obs_type must be 'grayscale' or 'rgb'")
    environment = EnvironmentConfig(
        env_id=_string(environment_raw["env_id"], "environment.env_id"),
        max_steps=_integer(environment_raw["max_steps"], "environment.max_steps", minimum=1),
        render_mode=render_mode,
        frame_delay=_number(environment_raw["frame_delay"], "environment.frame_delay", minimum=0),
        obs_type=obs_type,
    )

    evaluation_raw = _mapping(raw["evaluation"], "evaluation")
    _require_keys(
        evaluation_raw,
        {"active", "interval_decisions", "episodes"},
        "evaluation",
    )
    evaluation = EvaluationConfig(
        active=_bool(evaluation_raw["active"], "evaluation.active"),
        interval_decisions=_integer(
            evaluation_raw["interval_decisions"],
            "evaluation.interval_decisions",
            minimum=1,
        ),
        episodes=_integer(evaluation_raw["episodes"], "evaluation.episodes", minimum=1),
    )

    dashboard = DashboardConfig()
    if "dashboard" in raw:
        dashboard_raw = _mapping(raw["dashboard"], "dashboard")
        _require_keys(dashboard_raw, {"baseline_agent"}, "dashboard")
        baseline_agent = _string(
            dashboard_raw["baseline_agent"], "dashboard.baseline_agent"
        )
        if not _AGENT_NAME_PATTERN.fullmatch(baseline_agent):
            raise ConfigError(
                "dashboard.baseline_agent may contain only letters, digits, underscores, and hyphens"
            )
        if baseline_agent == agent_name:
            raise ConfigError("dashboard.baseline_agent must differ from agent_name")
        dashboard = DashboardConfig(baseline_agent=baseline_agent)

    dqn_raw = _mapping(raw["dqn"], "dqn")
    _require_keys(
        dqn_raw,
        {
            "memory_capacity",
            "gradient_steps_per_train",
            "training_interval_decisions",
            "mini_batch_size",
            "warmup_size",
            "epsilon_decay_decisions",
            "sampling_strategy",
            "target_sync_interval",
            "gamma",
            "epsilon_start",
            "epsilon_end",
            "learning_rate",
            "max_grad_norm",
        },
        "dqn",
        optional={
            "diagnostics",
            "priority_alpha",
            "importance_beta_start",
            "importance_beta_end",
        },
    )
    dqn = DQNConfig(
        memory_capacity=_integer(dqn_raw["memory_capacity"], "dqn.memory_capacity", minimum=1),
        gradient_steps_per_train=_integer(dqn_raw["gradient_steps_per_train"], "dqn.gradient_steps_per_train", minimum=1),
        training_interval_decisions=_integer(
            dqn_raw["training_interval_decisions"],
            "dqn.training_interval_decisions",
            minimum=1,
        ),
        mini_batch_size=_integer(dqn_raw["mini_batch_size"], "dqn.mini_batch_size", minimum=1),
        warmup_size=_integer(dqn_raw["warmup_size"], "dqn.warmup_size", minimum=1),
        epsilon_decay_decisions=_integer(
            dqn_raw["epsilon_decay_decisions"],
            "dqn.epsilon_decay_decisions",
            minimum=1,
        ),
        sampling_strategy=_sampling_strategy(
            dqn_raw["sampling_strategy"], "dqn.sampling_strategy"
        ),
        priority_alpha=_number(
            dqn_raw.get("priority_alpha", 0.5),
            "dqn.priority_alpha",
            minimum=0,
            maximum=1,
        ),
        importance_beta_start=_number(
            dqn_raw.get("importance_beta_start", 0.4),
            "dqn.importance_beta_start",
            minimum=0,
            maximum=1,
        ),
        importance_beta_end=_number(
            dqn_raw.get("importance_beta_end", 1.0),
            "dqn.importance_beta_end",
            minimum=0,
            maximum=1,
        ),
        target_sync_interval=_integer(dqn_raw["target_sync_interval"], "dqn.target_sync_interval", minimum=1),
        gamma=_number(dqn_raw["gamma"], "dqn.gamma", minimum=0, maximum=1, maximum_inclusive=False),
        epsilon_start=_number(dqn_raw["epsilon_start"], "dqn.epsilon_start", minimum=0, maximum=1),
        epsilon_end=_number(dqn_raw["epsilon_end"], "dqn.epsilon_end", minimum=0, maximum=1),
        learning_rate=_number(dqn_raw["learning_rate"], "dqn.learning_rate", minimum=0, minimum_inclusive=False),
        max_grad_norm=_number(dqn_raw["max_grad_norm"], "dqn.max_grad_norm", minimum=0, minimum_inclusive=False),
        diagnostics=(
            _bool(dqn_raw["diagnostics"], "dqn.diagnostics")
            if "diagnostics" in dqn_raw
            else False
        ),
    )
    if dqn.memory_capacity < dqn.warmup_size:
        raise ConfigError("dqn.memory_capacity must be at least dqn.warmup_size")
    if dqn.warmup_size < dqn.gradient_steps_per_train:
        raise ConfigError("dqn.warmup_size must be at least dqn.gradient_steps_per_train")
    if dqn.warmup_size < dqn.mini_batch_size:
        raise ConfigError("dqn.warmup_size must be at least dqn.mini_batch_size")
    if dqn.epsilon_end > dqn.epsilon_start:
        raise ConfigError("dqn.epsilon_end must not exceed dqn.epsilon_start")
    if dqn.importance_beta_end < dqn.importance_beta_start:
        raise ConfigError(
            "dqn.importance_beta_end must not be less than dqn.importance_beta_start"
        )

    return ExperimentConfig(
        agent_name, reset, seed, run, environment, evaluation, dqn, dashboard
    )


def _require_keys(
    mapping: dict[str, Any],
    expected: set[str],
    location: str,
    *,
    optional: set[str] | None = None,
) -> None:
    optional = optional or set()
    missing = expected - mapping.keys()
    unknown = mapping.keys() - expected - optional
    if missing:
        raise ConfigError(f"{location} is missing required keys: {', '.join(sorted(missing))}")
    if unknown:
        raise ConfigError(f"{location} contains unknown keys: {', '.join(sorted(unknown))}")


def _mapping(value: Any, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{location} must be a mapping")
    return value


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{location} must be a non-empty string")
    return value


def _sampling_strategy(value: Any, location: str) -> str:
    strategy = _string(value, location)
    if strategy not in {"PER", "Random"}:
        raise ConfigError(f"{location} must be one of: PER, Random")
    return strategy


def _bool(value: Any, location: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{location} must be a boolean")
    return value


def _integer(value: Any, location: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{location} must be an integer >= {minimum}")
    return value


def _number(
    value: Any,
    location: str,
    *,
    minimum: float,
    maximum: float | None = None,
    minimum_inclusive: bool = True,
    maximum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{location} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{location} must be finite")
    valid_minimum = number >= minimum if minimum_inclusive else number > minimum
    valid_maximum = (
        True
        if maximum is None
        else number <= maximum if maximum_inclusive else number < maximum
    )
    if not valid_minimum or not valid_maximum:
        minimum_operator = ">=" if minimum_inclusive else ">"
        maximum_text = "" if maximum is None else f" and {'<=' if maximum_inclusive else '<'} {maximum}"
        raise ConfigError(f"{location} must be {minimum_operator} {minimum}{maximum_text}")
    return number
