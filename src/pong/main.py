from __future__ import annotations

import argparse
import sys

import ale_py
import gymnasium as gym

from pong.agent import MemoryAgent, RandomAgent
from pong.config import ConfigError, ExperimentConfig, load_experiment_config, seed_experiment
from pong.dqn import AgentManager
from pong.pong import PongSettings, play_pong
from pong.reporter import Reporter
from pong.runtime import EvaluationControls, RuntimeController


DEFAULT_ENV_ID = "ALE/Pong-v5"
_CONFIG_ONLY_OPTIONS = {
    "--env-id",
    "--episodes",
    "--evaluate",
    "--max-steps",
    "--agent-name",
    "--render-mode",
    "--frame-delay",
    "--agent",
    "--seed",
}
gym.register_envs(ale_py)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(description="Run a Gymnasium Pong agent.")
    parser.add_argument("--config", help="Strict JSON or YAML DQN experiment config.")
    parser.add_argument("--env-id", default=DEFAULT_ENV_ID, help="Gymnasium environment id.")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to run.")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate periodically during training.")
    parser.add_argument("--max-steps", type=int, default=1_000, help="Maximum steps per episode.")
    parser.add_argument("--agent-name", type=str, default="player", help="Name used for agent state and reports.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed identifying the run.")
    parser.add_argument(
        "--render-mode",
        choices=["human", "rgb_array"],
        default="rgb_array",
        help="Use 'human' to open a visual Atari window.",
    )
    parser.add_argument(
        "--frame-delay",
        type=float,
        default=0.0,
        help="Seconds to wait between frames, useful with --render-mode human.",
    )
    parser.add_argument(
        "--agent",
        choices=["random", "dqn", "memory"],
        default="random",
        help="Use random actions or an untrained DQN policy.",
    )
    args = parser.parse_args(raw_args)

    if args.config:
        overrides = {
            argument.split("=", 1)[0]
            for argument in raw_args
            if argument.startswith("--")
        } & _CONFIG_ONLY_OPTIONS
        if overrides:
            parser.error(
                "--config is authoritative and cannot be combined with "
                + ", ".join(sorted(overrides))
            )
    return args


def _settings_from_config(config: ExperimentConfig) -> PongSettings:
    return PongSettings(
        agent_name=config.agent_name,
        env_id=config.environment.env_id,
        decisions=config.run.decisions,
        max_steps=config.environment.max_steps,
        render_mode=config.environment.render_mode,
        frame_delay=config.environment.frame_delay,
        obs_type=config.environment.obs_type,
        evaluation_active=config.evaluation.active,
        evaluation_interval_decisions=config.evaluation.interval_decisions,
        evaluation_episodes=config.evaluation.episodes,
        seed=config.seed,
    )


def main() -> None:
    args = parse_args()

    agent_mgr: AgentManager | None = None
    runtime: RuntimeController | None = None
    if args.config:
        try:
            config = load_experiment_config(args.config)
        except ConfigError as error:
            raise SystemExit(f"Configuration error: {error}") from error

        seed_experiment(config.seed)
        agent_mgr = AgentManager(
            config.agent_name,
            training_signature=config.training_signature(),
        )
        if config.reset:
            agent_mgr.reset_experiment()
        try:
            agent = agent_mgr.load_agent(config.dqn.agent_kwargs())
        except ValueError as error:
            raise SystemExit(f"Configuration error: {error}") from error
        settings = _settings_from_config(config)
        reporter = Reporter(config.agent_name, seed=config.seed)
        if agent.training_decisions != reporter.training_decisions:
            raise SystemExit(
                "Configuration error: checkpoint and report decision counters do not "
                "match; set reset: true to start a fresh experiment"
            )
        runtime = RuntimeController(
            config.agent_name,
            configured_decisions=config.run.decisions,
            controls=EvaluationControls(
                active=config.evaluation.active,
                interval_decisions=config.evaluation.interval_decisions,
                episodes=config.evaluation.episodes,
            ),
        )
        runtime.start()
    else:
        seed_experiment(args.seed)
        if args.agent == "random":
            agent = RandomAgent()
        elif args.agent == "memory":
            agent = MemoryAgent()
        elif args.agent == "dqn":
            agent_mgr = AgentManager(args.agent_name)
            agent = agent_mgr.load_agent()
        else:
            raise ValueError(f"Unknown agent: {args.agent}")

        settings = PongSettings(
            agent_name=args.agent_name or "default",
            env_id=args.env_id,
            episodes=args.episodes,
            max_steps=args.max_steps,
            render_mode=args.render_mode,
            frame_delay=args.frame_delay,
            evaluation_active=args.evaluate,
            seed=args.seed,
        )
        reporter = Reporter(args.agent_name or "default", seed=settings.seed)

    try:
        try:
            play_pong(settings, agent, reporter, runtime=runtime)
        finally:
            reporter.flush()
            if agent_mgr:
                agent_mgr.save_agent(agent)
    except BaseException as error:
        if runtime is not None:
            runtime.fail(error)
        raise
    else:
        if runtime is not None:
            runtime.complete()
