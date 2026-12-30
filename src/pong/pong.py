
from dataclasses import dataclass, replace
import logging
import time

import ale_py
import gymnasium as gym
import numpy as np

from pong.agent import Agent
from pong.reporter import Reporter
from pong.runtime import EvaluationControls, RuntimeController


_WATCH_EVALUATION_FRAME_DELAY = 1 / 30

@dataclass
class PongSettings:
    agent_name: str = "player"
    env_id: str = "ALE/Pong-v5"
    episodes: int = 1
    decisions: int | None = None
    max_steps: int = 1000
    render_mode: str = "human"
    frame_delay: float = 0.0
    obs_type: str = "grayscale"
    evaluation_active: bool = False
    evaluation_interval_decisions: int = 500_000
    evaluation_episodes: int = 20
    seed: int | None = None


@dataclass(frozen=True)
class EvaluationResult:
    episode_rewards: list[float]
    mean_reward: float
    median_reward: float
    ci_lower: float
    ci_upper: float

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

gym.register_envs(ale_py)

def _make_pong_environment(settings: PongSettings):
    env = gym.make(
        settings.env_id,
        render_mode=settings.render_mode,
        obs_type=settings.obs_type,
        frameskip=1,
    )

    env = gym.wrappers.AtariPreprocessing(
        env,
        screen_size=84,
        grayscale_obs=True,
        frame_skip=4,
        scale_obs=False,
    )

    env = gym.wrappers.FrameStackObservation(
        env,
        stack_size=4,
    )
    return env


def _play_episode(
    env,
    settings: PongSettings,
    agent: Agent,
    *,
    explore: bool,
    observe: bool,
    frame_delay: float,
    reset_seed: int | None = None,
) -> tuple[float, int]:
    observation, _ = env.reset(seed=reset_seed)
    total_reward = 0.0

    for step in range(1, settings.max_steps + 1):
        action = agent.act(observation, explore=explore)
        #logger.info(f"action: {action}")
        observation, reward, terminated, truncated, _ = env.step(action)
        done = terminated

        if observe:
            agent.observe(reward, observation, done)

        total_reward += float(reward)

        if frame_delay > 0:
            time.sleep(frame_delay)

        if done:
            break

    return total_reward, step


def _bootstrap_confidence_interval(rewards: list[float]) -> tuple[float, float]:
    if not rewards:
        raise ValueError("at least one evaluation reward is required")

    reward_array = np.asarray(rewards, dtype=np.float64)
    generator = np.random.default_rng(0)
    sample_indices = generator.integers(
        0, len(reward_array), size=(10_000, len(reward_array))
    )
    sample_means = reward_array[sample_indices].mean(axis=1)
    lower, upper = np.quantile(sample_means, [0.025, 0.975])
    return float(lower), float(upper)


def evaluate_pong(
    settings: PongSettings,
    agent: Agent,
    *,
    render_mode: str | None = None,
    frame_delay: float = 0.0,
) -> EvaluationResult:
    if settings.evaluation_episodes <= 0:
        raise ValueError("evaluation_episodes must be positive")

    logger.info("agent=%s Starting evaluation", settings.agent_name)
    evaluation_settings = (
        replace(settings, render_mode=render_mode)
        if render_mode is not None
        else settings
    )
    env = _make_pong_environment(evaluation_settings)
    try:
        episode_rewards = [
            _play_episode(
                env,
                evaluation_settings,
                agent,
                explore=False,
                observe=False,
                frame_delay=frame_delay,
                reset_seed=evaluation_settings.seed if episode == 0 else None,
            )[0]
            for episode in range(settings.evaluation_episodes)
        ]
    finally:
        env.close()

    reward_array = np.asarray(episode_rewards, dtype=np.float64)
    ci_lower, ci_upper = _bootstrap_confidence_interval(episode_rewards)
    return EvaluationResult(
        episode_rewards=episode_rewards,
        mean_reward=float(reward_array.mean()),
        median_reward=float(np.median(reward_array)),
        ci_lower=ci_lower,
        ci_upper=ci_upper,
    )


def play_pong(
    settings: PongSettings,
    agent: Agent,
    reporter: Reporter,
    runtime: RuntimeController | None = None,
) -> None:
    if settings.evaluation_interval_decisions <= 0:
        raise ValueError("evaluation_interval_decisions must be positive")
    if settings.decisions is not None and settings.decisions <= 0:
        raise ValueError("decisions must be positive")

    env = _make_pong_environment(settings)

    try:
        overall_reward = 0.0
        rolling_rewards: list[float] = []
        reported_decisions = getattr(reporter, "training_decisions", 0)
        reported_episodes = getattr(reporter, "training_episodes", 0)
        total_decisions = reported_decisions if isinstance(reported_decisions, int) else 0
        completed_episodes = (
            reported_episodes if isinstance(reported_episodes, int) else 0
        )
        starting_episodes = completed_episodes
        episode = completed_episodes

        while (
            total_decisions < settings.decisions
            if settings.decisions is not None
            else episode - starting_episodes < settings.episodes
        ):
            episode += 1
            observation, _ = env.reset(
                seed=settings.seed if episode == 1 else None
            )
            total_reward = 0.0
            losses: list[float] = []
            environment_done = False

            remaining = (
                settings.decisions - total_decisions
                if settings.decisions is not None
                else settings.max_steps
            )
            step_limit = min(settings.max_steps, remaining)

            for step in range(1, step_limit + 1):
                action = agent.act(observation, explore=True)
                observation, reward, terminated, truncated, _ = env.step(action)
                environment_done = terminated or truncated
                agent.observe(reward, observation, environment_done)
                total_decisions += 1
                total_reward += float(reward)

                training_loss = agent.train()
                if training_loss is not None:
                    losses.append(float(training_loss))

                if (
                    settings.evaluation_active
                    and total_decisions % settings.evaluation_interval_decisions == 0
                ):
                    controls = runtime.poll_controls() if runtime is not None else None
                    watch = controls.watch if controls is not None else False
                    evaluation = evaluate_pong(
                        settings,
                        agent,
                        **(
                            {
                                "render_mode": "human" if watch else "rgb_array",
                                "frame_delay": (
                                    _WATCH_EVALUATION_FRAME_DELAY if watch else 0.0
                                ),
                            }
                            if runtime is not None
                            else {}
                        ),
                    )
                    reporter.record_evaluation(
                        episode=episode,
                        training_decisions=total_decisions,
                        training_episodes=completed_episodes,
                        epsilon=getattr(agent, "epsilon", 0.0),
                        episode_rewards=evaluation.episode_rewards,
                        mean_reward=evaluation.mean_reward,
                        median_reward=evaluation.median_reward,
                        ci_lower=evaluation.ci_lower,
                        ci_upper=evaluation.ci_upper,
                    )

                if settings.frame_delay > 0:
                    time.sleep(settings.frame_delay)
                if environment_done:
                    break

            partial = (
                settings.decisions is not None
                and total_decisions == settings.decisions
                and not environment_done
                and step < settings.max_steps
            )
            if not partial:
                completed_episodes += 1

            loss_average = sum(losses) / len(losses) if losses else None
            overall_reward += total_reward
            rolling_rewards.append(total_reward)
            rolling_rewards = rolling_rewards[-20:]
            reporter.record(
                episode,
                step,
                total_reward,
                loss_average,
                agent,
                training_decisions=total_decisions,
                training_episodes=completed_episodes,
                episode_complete=not partial,
            )

            if episode % 10 == 0:
                logger.info(
                    "agent=%s episode=%d decisions=%d reward=%.1f "
                    "rolling_average=%.1f average_reward=%.1f",
                    settings.agent_name,
                    episode,
                    total_decisions,
                    total_reward,
                    sum(rolling_rewards) / len(rolling_rewards),
                    overall_reward / episode,
                )

            if runtime is not None:
                runtime.update_progress(
                    completed_decisions=total_decisions,
                    completed_episodes=completed_episodes,
                    training_batches=getattr(agent, "trainings", 0),
                    optimizer_steps=getattr(agent, "optimizer_steps", 0),
                    epsilon=getattr(agent, "epsilon", None),
                    steps=step,
                    reward=total_reward,
                    loss=loss_average,
                    episode_complete=not partial,
                )
            
    finally:
        env.close()
    
