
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
    max_steps: int = 1000
    render_mode: str = "human"
    frame_delay: float = 0.0
    obs_type: str = "grayscale"
    evaluation_active: bool = False
    evaluation_interval: int = 50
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
    if settings.evaluation_interval <= 0:
        raise ValueError("evaluation_interval must be positive")

    env = _make_pong_environment(settings)

    try:
        overall_reward = 0.0

        rolling_reward_size = 20
        rolling_rewards = [0 for _ in range(rolling_reward_size)]
        rolling_index = 0
        rolling_average = 0
        
        for episode in range(1, settings.episodes + 1):
            total_reward, step = _play_episode(
                env,
                settings,
                agent,
                explore=True,
                observe=True,
                frame_delay=settings.frame_delay,
                reset_seed=settings.seed if episode == 1 else None,
            )

            training_loss = agent.train()
            overall_reward += total_reward
            average_reward = overall_reward / episode

            rolling_rewards[rolling_index] = total_reward
            rolling_index = (rolling_index + 1) % 20
            rolling_average = sum(rolling_rewards) / len(rolling_rewards)

            reporter.record(episode, step, total_reward, training_loss, agent)
            if episode % 10 == 0:
                logger.info(
                    "agent=%s episode=%d steps=%d reward=%.1f "
                    "rolling_average=%s average_reward=%.1f",
                    settings.agent_name,
                    episode,
                    step,
                    total_reward,
                    rolling_average,
                    average_reward,
                )

            controls = (
                runtime.poll_controls()
                if runtime is not None
                else EvaluationControls(
                    active=settings.evaluation_active,
                    interval=settings.evaluation_interval,
                    episodes=settings.evaluation_episodes,
                )
            )
            training_calls = getattr(agent, "trainings", 0)
            if controls.active and episode % controls.interval == 0:
                evaluation_settings = replace(
                    settings,
                    evaluation_episodes=controls.episodes,
                )
                if runtime is None:
                    evaluation = evaluate_pong(evaluation_settings, agent)
                else:
                    evaluation = evaluate_pong(
                        evaluation_settings,
                        agent,
                        render_mode="human" if controls.watch else "rgb_array",
                        frame_delay=(
                            _WATCH_EVALUATION_FRAME_DELAY if controls.watch else 0.0
                        ),
                    )
                reporter.record_evaluation(
                    episode=episode,
                    epsilon=getattr(agent, "epsilon", 0.0),
                    episode_rewards=evaluation.episode_rewards,
                    mean_reward=evaluation.mean_reward,
                    median_reward=evaluation.median_reward,
                    ci_lower=evaluation.ci_lower,
                    ci_upper=evaluation.ci_upper,
                )
                logger.info(
                    "agent=%s evaluation episodes=%d mean_reward=%.2f "
                    "median_reward=%.2f ci95=[%.2f, %.2f]",
                    settings.agent_name,
                    len(evaluation.episode_rewards),
                    evaluation.mean_reward,
                    evaluation.median_reward,
                    evaluation.ci_lower,
                    evaluation.ci_upper,
                )

            if runtime is not None:
                runtime.update_progress(
                    completed_episodes=episode,
                    training_calls=training_calls,
                    epsilon=getattr(agent, "epsilon", None),
                    steps=step,
                    reward=total_reward,
                    loss=training_loss,
                )
            
    finally:
        env.close()
    
