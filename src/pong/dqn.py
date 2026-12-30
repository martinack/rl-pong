from __future__ import annotations
import logging
import math

from gymnasium.core import ObsType
import numpy as np
from torch import optim

from pathlib import Path

from pong.agent import Agent
from pong.memory import (
    PrioritizedBatch,
    PrioritizedExperienceMemory,
    PrioritizedExperienceSampler,
    RandomSamplingStrategy,
    Transition,
)

import torch
import torch.nn as nn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class DQNAgent(Agent):

    def __init__(
        self,
        memory_capacity: int = 100_000,
        gradient_steps_per_train: int = 200,
        training_interval_decisions: int = 2_500,
        mini_batch_size: int = 32,
        warmup_size: int = 20_000,
        epsilon_decay_decisions: int = 24_980_000,
        sampling_strategy: str = "PER",
        priority_alpha: float = 0.5,
        importance_beta_start: float = 0.4,
        importance_beta_end: float = 1.0,
        target_sync_interval: int = 500,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 10.0,
        diagnostics: bool = False,
        agent_name: str = "unnamed",
    ):
        super().__init__()
        if gradient_steps_per_train <= 0:
            raise ValueError("gradient_steps_per_train must be positive")
        if training_interval_decisions <= 0:
            raise ValueError("training_interval_decisions must be positive")
        if mini_batch_size <= 0:
            raise ValueError("mini_batch_size must be positive")
        if warmup_size < gradient_steps_per_train:
            raise ValueError(
                "warmup_size must be at least gradient_steps_per_train"
            )
        if warmup_size < mini_batch_size:
            raise ValueError("warmup_size must be at least mini_batch_size")
        if memory_capacity < warmup_size:
            raise ValueError("memory_capacity must be at least warmup_size")
        if epsilon_decay_decisions <= 0:
            raise ValueError("epsilon_decay_decisions must be positive")
        if target_sync_interval <= 0:
            raise ValueError("target_sync_interval must be positive")
        if not 0 <= gamma < 1:
            raise ValueError("gamma must be in [0, 1)")
        if not 0 <= epsilon_end <= epsilon_start <= 1:
            raise ValueError("epsilon values must satisfy 0 <= end <= start <= 1")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        if not isinstance(diagnostics, bool):
            raise ValueError("diagnostics must be a boolean")
        if sampling_strategy not in {"PER", "Random"}:
            raise ValueError("sampling_strategy must be one of: PER, Random")
        if not 0 <= priority_alpha <= 1:
            raise ValueError("priority_alpha must be in [0, 1]")
        if not 0 <= importance_beta_start <= importance_beta_end <= 1:
            raise ValueError(
                "importance beta values must satisfy 0 <= start <= end <= 1"
            )

        self.memory = PrioritizedExperienceMemory(capacity=memory_capacity)
        self.device = _select_device()
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm
        self.gradient_steps_per_train = gradient_steps_per_train
        self.training_interval_decisions = training_interval_decisions
        self.mini_batch_size = mini_batch_size
        self.warmup_size = warmup_size
        self.epsilon_decay_decisions = epsilon_decay_decisions
        self.training_decisions = 0
        self.trainings = 0
        self.optimizer_steps = 0
        self.optimizer: optim.Optimizer | None = None
        self.loss_fn: nn.Module | None = None
        self.policy_network: DeepQNetwork | None = None
        self.target_network: DeepQNetwork | None = None
        self.average_loss: float = 0
        self.sampling_strategy = sampling_strategy
        self.priority_alpha = priority_alpha
        self.importance_beta_start = importance_beta_start
        self.importance_beta_end = importance_beta_end
        self.target_sync_interval = target_sync_interval
        self.diagnostics = diagnostics
        self.agent_name = agent_name
        self._diagnostic_states: tuple[np.ndarray, ...] | None = None
        self._last_gradient_norm: float | None = None
        self._last_mean_abs_td_error: float | None = None

        self.memory.sampler = (
            PrioritizedExperienceSampler(
                alpha=priority_alpha,
                beta=importance_beta_start,
            )
            if sampling_strategy == "PER"
            else RandomSamplingStrategy()
        )
        logger.info(
            "agent=%s Using %s replay sampler", self.agent_name, sampling_strategy
        )
        logger.info("agent=%s Using training device: %s", self.agent_name, self.device)

    def _initialize_network(self, observation_shape: ObsType) -> None:

        if self.policy_network is None:
            self.observation_shape = observation_shape
            self.policy_network = DeepQNetwork(
                observation_shape=observation_shape,
                action_count=len(self.action_space),
            ).to(self.device)
            self.optimizer = optim.Adam(
                self.policy_network.parameters(), lr=self.learning_rate
            )

            self.loss_fn = nn.SmoothL1Loss(reduction="none")

        if self.target_network is None:
            self.target_network = DeepQNetwork(
                observation_shape=observation_shape,
                action_count=len(self.action_space),
            ).to(self.device)
            self.target_network.load_state_dict(self.policy_network.state_dict())

    def act(self, observation: ObsType, explore: bool = True) -> int:

        self._initialize_network(observation.shape)
        
        self.state = observation

        if explore and np.random.rand() < self.epsilon:
            self.action = self.action_space[np.random.randint(len(self.action_space))]
        else:
            q_values = self.policy_network.q_values(observation)
            self.action = self.action_space[np.argmax(q_values)]
        
        return self.action.value

    def observe(self, reward: float, new_state: ObsType, done: bool) -> int:
        self.memory.push(self.state, self.action, reward, new_state, done)
        self.training_decisions += 1
        progress = min(
            1.0,
            max(0, self.training_decisions - self.warmup_size)
            / self.epsilon_decay_decisions,
        )
        self.epsilon = self.epsilon_start + progress * (
            self.epsilon_end - self.epsilon_start
        )

    def train_step(self, memories: list[Transition]) -> float:
        indices, states, actions, rewards, next_states, dones, _ = zip(*memories)

        state_tensor = self.policy_network.observations_to_tensor(states).to(self.device)
        next_state_tensor = self.policy_network.observations_to_tensor(next_states).to(self.device)
        action_indices = torch.tensor(
            [self.action_space.index(action) for action in actions],
            dtype=torch.long,
            device=self.device,
        )
        reward_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        done_tensor = torch.tensor(dones, dtype=torch.float32, device=self.device)

        q_values = self.policy_network(state_tensor)
        predicted_q = q_values.gather(1, action_indices.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target_network(next_state_tensor).max(dim=1).values
            target_q = reward_tensor + self.gamma * (1.0 - done_tensor) * next_q

        losses = self.loss_fn(predicted_q, target_q)
        if isinstance(memories, PrioritizedBatch):
            losses = losses * losses.new_tensor(memories.importance_weights)
        loss = losses.mean()
        td_error = target_q - predicted_q
        self._last_mean_abs_td_error = float(td_error.detach().abs().mean())
        self.memory.prioritize(indices, td_error)

        self.optimizer.zero_grad()
        loss.backward()

        gradient_norm = nn.utils.clip_grad_norm_(
            self.policy_network.parameters(), max_norm=self.max_grad_norm
        )
        self._last_gradient_norm = float(gradient_norm)

        self.optimizer.step()

        return loss.item()

    def train(self) -> float:
        decisions_after_warmup = self.training_decisions - self.warmup_size
        if (
            decisions_after_warmup <= 0
            or decisions_after_warmup % self.training_interval_decisions != 0
        ):
            return None

        if isinstance(self.memory.sampler, PrioritizedExperienceSampler):
            progress = min(
                1.0, decisions_after_warmup / self.epsilon_decay_decisions
            )
            beta = self.importance_beta_start + progress * (
                self.importance_beta_end - self.importance_beta_start
            )
            self.memory.sampler.set_beta(beta)

        training_sample = self.memory.sample(
            self.gradient_steps_per_train, self.mini_batch_size
        )
        sampled_reward_summary: tuple[int, int, int, float] | None = None
        sampled_action_counts: list[int] | None = None
        if self.diagnostics:
            sampled_transitions = [
                transition for batch in training_sample for transition in batch
            ]
            sampled_rewards = [float(transition[3]) for transition in sampled_transitions]
            sampled_reward_summary = (
                sum(reward > 0 for reward in sampled_rewards),
                sum(reward < 0 for reward in sampled_rewards),
                sum(reward == 0 for reward in sampled_rewards),
                sum(sampled_rewards) / len(sampled_rewards),
            )
            sampled_action_counts = [
                sum(transition[2] == action for transition in sampled_transitions)
                for action in self.action_space
            ]

        training_loss = 0
        gradient_norms: list[float] = []
        mean_abs_td_errors: list[float] = []
        for batch in training_sample:
            self._last_gradient_norm = None
            self._last_mean_abs_td_error = None
            training_loss += self.train_step(batch)
            if self._last_gradient_norm is not None:
                gradient_norms.append(self._last_gradient_norm)
            if self._last_mean_abs_td_error is not None:
                mean_abs_td_errors.append(self._last_mean_abs_td_error)
            self.optimizer_steps += 1
            if self.optimizer_steps % self.target_sync_interval == 0:
                self.target_network.load_state_dict(self.policy_network.state_dict())

        training_loss_average = training_loss / self.gradient_steps_per_train
        # ``average_loss`` is the mean loss of completed training calls.  Each
        # call contains the same number of mini-batches, so its mean can be
        # incorporated as one additional observation.
        self.average_loss = (
            (self.average_loss * self.trainings) + training_loss_average
        ) / (self.trainings + 1)

        self.trainings += 1
        if self.diagnostics:
            self._log_training_diagnostics(
                training_loss_average,
                _mean_or_none(gradient_norms),
                _mean_or_none(mean_abs_td_errors),
                sampled_reward_summary,
                sampled_action_counts,
            )

        #logger.info(f"Training summary: Trainings: {self.trainings}, Epsilon: {self.epsilon}, Training loss: {training_loss_average}, Average loss: {self.average_loss}")
        return training_loss_average

    def _log_training_diagnostics(
        self,
        loss: float,
        gradient_norm: float | None,
        mean_abs_td_error: float | None,
        sampled_reward_summary: tuple[int, int, int, float] | None,
        sampled_action_counts: list[int] | None,
    ) -> None:
        """Log model-health measurements without affecting optimization."""
        if sampled_reward_summary is None or sampled_action_counts is None:
            raise RuntimeError("diagnostic replay summary was not collected")
        if self._diagnostic_states is None:
            self._diagnostic_states = self._diagnostic_probe_states()

        state_tensor = self.policy_network.observations_to_tensor(
            self._diagnostic_states
        ).to(self.device)
        activation = state_tensor
        activation_health: list[str] = []
        with torch.no_grad():
            for index, layer in enumerate(self.policy_network.features):
                activation = layer(activation)
                if isinstance(layer, nn.ReLU):
                    nonzero_ratio = torch.count_nonzero(activation).item() / activation.numel()
                    activation_health.append(
                        f"relu{index}:nonzero={nonzero_ratio:.3f},max={activation.max().item():.3g}"
                    )
            q_values = self.policy_network.head(activation)

        action_counts = torch.bincount(
            q_values.argmax(dim=1), minlength=len(self.action_space)
        ).tolist()
        greedy_action_summary = ",".join(
            f"{action.name}={count}"
            for action, count in zip(self.action_space, action_counts)
        )
        sampled_action_summary = ",".join(
            f"{action.name}={count}"
            for action, count in zip(self.action_space, sampled_action_counts)
        )
        parameter_norm = math.sqrt(
            sum(
                parameter.detach().square().sum().item()
                for parameter in self.policy_network.parameters()
            )
        )
        q_mean = ",".join(f"{value:.3g}" for value in q_values.mean(dim=0).tolist())
        q_std = ",".join(
            f"{value:.3g}" for value in q_values.std(dim=0, unbiased=False).tolist()
        )
        logger.info(
            "agent=%s diagnostics training=%d loss=%.4g td_abs=%s grad_norm=%s "
            "param_norm=%.4g sampled_rewards=[pos=%d,neg=%d,zero=%d,mean=%.4g] "
            "sampled_actions=[%s] q_mean=[%s] q_std=[%s] greedy_probe=[%s] %s",
            self.agent_name,
            self.trainings,
            loss,
            _format_optional(mean_abs_td_error),
            _format_optional(gradient_norm),
            parameter_norm,
            *sampled_reward_summary,
            sampled_action_summary,
            q_mean,
            q_std,
            greedy_action_summary,
            " ".join(activation_health),
        )

    def _diagnostic_probe_states(self) -> tuple[np.ndarray, ...]:
        """Keep a small, fixed set of replay states for comparable logs."""
        probe_count = min(16, len(self.memory.buffer))
        indices = np.linspace(0, len(self.memory.buffer) - 1, probe_count, dtype=int)
        return tuple(
            np.array(self.memory.buffer[index][1], copy=True) for index in indices
        )


def _mean_or_none(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4g}"

class DeepQNetwork(nn.Module):
    def __init__(self, observation_shape: tuple[int, ...], action_count: int):

        super().__init__()

        channels, height, width = observation_shape

        self.features = nn.Sequential(
            nn.Conv2d(
                channels, 32,
                kernel_size=8, stride=4
            ),
            nn.ReLU(),

            nn.Conv2d(
                32, 64,
                kernel_size=4, stride=2
            ),
            nn.ReLU(),

            nn.Conv2d(
                64, 64,
                kernel_size=3, stride=1
            ),
            nn.ReLU(),

            nn.Flatten(),
        )

        # Infer the flattened convolutional output size
        with torch.no_grad():
            dummy = torch.zeros(
                1, channels, height, width
            )
            feature_size = self.features(dummy).shape[1]

        self.head = nn.Sequential(
            nn.Linear(feature_size, 512),
            nn.ReLU(),
            nn.Linear(512, action_count),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.head(x)

    def observation_to_tensor(self, observation: ObsType) -> torch.Tensor:
        return torch.as_tensor(
            np.array(observation, copy=True),
            dtype=torch.float32,
        ).unsqueeze(0) / 255.0

    def observations_to_tensor(
        self, observations: tuple[ObsType, ...]
    ) -> torch.Tensor:
        return torch.as_tensor(
            np.stack([np.array(observation, copy=True) for observation in observations]),
            dtype=torch.float32,
        ) / 255.0

    def q_values(self, observation: ObsType) -> np.ndarray:
        with torch.no_grad():
            device = next(self.parameters()).device
            tensor = self.observation_to_tensor(observation).to(device)
            return self.forward(tensor).squeeze(0).cpu().numpy()
        
class AgentManager:

    def __init__(
        self,
        agent_name: str,
        training_signature: dict | None = None,
    ):
        self.agent_name: str = agent_name
        self.training_signature = training_signature

    @property
    def checkpoint_path(self) -> Path:
        return Path(f"checkpoints/{self.agent_name}.pt")

    @property
    def report_paths(self) -> tuple[Path, Path]:
        return (
            Path(f"reports/{self.agent_name}.csv"),
            Path(f"reports/{self.agent_name}-evaluation.csv"),
        )

    def reset_experiment(self) -> None:
        for file in (self.checkpoint_path, *self.report_paths):
            if file.exists():
                file.unlink()

    def save_agent(self, agent: DQNAgent):

        if not agent or not agent.policy_network:
            return

        file = self.checkpoint_path
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "memory_capacity": agent.memory.capacity,
                "gradient_steps_per_train": agent.gradient_steps_per_train,
                "training_interval_decisions": agent.training_interval_decisions,
                "mini_batch_size": agent.mini_batch_size,
                "warmup_size": agent.warmup_size,
                "epsilon_decay_decisions": agent.epsilon_decay_decisions,
                "sampling_strategy": agent.sampling_strategy,
                "priority_alpha": agent.priority_alpha,
                "importance_beta_start": agent.importance_beta_start,
                "importance_beta_end": agent.importance_beta_end,
                "target_sync_interval": agent.target_sync_interval,
                "gamma": agent.gamma,
                "epsilon_start": agent.epsilon_start,
                "epsilon_end": agent.epsilon_end,
                "learning_rate": agent.learning_rate,
                "max_grad_norm": agent.max_grad_norm,
                "training_signature": self.training_signature,

                "observation_shape": agent.observation_shape,
                "policy_network": agent.policy_network.state_dict(),
                "target_network": agent.target_network.state_dict(),
                "optimizer": agent.optimizer.state_dict(),
                "epsilon": agent.epsilon,
                "training_decisions": agent.training_decisions,
                "trainings": agent.trainings,
                "optimizer_steps": agent.optimizer_steps,
                "average_loss": agent.average_loss,
            },
            file,
        )

    def load_agent(self, agent_kwargs: dict | None = None):

        file = self.checkpoint_path
        if not file.exists():
            return (
                DQNAgent(agent_name=self.agent_name, **agent_kwargs)
                if agent_kwargs is not None
                else DQNAgent(100_000, agent_name=self.agent_name)
            )

        checkpoint = torch.load(file, map_location="cpu", weights_only=False)

        if self.training_signature is not None:
            saved_signature = checkpoint.get("training_signature")
            if saved_signature is None:
                raise ValueError(
                    "checkpoint has no training signature; set reset: true to start a fresh experiment"
                )
            if saved_signature != self.training_signature:
                raise ValueError(
                    "checkpoint hyperparameters do not match this configuration; set reset: true to start a fresh experiment"
                )

        required_decision_fields = {
            "training_interval_decisions",
            "epsilon_decay_decisions",
            "training_decisions",
        }
        if not required_decision_fields <= checkpoint.keys():
            raise ValueError(
                "checkpoint predates decision-based training; set reset: true to start a fresh experiment"
            )

        agent: DQNAgent = DQNAgent(
            agent_name=self.agent_name,
            **(
                agent_kwargs
                if agent_kwargs is not None
                else {
                    "memory_capacity": checkpoint["memory_capacity"],
                    "gradient_steps_per_train": checkpoint.get(
                        "gradient_steps_per_train", checkpoint.get("batch_size", 200)
                    ),
                    "training_interval_decisions": checkpoint[
                        "training_interval_decisions"
                    ],
                    "mini_batch_size": checkpoint["mini_batch_size"],
                    "warmup_size": checkpoint["warmup_size"],
                    "epsilon_decay_decisions": checkpoint[
                        "epsilon_decay_decisions"
                    ],
                    "sampling_strategy": checkpoint.get("sampling_strategy", "PER"),
                    "priority_alpha": checkpoint.get("priority_alpha", 0.5),
                    "importance_beta_start": checkpoint.get(
                        "importance_beta_start", 0.4
                    ),
                    "importance_beta_end": checkpoint.get("importance_beta_end", 1.0),
                    "target_sync_interval": checkpoint.get("target_sync_interval", 500),
                    "gamma": checkpoint.get("gamma", 0.99),
                    "epsilon_start": checkpoint.get("epsilon_start", 1.0),
                    "epsilon_end": checkpoint.get("epsilon_end", 0.05),
                    "learning_rate": checkpoint.get("learning_rate", 1e-3),
                    "max_grad_norm": checkpoint.get("max_grad_norm", 10.0),
                }
            )
        )

        agent._initialize_network(checkpoint["observation_shape"])

        agent.policy_network.load_state_dict(checkpoint["policy_network"])
        agent.target_network.load_state_dict(checkpoint["target_network"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.epsilon = checkpoint["epsilon"]
        agent.training_decisions = checkpoint["training_decisions"]
        agent.trainings = checkpoint["trainings"]
        agent.optimizer_steps = checkpoint.get(
            "optimizer_steps", agent.trainings * agent.gradient_steps_per_train
        )
        agent.average_loss = checkpoint["average_loss"]

        return agent

