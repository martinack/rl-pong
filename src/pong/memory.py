from __future__ import annotations

from abc import ABC, abstractmethod
import math
import random
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor


Transition = tuple[int, Any, Any, float, Any, bool, float]
PRIORITY_EPSILON = 1e-6


class PrioritizedBatch(list[Transition]):
    """Sampled transitions with aligned importance weights from the draw."""

    def __init__(self, transitions: list[Transition], importance_weights: list[float]):
        super().__init__(transitions)
        self.importance_weights = importance_weights


class Memory(ABC):
    """Storage and sampling contract for replay transitions."""

    def __init__(self, capacity: int):
        self.capacity: int = capacity
        self.buffer: list[Transition] = []
        self.position: int = 0

    def push_internal(self, state, action, reward, next_state, done) -> None:
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (self.position, state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def push(
        self,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> None:
        self.push_internal(state, action, reward, next_state, done)
        self.after_push(state, action, reward, next_state, done)

    @abstractmethod
    def after_push(
        self,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> None:
        """Add one environment transition to the replay memory."""

    @abstractmethod
    def sample(self, batch_size: int, mini_batch_size: int) -> list[list[Transition]]:
        """Return up to ``batch_size`` transitions."""

    def __len__(self):
        return len(self.buffer)

class SamplingStrategy(ABC):
    @abstractmethod
    def sample(self, memory: Memory, batch_size: int, mini_batch_size: int) -> list[list[Transition]]:
        """Sample from given memory"""

class RandomSamplingStrategy(SamplingStrategy):

    def sample(self, memory: Memory, batch_size: int, mini_batch_size: int) -> list[list[Transition]]:
        mini_batch_size = min(mini_batch_size, len(memory))
        batch_size = min(batch_size, len(memory))

        return [
            random.choices(memory.buffer, k=mini_batch_size)
            for _ in range(batch_size)
        ]

class StrategyMemory(Memory):
    def __init__(self, capacity: int, sampler: SamplingStrategy = RandomSamplingStrategy()):
        super().__init__(capacity)
        self.sampler: SamplingStrategy = sampler

    def after_push(self, state, action, reward, next_state, done):
        pass
    
    def sample(self, batch_size: int, mini_batch_size: int) -> list[list[Transition]]:
        return self.sampler.sample(self, batch_size, mini_batch_size)

class RandomMemory(StrategyMemory):
    def __init__(self, capacity):
        super().__init__(capacity)

    def after_push(self, state, action, reward, next_state, done):
        pass

class RoundAwareMemory(StrategyMemory):

    def __init__(self, capacity):
        super().__init__(capacity)

        self.winning_rounds = [[]]
        self.loosing_rounds = [[]]

        steps_per_round = 1000 / 21 # assume ~1000 steps / episode; 21 rounds / episode
        rounds = round(capacity / steps_per_round)
        self.no_of_rounds = rounds / 2 
        self.winning_position = 0
        self.loosing_position = 0

    def after_push(self, state, action, reward, next_state, done):
        if reward == 0:
            return

        round = self.buffer[:]
        if reward > 0:
            self._add_winning_round(round)
        else:
            self._add_loosing_round(round)

        self.position = 0
        self.buffer = []

    def _add_winning_round(self, round) -> None:

        if len(self.winning_rounds) < self.no_of_rounds:
            self.winning_rounds.append(None)

        self.winning_rounds[self.winning_position] = round
        self.winning_position = (self.winning_position + 1) % self.no_of_rounds

    def _add_loosing_round(self, round) -> None:

        if len(self.loosing_rounds) < self.no_of_rounds:
            self.loosing_rounds.append(None)

        self.loosing_rounds[self.loosing_position] = round
        self.loosing_position = (self.loosing_position + 1) % self.no_of_rounds
        

class RewardMemory(StrategyMemory):

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self.rewards_idx = set()

    def after_push(self, state, action, reward, next_state, done):

        if self.position == 0:
            idx = self.capacity - 1
        else:
            idx = self.position - 1
        
        if reward != 0:
            self.rewards_idx.add(idx)
        elif idx in self.rewards_idx:
            self.rewards_idx.remove(idx)

class PrioritizedExperienceMemory(RewardMemory):
    def __init__(self, capacity: int):
        super().__init__(capacity)
        self.max_priority = 1.0

    def after_push(self, state, action, reward, next_state, done):
        super().after_push(state, action, reward, next_state, done)
        self._store_priority(self.position - 1, self.max_priority)

    def prioritize(self, indices: tuple[int, ...], td_errors: Tensor) -> None:
        errors = td_errors.detach().abs().tolist()
        for index, error in zip(indices, errors, strict=True):
            self._store_priority(index, error + PRIORITY_EPSILON)

    def _store_priority(self, index: int, priority: float):
        item: Transition = self.buffer[index]
        self.buffer[index] = (item[0], item[1], item[2], item[3], item[4], item[5], priority)
        self.max_priority = max(self.max_priority, priority)


class RewardBiasedSampler(RandomSamplingStrategy):

    def sample(self, memory: Memory, batch_size: int, mini_batch_size: int) -> list[list[Transition]]:
        
        if not isinstance(memory, RewardMemory):
            return super().sample(memory, batch_size, mini_batch_size)

        # amount of reward indices - either the size of a mini batch, or all that are available
        reward_count = min(len(memory.rewards_idx), mini_batch_size)

        # amount of other indices - used to fill the mini batch
        other_count = mini_batch_size - reward_count

        # fill the indices
        mini_batch_indices = random.sample(sorted(memory.rewards_idx), reward_count)
        mini_batch_indices.extend(
                    random.choices(range(len(memory.buffer)), k=other_count)
                )

        random.shuffle(mini_batch_indices)

        batch = [
            [
                memory.buffer[idx - batch_no]
                for idx in mini_batch_indices
            ]
            for batch_no in range(batch_size)
        ]

        return batch

class RoundAwareRewardBiasedSampler(RandomSamplingStrategy):

    def sample(self, memory, batch_size, mini_batch_size):
        if not isinstance(memory, RoundAwareMemory):
            return super().sample(memory, batch_size, mini_batch_size)
        
        

class PrioritizedExperienceSampler(RandomSamplingStrategy):

    def __init__(self, alpha: float = 0.5, beta: float = 0.4):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        if not 0 <= beta <= 1:
            raise ValueError("beta must be in [0, 1]")
        self.alpha = alpha
        self.beta = beta

    def set_beta(self, beta: float) -> None:
        if not 0 <= beta <= 1:
            raise ValueError("beta must be in [0, 1]")
        self.beta = beta

    def sample(self, memory: Memory, batch_size: int, mini_batch_size: int) -> list[list[Transition]]:
        if not isinstance(memory, PrioritizedExperienceMemory):
            return super().sample(memory, batch_size, mini_batch_size)
        if not memory or batch_size <= 0 or mini_batch_size <= 0:
            return []

        priorities = [max(entry[6], PRIORITY_EPSILON) for entry in memory.buffer]
        scaled_priorities = [priority ** self.alpha for priority in priorities]
        indices = random.choices(
            range(len(memory)),
            weights=scaled_priorities,
            k=batch_size * mini_batch_size,
        )
        # Normalizing (N * P(i))**-beta by its maximum simplifies to the
        # minimum scaled priority divided by the sampled scaled priority,
        # raised to beta.
        min_scaled_priority = min(scaled_priorities)
        batches: list[list[Transition]] = []
        for start in range(0, len(indices), mini_batch_size):
            batch_indices = indices[start:start + mini_batch_size]
            batches.append(
                PrioritizedBatch(
                    [memory.buffer[index] for index in batch_indices],
                    [
                        (min_scaled_priority / scaled_priorities[index]) ** self.beta
                        for index in batch_indices
                    ],
                )
            )
        return batches
