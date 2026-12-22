
import enum
import random

from gymnasium.core import ObsType

from abc import ABC, abstractmethod

from pong.memory import Memory, RandomMemory

class PongAction(enum.IntEnum):
    NOOP = 0
    LEFT = 3
    RIGHT = 2
    
class Agent(ABC):

    action_space: list[PongAction] = [PongAction.LEFT, PongAction.RIGHT, PongAction.NOOP]
    train_every_step = False

    def __init__(self):
        pass

    @abstractmethod
    def act(self, state: ObsType, explore: bool = True) -> int:
        pass

    @abstractmethod
    def observe(self, reward: float, new_state: ObsType, done: bool) -> int:
        pass

    @abstractmethod
    def train(self) -> float:
        pass

class RandomAgent(Agent):

    def act(self, observation: ObsType, explore: bool = True) -> int:
        return self.action_space[random.randint(0, len(self.action_space) - 1)].value

    def observe(self, reward: float, new_state: ObsType, done: bool) -> int:
        pass

    def train(self) -> float:
        pass

class MemoryAgent(Agent):

    def __init__(self, memory_capacity: int = 10_000):
        super().__init__()
        self.memory: Memory = RandomMemory(capacity=memory_capacity)

    def act(self, observation: ObsType, explore: bool = True) -> int:
        self.state = observation
        self.action = self.action_space[random.randint(0, len(self.action_space) - 1)]
        return self.action.value

    def observe(self, reward: float, new_state: ObsType, done: bool) -> int:
        self.memory.push(self.state, self.action, reward, new_state, done)

    def train(self) -> float:
        print(f"Memory size: {len(self.memory)}")
        pass
