from abc import ABC, abstractmethod
from elements.Observation import Observation

class Environment(ABC):

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.grid = [[0 for _ in range(width)] for _ in range(height)]
        self.agent_positions = {}

    @abstractmethod
    def observation_for(self, agent):
        return Observation(self, agent)

    @abstractmethod
    def update(self):
        pass

    @abstractmethod
    def apply_action(self, agent, act):
        pass

    def getAgent_position(self, agent):
        return self.agent_positions[agent]