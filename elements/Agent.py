from abc import ABC, abstractmethod
from elements.Sensor import Sensor

class Agent(ABC):

    def __init__(self, name, radius):
        self.name = name
        self.sensor = Sensor(radius)
        #self.last_observation = None

    @abstractmethod
    def observe(self, observation):
        #self.last_observation = observation
        pass

    @abstractmethod
    def act(self):
      pass


    @staticmethod
    def cria(agent_data):
        """
        [Requisito do Enunciado] Factory Method: Cria o agente correto a partir do JSON.
        """
        # IMPORTANTE: Importações locais para evitar o erro circular (Agent <-> LearningAgent)
        from elements.SimpleAgent import SimpleAgent
        from elements.LearningAgent import LearningAgent
        from elements.LearningPolicy import LearningPolicy

        name = agent_data['name']
        radius = agent_data['radius']
        ag_type = agent_data['type']

        if ag_type == "SimpleAgent":
            return SimpleAgent(name, radius)

        elif ag_type == "LearningAgent":
            mode = agent_data.get('mode', 'learning')
            pol_params = agent_data.get('policy_params', {})
            policy = LearningPolicy(**pol_params)
            return LearningAgent(name, radius, mode, policy)

        else:
            raise ValueError(f"Tipo de agente desconhecido: {ag_type}")

    def __repr__(self):
        return f"Agent({self.name})"