import json
import numpy as np

# Importar as tuas classes
from elements.SimulationEngine import SimulationEngine
from environments.Lighthouse import Lighthouse
from environments.Foraging import Foraging
from elements.SimpleAgent import SimpleAgent
from elements.LearningAgent import LearningAgent
from elements.LearningPolicy import LearningPolicy

class SimulationFactory:

    @staticmethod
    def create_from_file(filename):
        # 1. Ler o ficheiro JSON
        with open(filename, 'r') as f:
            data = json.load(f)

        # 2. Construir o Ambiente
        env_data = data['environment']
        env = SimulationFactory._build_environment(env_data)

        # 3. Construir os Agentes e adicioná-los ao ambiente
        agents = []
        for agent_conf in data['elements']:
            agent = SimulationFactory._build_agent(agent_conf)

            # Adicionar agente na posição inicial definida no JSON
            pos = tuple(agent_conf['start_pos'])
            env.add_agent(agent, pos)
            agents.append(agent)

        # 4. Criar e devolver o Motor de Simulação
        # O motor não precisa de saber os steps aqui, isso é passado no run()
        return SimulationEngine(environment=env, agents=agents)

    @staticmethod
    def _build_environment(env_data):
        width = env_data['width']
        height = env_data['height']
        params = env_data.get('params', {}) # Parâmetros extra (reward, penalty...)

        # Gera uma grelha vazia base (podes melhorar isto para ler um mapa de ficheiro)
        # 0 = vazio
        grid = [[0 for _ in range(width)] for _ in range(height)]

        if env_data['type'] == "Lighthouse":
            # Configuração específica do Farol (ex: meter farol no canto oposto)
            # Nota: O teu Lighthouse espera uma grelha já com valores.
            # Aqui vamos criar uma básica ou podes carregar de outro sítio.
            grid[height-1][width-1] = 10 # Farol simples

            return Lighthouse(grid=grid, **params)

        elif env_data['type'] == "Foraging":
            # Configuração específica do Foraging
            nest_pos = (0, 0) # Ninho por defeito
            # Podes adicionar recursos aleatórios aqui se quiseres

            return Foraging(grid=grid, nest_pos=nest_pos, **params)

        else:
            raise ValueError(f"Ambiente desconhecido: {env_data['type']}")

    @staticmethod
    def _build_agent(agent_data):
        name = agent_data['name']
        radius = agent_data['radius']

        if agent_data['type'] == "SimpleAgent":
            return SimpleAgent(name, radius)

        elif agent_data['type'] == "LearningAgent":
            mode = agent_data.get('mode', 'learning')

            # Configurar a política de aprendizagem (alpha, gamma, epsilon)
            pol_params = agent_data.get('policy_params', {})
            policy = LearningPolicy(**pol_params)

            return LearningAgent(name, radius, mode=mode, policy=policy)

        else:
            raise ValueError(f"Agente desconhecido: {agent_data['type']}")