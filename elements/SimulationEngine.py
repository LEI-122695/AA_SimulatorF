import json
import time
import os
import numpy as np

# Tenta importar classes (fallback se não encontrar)
try:
    from environments.Lighthouse import Lighthouse
    from environments.Foraging import Foraging
    from elements.Agent import Agent
except ImportError:
    pass


class SimulationEngine:

    def __init__(self, environment, agents, visualizer=None):
        self.env = environment
        self.agents = agents
        self.visualizer = visualizer

    def getAgents(self):
        """Retorna a lista de agentes da simulação."""
        return self.agents

    def run_episode(self, max_steps, training_mode=False, step_callback=None, delay=0.0):
        """
        Executa um episódio completo.
        Protegido contra fecho repentino da janela de visualização.
        """
        steps = 0
        terminal = False

        # --- 1. OBSERVAÇÃO INICIAL (S_0) ---
        for agent in self.agents:
            if hasattr(self.env, "observation_for") and hasattr(agent, "observe"):
                initial_obs = self.env.observation_for(agent)
                agent.observe(initial_obs)

        while steps < max_steps and not terminal:
            # --- 2. DECIDIR E AGIR (A_t) ---
            agent_actions = {}
            for agent in self.agents:
                if hasattr(agent, "act"):
                    act = agent.act()
                    agent_actions[agent] = act
                    self.env.apply_action(agent, act)

            # --- 3. ATUALIZAR AMBIENTE ---
            if hasattr(self.env, "update"):
                self.env.update()

            # --- 4. CICLO DE APRENDIZAGEM ---
            for agent in self.agents:
                # A. Observar S_{t+1}
                if hasattr(self.env, "observation_for") and hasattr(agent, "observe"):
                    new_obs = self.env.observation_for(agent)
                    agent.observe(new_obs)

                # B. Recompensa
                reward = 0.0
                if hasattr(self.env, "compute_reward"):
                    reward = self.env.compute_reward(agent)

                # C. Callback (Métricas)
                if step_callback:
                    step_callback(agent, reward, agent_actions.get(agent))

                # D. Aprender
                if training_mode and hasattr(agent, "evaluate"):
                    is_term = self.env.is_terminal() if hasattr(self.env, 'is_terminal') else False
                    agent.evaluate(reward, terminal=is_term)

            # --- 5. VISUALIZAÇÃO (ROBUSTA) ---
            if self.visualizer:
                try:
                    self.visualizer.render()
                    if delay > 0:
                        time.sleep(delay)
                except Exception:
                    print(f"\n>>> Visualização encerrada (Janela fechada). Parando episódio.")
                    terminal = True  # Sai do loop limpo

            # --- 6. VERIFICAÇÃO DE TÉRMINO ---
            if hasattr(self.env, "is_terminal") and self.env.is_terminal():
                terminal = True

            # Verificação Foraging (Sem recursos e ninguém carrega nada)
            if hasattr(self.env, 'resources'):
                resources_left = np.sum(self.env.resources[self.env.resources > 0]) > 0
                carrying = False
                for a in self.agents:
                    last_obs = getattr(a, 'newObs', getattr(a, 'current_observation', None))
                    if last_obs and getattr(last_obs, 'carrying', False):
                        carrying = True
                        break

                if not resources_left and not carrying:
                    terminal = True

            steps += 1

        return steps

    def run_training(self, episodes=50, max_steps=500):
        episode_rewards = []
        if hasattr(self.env, "reset"): self.env.reset()

        for _ in range(episodes):
            self.run_episode(max_steps=max_steps, training_mode=True)

            total = 0
            if hasattr(self.env, "cumulative_reward"):
                total = sum(self.env.cumulative_reward.get(a, 0) for a in self.agents)
            episode_rewards.append(total)

            if hasattr(self.env, "reset"): self.env.reset()

            for agent in self.agents:
                if hasattr(agent, "reset_state"):
                    agent.reset_state()
                else:
                    agent.lastObs = None
                    agent.newObs = None
                    agent.lastAction = None

        return episode_rewards

    @staticmethod
    def create(filename):
        print(f"-> A carregar simulação de: {filename}")
        if not os.path.exists(filename): return None

        with open(filename, 'r') as f:
            data = json.load(f)

        env_data = data['environment']
        from environments.Lighthouse import Lighthouse
        from environments.Foraging import Foraging
        from elements.Agent import Agent

        if 'grid_map' in env_data:
            grid = env_data['grid_map']
            width = len(grid[0])
            height = len(grid)
        else:
            width = env_data.get('width', 10)
            height = env_data.get('height', 10)
            grid = [[0 for _ in range(width)] for _ in range(height)]

        params = env_data.get('params', {})

        if env_data['type'] == "Lighthouse":
            if 'grid_map' not in env_data: grid[height - 1][width - 1] = 10
            environment = Lighthouse(grid, **params)
        elif env_data['type'] == "Foraging":
            nest = tuple(env_data.get('nest_pos', [0, 0]))
            environment = Foraging(grid, nest_pos=nest, **params)
        else:
            return None

        agents = []
        for agent_conf in data.get('elements', []):
            agent = Agent.cria(agent_conf)
            if agent:
                environment.add_agent(agent, tuple(agent_conf['start_pos']))
                agents.append(agent)

        engine = SimulationEngine(environment, agents)
        engine.config_steps = data.get('simulation', {}).get('steps', 100)
        engine.config_delay = data.get('simulation', {}).get('delay', 0.1)
        return engine