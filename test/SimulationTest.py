import sys
import random
import numpy as np
import os
import copy
import json

# ==============================================================================
# CONFIGURAÇÃO DE CAMINHOS
# ==============================================================================
# Ajusta o caminho para a pasta raiz se necessário
sys.path.append(os.getcwd())

from elements.LearningAgent import LearningAgent
from elements.SimpleAgent import SimpleAgent
from elements.Action import ActionType
from elements.LearningPolicy import LearningPolicy
from environments.Lighthouse import Lighthouse
from environments.Foraging import Foraging
from MetricsTracker import MetricsTracker  # Certifica-te que o ficheiro está na mesma pasta ou no path


class SimulationTest:
    """
    Suite de Simulação (Batch Runner).
    Gera métricas completas para Simple, Q-Learning e Genetic.
    """

    def __init__(self, output_dir='json'):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        # MAPA LIGHTHOUSE (Difícil)
        self.lighthouse_grid = [
            [0, 0, -1, 0, 0, 0, 0, 0, 0, 0],
            [0, -1, 0, 0, 0, 0, 0, -1, 0, 0],
            [0, 0, 0, 0, -1, 0, 0, 0, 0, 0],
            [-1, 0, 0, 0, 0, 0, -1, 0, 0, 0],
            [0, 0, -1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, -1, 0, 0, 0, 0],
            [0, -1, 0, 0, 0, 0, 0, 0, -1, 0],
            [0, 0, 0, -1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, -1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 50]
        ]

    def _get_foraging_map(self):
        # MAPA FORAGING (Padrão)
        grid = [
            [0, 1, -1, 0, 0, 0, 0, 1, 0, 1],
            [0, 0, -1, 1, 0, 0, 0, 0, 0, 0],
            [1, 0, -1, 0, 0, 1, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 1, 0, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 1, 0, 0, 0, 1]
        ]
        return grid, (5, 4)  # Grid, NestPos

    # ==============================================================================
    # 1. BASELINES (SimpleAgent)
    # ==============================================================================
    def run_baseline_lighthouse(self):
        print("\n>>> [1/6] Running Baseline: SimpleAgent @ Lighthouse")
        # Define o tipo de cenário corretamente
        metrics = MetricsTracker(scenario_type="lighthouse")

        params = {'wall_penalty': -100.0, 'step_penalty': -1.0, 'goal_reward': 500.0}
        agent = SimpleAgent("SimpleLH", radius=2)

        for i in range(100):
            env = Lighthouse(copy.deepcopy(self.lighthouse_grid), **params)
            env.add_agent(agent, (0, 0))

            steps = 0
            while steps < 200 and not env.is_terminal():
                obs = env.observation_for(agent)
                agent.observe(obs)
                act = agent.act()
                env.apply_action(agent, act)
                env.update()

                reward = env.compute_reward(agent)

                # Deteta colisão
                is_collision = reward <= params['wall_penalty']
                metrics.log_step(reward, is_invalid_action=is_collision)
                steps += 1

            pos = env.agent_positions[agent]
            chegou = (env.world[pos[1]][pos[0]] == 50)
            metrics.end_episode(i, reached_goal=chegou)

        metrics.save_metrics('simple_lighthouse_metrics')

    def run_baseline_foraging(self):
        print("\n>>> [2/6] Running Baseline: SimpleAgent @ Foraging")
        metrics = MetricsTracker(scenario_type="foraging")
        agent = SimpleAgent("SimpleForager", radius=2)

        for i in range(100):
            grid, nest = self._get_foraging_map()
            env = Foraging(grid, nest, step_penalty=-1.0, collect_reward=50.0, drop_reward=100.0)
            env.add_agent(agent, nest)
            total_resources_map = np.sum(env.resources)

            steps = 0
            while steps < 200:
                obs = env.observation_for(agent)
                agent.observe(obs)
                act = agent.act()
                env.apply_action(agent, act)
                env.update()

                reward = env.compute_reward(agent)
                metrics.log_step(reward)
                if reward > 5.0:
                    metrics.log_deposit()

                if np.sum(env.resources[env.resources > 0]) == 0: break
                steps += 1

            metrics.end_episode(i, total_resources_available=total_resources_map)

        metrics.save_metrics('simple_foraging_metrics')

    # ==============================================================================
    # 2. Q-LEARNING
    # ==============================================================================
    def run_lighthouse_learning(self):
        print(f"\n>>> [3/6] Running Lighthouse: Q-Learning")
        metrics = MetricsTracker(scenario_type="lighthouse")

        nav_actions = [ActionType.UP, ActionType.DOWN, ActionType.LEFT, ActionType.RIGHT]
        policy = LearningPolicy(actions=nav_actions, alpha=0.1, gamma=0.99, epsilon=1.0, decay=0.9995)
        # Reflexos desligados para testar aprendizagem pura
        lh_config = {'use_reflexes': False, 'stuck_threshold': 5}
        learner = LearningAgent("Learner", radius=2, mode="learning", policy=policy, config=lh_config)
        params = {'wall_penalty': -100.0, 'step_penalty': -1.0, 'goal_reward': 500.0}

        TOTAL_EPISODES = 3000

        for i in range(TOTAL_EPISODES):
            env = Lighthouse(copy.deepcopy(self.lighthouse_grid), **params)
            while True:
                start_pos = (random.randint(0, 9), random.randint(0, 9))
                if env.world[start_pos[1]][start_pos[0]] == 0: break
            env.add_agent(learner, start_pos)

            learner.history = []
            learner.countColiision = 0

            steps = 0
            while steps < 200 and not env.is_terminal():
                obs = env.observation_for(learner)
                learner.observe(obs)
                act = learner.act()
                env.apply_action(learner, act)
                env.update()

                reward = env.compute_reward(learner)
                learner.evaluate(reward, terminal=env.is_terminal())

                is_collision = reward <= params['wall_penalty']
                metrics.log_step(reward, is_invalid_action=is_collision)
                steps += 1

            learner.policy.decayEpsilon()

            pos = env.agent_positions[learner]
            chegou = (env.world[pos[1]][pos[0]] == 50)
            metrics.end_episode(i, reached_goal=chegou)

            if (i + 1) % 500 == 0:
                print(f"   Ep {i + 1}/{TOTAL_EPISODES} | Epsilon: {learner.policy.epsilon:.3f}")

        metrics.save_metrics("lighthouse_robust_metrics")

    def run_foraging_learning(self):
        print("\n>>> [4/6] Running Foraging: Q-Learning")
        metrics = MetricsTracker(scenario_type="foraging")

        nav_actions = [ActionType.UP, ActionType.DOWN, ActionType.LEFT, ActionType.RIGHT]
        policy = LearningPolicy(actions=nav_actions, alpha=0.1, gamma=0.99, epsilon=1.0, decay=0.999)
        # Reflexos ligados para Foraging
        fg_config = {'use_reflexes': True, 'use_nest_memory': True, 'nest_value': 9.0}
        agent = LearningAgent("SmartForager", radius=2, mode="learning", policy=policy, config=fg_config)

        TOTAL_EPISODES = 3000

        for i in range(TOTAL_EPISODES):
            grid, nest = self._get_foraging_map()
            env = Foraging(grid, nest, step_penalty=-1.0, collect_reward=50.0, drop_reward=100.0)
            total_resources_map = np.sum(env.resources)

            if random.random() < 0.3:
                start_pos = nest
            else:
                while True:
                    rx, ry = random.randint(0, 9), random.randint(0, 7)
                    if env.resources[ry][rx] >= 0:
                        start_pos = (rx, ry); break

            env.add_agent(agent, start_pos)
            agent.history = []

            steps = 0
            while steps < 200 and np.sum(env.resources[env.resources > 0]) > 0:
                obs = env.observation_for(agent)
                agent.observe(obs)
                act = agent.act()
                env.apply_action(agent, act)
                env.update()

                reward = env.compute_reward(agent)
                if act.type in nav_actions:
                    agent.evaluate(reward)

                metrics.log_step(reward)
                if reward > 5.0: metrics.log_deposit()
                steps += 1

            agent.policy.decayEpsilon()
            metrics.end_episode(i, total_resources_available=total_resources_map)

            if (i + 1) % 500 == 0:
                mean_rew = np.mean(metrics.history['total_rewards'][-10:])
                print(f"   Ep {i + 1}/{TOTAL_EPISODES} | Reward Médio Recente: {mean_rew:.1f}")

        metrics.save_metrics('smart_forager_results')

    # ==============================================================================
    # 3. GENETIC ALGORITHMS (Estrutura Atualizada para MetricsTracker)
    # ==============================================================================
    def run_lighthouse_genetic(self):
        print(f"\n>>> [5/6] Running Lighthouse: Genetic Algorithm")

        # INICIALIZA O TRACKER
        metrics = MetricsTracker(scenario_type="lighthouse")

        POP_SIZE = 50
        GENERATIONS = 50
        ELITISM = 2
        GENOME_LENGTH = 50
        MUTATION_RATE = 0.05

        nav_actions = [ActionType.UP, ActionType.DOWN, ActionType.LEFT, ActionType.RIGHT]
        # Reflexos True ajuda o genético a não ser "burro"
        agent_config = {'use_reflexes': True}

        population = []
        for i in range(POP_SIZE):
            pol = LearningPolicy(actions=nav_actions, genome_length=GENOME_LENGTH, mutation_rate=MUTATION_RATE)
            agent = LearningAgent(f"Gen_{i}", radius=2, mode="genetic", policy=pol, config=agent_config)
            population.append(agent)

        for gen in range(GENERATIONS):
            # Para guardar estatísticas do Melhor Agente desta geração
            best_agent_stats = {
                'fitness': -float('inf'),
                'steps': 0,
                'invalid_actions': 0,
                'reached_goal': False
            }

            for agent in population:
                env = Lighthouse(copy.deepcopy(self.lighthouse_grid), wall_penalty=-100.0, step_penalty=-1.0)
                env.add_agent(agent, (0,0))
                agent.reset_genotype_execution()

                # Contadores locais do agente
                agent_steps = 0
                agent_collisions = 0

                while agent_steps < GENOME_LENGTH and not env.is_terminal():
                    obs = env.observation_for(agent)
                    agent.observe(obs)
                    act = agent.act()
                    env.apply_action(agent, act)
                    env.update()

                    # Calcula reward só para verificar colisões
                    reward = env.compute_reward(agent)
                    if reward <= -100.0: # Colisão
                        agent_collisions += 1

                    agent_steps += 1

                # Cálculo do Fitness
                dist = abs(env.agent_positions[agent][0] - 9) + abs(env.agent_positions[agent][1] - 9)
                score = env.cumulative_reward.get(agent, -999)
                if not env.is_terminal():
                    score -= (dist * 2.0) # Penalidade por distância se não chegou

                agent.policy.setFitness(score)

                # Verifica se é o melhor até agora para guardar nas métricas
                if score > best_agent_stats['fitness']:
                    best_agent_stats['fitness'] = score
                    best_agent_stats['steps'] = agent_steps
                    best_agent_stats['invalid_actions'] = agent_collisions
                    best_agent_stats['reached_goal'] = env.is_terminal()

            # --- REGISTO NO METRICS TRACKER ---
            # Injetamos os dados do CAMPEÃO desta geração como se fosse um episódio
            metrics.ep_reward = best_agent_stats['fitness']
            metrics.ep_steps = best_agent_stats['steps']
            metrics.ep_invalid_actions = best_agent_stats['invalid_actions']
            metrics.end_episode(gen, reached_goal=best_agent_stats['reached_goal'])

            # Ordenar e Reprodução
            population.sort(key=lambda a: a.policy.fitness, reverse=True)
            if (gen+1) % 10 == 0:
                print(f"   Gen {gen+1}/{GENERATIONS} | Best Fitness: {population[0].policy.fitness:.2f}")

            new_pop = population[:ELITISM]
            while len(new_pop) < POP_SIZE:
                parents = random.sample(population[:POP_SIZE//2], 2)
                child_pol = LearningPolicy.crossover(parents[0].policy, parents[1].policy)
                child_pol.mutate()
                new_pop.append(LearningAgent(f"Gen_{gen}", 2, "genetic", policy=child_pol, config=agent_config))
            population = new_pop

        # Salva o JSON completo (com steps, rewards e collisions)
        metrics.save_metrics("lh_genetic")


    def run_foraging_genetic(self):
        print(f"\n>>> [6/6] Running Foraging: Genetic Algorithm")

        metrics = MetricsTracker(scenario_type="foraging")

        POP_SIZE = 50
        GENERATIONS = 50
        ELITISM = 2
        GENOME_LENGTH = 100
        MUTATION_RATE = 0.08

        # Reflexos True é CRUCIAL no Foraging
        agent_config = {'use_reflexes': True}
        nav_actions = [ActionType.UP, ActionType.DOWN, ActionType.LEFT, ActionType.RIGHT, ActionType.COLLECT, ActionType.DROP]

        population = []
        for i in range(POP_SIZE):
            pol = LearningPolicy(actions=nav_actions, genome_length=GENOME_LENGTH, mutation_rate=MUTATION_RATE)
            agent = LearningAgent(f"Gen_{i}", radius=2, mode="genetic", policy=pol, config=agent_config)
            population.append(agent)

        for gen in range(GENERATIONS):

            best_agent_stats = {
                'fitness': -float('inf'),
                'steps': 0,
                'resources': 0
            }

            for agent in population:
                grid, nest = self._get_foraging_map()
                env = Foraging(grid, nest, step_penalty=-1.0)
                env.add_agent(agent, nest)
                agent.reset_genotype_execution()

                agent_steps = 0
                # O environment do foraging não dá o count direto de recursos facilmente sem logar,
                # então vamos deduzir pelo reward acumulado ou usar uma heurística

                # Vamos contar recursos olhando para o mapa no fim? Não, o agente pode ter largado.
                # Solução: Acompanhar reward. Se reward > 5 num passo, foi depósito.
                resources_collected = 0

                while agent_steps < GENOME_LENGTH:
                    obs = env.observation_for(agent)
                    agent.observe(obs)
                    act = agent.act()
                    env.apply_action(agent, act)
                    env.update()

                    r = env.compute_reward(agent)
                    if r > 5.0: # Assumindo drop_reward > 5
                        resources_collected += 1

                    if np.sum(env.resources[env.resources > 0]) == 0 and not getattr(agent.newObs, 'carrying', False):
                        break
                    agent_steps += 1

                score = env.cumulative_reward.get(agent, -999)
                agent.policy.setFitness(score)

                if score > best_agent_stats['fitness']:
                    best_agent_stats['fitness'] = score
                    best_agent_stats['steps'] = agent_steps
                    best_agent_stats['resources'] = resources_collected

            # --- REGISTO NO METRICS TRACKER ---
            metrics.ep_reward = best_agent_stats['fitness']
            metrics.ep_steps = best_agent_stats['steps']
            metrics.ep_resources = best_agent_stats['resources']
            # O metrics tracker calcula o "cycle time" internamente, aqui podemos ignorar ou falsificar
            metrics.end_episode(gen)

            # Evolução
            population.sort(key=lambda a: a.policy.fitness, reverse=True)
            if (gen+1) % 10 == 0:
                print(f"   Gen {gen+1}/{GENERATIONS} | Best Fitness: {population[0].policy.fitness:.2f}")

            new_pop = population[:ELITISM]
            while len(new_pop) < POP_SIZE:
                parents = random.sample(population[:POP_SIZE//2], 2)
                child_pol = LearningPolicy.crossover(parents[0].policy, parents[1].policy)
                child_pol.mutate()
                new_pop.append(LearningAgent(f"Gen_{gen}", 2, "genetic", policy=child_pol, config=agent_config))
            population = new_pop

        metrics.save_metrics("fg_genetic")

    def run_all(self):
        print("=" * 60)
        print("INICIANDO BATCH DE TREINO E TESTES")
        print("=" * 60)

        # Corre sequencialmente
        self.run_baseline_lighthouse()
        self.run_baseline_foraging()
        self.run_lighthouse_learning()
        self.run_foraging_learning()
        self.run_lighthouse_genetic()
        self.run_foraging_genetic()

        print("\n" + "=" * 60)
        print("FIM. Ficheiros JSON gerados na pasta 'json/'.")
        print("Agora corre o GraphGenerator.py para veres os resultados.")
        print("=" * 60)


if __name__ == "__main__":
    test = SimulationTest()
    test.run_all()