import sys
import time
import random
import argparse
import numpy as np
import copy
import os
import json

# ==============================================================================
# CONFIGURAÇÃO DE CAMINHOS
# ==============================================================================
# Ajusta o caminho para encontrar os módulos na pasta raiz
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elements.LearningAgent import LearningAgent
from elements.SimpleAgent import SimpleAgent
from elements.LearningPolicy import LearningPolicy
from elements.Action import Action, ActionType
from environments.Lighthouse import Lighthouse
from environments.Foraging import Foraging
from visualizers.LighthouseVisualizer import LighthouseVisualizer
from visualizers.ForagingVisualizer import ForagingVisualizer
from MetricsTracker import MetricsTracker
from elements.SimulationEngine import SimulationEngine


def load_config(filename):
    """Carrega o JSON, procurando em várias pastas."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(base_dir)

    paths = [
        os.path.join(base_dir, 'configs', filename),
        os.path.join(parent_dir, 'configs', filename),
        os.path.join(base_dir, 'json', filename),
        os.path.join(parent_dir, 'json', filename),
        filename
    ]

    for p in paths:
        if os.path.exists(p):
            print(f">>> A CARREGAR CONFIG: {p}")
            with open(p, 'r') as f:
                return json.load(f)

    print(f"❌ ERRO: Config '{filename}' não encontrada.")
    sys.exit(1)


# ==============================================================================
# CENÁRIOS FORAGING (Recolha)
# ==============================================================================

def show_fg_learning():
    """Treina Q-Learning no Foraging usando SimulationEngine."""
    cfg = load_config('fg_learning.json')
    grid_base = cfg['environment'].pop('grid')
    nest = tuple(cfg['environment'].pop('nest_pos'))
    params = cfg['environment']

    nav_actions = [ActionType.UP, ActionType.DOWN, ActionType.LEFT, ActionType.RIGHT, ActionType.COLLECT, ActionType.DROP]
    policy = LearningPolicy(actions=nav_actions, **cfg['policy'])
    agent = LearningAgent("SmartFG", radius=2, mode="learning", policy=policy, config=cfg['agent_config'])

    tracker = MetricsTracker(scenario_type="foraging")

    print(f">>> A TREINAR {cfg['training_episodes']} episódios...")

    for i in range(cfg['training_episodes']):
        env = Foraging(copy.deepcopy(grid_base), nest, **params)
        total_resources_map = np.sum(env.resources)

        start_pos = nest if random.random() < 0.3 else (
            random.randint(0, env.width - 1),
            random.randint(0, env.height - 1)
        )
        env.add_agent(agent, start_pos)

        def train_callback(ag, reward, action):
            if reward > 5.0: tracker.log_deposit()
            tracker.log_step(reward)

        engine = SimulationEngine(env, [agent], visualizer=None)
        engine.run_episode(max_steps=cfg['max_steps'], training_mode=True, step_callback=train_callback)

        agent.policy.decayEpsilon()
        if (i + 1) % 500 == 0:
            print(f"   Ep {i + 1}: Epsilon {agent.policy.epsilon:.4f}")

        tracker.end_episode(i, total_resources_available=total_resources_map)

    tracker.save_metrics('fg_learning_metrics')

    # --- FASE 2: MELHOR SEED (Visualização) ---
    print("\n>>> A selecionar melhor seed (TEST MODE)...")
    agent.mode = "test"
    agent.policy.epsilon = 0.3
    best_seed, best_score = None, -float('inf')

    for seed in range(cfg['best_of_seeds']):
        random.seed(seed)
        np.random.seed(seed)
        env = Foraging(copy.deepcopy(grid_base), nest, **params)
        env.add_agent(agent, nest)
        engine = SimulationEngine(env, [agent], visualizer=None)
        engine.run_episode(max_steps=600, training_mode=False)
        score = env.cumulative_reward.get(agent, 0)
        if score > best_score:
            best_score = score
            best_seed = seed

    print(f">>> 🏆 VENCEDOR: Seed {best_seed} com Score {best_score:.1f}")

    random.seed(best_seed)
    np.random.seed(best_seed)
    env = Foraging(copy.deepcopy(grid_base), nest, step_penalty=0.0)
    env.add_agent(agent, nest)

    viz = ForagingVisualizer(env, cell_size=50)
    viz.setup()
    viz.window.title(f"Foraging Learning (Best Seed: {best_seed})")

    engine = SimulationEngine(env, [agent], visualizer=viz)
    engine.run_episode(max_steps=cfg['test_steps'], training_mode=False, delay=0.1)
    viz.close()


def show_fg_simple():
    """SimpleAgent no Foraging."""
    cfg = load_config('fg_simple.json')
    grid_base = cfg['environment'].pop('grid')
    nest = tuple(cfg['environment'].pop('nest_pos'))
    params = cfg['environment']

    agent = SimpleAgent("SimpleFG", radius=2)
    tracker = MetricsTracker(scenario_type="foraging")
    n_episodes = cfg.get('training_episodes', 1000)

    print(f">>> A TESTAR SimpleAgent ({n_episodes} episódios)...")

    for i in range(n_episodes):
        env = Foraging(copy.deepcopy(grid_base), nest, **params)
        total_resources = np.sum(env.resources)
        env.add_agent(agent, nest)

        def fg_simple_callback(ag, reward, action):
            if reward > 5.0: tracker.log_deposit()
            tracker.log_step(reward)

        engine = SimulationEngine(env, [agent], visualizer=None)
        engine.run_episode(max_steps=cfg.get('max_steps', 200), training_mode=False, step_callback=fg_simple_callback)
        tracker.end_episode(i, total_resources_available=total_resources)

    tracker.save_metrics('fg_simple_metrics')

    print("\n>>> DEMO VISUAL...")
    env = Foraging(copy.deepcopy(grid_base), nest, step_penalty=0.0)
    env.add_agent(agent, nest)
    viz = ForagingVisualizer(env, cell_size=50)
    viz.setup()
    engine = SimulationEngine(env, [agent], visualizer=viz)
    engine.run_episode(max_steps=200, delay=0.1)
    viz.close()


def show_fg_genetic():
    """Algoritmo Genético no Foraging."""
    cfg = load_config('fg_genetic.json')
    grid = cfg['environment'].pop('grid')
    nest_pos = tuple(cfg['environment'].pop('nest_pos'))
    params = cfg['environment']

    gen_params = cfg['genetic']
    POP_SIZE = gen_params['population_size']
    GENERATIONS = gen_params['generations']
    ELITISM = gen_params['elitism']
    GENOME_LENGTH = gen_params['genome_length']
    MUTATION_RATE = gen_params['mutation_rate']

    # CRÍTICO: use_reflexes=True para Foraging
    agent_config = cfg.get('agent_config', {'use_reflexes': True})

    nav_actions = [ActionType.UP, ActionType.DOWN, ActionType.LEFT, ActionType.RIGHT, ActionType.COLLECT, ActionType.DROP]

    # Criar População
    population = []
    for i in range(POP_SIZE):
        pol = LearningPolicy(actions=nav_actions, genome_length=GENOME_LENGTH, mutation_rate=MUTATION_RATE)
        # Modo 'genetic' instrui o agente a seguir o genoma
        agent = LearningAgent(f"Gen_{i}", radius=2, mode="genetic", policy=pol, config=agent_config)
        population.append(agent)

    # Tracker para guardar o fitness da melhor geração
    metrics_saver = MetricsTracker(scenario_type="foraging")
    best_fitness_history = []

    print(f">>> A EVOLUIR FORAGING ({GENERATIONS} gerações)...")

    for gen in range(GENERATIONS):
        # Avaliar cada agente
        for agent in population:
            env = Foraging(copy.deepcopy(grid), nest_pos, **params)
            env.add_agent(agent, nest_pos)

            # Reset genoma (ponteiro de ações a 0)
            agent.reset_genotype_execution()

            # Executa com SimulationEngine
            engine = SimulationEngine(env, [agent], visualizer=None)
            engine.run_episode(max_steps=GENOME_LENGTH, training_mode=False)

            # Fitness = Reward Acumulado
            score = env.cumulative_reward.get(agent, -999)
            agent.policy.setFitness(score)

        # Ordenar e Evoluir
        population.sort(key=lambda a: a.policy.fitness, reverse=True)
        best = population[0]
        best_fitness_history.append(best.policy.fitness)

        if (gen + 1) % 10 == 0:
            print(f"   Gen {gen + 1}/{GENERATIONS} | Melhor Fitness: {best.policy.fitness:.1f}")

        new_pop = population[:ELITISM]
        while len(new_pop) < POP_SIZE:
            parents = random.sample(population[:POP_SIZE // 2], 2)
            child_pol = LearningPolicy.crossover(parents[0].policy, parents[1].policy)
            child_pol.mutate()
            new_pop.append(LearningAgent(f"Gen_{gen}", 2, "genetic", policy=child_pol, config=agent_config))
        population = new_pop

    # Guardar métricas (compatível com graphs)
    metrics_saver.history['total_rewards'] = best_fitness_history
    metrics_saver.save_metrics("fg_genetic_metrics")

    # Visualizar Campeão
    print("\n>>> VISUALIZAR CAMPEÃO GENÉTICO...")
    champion = population[0]
    env = Foraging(copy.deepcopy(grid), nest_pos, step_penalty=0.0)
    champion.reset_genotype_execution()
    env.add_agent(champion, nest_pos)

    viz = ForagingVisualizer(env, cell_size=50)
    viz.setup()
    viz.window.title(f"Genetic Champion (Fit: {champion.policy.fitness:.1f})")

    engine = SimulationEngine(env, [champion], visualizer=viz)
    engine.run_episode(max_steps=GENOME_LENGTH + 50, training_mode=False, delay=0.1)
    viz.close()


# ==============================================================================
# CENÁRIOS LIGHTHOUSE (Labirinto)
# ==============================================================================

def show_lh_simple():
    """SimpleAgent no Lighthouse."""
    cfg = load_config('lh_simple.json')
    grid = cfg['environment'].pop('grid')
    params = cfg['environment']
    agent = SimpleAgent("SimpleLH", radius=1)
    tracker = MetricsTracker(scenario_type="lighthouse")

    print(f">>> A RECOLHER ESTATÍSTICAS ({cfg['training_episodes']} episódios)...")

    for i in range(cfg['training_episodes']):
        env = Lighthouse(copy.deepcopy(grid), **params)
        env.add_agent(agent, (0, 0))

        if hasattr(agent, 'policy') and agent.policy:
            agent.policy.epsilon = 1.0

        def lh_stats_callback(ag, reward, action):
            is_collision = abs(reward - params['wall_penalty']) < 0.01
            tracker.log_step(reward, is_invalid_action=is_collision)

        engine = SimulationEngine(env, [agent], visualizer=None)
        engine.run_episode(max_steps=cfg['max_steps'], training_mode=False, step_callback=lh_stats_callback)
        pos = env.agent_positions[agent]
        chegou = (env.world[pos[1]][pos[0]] == 50)
        tracker.end_episode(i, reached_goal=chegou)

    tracker.save_metrics('lh_simple_metrics')

    print("\n>>> VISUALIZAÇÃO SIMPLE AGENT...")
    env = Lighthouse(copy.deepcopy(grid), **params)
    env.add_agent(agent, (0, 0))
    viz = LighthouseVisualizer(env, cell_size=50)
    viz.setup()
    engine = SimulationEngine(env, [agent], visualizer=viz)
    engine.run_episode(max_steps=cfg['max_steps'], delay=0.1)
    viz.close()


def show_lh_learning():
    """Q-Learning no Lighthouse."""
    cfg = load_config('lh_learning.json')
    grid = cfg['environment'].pop('grid')
    params = cfg['environment']

    # 1. Definir caminho para salvar o modelo
    model_path = os.path.join(os.path.dirname(__file__), "models", "q_table_lh.pkl")

    nav_actions = [ActionType.UP, ActionType.DOWN, ActionType.LEFT, ActionType.RIGHT]
    policy = LearningPolicy(actions=nav_actions, **cfg['policy'])
    agent = LearningAgent("SmartLH", radius=2, mode="learning", policy=policy, config=cfg['agent_config'])

    tracker = MetricsTracker(scenario_type="lighthouse")
    best_steps = float('inf')
    best_actions_replay = []
    best_episode_num = -1

    print(f">>> A TREINAR ({cfg['training_episodes']} episódios)...")

    # --- CICLO DE TREINO ---
    for i in range(cfg['training_episodes']):
        env = Lighthouse(copy.deepcopy(grid), **params)

        # Iniciar longe do objetivo para forçar navegação
        # (O reset do Lighthouse já faz isso, mas garantimos aqui)
        env.add_agent(agent, (0, 0))
        current_episode_actions = []

        def train_callback(ag, reward, action):
            is_collision = abs(reward - params['wall_penalty']) < 0.01
            tracker.log_step(reward, is_invalid_action=is_collision)
            if action: current_episode_actions.append(action)

        engine = SimulationEngine(env, [agent], visualizer=None)
        steps_taken = engine.run_episode(max_steps=cfg['max_steps'], training_mode=True, step_callback=train_callback)

        agent.policy.decayEpsilon()

        pos = env.agent_positions[agent]
        chegou = (env.world[pos[1]][pos[0]] == 50)
        if chegou and steps_taken < best_steps:
            best_steps = steps_taken
            best_episode_num = i
            best_actions_replay = list(current_episode_actions)
            print(f"   [Recorde] Ep {i}: {steps_taken} passos.")

        tracker.end_episode(i, reached_goal=chegou)

        if (i+1) % 500 == 0:
            print(f"   Ep {i+1}: Epsilon {agent.policy.epsilon:.4f}")

    tracker.save_metrics('lighthouse_robust_metrics')

    print(f"\n>>> 🏆 REPLAY DO EPISÓDIO {best_episode_num} ({best_steps} passos)")
    if best_actions_replay:
        env = Lighthouse(copy.deepcopy(grid), **params)
        env.add_agent(agent, (0, 0))
        viz = LighthouseVisualizer(env, cell_size=50)
        viz.setup()
        try:
            for action in best_actions_replay:
                env.apply_action(agent, action)
                env.update()
                viz.render()
                time.sleep(0.1)
        except KeyboardInterrupt: pass
        finally: viz.close()


def show_lh_genetic():
    """Algoritmo Genético no Lighthouse."""
    cfg = load_config('lh_genetic.json')
    grid = cfg['environment'].pop('grid')
    params = cfg['environment']

    gen_params = cfg['genetic']
    POP_SIZE = gen_params['population_size']
    GENERATIONS = gen_params['generations']
    ELITISM = gen_params['elitism']
    GENOME_LENGTH = gen_params['genome_length']
    MUTATION_RATE = gen_params['mutation_rate']

    agent_config = cfg.get('agent_config', {'use_reflexes': False}) # Reflexos OFF no Lighthouse (opcional)
    nav_actions = [ActionType.UP, ActionType.DOWN, ActionType.LEFT, ActionType.RIGHT]

    population = []
    for i in range(POP_SIZE):
        pol = LearningPolicy(actions=nav_actions, genome_length=GENOME_LENGTH, mutation_rate=MUTATION_RATE)
        agent = LearningAgent(f"Gen_{i}", radius=2, mode="genetic", policy=pol, config=agent_config)
        population.append(agent)

    metrics_saver = MetricsTracker(scenario_type="lighthouse")
    best_fitness_history = []

    print(f">>> A EVOLUIR LIGHTHOUSE ({GENERATIONS} gerações)...")

    for gen in range(GENERATIONS):
        for agent in population:
            env = Lighthouse(copy.deepcopy(grid), **params)
            env.add_agent(agent, (0, 0))
            agent.reset_genotype_execution()

            # Executa com SimulationEngine
            engine = SimulationEngine(env, [agent], visualizer=None)
            engine.run_episode(max_steps=GENOME_LENGTH, training_mode=False)

            # Fitness: Reward - Distância ao Objetivo (para desempatar)
            dist = abs(env.agent_positions[agent][0] - 9) + abs(env.agent_positions[agent][1] - 9)
            score = env.cumulative_reward.get(agent, -999)
            if not env.is_terminal(): score -= (dist * 2.0)
            agent.policy.setFitness(score)

        population.sort(key=lambda a: a.policy.fitness, reverse=True)
        best = population[0]
        best_fitness_history.append(best.policy.fitness)

        if (gen + 1) % 10 == 0:
            print(f"   Gen {gen + 1}/{GENERATIONS} | Melhor Fitness: {best.policy.fitness:.1f}")

        new_pop = population[:ELITISM]
        while len(new_pop) < POP_SIZE:
            parents = random.sample(population[:POP_SIZE // 2], 2)
            child_pol = LearningPolicy.crossover(parents[0].policy, parents[1].policy)
            child_pol.mutate()
            new_pop.append(LearningAgent(f"Gen_{gen}", 2, "genetic", policy=child_pol, config=agent_config))
        population = new_pop

    metrics_saver.history['total_rewards'] = best_fitness_history
    metrics_saver.save_metrics("lh_genetic_metrics")

    print("\n>>> VISUALIZAR CAMPEÃO GENÉTICO...")
    champion = population[0]
    env = Lighthouse(copy.deepcopy(grid), **params)
    champion.reset_genotype_execution()
    env.add_agent(champion, (0, 0))

    viz = LighthouseVisualizer(env, cell_size=50)
    viz.setup()
    viz.window.title(f"Genetic Champion (Fit: {champion.policy.fitness:.1f})")

    engine = SimulationEngine(env, [champion], visualizer=viz)
    engine.run_episode(max_steps=GENOME_LENGTH + 10, training_mode=False, delay=0.1)
    viz.close()


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualizadores de Simulação")
    parser.add_argument("scenario", nargs="?", default="fg_learning",
                        choices=[
                            "lh_simple", "lh_learning", "lh_genetic",
                            "fg_simple", "fg_learning", "fg_genetic"
                        ],
                        help="Cenário a executar")

    args = parser.parse_args()

    if args.scenario == "lh_simple":
        show_lh_simple()
    elif args.scenario == "lh_learning":
        show_lh_learning()
    elif args.scenario == "lh_genetic":
        show_lh_genetic()
    elif args.scenario == "fg_simple":
        show_fg_simple()
    elif args.scenario == "fg_learning":
        show_fg_learning()
    elif args.scenario == "fg_genetic":
        show_fg_genetic()
