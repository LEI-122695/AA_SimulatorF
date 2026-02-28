import argparse
import sys
import os
import time
import numpy as np
import copy

# Configura caminhos para importar seus módulos
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elements.LearningAgent import LearningAgent


from environments.Foraging import Foraging
from visualizers.ForagingVisualizer import ForagingVisualizer


from elements.LearningPolicy import LearningPolicy
from elements.Action import ActionType
from environments.Lighthouse import Lighthouse
from visualizers.LighthouseVisualizer import LighthouseVisualizer
from elements.SimulationEngine import SimulationEngine


def test_new_scenario():
    print(">>> 🧪 INICIANDO TESTE DE GENERALIZAÇÃO (CENÁRIO FÁCIL)")

    # 1. DEFINIR UM NOVO MAPA MAIS FÁCIL
    # 0 = Vazio, -1 = Parede, 1 = Recurso
    # Ninho estará em (0,0) - Canto Superior Esquerdo
    new_grid = [
        [0, 0, 0, 0, 0, 1, 1, 0, 0, 0],  # Ninho (0,0) livre, recursos perto
        [0, 0, 0, 0, 0, 1, 1, 0, 0, 0],  # Mais recursos fáceis
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Espaço livre
        [0, 0, 0, -1, -1, 0, 0, 0, 0, 0],  # Pequena parede isolada
        [0, 0, 0, -1, -1, 0, 0, 0, 0, 0],  # Obstáculo fácil de contornar
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Espaço livre
        [1, 1, 0, 0, 0, 0, 0, 0, 1, 1],  # Recursos nos cantos
        [1, 1, 0, 0, 0, 0, 0, 0, 1, 1]  # Recursos nos cantos
    ]
    new_nest_pos = (0, 0)

    # 2. CONFIGURAR O AGENTE
    nav_actions = [ActionType.UP, ActionType.DOWN, ActionType.LEFT, ActionType.RIGHT, ActionType.COLLECT,
                   ActionType.DROP]

    # Criamos uma política vazia
    policy = LearningPolicy(actions=nav_actions)

    # CARREGAMOS O CÉREBRO SALVO
    # Certifique-se que o arquivo existe! (Rode o test_visualizers.py fg_learning antes)
    model_path = os.path.join(os.path.dirname(__file__), "models", "q_table_fg.pkl")

    if not os.path.exists(model_path):
        print(f"❌ ARQUIVO NÃO ENCONTRADO: {model_path}")
        print(">>> Por favor, execute primeiro: python test_visualizers.py fg_learning")
        return

    try:
        policy.load_model(model_path)
    except Exception as e:
        print(f"❌ Erro ao carregar modelo: {e}")
        return

    # Configuração de Teste
    config = {
        'use_reflexes': True,
        'use_nest_memory': True  # Força ele a procurar visualmente
    }

    agent = LearningAgent("SmartGenius", radius=2, mode="test", policy=policy, config=config)

    # Epsilon baixo (mas não zero absoluto, caso ele fique preso num loop infinito)
    # Se ele estiver muito bem treinado, 0.0 funciona. Se travar, tente 0.05.
    agent.policy.epsilon = 0.05

    # 3. CONFIGURAR AMBIENTE E VISUALIZADOR
    env = Foraging(new_grid, nest_pos=new_nest_pos, step_penalty=0.0)

    # Iniciar o agente no meio do mapa (longe de paredes)
    start_pos = (0, 0)
    env.add_agent(agent, start_pos)

    viz = ForagingVisualizer(env, cell_size=50)
    viz.setup()
    viz.window.title("Cenário Fácil: Generalização")

    print(f">>> Agente iniciando em {start_pos}, Ninho em {new_nest_pos}")

    # 4. RODAR
    engine = SimulationEngine(env, [agent], visualizer=viz)

    # Delay confortável para assistir
    engine.run_episode(max_steps=1000, training_mode=False, delay=0.15)

    viz.close()
    print(">>> Teste finalizado.")


def test_lighthouse_generalization():
    print(">>> 🧪 TESTE DE GENERALIZAÇÃO: LIGHTHOUSE")

    # 1. NOVO MAPA (Totalmente diferente do treino)
    # 0 = Vazio, -1 = Parede, 50 = Farol (Objetivo)
    # Vamos colocar o Farol no canto INFERIOR ESQUERDO (antes era no canto direito)
    # E criar uma barreira no meio.
    new_grid = [
      [0, 0, -1, 0, 0, 0, 0, 0, 0, 0],
      [0, -1, 0, 0, 0, 0, 0, -1, 0, 0],
      [0, 0, 0, 0, -1, 0, 0, 0, 0, 0],
      [-1, 0, 0, 0, 0, 0, -1, 0, 0, 0],
      [0, 0, -1, 0, 0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, -1, 0, 0, 0, 0],
      [0, -1, 0, 0, 0, 0, 0, 0, -1, 0],
      [0, 0, 0, -1, 0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0, 0, -1, 0, 0],
      [0, 0, 0, 0, 0, 0, 0, 0, 0, 50]# FAROL AQUI (9,0) -> (x=0, y=9)
    ]

    # 2. CARREGAR AGENTE
    model_path = os.path.join(os.path.dirname(__file__), "models", "q_table_lh.pkl")

    nav_actions = [ActionType.UP, ActionType.DOWN, ActionType.LEFT, ActionType.RIGHT]
    policy = LearningPolicy(actions=nav_actions)

    if not os.path.exists(model_path):
        print(f"❌ Modelo não encontrado: {model_path}")
        print("Rode primeiro: python test_visualizers.py lh_learning")
        return

    policy.load_model(model_path)

    # Configuração de Teste
    config = {
        'use_reflexes': False,  # Lighthouse puro geralmente não usa reflexos complexos, baseia-se no gradiente
        'stuck_threshold': 5
    }

    agent = LearningAgent("LightSeeker", radius=2, mode="test", policy=policy, config=config)
    agent.policy.epsilon = 0.0  # Confiança total no que aprendeu

    # 3. AMBIENTE
    # penalty severo para paredes para ele respeitar o que aprendeu
    env = Lighthouse(new_grid, wall_penalty=-10.0, step_penalty=-0.1)

    # Iniciar o agente no canto oposto ao farol (Top Right)
    start_pos = (9, 0)
    env.add_agent(agent, start_pos)

    viz = LighthouseVisualizer(env, cell_size=40)
    viz.setup()
    viz.window.title("Lighthouse: Novo Mapa")

    print(f">>> Farol em (0, 9). Agente começa em {start_pos}.")

    # 4. RODAR
    engine = SimulationEngine(env, [agent], visualizer=viz)
    engine.run_episode(max_steps=1000, training_mode=False, delay=0.1)

    viz.close()
    print(">>> Fim do teste.")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="testes dos treinos")
    parser.add_argument("mode", nargs="?", default="test_lh",
                        choices=["test_lh","test_fg"],
                        help="test mode")

    args = parser.parse_args()

    if args.mode == "test_lh":
        test_lighthouse_generalization()
    elif args.mode == "test_fg":
        test_new_scenario()
