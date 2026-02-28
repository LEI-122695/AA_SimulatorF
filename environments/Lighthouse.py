import numpy as np

from elements.Observation import Observation
from environments.Environment import Environment



class Lighthouse(Environment):
    """
    Ambiente do Farol.

    - self.world: mapa físico
        0    -> espaço livre
        -1   -> obstáculo simples
        -5   -> parede dura
        -10  -> proibição total
        >0   -> célula do farol (valor base da luz)

    - A partir da posição do farol, gera-se um GRADIENTE de luz:
        light[y, x] = max(0, lighthouse_value - dist_manhattan)

    - O agente observa:
        grid = light + penalizações_físicas + penalização_novidade
    """

    def __init__(self, grid, novelty_penalty=0.2, step_penalty=-0.05,
                 wall_penalty=-1.0, goal_reward=10.0,
                 movement_reward_multiplier=2.0):  # NOVO
        height = len(grid)
        width = len(grid[0])
        super().__init__(width, height)
        self.last_distance = {}
        self.last_move_valid = {}
        self.world = np.array(grid, dtype=float)
        self.light = np.zeros((height, width), dtype=float)
        self.novelty_penalty = novelty_penalty
        self.visits = np.zeros((height, width), dtype=float)
        self.agent_positions = {}
        self.step_reward = {}        # recompensa deste passo
        self.cumulative_reward = {}  # soma ao longo do episódio
        self.step_penalty = step_penalty
        self.wall_penalty = wall_penalty
        self.goal_reward = goal_reward
        self.movement_reward_multiplier = movement_reward_multiplier  # NOVO: Multiplicador de recompensa de movimento
        self.lighthouse_pos, self.lighthouse_value = self._find_lighthouse() #fica
        self._compute_light_gradient()
        self.grid = self._compute_total_grid()
        self.env_type = "lighthouse"

    def _find_lighthouse(self): #procura a celula com maior valor positivo e assume que esta é o farol
        max_val = 0
        pos = (None, None)

        h, w = self.world.shape
        for y in range(h):
            for x in range(w):
                if self.world[y, x] > max_val:
                    max_val = self.world[y, x]
                    pos = (x, y)
        return pos, max_val

        # Ficheiro: environments/Lighthouse.py

    def observation_for(self, agent):
        # 4. Adicione env_type="lighthouse"
        return Observation(self, agent, env_type="lighthouse")

    def _compute_light_gradient(self): #calucla o gradinete de luz
        lx, ly = self.lighthouse_pos
        h, w = self.world.shape

        for y in range(h):
            for x in range(w):
                dist = abs(x - lx) + abs(y - ly)
                self.light[y, x] = max(0.0, self.lighthouse_value - dist)

    def _compute_total_grid(self): #calcula o gradiente com os obstaculos e a novidade
        physical_penalties = np.where(self.world < 0, self.world, 0.0)
        novelty_penalties = -self.novelty_penalty * self.visits
        total = self.light + physical_penalties + novelty_penalties
        return total


    def add_agent(self, agent, pos): #adiciona um agenete numa posição
        self.agent_positions[agent] = np.array(pos, dtype=int)
        self.step_reward[agent] = 0.0
        self.cumulative_reward[agent] = 0.0
        # inicializa distância ao farol
        fx, fy = self.lighthouse_pos
        x, y = pos
        self.last_distance[agent] = abs(x - fx) + abs(y - fy)
        self.last_move_valid[agent] = True

    def apply_action(self, agent, act): #converte a ação em moviemnto
        dx, dy = act.to_vector()
        x, y = self.agent_positions[agent]
        nx, ny = x + dx, y + dy
        # assume movimento inválido
        self.last_move_valid[agent] = False
        # movimento fora do mapa
        if not (0 <= nx < self.width and 0 <= ny < self.height):
            return
        # parede / obstáculo (qualquer valor negativo na world)
        if self.world[ny, nx] < 0:
            return
        # movimento válido → atualiza posição
        self.agent_positions[agent] = np.array((nx, ny))
        self.last_move_valid[agent] = True

    def update(self): #invermenta visitas
        for agent, pos in self.agent_positions.items():
            x, y = pos
            self.visits[y, x] += 1.0
        self.grid = self._compute_total_grid() #recalucla a grid

    # Recompensa para RL
    def compute_reward(self, agent):
        x, y = self.agent_positions[agent]
        fx, fy = self.lighthouse_pos

        dist_new = abs(x - fx) + abs(y - fy)
        dist_old = self.last_distance.get(agent, dist_new)

        # 1. Penalização base por passo (gasta energia)
        reward = self.step_penalty

        # 2. Se bateu em parede / movimento inválido
        if not self.last_move_valid.get(agent, True):
            reward += self.wall_penalty
        else:
            # Recompensa por se aproximar do farol
            reward += self.movement_reward_multiplier * (dist_old - dist_new)

            # 3. [NOVO] PENALIDADE DE TÉDIO (NOVELTY)
            # Se já visitou esta célula muitas vezes, recebe penalidade.
            # self.visits[y, x] conta quantas vezes ele esteve aqui.
            visit_count = self.visits[y, x]
            if visit_count > 1:
                # Agora somamos o valor negativo.
                # Ex: reward += (-15.0 * 2) -> reward diminui em 30
                reward += (self.novelty_penalty * visit_count)

            # Bónus se chegou ao farol
            if (x, y) == (fx, fy):
                reward += self.goal_reward

        # Atualiza distâncias e acumulados
        self.last_distance[agent] = dist_new
        self.step_reward[agent] = reward
        self.cumulative_reward[agent] += reward
        return reward

    def is_terminal(self):
        fx, fy = self.lighthouse_pos
        for pos in self.agent_positions.values():
            if tuple(pos) == (fx, fy):
                return True
        return False

    def reset(self):
        import numpy as np, random

        fx, fy = self.lighthouse_pos  # Posição do farol

        for agent in self.agent_positions:
            # escolher posição válida QUE NÃO SEJA O FAROL
            while True:
                x = random.randint(0, self.width - 1)
                y = random.randint(0, self.height - 1)
                # Verifica se não é parede E não é o farol
                if self.world[y][x] != -1 and (x, y) != (fx, fy):
                    break

            # posição inicial nova
            self.agent_positions[agent] = np.array([x, y])

            # reset de estado
            self.step_reward[agent] = 0

            # *** AQUI: reset da recompensa acumulada ***
            self.cumulative_reward[agent] = 0

            self.last_move_valid[agent] = True

            fx, fy = self.lighthouse_pos
            self.last_distance[agent] = abs(x - fx) + abs(y - fy)

        # reset das visitas
        self.visits *= 0
