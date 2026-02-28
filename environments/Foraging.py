import numpy as np
from environments.Environment import Environment
from elements.Observation import Observation
from elements.Action import ActionType


class Foraging(Environment):
    #self.resources[y, x]  -> quantidade de recurso (>= 0) ou obstáculo (< 0, opcional) ???? recursos, obstaculos
    #self.nest_pos         -> posição do ninho
    #self.grid             -> o que os agentes "vêem" (recursos + marca do ninho)

    def __init__(
            self,
            grid,
            nest_pos,
            step_penalty=-0.05,
            collect_reward=10.0,
            drop_reward=20.0,
            failed_action_penalty=-1.0,
    ):
        """
        grid: lista de listas com valores (>=0 recurso, <0 obstáculo opcional)
        nest_pos: tuplo (x, y) com posição do ninho
        """
        height = len(grid)
        width = len(grid[0])

        super().__init__(width, height)

        # Recursos "físicos" (quanto há em cada célula)
        self.resources = np.array(grid, dtype=float)
        # Guardar cópia para reset
        self.initial_grid = np.array(grid, dtype=float)

        # Posição do ninho
        self.nest_pos = np.array(nest_pos, dtype=int)

        # Grid observada pelos agentes (recursos + ninho marcado)
        self.grid = self._build_grid()

        # Estado dos agentes
        self.agent_positions = {}
        self.carrying = {}           # elements -> bool
        self.step_reward = {}        # recompensa do último passo
        self.cumulative_reward = {}  # recompensa acumulada por episódio

        # Parâmetros de reward
        self.step_penalty = step_penalty
        self.collect_reward = collect_reward
        self.drop_reward = drop_reward
        self.failed_action_penalty = failed_action_penalty
        self.visited_cells = set()
        self.env_type = "foraging"

    # ------------------------------------------------------------------
    # Grid observada (recursos + ninho)
    # ------------------------------------------------------------------

    def _build_grid(self):
        """
        Constrói a grid que será usada pelo Observation:
        - começa pelos recursos
        - marca o ninho com um valor alto (sem destruir recurso eventualmente existente)
        """
        grid = self.resources.copy()

        nx, ny = int(self.nest_pos[0]), int(self.nest_pos[1])
        if 0 <= nx < self.width and 0 <= ny < self.height:
            # garantir que o ninho é claramente visível (>= 9)
            grid[ny, nx] = max(grid[ny, nx], 9.0)

        return grid

    # ------------------------------------------------------------------
    # Gestão de agentes
    # ------------------------------------------------------------------

    def add_agent(self, agent, pos):
        """
        Adiciona agente ao ambiente numa posição (x, y).
        """
        self.agent_positions[agent] = np.array(pos, dtype=int)
        self.carrying[agent] = False
        self.step_reward[agent] = 0.0
        self.cumulative_reward[agent] = 0.0

    # ------------------------------------------------------------------
    # Observação (mini-mapa via sensor, igual ao Lighthouse)
    # ------------------------------------------------------------------

    def observation_for(self, agent):
        return Observation(self, agent, env_type="foraging")

    def apply_action(self, agent, action):
        """
        Executa a ação do agente, atualiza posição, recursos,
        estado de 'carrying' e recompensa do passo.
        """
        #from elements.Action import ActionType

        # reset reward deste passo
        self.step_reward[agent] = 0.0 # por enquanto o reward é 0

        x, y = self.agent_positions[agent]
        orig_x, orig_y = int(x), int(y)

        at = action.type
        if at in (ActionType.UP, ActionType.DOWN, ActionType.LEFT, ActionType.RIGHT, ActionType.STAY):
            dx, dy = action.to_vector()
            nx, ny = orig_x + dx, orig_y + dy

            # Verificar limites e obstáculos
            if (
                    0 <= nx < self.width
                    and 0 <= ny < self.height
                    and self.resources[ny, nx] >= 0  # >=0 = célula livre ou recurso
            ):
                x, y = nx, ny
            else:
                # tentativa inválida
                self.step_reward[agent] += self.failed_action_penalty

            # atualizar posição
            self.agent_positions[agent] = np.array([x, y], dtype=int)

            # custo de passo
            self.step_reward[agent] += self.step_penalty

        # --------------------------------------------------
        # 2) COLLECT
        # --------------------------------------------------
        elif at == ActionType.COLLECT:
            cell_value = self.resources[y, x]

            if (not self.carrying[agent]) and (cell_value > 0):
                # existe recurso nesta célula
                self.resources[y, x] -= 1
                self.carrying[agent] = True
                self.step_reward[agent] += self.collect_reward
            else:
                # tentar apanhar onde não há recurso ou já a carregar
                self.step_reward[agent] += self.failed_action_penalty

        # --------------------------------------------------
        # 3) DROP (entregar no ninho)
        # --------------------------------------------------
        elif at == ActionType.DROP:
            if self.carrying[agent] and (x == self.nest_pos[0] and y == self.nest_pos[1]):
                self.carrying[agent] = False
                self.step_reward[agent] += self.drop_reward
            else:
                # drop fora do ninho ou sem recurso
                self.step_reward[agent] += self.failed_action_penalty

        # --------------------------------------------------
        # 4) SHAPING EXTRA (exploração / distância ao ninho)
        # --------------------------------------------------
        # Bónus por explorar células novas
        if (x, y) not in self.visited_cells:
            self.step_reward[agent] += 0.3
            self.visited_cells.add((x, y))

        # Bónus por se aproximar / afastar do ninho conforme estado
        dist_old = abs(orig_x - self.nest_pos[0]) + abs(orig_y - self.nest_pos[1])
        dist_new = abs(x - self.nest_pos[0]) + abs(y - self.nest_pos[1])

        # Se NÃO está a carregar, incentivamos afastar do ninho (procurar recursos)
        if not self.carrying[agent]:
            if dist_new > dist_old:
                self.step_reward[agent] += 0.1
        else:
            # Se está a carregar, incentivamos aproximar do ninho
            if dist_new < dist_old:
                self.step_reward[agent] += 0.2

        # Acumular recompensa total do episódio
        self.cumulative_reward[agent] += self.step_reward[agent]

    def update(self):
        """
        Atualiza o ambiente após cada passo.
        Aqui voltamos a construir a grid observada (recursos + ninho).
        Se quiseres dinâmica extra (regenerar recursos, etc.), é aqui.
        """
        self.grid = self._build_grid()

    # ------------------------------------------------------------------
    # Recompensa para RL
    # ------------------------------------------------------------------

    def compute_reward(self, agent):
        """
        Devolve a recompensa do ÚLTIMO passo para o agente dado.
        É isto que o Q-learning deve usar.
        """
        return float(self.step_reward.get(agent, 0.0))

    def is_terminal(self):
        return np.all(self.resources <= 0)

    #vai ter um reset??
    def reset(self):
        """Reseta o ambiente para um novo episódio"""
        import random

        # Recriar grid de recursos
        self.resources = self.initial_grid.copy()
        self.grid = self._build_grid()
        # limpar histórico de exploração
        self.visited_cells.clear()


        # Resetar posições dos agentes
        for agent in self.agent_positions:
            # Escolher posição aleatória válida
            while True:
                x = random.randint(0, self.width - 1)
                y = random.randint(0, self.height - 1)
                if self.resources[y, x] >= 0:  # Não é obstáculo
                    break
            self.agent_positions[agent] = np.array([x, y])
            self.carrying[agent] = False
            self.step_reward[agent] = 0.0
            self.cumulative_reward[agent] = 0.0