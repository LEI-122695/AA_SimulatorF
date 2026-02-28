from multiprocessing.dummy import current_process
from elements.Agent import Agent
from elements.Action import Action, ActionType
from elements.LearningPolicy import LearningPolicy
import random

class LearningAgent(Agent):
    def __init__(self, name, radius, mode, policy=None, config=None):
        super().__init__(name, radius)
        self.policy = policy if policy else LearningPolicy()
        self.mode = mode

        # Configuração Padrão
        default_config = {
            'nest_value': 9.0,
            'resource_min': 0.1,
            'stuck_threshold': 3,
            'loop_threshold': 4,
            'history_limit': 10,
            'use_reflexes': True,
            'use_nest_memory': True
        }

        self.config = default_config
        if config is not None:
            self.config.update(config)

        # Configuração de Teste
        if self.mode == 'test':
            self.policy.epsilon = 0.0
            self.policy.alpha = 0.0

        # Estado
        self.lastAction = None
        self.lastObs = None
        self.newObs = None

        # Memórias
        self.known_nests = set()
        self.countColiision = 0
        self.history = []

        # Genético
        self.genotype_step = 0

    def observe(self, observation):
        self.lastObs = self.newObs
        self.newObs = observation

        if self.newObs is not None:
            currentPos = self.newObs.agentPosition

            # Atualizar Histórico (Anti-Loop)
            self.history.append(currentPos)
            if len(self.history) > self.config['history_limit']:
                self.history.pop(0)

            # Detectar Paredes/Colisões
            if self.lastObs is not None:
                oldPos = self.lastObs.agentPosition
                nav_actions = [ActionType.UP, ActionType.DOWN, ActionType.LEFT, ActionType.RIGHT]

                if oldPos == currentPos and self.lastAction in nav_actions:
                    self.countColiision += 1
                else:
                    self.countColiision = 0

            # Memorizar Ninhos
            if self.config['use_nest_memory'] is True:
                x, y = currentPos
                local_map = self.newObs.get_map()
                nestValue = self.config['nest_value']

                for (dx, dy), val in local_map.items():
                    if val >= nestValue:
                        self.known_nests.add((x + dx, y + dy))

    def act(self):
        if self.newObs is None:
            return Action(ActionType.STAY)
        current_pos = self.newObs.agentPosition
        if self.config['use_reflexes']:
            local_map = self.newObs.get_map()
            my_cell_value = local_map.get((0, 0), 0)
            is_carrying = getattr(self.newObs, 'carrying', False)
            nest_val = self.config['nest_value']
            res_min = self.config['resource_min']

            if res_min < my_cell_value < nest_val and not is_carrying:
                return self._update_last_action(Action(ActionType.COLLECT))

            if is_carrying and my_cell_value >= nest_val:
                return self._update_last_action(Action(ActionType.DROP))

        if self.mode == "genetic":
            if hasattr(self.policy, 'genotype') and self.policy.genotype:
                if self.genotype_step < len(self.policy.genotype):
                    action_type = self.policy.genotype[self.genotype_step]
                    self.genotype_step += 1
                    # 4. CORRIGIDO: Tens de usar _update_last_action
                    return self._update_last_action(Action(action_type))

            return Action(ActionType.STAY)

        action = self.checkAntiStuck()
        if action: return self._update_last_action(action)

        if self.config['use_reflexes']:
            action = self._check_reflexes()
            if action: return self._update_last_action(action)


        action_type = self.policy.chooseAction(self.newObs)
        return self._update_last_action(Action(action_type))
    # --- MÉTODOS AUXILIARES ---

    def _update_last_action(self, action):
        self.lastAction = action.type
        return action

    def checkAntiStuck(self):
        currentPos = self.newObs.agentPosition
        wallStuck = self.countColiision >= self.config['stuck_threshold']
        loopStuck = self.history.count(currentPos) >= self.config['loop_threshold']

        random_action = random.choice([ActionType.UP, ActionType.DOWN, ActionType.LEFT, ActionType.RIGHT])

        if wallStuck:
            self.countColiision = 0
            self.history = []
            return Action(random_action)

        if loopStuck:
            if self.mode == 'test':
                self.history = []
                return Action(random_action)
            else: # CORREÇÃO DE INDENTAÇÃO AQUI
                env_type = getattr(self.newObs, 'env_type', 'lighthouse')
                #if env_type == 'foraging':
                   # self.policy.epsilon = max(self.policy.epsilon, 0.8)

        return None

    def _check_reflexes(self):
        local_map = self.newObs.get_map()
        my_cell_value = local_map.get((0, 0), 0)
        is_carrying = getattr(self.newObs, 'carrying', False)

        nest_val = self.config['nest_value']
        res_min = self.config['resource_min']

        if res_min < my_cell_value < nest_val and not is_carrying:
            return Action(ActionType.COLLECT)

        if is_carrying and my_cell_value >= nest_val:
            return Action(ActionType.DROP)

        if is_carrying and self.config['use_nest_memory'] and len(self.known_nests) > 0:
            return Action(self._get_path_to_nearest_nest())

        return None

    def _get_path_to_nearest_nest(self):
        my_x, my_y = self.newObs.agentPosition
        best_nest = None
        min_dist = float('inf')

        for (nx, ny) in self.known_nests:
            dist = abs(nx - my_x) + abs(ny - my_y)
            if dist < min_dist:
                min_dist = dist
                best_nest = (nx, ny)

        if best_nest is None: return ActionType.STAY

        dx = best_nest[0] - my_x
        dy = best_nest[1] - my_y

        if dx == 0 and dy == 0: return ActionType.DROP

        if abs(dx) > abs(dy):
            return ActionType.RIGHT if dx > 0 else ActionType.LEFT
        else:
            return ActionType.DOWN if dy > 0 else ActionType.UP

    def evaluate(self, reward, terminal=False):
        if self.mode != "learning": return
        if (self.lastObs is None or self.newObs is None or self.lastAction is None): return

        self.policy.update(
            obs=self.lastObs,
            action=self.lastAction,
            reward=reward,
            next_obs=self.newObs,
            terminal=terminal
        )

    def reset_genotype_execution(self):
        self.genotype_step = 0