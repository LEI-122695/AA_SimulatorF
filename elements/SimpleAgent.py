import random
from elements.Agent import Agent
from elements.Action import Action, ActionType


class SimpleAgent(Agent):

    def __init__(self, name, radius=1):
        super().__init__(name, radius)
        self.current_observation = None

    def observe(self, observation):
        self.current_observation = observation

    def act(self):
        if self.current_observation is None:
            return Action(ActionType.STAY)
        local_map = self.current_observation.get_map()

        # 1. Obter contexto
        # Se carrying não existir (Lighthouse), assume False
        is_carrying = getattr(self.current_observation, 'carrying', False)
        env_type = getattr(self.current_observation, 'env_type', 'unknown')

        directions = {
            (0, -1): ActionType.UP,
            (0, 1): ActionType.DOWN,
            (-1, 0): ActionType.LEFT,
            (1, 0): ActionType.RIGHT,
        }

        best_dir = None
        best_value = -1e9

        for (dx, dy), action_type in directions.items():
            if (dx, dy) not in local_map:
                continue

            val = local_map[(dx, dy)]

            # Ignora paredes (Lighthouse usa -1, -5, etc. Foraging usa -1)
            # Valor de segurança -5 cobre ambos
            if val < -0.5:  # Ajustado para ser mais sensível a qualquer obstáculo negativo
                continue

            # Só ignoramos o "Ninho" se estivermos no modo Foraging e vazios.
            # No Lighthouse, queremos ir para o valor alto sempre.
            if env_type == 'foraging':
                if val >= 9.0 and not is_carrying:
                    continue

            if val > best_value:
                best_value = val
                best_dir = (dx, dy)

        # Lógica de Desempate / Aleatoriedade (Random Walk)
        # Se não há nada interessante (best_value <= 0) ou se a melhor opção for ficar parado
        # Nota: No Lighthouse o valor é sempre > 0 se houver luz, por isso isto afeta pouco lá.
        if best_dir is None or best_value <= 0:
            valid_actions = []
            for (dx, dy), action_type in directions.items():
                val = local_map.get((dx, dy), -10)
                # Verifica se é chão válido
                if val >= -0.5:
                    # Aplica a mesma regra de ignorar ninho vazio
                    if env_type == 'foraging' and val >= 9.0 and not is_carrying:
                        continue
                    valid_actions.append(action_type)

            if valid_actions:
                return Action(random.choice(valid_actions))
            else:
                return Action(ActionType.STAY)

        return Action(directions[best_dir])