class Observation:

    def __init__(self, environment, agent,env_type="unknown"):
        self.local_map = {}

        # [CORREÇÃO] Usa getattr para evitar erro no Lighthouse
        # Se 'carrying' não existir no ambiente, devolve um dict vazio {}
        carrying_dict = getattr(environment, 'carrying', {})
        self.carrying = carrying_dict.get(agent, False)
        self.env_type = environment.env_type
        # Captura GPS Global
        self.agentPosition = tuple(environment.agent_positions[agent])

        self.build_map(environment, agent)

    def build_map(self, environment, agent):
        Px, Py = environment.agent_positions[agent]
        grid = environment.grid  # NumPy array
        MapH, MapW = grid.shape
        sensor = agent.sensor

        for (i, j) in sensor.get_visible_offsets():
            x = Px + i
            y = Py + j

            if 0 <= x < MapW and 0 <= y < MapH:
                self.local_map[(i, j)] = float(grid[y, x])

    def get_map(self):
        return self.local_map

    def print_observation(self):

        if not self.local_map:
            print("[Observação Vazia]")
            return

        offsets = list(self.local_map.keys())
        min_x = min(k[0] for k in offsets)
        max_x = max(k[0] for k in offsets)
        min_y = min(k[1] for k in offsets)
        max_y = max(k[1] for k in offsets)

        print(f"--- Observação (Pos Global: {self.agentPosition} | Carrying: {self.carrying}) ---")

        for j in range(min_y, max_y + 1):
            row_str = ""
            for i in range(min_x, max_x + 1):
                val = self.local_map.get((i, j))

                if val is not None:
                    if i == 0 and j == 0:
                        row_str += "   A    "
                    else:
                        row_str += f" {val:5.1f} "
                else:
                    row_str += "   ...  "

            print(row_str)
        print("---------------------------------------------------------")