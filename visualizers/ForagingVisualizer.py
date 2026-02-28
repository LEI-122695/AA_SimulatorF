import tkinter as tk
import numpy as np


class ForagingVisualizer:

    def __init__(self, environment, cell_size=30):
        self.env = environment
        self.cell_size = cell_size
        self.window = None
        self.canvas = None
        self.info_label = None

    def setup(self):
        """Inicializa a janela Tkinter"""
        self.window = tk.Tk()
        self.window.title("Foraging Environment")

        canvas_width = self.env.width * self.cell_size
        canvas_height = self.env.height * self.cell_size

        # Canvas principal
        self.canvas = tk.Canvas(
            self.window,
            width=canvas_width,
            height=canvas_height,
            bg="white"
        )
        self.canvas.pack()

        # Label para informações
        self.info_label = tk.Label(
            self.window,
            text="",
            font=("Arial", 10),
            bg="#F0F0F0",
            justify=tk.LEFT
        )
        self.info_label.pack(fill=tk.X, padx=5, pady=5)

    def render(self):
        """Desenha o estado atual do ambiente"""
        if self.canvas is None:
            self.setup()

        self.canvas.delete("all")

        # Desenhar células
        for y in range(self.env.height):
            for x in range(self.env.width):
                x0 = x * self.cell_size
                y0 = y * self.cell_size
                x1 = x0 + self.cell_size
                y1 = y0 + self.cell_size

                resource_val = self.env.resources[y, x]

                # Determinar cor
                if resource_val < 0:
                    # Obstáculo
                    color = "#333333"
                elif (x, y) == tuple(self.env.nest_pos):
                    # Ninho
                    color = "#8B4513"  # Marrom
                elif resource_val > 0:
                    # Recurso - intensidade baseada na quantidade
                    intensity = min(255, int(resource_val * 50))
                    color = f"#{intensity:02x}FF{intensity:02x}"  # Verde
                else:
                    # Vazio
                    color = "#F5F5DC"  # Bege claro

                self.canvas.create_rectangle(
                    x0, y0, x1, y1,
                    fill=color,
                    outline="#CCCCCC"
                )

                # Mostrar quantidade de recurso
                if resource_val > 0 and (x, y) != tuple(self.env.nest_pos):
                    self.canvas.create_text(
                        x0 + self.cell_size // 2,
                        y0 + self.cell_size // 2,
                        text=f"{int(resource_val)}",
                        font=("Arial", 10, "bold"),
                        fill="black"
                    )

                # Marcar ninho com "N"
                if (x, y) == tuple(self.env.nest_pos):
                    self.canvas.create_text(
                        x0 + self.cell_size // 2,
                        y0 + self.cell_size // 2,
                        text="NEST",
                        font=("Arial", 8, "bold"),
                        fill="white"
                    )

        # Desenhar agentes
        for agent, pos in self.env.agent_positions.items():
            x, y = pos
            cx = x * self.cell_size + self.cell_size // 2
            cy = y * self.cell_size + self.cell_size // 2
            radius = self.cell_size // 3

            # Cor baseada no tipo de agente
            if hasattr(agent, 'policy'):
                agent_color = "#FF0000"  # Vermelho para LearningAgent
            else:
                agent_color = "#0000FF"  # Azul para SimpleAgent

            # Se está carregando, adicionar borda dourada
            is_carrying = self.env.carrying.get(agent, False)
            outline_color = "#FFD700" if is_carrying else "black"
            outline_width = 3 if is_carrying else 2

            self.canvas.create_oval(
                cx - radius, cy - radius,
                cx + radius, cy + radius,
                fill=agent_color,
                outline=outline_color,
                width=outline_width
            )

            # Nome do agente
            self.canvas.create_text(
                cx, cy,
                text=agent.name[:2],
                font=("Arial", 10, "bold"),
                fill="white"
            )

        # Atualizar informações
        self._update_info()

        # Atualizar janela
        if self.window:
            self.window.update()

    def _update_info(self):
        """Atualiza o label com informações do ambiente"""
        if self.info_label is None:
            return

        total_resources = np.sum(self.env.resources[self.env.resources > 0])

        info_lines = [
            f"Recursos restantes: {int(total_resources)}",
        ]

        for agent in self.env.agent_positions.keys():
            carrying = "✓" if self.env.carrying.get(agent, False) else "✗"
            reward = self.env.cumulative_reward.get(agent, 0)
            info_lines.append(
                f"{agent.name}: Carregando={carrying} | Recompensa={reward:.2f}"
            )

        self.info_label.config(text="\n".join(info_lines))

    def update(self, delay=0.1):
        """Atualiza a visualização com delay"""
        self.render()
        if delay > 0 and self.window:
            self.window.after(int(delay * 1000))

    def start(self):
        """Inicia o loop principal do Tkinter"""
        if self.window:
            self.window.mainloop()

    def close(self):
        """Fecha a janela"""
        if self.window:
            self.window.destroy()
            self.window = None
            self.canvas = None
            self.info_label = None
