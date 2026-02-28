import tkinter as tk
import numpy as np


class LighthouseVisualizer:
    """
    Visualizador para o ambiente Lighthouse usando Tkinter.
    Mostra o gradiente de luz, obstáculos, agentes e o farol.
    """

    def __init__(self, environment, cell_size=30):
        self.env = environment
        self.cell_size = cell_size
        self.window = None
        self.canvas = None

    def setup(self):
        """Inicializa a janela Tkinter"""
        self.window = tk.Tk()
        self.window.title("Lighthouse Environment")

        canvas_width = self.env.width * self.cell_size
        canvas_height = self.env.height * self.cell_size

        self.canvas = tk.Canvas(
            self.window,
            width=canvas_width,
            height=canvas_height,
            bg="white"
        )
        self.canvas.pack()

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

                # Determinar cor baseada no tipo de célula
                world_val = self.env.world[y, x]
                light_val = self.env.light[y, x]

                # Obstáculo/Parede
                if world_val < 0:
                    color = "#333333"
                # Farol
                elif (x, y) == self.env.lighthouse_pos:
                    color = "#FFD700"  # Dourado
                # Gradiente de luz
                else:
                    # Normalizar intensidade de luz para cor
                    intensity = min(255, int(light_val * 25))
                    color = f"#{intensity:02x}{intensity:02x}FF"

                self.canvas.create_rectangle(
                    x0, y0, x1, y1,
                    fill=color,
                    outline="#CCCCCC"
                )




        # Desenhar agentes
        for agent, pos in self.env.agent_positions.items():
            x, y = pos
            cx = x * self.cell_size + self.cell_size // 2
            cy = y * self.cell_size + self.cell_size // 2
            radius = self.cell_size // 3

            # Cor diferente para diferentes tipos de agentes
            if hasattr(agent, 'policy'):
                agent_color = "#FF0000"  # Vermelho para LearningAgent
            else:
                agent_color = "#00FF00"  # Verde para SimpleAgent

            self.canvas.create_oval(
                cx - radius, cy - radius,
                cx + radius, cy + radius,
                fill=agent_color,
                outline="black",
                width=2
            )

            # Nome do agente
            self.canvas.create_text(
                cx, cy,
                text=agent.name[:2],
                font=("Arial", 10, "bold"),
                fill="white"
            )

        # Atualizar janela
        if self.window:
            self.window.update()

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