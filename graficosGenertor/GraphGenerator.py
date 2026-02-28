import json
import os
import matplotlib.pyplot as plt
import numpy as np

class GraphGenerator:
    def __init__(self, results_dir='json', output_dir='graficos'):
        self.results_dir = results_dir
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        plt.style.use('ggplot')  # Estilo bonito

        # ==============================================================================
        # MAPEAMENTO DE FICHEIROS (Tem de bater certo com SimulationTest.py)
        # ==============================================================================
        self.FILES_MAP = {
            # --- LIGHTHOUSE ---
            'lh_simple': 'simple_lighthouse_metrics.json',
            'lh_learn':  'lighthouse_robust_metrics.json',
            'lh_genetic': 'lh_genetic.json',

            # --- FORAGING ---
            'fg_simple': 'simple_foraging_metrics.json',
            'fg_learn':  'smart_forager_results.json',
            'fg_genetic': 'fg_genetic.json'
        }

    def _load_data(self, key, metric_name='total_rewards'):
        """Carrega dados do JSON de forma robusta."""
        filename = self.FILES_MAP.get(key, f"{key}.json")
        path = os.path.join(self.results_dir, filename)

        if not os.path.exists(path):
            print(f"      ❌ ERRO: Ficheiro não existe -> {filename}")
            return []

        try:
            with open(path, 'r') as f:
                data = json.load(f)

            # Extração de dados
            val = []
            if isinstance(data, dict):
                # Tenta chave direta
                if metric_name in data:
                    val = data[metric_name]
                # Tenta dentro de 'metrics' (formato antigo)
                elif 'metrics' in data and metric_name in data['metrics']:
                    val = data['metrics'][metric_name]
                # Caso especial: Genético guarda fitness em 'total_rewards'
                elif 'genetic' in key and metric_name == 'episode_rewards':
                    val = data.get('total_rewards', [])
            elif isinstance(data, list):
                val = data

            if not val:
                print(f"      ⚠️  Aviso: '{metric_name}' vazio em {filename}")

            return val

        except Exception as e:
            print(f"      ❌ ERRO ao ler {filename}: {e}")
            return []

    def _moving_average(self, data, window_size=50):
        """Suaviza a curva."""
        if not data or len(data) < window_size:
            return data
        return np.convolve(data, np.ones(window_size) / window_size, mode='valid')

    # ==============================================================================
    # 1. GRÁFICOS STANDARD (1 vs 1)
    # ==============================================================================
    def plot_metric(self, scenario, metric, y_label, title, learn_k, simple_k):
        print(f"📊 A gerar: {title} ({scenario})...")
        d_learn = self._load_data(learn_k, metric)
        d_simple = self._load_data(simple_k, metric)

        if not d_learn: return

        plt.figure(figsize=(10, 6))

        # Learning Agent (Curva Suavizada)
        plt.plot(d_learn, alpha=0.15, color='tab:blue')
        plt.plot(self._moving_average(d_learn), color='tab:blue', linewidth=2, label='Q-Learning')

        # Simple Agent (Linha Média)
        if d_simple:
            avg = np.mean(d_simple)
            plt.axhline(avg, color='tab:orange', linestyle='--', label=f'Simple Baseline ({avg:.1f})')

        plt.title(f"{scenario}: {title}")
        plt.xlabel("Episódios")
        plt.ylabel(y_label)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(self.output_dir, f"{scenario.lower()}_{metric}.png"))
        plt.close()

    def plot_genetic(self, scenario, simple_k, genetic_k):
        print(f"🧬 A gerar Genético: {scenario}...")
        # Nota: Genético guarda o Fitness na chave 'total_rewards'
        d_gen = self._load_data(genetic_k, 'total_rewards')
        d_simple = self._load_data(simple_k, 'total_rewards')

        if not d_gen: return

        plt.figure(figsize=(10, 6))

        # Genético (Degraus)
        plt.plot(d_gen, drawstyle='steps-post', color='tab:brown', linewidth=2.5, marker='.', label='Genetic (Melhor Fitness)')

        # Simple (Linha Média)
        if d_simple:
            avg = np.mean(d_simple)
            plt.axhline(avg, color='gray', linestyle='--', label=f'Simple Baseline ({avg:.1f})')

        plt.title(f"{scenario}: Evolução Genética")
        plt.xlabel("Gerações")
        plt.ylabel("Fitness")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(self.output_dir, f"{scenario.lower()}_genetic_evolution.png"))
        plt.close()

    # ==============================================================================
    # 2. GRAND BATTLE (3 MODOS JUNTOS)
    # ==============================================================================
    def plot_grand_battle(self, scenario, metric, y_label, title, simple_k, learn_k, genetic_k):
        print(f"⚔️  A gerar GRAND BATTLE: {title}...")

        d_simple = self._load_data(simple_k, metric)
        d_learn = self._load_data(learn_k, metric)
        d_gen = self._load_data(genetic_k, metric)

        if not d_learn or not d_gen:
            print("      ⚠️ Faltam dados para comparar os 3 modos.")
            return

        plt.figure(figsize=(12, 7))

        # 1. Simple (Linha de base pontilhada)
        if d_simple:
            val = np.mean(d_simple)
            plt.axhline(val, color='gray', linestyle=':', linewidth=2, label=f'Simple (Média: {val:.0f})')

        # 2. Q-Learning (Limitamos aos primeiros 200-300 eps para escala visual)
        # Se mostrarmos 3000 eps, o genético (50 gens) fica esmagado no canto.
        limit = min(len(d_learn), 300)
        plt.plot(self._moving_average(d_learn)[:limit], color='tab:blue', linewidth=2, label='Q-Learning (Tendência)')

        # 3. Genetic (Linha "Steps")
        plt.plot(d_gen, drawstyle='steps-post', color='tab:red', linewidth=2.5, marker='o', markersize=4, label='Genetic (Gerações)')

        plt.title(f"COMPARATIVO FINAL: {scenario} - {title}")
        plt.xlabel("Iterações (Episódios vs Gerações)")
        plt.ylabel(y_label)
        plt.legend()
        plt.grid(True, alpha=0.3)

        filename = f"BATTLE_{scenario}_{metric}.png"
        plt.savefig(os.path.join(self.output_dir, filename))
        plt.close()
        print(f"   ✅ Salvo: {filename}")

    def generate_all(self):
        # 1. LIGHTHOUSE: Passos (Eficiência)
        self.plot_metric(
            scenario_name='Lighthouse',
            metric_key='steps_count',
            y_label='Passos até o Objetivo',
            title='Passos até o Objetivo',
            learn_key='lh_learn',
            simple_key='lh_simple'
        )

        # 2. LIGHTHOUSE: Recompensas
        self.plot_metric(
            scenario_name='Lighthouse',
            metric_key='total_rewards',
            y_label='Recompensa Total',
            title='Recompensa Total',
            learn_key='lh_learn',
            simple_key='lh_simple'
        )

        # 3. FORAGING: Recursos (Produtividade)
        self.plot_metric(
            scenario_name='Foraging',
            metric_key='resources_delivered',
            y_label='Recursos Entregues',
            title='Recursos Entregues',
            learn_key='fg_learn',
            simple_key='fg_simple'
        )

        # 4. FORAGING: Recompensas (NOVO)
        self.plot_metric(
            scenario_name='Foraging',
            metric_key='total_rewards',
            y_label='Recompensa Acumulada',
            title='Recompensa total',
            learn_key='fg_learn',
            simple_key='fg_simple'
        )


if __name__ == "__main__":
    # Lógica para encontrar pastas mesmo se correr de subdiretório
    base = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(base) == 'test':
        base = os.path.dirname(base)

    # Procura na pasta atual ou sobe um nível se necessário
    json_path = os.path.join(base, 'json')
    if not os.path.exists(json_path):
        json_path = os.path.join(os.path.dirname(base), 'json')

    graficos_path = os.path.join(base, 'graficos')

    if os.path.exists(json_path):
        GraphGenerator(json_path, graficos_path).generate_all()
    else:
        print("❌ ERRO: Pasta 'json' não encontrada. Corre o SimulationTest.py primeiro.")