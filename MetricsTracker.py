import os
import json
import numpy as np


class MetricsTracker:
    def __init__(self, scenario_type="lighthouse"):
        """
        scenario_type: 'lighthouse' ou 'foraging'
        """
        self.scenario_type = scenario_type

        # --- Armazenamento Global (Histórico de todos os episódios) ---
        self.history = {
            "episode_numbers": [],
            "total_rewards": [],
            "steps_count": [],

            # Específico Lighthouse
            "success_rate": [],  # 0 ou 1 (booleano)
            #"invalid_actions": [],  # Contagem de paredes/limites

            # Específico Foraging
            "resources_delivered": [],
            "resources_per_step": [],
            "collection_success_rate": [],  # % do total disponível
            "avg_cycle_time": []  # Tempo médio para depositar
        }

        # --- Variáveis Temporárias do Episódio Atual ---
        self.reset_episode_counters()

    def reset_episode_counters(self):
        """Reinicia contadores para o início de um novo episódio."""
        self.ep_reward = 0.0
        self.ep_steps = 0
        #self.ep_invalid_actions = 0

        # Foraging vars
        self.ep_resources = 0
        self.ep_cycle_times = []  # Lista de tempos entre depósitos
        self.last_deposit_step = 0

    # ==========================================
    # MÉTODOS DE ATUALIZAÇÃO (Chamar no Loop)
    # ==========================================

    def log_step(self, reward, is_invalid_action=False):
        """Chamar a cada passo do agente."""
        self.ep_reward += reward
        self.ep_steps += 1
        #alid_action:
            #self.ep_invalid_actions += 1

    def log_deposit(self):
        """(Apenas Foraging) Chamar quando o agente deposita algo no ninho."""
        self.ep_resources += 1

        # Calcula tempo desde o último depósito (ciclo)
        cycle_time = self.ep_steps - self.last_deposit_step
        self.ep_cycle_times.append(cycle_time)
        self.last_deposit_step = self.ep_steps

    # ==========================================
    # FINALIZAÇÃO DE EPISÓDIO
    # ==========================================

    def end_episode(self, episode_num, reached_goal=False, total_resources_available=0):
        """Chamar quando o episódio termina (sucesso ou timeout)."""

        # 1. Salvar Métricas Comuns
        self.history["episode_numbers"].append(episode_num)
        self.history["total_rewards"].append(self.ep_reward)
        self.history["steps_count"].append(self.ep_steps)

        # 2. Salvar Métricas Lighthouse
        if self.scenario_type == "lighthouse":
            self.history["success_rate"].append(1 if reached_goal else 0)
            #self.history["invalid_actions"].append(self.ep_invalid_actions)

        # 3. Salvar Métricas Foraging
        elif self.scenario_type == "foraging":
            self.history["resources_delivered"].append(self.ep_resources)

            # Recursos por passo (Eficiência)
            # Evitar divisão por zero
            res_per_step = (self.ep_resources / self.ep_steps) if self.ep_steps > 0 else 0
            self.history["resources_per_step"].append(res_per_step)

            # Taxa de sucesso de recolha (% do que existia no mapa)
            if total_resources_available > 0:
                collection_rate = (self.ep_resources / total_resources_available) * 100
            else:
                collection_rate = 0
            self.history["collection_success_rate"].append(collection_rate)

            # Tempo médio por recolha
            if len(self.ep_cycle_times) > 0:
                avg_time = sum(self.ep_cycle_times) / len(self.ep_cycle_times)
            else:
                avg_time = 0  # Não recolheu nada
            self.history["avg_cycle_time"].append(avg_time)

        # Preparar para o próximo
        self.reset_episode_counters()

    # ==========================================
    # EXPORTAÇÃO
    # ==========================================

    def save_metrics(self, filename_prefix="metrics"):
        """Usa a sua lógica de salvar JSON."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        if os.path.basename(base_dir) == 'test':
            base_dir = os.path.dirname(base_dir)

        json_dir = os.path.join(base_dir, 'json')
        if not os.path.exists(json_dir):
            os.makedirs(json_dir)

        filepath = os.path.join(json_dir, f"{filename_prefix}.json")

        # Salva o dicionário completo history
        with open(filepath, 'w') as f:
            json.dump(self.history, f)

        print(f">>> 💾 Métricas completas salvas em: {filepath}")