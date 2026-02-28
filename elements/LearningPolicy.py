import os
import pickle
import random
import copy  # Importante para o deepcopy
from elements.Action import ActionType


class LearningPolicy:

    def __init__(self, actions=None, alpha=0.1, gamma=0.99, epsilon=1.0, decay=0.995, genome_length=50, mutation_rate=0.01):
        self.actions = list(ActionType) if actions is None else actions # se não receber um conjunto de ações usa a o enum ActionType, actions é importante para a  contrução da Q-tabel
        self.q = {} # inicialisação da Q-table (possui um Key e Value )
        self.alpha = alpha #peso do novo conhecimento
        self.gamma = gamma #quanto a agente valoria recompensa futura
        self.epsilon = epsilon #movimentos aleatorios no incionio
        self.decay = decay #diminuição do epsilon
        self.min_epsilon = 0.05 #o minimo que o apsilon pode ter
        # --- PARÂMETROS AG (Genético) ---
        self.genome_length = genome_length
        self.mutation_rate = mutation_rate
        # O Genótipo é inicializado com valores aleatórios (lista de ActionType)
        self.genotype = [random.choice(self.actions) for _ in range(self.genome_length)]
        self.fitness = -float('inf')


############################# Q- LEARNING ############################################
    def getKeyState(self, observation):
        """Transforma a percepção local em uma chave para a Q-Table."""
        if observation is None:
            return "None"

        # 1. Obtém o mapa local (o que o sensor vê ao redor)
        local_map = observation.get_map()

        # 2. Ordena os offsets para garantir que a percepção seja consistente
        sorted_offsets = sorted(local_map.keys(), key=lambda x: (x[1], x[0]))

        # 3. Discretiza os valores para simplificar o aprendizado
        perceptions = []
        for offset in sorted_offsets:
            val = local_map[offset]
            if val < -0.5:
                perceptions.append("W")  # Parede/Obstáculo
            elif val >= 9.0:
                perceptions.append("N")  # Ninho
            elif val > 0:
                perceptions.append("R")  # Recurso ou Luz
            else:
                perceptions.append("_")  # Espaço vazio

        # 4. Adiciona o estado interno 'carrying'
        is_carrying = 1 if getattr(observation, 'carrying', False) else 0

        # Retorna uma string que representa o estado visual atual
        return f"{tuple(perceptions)}|{is_carrying}"

    def existState(self, state):
        """Garante que o estado existe na Q-Table com valores iniciais zero."""
        if state not in self.q:
            self.q[state] = {action: 0.0 for action in self.actions}

    def chooseAction(self, observation):
        """Escolhe a ação baseada na observação sensorial (E-greedy)."""
        state = self.getKeyState(observation)
        self.existState(state)  # Agora o método existe!

        if random.random() < self.epsilon:
            return random.choice(self.actions)

        q_values = self.q[state]
        max_q = max(q_values.values())

        # Escolhe aleatoriamente entre as melhores ações (em caso de empate)
        best_actions = [a for a, v in q_values.items() if v == max_q]
        return random.choice(best_actions)

    def update(self, obs, action, reward, next_obs, terminal=False): # atualiza a q-table usando a recompesna associada a formula Q-learning
        state = self.getKeyState(obs) #pegar o state atual
        next_state = self.getKeyState(next_obs) #e o proximo

        self.existState(state) #garantir que existem n q -table
        self.existState(next_state)

        current_q = self.q[state][action] #valor atual do estado e sua ação

        max_next_q = 0.0 if terminal else max(self.q[next_state].values()) # se for terminal é 0.0 se não pega o maximo do proximo

        new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q) # Fórmula Q-Learning
        self.q[state][action] = new_q #atualiza Q-table

    def decayEpsilon(self): #diminuição do epsilon até chegar no minimo epsilon
        if self.epsilon > self.min_epsilon:
            self.epsilon *= self.decay

    def save_model(self, filename):
        """Salva a Q-Table em um arquivo .pkl"""
        # Garante que a pasta existe
        directory = os.path.dirname(filename)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)

        with open(filename, 'wb') as f:
            pickle.dump(self.q, f)
        print(f">>> 💾 Modelo (Q-Table) salvo em: {filename}")

    def load_model(self, filename):
        """Carrega uma Q-Table de um arquivo .pkl"""
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                self.q = pickle.load(f)
            print(f">>> 📂 Modelo carregado de: {filename}")
        else:
            print(f">>> ⚠️ Aviso: Arquivo {filename} não encontrado. Começando do zero.")

############################# ALG. GENÉTICOS ############################################


    def setFitness(self, score):
        """Define o fitness do genótipo após o episódio."""
        self.fitness = score

    def resetGenotype(self):
        """Gera um novo genótipo aleatório."""
        self.genotype = [random.choice(self.actions) for _ in range(self.genome_length)]


    @staticmethod
    def crossover(policy1, policy2):
        """
        Cria uma NOVA policy (Filho) combinando o genoma dos pais.
        """
        # 1. Criar uma nova instância de Política (Filho)
        # Herda os parâmetros (tamanho e mutação) dos pais
        child_policy = LearningPolicy(
            actions=policy1.actions,
            genome_length=policy1.genome_length,
            mutation_rate=policy1.mutation_rate
        )

        # 2. Combinar os genes (Corte e Cola)
        g1 = policy1.genotype
        g2 = policy2.genotype

        # Proteção contra genomas vazios
        if len(g1) < 2:
            return child_policy

        point = random.randint(1, len(g1) - 1)

        # Define o genótipo do filho com a mistura
        child_policy.genotype = g1[:point] + g2[point:]

        # 3. IMPORTANTE: Retornar o OBJETO child_policy, não a lista
        return child_policy

    def mutate(self):
        """Aplica mutação ao próprio genótipo da instância."""
        for i in range(len(self.genotype)):
            if random.random() < self.mutation_rate:
                self.genotype[i] = random.choice(self.actions)