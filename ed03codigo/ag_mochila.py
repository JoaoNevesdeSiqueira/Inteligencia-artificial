"""Algoritmo genético para o problema da mochila 0/1."""

import argparse
import csv
import random
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent


def ler_instancia(filepath):
    weights, values, limits = [], [], []
    with open(filepath, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if "Capacidade" in row["Item"]:
                limits.append(int(row["Peso"]))
            else:
                weights.append(int(row["Peso"]))
                values.append(int(row["Valor"]))
    if len(limits) != 1 or limits[0] < 0 or not weights or min(weights) <= 0:
        raise ValueError("Confira os pesos e a capacidade da mochila.")
    return weights, values, limits[0]


def optimum(weights, values, capacity):
    """Descending capacities prevent reusing an item."""
    best = [0] * (capacity + 1)
    for weight, value in zip(weights, values, strict=True):
        for limit in range(capacity, weight - 1, -1):
            best[limit] = max(best[limit], best[limit - weight] + value)
    return best[capacity]


def fitness(individuo, pesos, valores, capacidade):
    peso_total = sum([gene * peso for gene, peso in zip(individuo, pesos)])
    valor_total = sum([gene * valor for gene, valor in zip(individuo, valores)])

    # Se o peso for maior que a capacidade, não pode, então valor é 0
    if peso_total > capacidade:
        return 0
    else:
        return valor_total


# Tipos de crossover
# Aqui fazemos o cruzamento de dois pais para gerar um filho


# Crossover de 1 ponto: cortamos o pai e colamos um pedaço do outro
def crossover_1p(pai1, pai2):
    if len(pai1) < 2:
        return pai1.copy()
    ponto = random.randint(1, len(pai1) - 1)
    return pai1[:ponto] + pai2[ponto:]


# Crossover de 2 pontos: cortamos em dois lugares
def crossover_2p(pai1, pai2):
    if len(pai1) < 2:
        return pai1.copy()
    p1, p2 = sorted(random.sample(range(len(pai1)), 2))
    return pai1[:p1] + pai2[p1:p2] + pai1[p2:]


# Crossover uniforme: sorteamos gene a gene de qual pai vem
def crossover_uniforme(pai1, pai2):
    return [pai1[i] if random.random() < 0.5 else pai2[i] for i in range(len(pai1))]


# Mutação: invertemos um gene com uma certa chance
def mutar(individuo, taxa_mutacao):
    return [1 - gene if random.random() < taxa_mutacao else gene for gene in individuo]


# Inicialização aleatória da população
def populacao_aleatoria(tam_individuo, tam_populacao):
    return [
        [random.randint(0, 1) for _ in range(tam_individuo)]
        for _ in range(tam_populacao)
    ]


# Inicialização com heurística: tenta colocar o máximo de itens possível
def populacao_heuristica(pesos, capacidade, tam_populacao):
    populacao = []
    for _ in range(tam_populacao):
        individuo = [0] * len(pesos)
        peso_acumulado = 0
        indices = list(range(len(pesos)))
        random.shuffle(indices)
        for i in indices:
            if peso_acumulado + pesos[i] <= capacidade:
                individuo[i] = 1
                peso_acumulado += pesos[i]
        populacao.append(individuo)
    return populacao


# Função principal do Algoritmo Genético
def algoritmo_genetico(
    pesos,
    valores,
    capacidade,
    tam_populacao,
    geracoes,
    crossover_fn,
    taxa_mutacao,
    tipo_init,
    usar_convergencia=False,
):

    n = len(pesos)

    # Inicializamos a população
    if tipo_init == "aleatoria":
        populacao = populacao_aleatoria(n, tam_populacao)
    else:
        populacao = populacao_heuristica(pesos, capacidade, tam_populacao)

    melhor_fitness = 0
    estagnado = 0
    for _ in range(geracoes):
        # Ordenamos a população pelo fitness
        populacao = sorted(
            populacao,
            key=lambda ind: fitness(ind, pesos, valores, capacidade),
            reverse=True,
        )

        nova_populacao = populacao[:2]  # Mantemos os 2 melhores (elitismo)

        while len(nova_populacao) < tam_populacao:
            # Seleção dos pais (entre os 10 melhores)
            pais = random.sample(populacao[:10], 2)

            # Cruzamos os pais
            filho = crossover_fn(pais[0], pais[1])

            # Mutamos o filho
            filho = mutar(filho, taxa_mutacao)

            nova_populacao.append(filho)

        populacao = nova_populacao

        # Critério de parada por convergência
        if usar_convergencia:
            atual_melhor = max(
                fitness(ind, pesos, valores, capacidade) for ind in populacao
            )
            if atual_melhor == melhor_fitness:
                estagnado += 1
            else:
                estagnado = 0
                melhor_fitness = atual_melhor
            if estagnado >= 10:  # Paramos se não melhorar em 10 gerações
                break

    melhor_individuo = max(
        populacao, key=lambda ind: fitness(ind, pesos, valores, capacidade)
    )
    score = fitness(melhor_individuo, pesos, valores, capacidade)
    return (melhor_individuo, score) if score > 0 else ([0] * n, 0)


# Configurações de operadores
crossovers = {
    "1_ponto": crossover_1p,
    "2_pontos": crossover_2p,
    "uniforme": crossover_uniforme,
}
mutacoes = {"baixa": 0.01, "media": 0.05, "alta": 0.1}
inicializacoes = ["aleatoria", "heuristica"]
criterios_parada = [False, True]  # False: gerações fixas, True: convergência


def experiment(number):
    weights, values, capacity = ler_instancia(DATA / f"knapsack_{number}.csv")
    target = optimum(weights, values, capacity)
    for name, crossover in crossovers.items():
        for level, rate in mutacoes.items():
            for init in inicializacoes:
                for stop in criterios_parada:
                    start = time.perf_counter()
                    solution, score = algoritmo_genetico(
                        weights, values, capacity, 50, 100, crossover, rate, init, stop
                    )
                    elapsed = time.perf_counter() - start
                    weight = sum(
                        w * bit for w, bit in zip(weights, solution, strict=True)
                    )
                    yield [
                        number,
                        name,
                        level,
                        init,
                        "convergencia" if stop else "fixo",
                        score,
                        weight,
                        capacity,
                        round(elapsed, 4),
                        target,
                        target - score,
                    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--instance", type=int, choices=range(1, 11))
    args = parser.parse_args()
    output = DATA / "resultados"
    output.mkdir(exist_ok=True)
    path = output / f"mochila_{args.instance or 'todas'}_{args.seed}.csv"
    random.seed(args.seed)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "Instancia",
                "Crossover",
                "Mutacao",
                "Inicializacao",
                "Criterio_Parada",
                "Valor",
                "Peso_Total",
                "Capacidade",
                "Tempo",
                "Otimo",
                "Diferenca",
            ]
        )
        for number in [args.instance] if args.instance else range(1, 11):
            rows = list(experiment(number))
            writer.writerows(rows)
            hits = sum(row[-1] == 0 for row in rows)
            print(
                f"Instância {number} | ótimo {rows[0][-2]} | {hits}/{len(rows)} atingiram o ótimo"
            )
    print(path)


if __name__ == "__main__":
    main()
