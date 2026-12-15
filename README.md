# ![Inteligência artificial](docs/img/cover.svg)

[English](README.en.md) · [Testes](https://github.com/JoaoNevesdeSiqueira/Inteligencia-artificial/actions/workflows/test.yml)

A linha na capa segue os 32 passos que a busca em largura encontrou no [primeiro labirinto](ed02codigo/labirinto1/maze1.txt). Neste projeto da faculdade, comparei quatro estratégias de busca e testei um algoritmo genético para escolher itens de uma mochila com limite de peso.

## Labirintos

Com Python 3.10 ou mais recente, execute na raiz do repositório. Os dois experimentos usam apenas a biblioteca padrão.

```bash
python ed02codigo/maze.py
```

A [implementação](ed02codigo/maze.py) compara busca em largura (BFS), profundidade (DFS), A* e busca gulosa. Cada movimento horizontal ou vertical custa um passo. A* e a busca gulosa usam a distância de Manhattan.

| Labirinto | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Passos até a saída | 32 | 74 | 146 | 128 | 500 | 408 |

Os quatro métodos empataram em número de passos nesses mapas. Em outros mapas, DFS e busca gulosa podem encontrar caminhos mais longos. O terminal também mostra tempo e pico de memória rastreada pelo Python durante cada busca.

## Problema da mochila

O [algoritmo genético](ed03codigo/ag_mochila.py) combina três cruzamentos, três taxas de mutação, duas formas de iniciar a população e dois critérios de parada. Cada item pode entrar na mochila uma única vez.

```bash
python ed03codigo/ag_mochila.py --seed 42
```

Comparei as 36 configurações em cada uma das dez instâncias com o valor ótimo calculado por programação dinâmica. Em uma execução com Python 3.13 e semente 42, **250 de 360 tentativas** atingiram o ótimo.

| Instância | Itens | Capacidade | Valor ótimo | Configurações que atingiram o ótimo |
| --- | ---: | ---: | ---: | ---: |
| 1 | 5 | 50 | 973 | 36 de 36 |
| 5 | 12 | 120 | 1.354 | 30 de 36 |
| 10 | 30 | 300 | 3.461 | 4 de 36 |

Uma única semente permite reproduzir o teste. Para comparar a estabilidade das configurações, repita com outras sementes. A opção `--instance 10` executa só a última instância e reinicia a sequência aleatória.

Os novos CSVs ficam em `ed03codigo/resultados/`. A coluna `Diferenca` mostra quanto faltou para atingir o ótimo. O [CSV do trabalho original](ed03codigo/resultados_ag_mochila.csv) permanece separado.

## Testes

```bash
python -m unittest -v
```

Os testes conferem os caminhos, mapas inválidos, limites de peso, valores ótimos e repetição dos resultados com a mesma semente.

## Trabalhos da faculdade

[Relatório dos labirintos](ed02relatorio.pdf/Relatorio_Lab_Joao_Neves.pdf) · [Relatório da mochila](ed03relatorio.pdf/Ed_3%20Joao%20Neves.pdf) · [Primeira resenha](ed01artigo.pdf/Resenha%20Joaosiqueira.pdf) · [Resenha final](ed04resenha.pdf/Ed_4%20Joao%20Neves.pdf)

Os relatórios registram a versão acadêmica. A versão atual mede o pico de memória com `tracemalloc` e verifica a convergência depois de avaliar também os novos indivíduos.
