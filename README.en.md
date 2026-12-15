# ![Artificial intelligence](docs/img/cover-en.svg)

[Português](README.md) · [Tests](https://github.com/JoaoNevesdeSiqueira/Inteligencia-artificial/actions/workflows/test.yml)

The cover traces the 32 moves found by breadth-first search in the [first maze](ed02codigo/labirinto1/maze1.txt). This coursework compares four search strategies and explores genetic optimization for the 0/1 knapsack problem.

## Run the experiments

Use Python 3.10 or later from the repository root. Both experiments use only the standard library.

```bash
python ed02codigo/maze.py
python ed03codigo/ag_mochila.py --seed 42
python -m unittest -v
```

[The maze solver](ed02codigo/maze.py) compares BFS, DFS, A* and greedy best-first search. All four found paths of 32, 74, 146, 128, 500 and 408 moves on the six supplied maps. The program reports elapsed time and peak traced Python memory.

[The genetic algorithm](ed03codigo/ag_mochila.py) tests 36 configurations per instance and compares each result with a dynamic programming optimum. In a full run on Python 3.13 with seed 42, 250 of 360 trials reached the optimum. Repeat with other seeds to assess variability.

Use `--instance 10` for a single instance with a fresh random sequence. New CSV files go to `ed03codigo/resultados/`. The [original results](ed03codigo/resultados_ag_mochila.csv) and [coursework reports](README.md#trabalhos-da-faculdade) are preserved.
