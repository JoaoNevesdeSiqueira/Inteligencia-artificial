import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ed02codigo import maze
from ed03codigo import ag_mochila as bag


class SearchTests(unittest.TestCase):
    def test_routes(self):
        for number, distance in enumerate([32, 74, 146, 128, 500, 408], 1):
            grid, start, end = maze.load_maze(maze.maze_file(number))
            for name, search in maze.SEARCHES.items():
                with self.subTest(number=number, algorithm=name):
                    path, _, _ = search(grid, start, end)
                    self.assertEqual(path[-1], end)
                    self.assertEqual(len(set(path)), len(path))
                    for previous, cell in zip([start] + path, path):
                        self.assertIn(cell, maze.get_neighbors(previous, grid))
                    if name in ("BFS", "A*"):
                        self.assertEqual(len(path), distance)

    def test_no_route(self):
        for search in maze.SEARCHES.values():
            self.assertEqual(search(["S#E"], (0, 0), (0, 2))[0], [])

    def test_invalid_maze(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "maze.txt"
            for content in ("", "SS E", "S ", "S E\n#"):
                file.write_text(content)
                with self.assertRaises(ValueError):
                    maze.load_maze(file)


class KnapsackTests(unittest.TestCase):
    def test_optimum_and_feasibility(self):
        random.seed(42)
        for number, expected in enumerate(
            [973, 837, 723, 1963, 1354, 1915, 2380, 2869, 3164, 3461], 1
        ):
            data = bag.ler_instancia(bag.DATA / f"knapsack_{number}.csv")
            self.assertEqual(bag.optimum(*data), expected)
            weights, values, capacity = data
            for crossover in bag.crossovers.values():
                bits, score = bag.algoritmo_genetico(
                    *data, 15, 20, crossover, 0.05, "heuristica", True
                )
                self.assertEqual(len(bits), len(weights))
                self.assertLessEqual(
                    sum(w * b for w, b in zip(weights, bits)), capacity
                )
                self.assertEqual(score, sum(v * b for v, b in zip(values, bits)))
                self.assertLessEqual(score, expected)

    def test_no_item_fits(self):
        self.assertEqual(
            bag.algoritmo_genetico(
                [10], [9], 1, 5, 4, bag.crossover_1p, 0.1, "aleatoria"
            ),
            ([0], 0),
        )

    def test_each_item_used_once(self):
        self.assertEqual(bag.optimum([2, 3], [5, 6], 4), 6)

    def test_repeatability(self):
        def results():
            random.seed(42)
            return [row[:8] + row[9:] for row in bag.experiment(1)]

        first = results()
        self.assertEqual(len(first), 36)
        self.assertEqual(first, results())
