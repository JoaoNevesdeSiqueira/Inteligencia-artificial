"""Compare graph searches on the six bundled mazes."""

import heapq
import time
import tracemalloc
from collections import deque
from functools import wraps
from pathlib import Path


def load_maze(path):
    maze = Path(path).read_text(encoding="utf-8").splitlines()
    if not maze or any(len(row) != len(maze[0]) for row in maze):
        raise ValueError("Labirinto vazio ou com linhas de tamanhos diferentes.")
    points = {}
    for marker in "SE":
        matches = [
            (y, x)
            for y, row in enumerate(maze)
            for x, cell in enumerate(row)
            if cell == marker
        ]
        if len(matches) != 1:
            raise ValueError(f"Esperado exatamente um marcador {marker}.")
        points[marker] = matches[0]
    return maze, points["S"], points["E"]


def get_neighbors(pos, maze):
    y, x = pos
    neighbors = []
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        ny, nx = y + dy, x + dx
        if (
            0 <= ny < len(maze)
            and 0 <= nx < len(maze[0])
            and maze[ny][nx] in [" ", "E"]
        ):
            neighbors.append((ny, nx))
    return neighbors


def reconstruct_path(came_from, end):
    path = []
    curr = end
    while curr in came_from:
        path.append(curr)
        curr = came_from[curr]
    path.reverse()
    return path


def measure(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        tracemalloc.start()
        try:
            start = time.perf_counter()
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            return result, elapsed, tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    return wrapper


@measure
def bfs(maze, start, end):
    queue = deque([start])
    came_from = {}
    visited = {start}
    while queue:
        current = queue.popleft()
        if current == end:
            return reconstruct_path(came_from, end)
        for neighbor in get_neighbors(current, maze):
            if neighbor not in visited:
                visited.add(neighbor)
                came_from[neighbor] = current
                queue.append(neighbor)
    return []


@measure
def dfs(maze, start, end):
    stack = [start]
    came_from = {}
    visited = {start}
    while stack:
        current = stack.pop()
        if current == end:
            return reconstruct_path(came_from, end)
        for neighbor in get_neighbors(current, maze):
            if neighbor not in visited:
                visited.add(neighbor)
                came_from[neighbor] = current
                stack.append(neighbor)
    return []


def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


@measure
def astar(maze, start, end):
    open_set = [(0, start)]
    came_from = {}
    g_score = {start: 0}
    while open_set:
        _, current = heapq.heappop(open_set)
        if current == end:
            return reconstruct_path(came_from, end)
        for neighbor in get_neighbors(current, maze):
            tentative_g = g_score[current] + 1
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                priority = tentative_g + heuristic(neighbor, end)
                heapq.heappush(open_set, (priority, neighbor))
                came_from[neighbor] = current
    return []


@measure
def greedy(maze, start, end):
    open_set = [(heuristic(start, end), start)]
    came_from = {}
    visited = {start}
    while open_set:
        _, current = heapq.heappop(open_set)
        if current == end:
            return reconstruct_path(came_from, end)
        for neighbor in get_neighbors(current, maze):
            if neighbor not in visited:
                visited.add(neighbor)
                heapq.heappush(open_set, (heuristic(neighbor, end), neighbor))
                came_from[neighbor] = current
    return []


SEARCHES = {"BFS": bfs, "DFS": dfs, "A*": astar, "Gulosa": greedy}


def maze_file(number):
    return Path(__file__).parent / f"labirinto{number}" / f"maze{number}.txt"


def run(number):
    path = maze_file(number)
    data = load_maze(path)
    print(path.name)
    for name, search in SEARCHES.items():
        route, elapsed, peak = search(*data)
        steps = f"{len(route)} passos" if route else "sem caminho"
        print(
            f"{name:7} {steps:16} {elapsed * 1000:8.3f} ms | pico {peak / 1024:.2f} KiB"
        )


if __name__ == "__main__":
    for number in range(1, 7):
        run(number)
