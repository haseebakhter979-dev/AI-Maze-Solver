"""
Maze Generation Utilities for 2D Grid State-Space Search.
Cell Encoding:
  0 = Open cell (step cost = 1)
  1 = Wall / Obstacle (impassable)
  2 = Weighted cell / Rough terrain (step cost = 5, optional feature for UCS / A*)
"""

import random
from typing import List, Optional, Tuple

Coord = Tuple[int, int]
Grid = List[List[int]]


def create_empty_grid(rows: int, cols: int) -> Grid:
    """Creates an empty grid filled with open cells (0)."""
    return [[0 for _ in range(cols)] for _ in range(rows)]


def generate_random_obstacles(
    rows: int,
    cols: int,
    start: Coord,
    goal: Coord,
    wall_density: float = 0.28,
    seed: Optional[int] = None,
) -> Grid:
    """Generates a random obstacle map while keeping start and goal open."""
    rng = random.Random(seed)
    grid = create_empty_grid(rows, cols)
    for r in range(rows):
        for c in range(cols):
            if (r, c) in (start, goal):
                continue
            if rng.random() < wall_density:
                grid[r][c] = 1
    return grid


def generate_recursive_backtracker_maze(
    rows: int,
    cols: int,
    start: Coord,
    goal: Coord,
    braid_prob: float = 0.15,
    seed: Optional[int] = None,
) -> Grid:
    """
    Generates a classic structured labyrinth using randomized DFS (Recursive Backtracker).
    Includes an optional `braid_prob` to remove a small fraction of dead-end walls so
    multiple paths exist—ideal for comparing optimal vs. non-optimal algorithms!
    """
    rng = random.Random(seed)
    grid = [[1 for _ in range(cols)] for _ in range(rows)]

    # Start carving from an odd-aligned anchor near `start`
    sr = start[0] if start[0] % 2 == 1 else max(1, min(rows - 2, start[0] + 1))
    sc = start[1] if start[1] % 2 == 1 else max(1, min(cols - 2, start[1] + 1))
    if rows < 3 or cols < 3:
        grid = create_empty_grid(rows, cols)
        return grid

    stack: List[Coord] = [(sr, sc)]
    grid[sr][sc] = 0

    while stack:
        r, c = stack[-1]
        directions = [(-2, 0), (2, 0), (0, -2), (0, 2)]
        rng.shuffle(directions)
        carved = False
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1:
                grid[r + dr // 2][c + dc // 2] = 0
                grid[nr][nc] = 0
                stack.append((nr, nc))
                carved = True
                break
        if not carved:
            stack.pop()

    # Add occasional loops (braiding) to create alternative routes of varying lengths
    if braid_prob > 0:
        for r in range(1, rows - 1):
            for c in range(1, cols - 1):
                if grid[r][c] == 1 and rng.random() < braid_prob:
                    # Only open walls that connect two open cells cleanly
                    horizontal_open = grid[r][c - 1] == 0 and grid[r][c + 1] == 0
                    vertical_open = grid[r - 1][c] == 0 and grid[r + 1][c] == 0
                    if horizontal_open or vertical_open:
                        grid[r][c] = 0

    # Guarantee start and goal and at least one adjacent cell around each are open
    for pt in (start, goal):
        pr, pc = pt
        grid[pr][pc] = 0
        neighbors = [(pr - 1, pc), (pr + 1, pc), (pr, pc - 1), (pr, pc + 1)]
        valid_neighbors = [(nr, nc) for nr, nc in neighbors if 0 <= nr < rows and 0 <= nc < cols]
        if valid_neighbors and all(grid[nr][nc] == 1 for nr, nc in valid_neighbors):
            nr, nc = rng.choice(valid_neighbors)
            grid[nr][nc] = 0

    return grid


def generate_weighted_terrain_maze(
    rows: int,
    cols: int,
    start: Coord,
    goal: Coord,
    wall_density: float = 0.22,
    weight_density: float = 0.20,
    seed: Optional[int] = None,
) -> Grid:
    """
    Generates a grid with both walls (cost = inf) and weighted terrain cells (cost = 5).
    Useful for demonstrating how UCS and A* avoid costly terrain while BFS ignores weights.
    """
    rng = random.Random(seed)
    grid = create_empty_grid(rows, cols)
    for r in range(rows):
        for c in range(cols):
            if (r, c) in (start, goal):
                continue
            roll = rng.random()
            if roll < wall_density:
                grid[r][c] = 1
            elif roll < wall_density + weight_density:
                grid[r][c] = 2
    return grid
