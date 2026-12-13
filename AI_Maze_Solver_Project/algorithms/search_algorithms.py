"""
Implementation of Uninformed and Informed AI State-Space Search Algorithms.
Algorithms included:
1. Breadth-First Search (BFS)
2. Depth-First Search (DFS)
3. Uniform-Cost Search (UCS)
4. Greedy Best-First Search
5. A* Search
"""

import heapq
import time
from collections import deque
from typing import Callable, Dict, List, Optional, Set, Tuple

Coord = Tuple[int, int]
Grid = List[List[int]]  # 0 = open, 1 = wall, 2 = weighted cell (optional higher cost)


def manhattan_distance(a: Coord, b: Coord) -> int:
    """Admissible heuristic for 4-directional grid movement."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean_distance(a: Coord, b: Coord) -> float:
    """Alternative heuristic (admissible when unit step cost >= 1)."""
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


HEURISTICS: Dict[str, Callable[[Coord, Coord], float]] = {
    "Manhattan Distance": manhattan_distance,
    "Euclidean Distance": euclidean_distance,
}


def get_neighbors(grid: Grid, node: Coord) -> List[Coord]:
    """
    Returns valid walkable neighbors in 4 directions: Up, Down, Left, Right.
    Cell values:
      0 -> Open cell (cost = 1)
      1 -> Wall / Obstacle (impassable)
      2 -> Weighted / Rough terrain cell (cost = 5)
    """
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    r, c = node
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Up, Down, Left, Right
    neighbors: List[Coord] = []

    for dr, dc in directions:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != 1:
            neighbors.append((nr, nc))
    return neighbors


def get_step_cost(grid: Grid, to_node: Coord) -> int:
    """Returns movement cost into `to_node`. Open cell = 1, Weighted cell = 5."""
    r, c = to_node
    return 5 if grid[r][c] == 2 else 1


def reconstruct_path(came_from: Dict[Coord, Optional[Coord]], start: Coord, goal: Coord) -> List[Coord]:
    """Reconstructs the path from start to goal using parent pointers."""
    if goal not in came_from:
        return []
    path: List[Coord] = []
    curr: Optional[Coord] = goal
    while curr is not None:
        path.append(curr)
        curr = came_from[curr]
    path.reverse()
    return path if path and path[0] == start else []


def compute_path_cost(grid: Grid, path: List[Coord]) -> int:
    """Computes total accumulated path cost (excluding start cell entry cost)."""
    if len(path) <= 1:
        return 0
    return sum(get_step_cost(grid, step) for step in path[1:])


def _format_result(
    found: bool,
    path: List[Coord],
    explored_order: List[Coord],
    frontier_snapshots: List[List[Coord]],
    start_time: float,
    grid: Grid,
    algorithm_name: str,
) -> Dict:
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    path_steps = max(0, len(path) - 1) if found else 0
    total_cost = compute_path_cost(grid, path) if found else 0
    return {
        "algorithm": algorithm_name,
        "found": found,
        "path": path,
        "path_length": path_steps,
        "total_cost": total_cost,
        "explored_order": explored_order,
        "explored_count": len(explored_order),
        "frontier_snapshots": frontier_snapshots,
        "execution_time_ms": round(elapsed_ms, 4),
    }


def bfs(
    grid: Grid,
    start: Coord,
    goal: Coord,
    heuristic: Optional[Callable[[Coord, Coord], float]] = None,
) -> Dict:
    """
    Breadth-First Search (BFS):
    Explores level by level using a FIFO queue.
    Guarantees shortest path in terms of step count on unweighted grids.
    """
    start_time = time.perf_counter()
    if start == goal:
        return _format_result(True, [start], [start], [[]], start_time, grid, "Breadth-First Search (BFS)")

    queue: deque[Coord] = deque([start])
    came_from: Dict[Coord, Optional[Coord]] = {start: None}
    visited: Set[Coord] = {start}
    explored_order: List[Coord] = []
    frontier_snapshots: List[List[Coord]] = []

    while queue:
        current = queue.popleft()
        explored_order.append(current)

        if current == goal:
            frontier_snapshots.append(list(queue))
            path = reconstruct_path(came_from, start, goal)
            return _format_result(True, path, explored_order, frontier_snapshots, start_time, grid, "Breadth-First Search (BFS)")

        for neighbor in get_neighbors(grid, current):
            if neighbor not in visited:
                visited.add(neighbor)
                came_from[neighbor] = current
                queue.append(neighbor)

        frontier_snapshots.append(list(queue))

    return _format_result(False, [], explored_order, frontier_snapshots, start_time, grid, "Breadth-First Search (BFS)")


def dfs(
    grid: Grid,
    start: Coord,
    goal: Coord,
    heuristic: Optional[Callable[[Coord, Coord], float]] = None,
) -> Dict:
    """
    Depth-First Search (DFS):
    Explores deeply along branches using a LIFO stack before backtracking.
    Complete on finite grids with cycle checking, but not guaranteed optimal.
    """
    start_time = time.perf_counter()
    if start == goal:
        return _format_result(True, [start], [start], [[]], start_time, grid, "Depth-First Search (DFS)")

    stack: List[Coord] = [start]
    came_from: Dict[Coord, Optional[Coord]] = {start: None}
    visited: Set[Coord] = set()
    explored_order: List[Coord] = []
    frontier_snapshots: List[List[Coord]] = []

    while stack:
        current = stack.pop()
        if current in visited:
            continue

        visited.add(current)
        explored_order.append(current)

        if current == goal:
            frontier_snapshots.append(list(stack))
            path = reconstruct_path(came_from, start, goal)
            return _format_result(True, path, explored_order, frontier_snapshots, start_time, grid, "Depth-First Search (DFS)")

        # Reverse neighbors so Up/Down/Left/Right priority feels natural when popped
        for neighbor in reversed(get_neighbors(grid, current)):
            if neighbor not in visited:
                if neighbor not in came_from:
                    came_from[neighbor] = current
                stack.append(neighbor)

        frontier_snapshots.append(list(stack))

    return _format_result(False, [], explored_order, frontier_snapshots, start_time, grid, "Depth-First Search (DFS)")


def ucs(
    grid: Grid,
    start: Coord,
    goal: Coord,
    heuristic: Optional[Callable[[Coord, Coord], float]] = None,
) -> Dict:
    """
    Uniform-Cost Search (UCS):
    Expands the frontier node with the lowest accumulated path cost g(n).
    Optimal for any non-negative step costs (both uniform and weighted grids).
    """
    start_time = time.perf_counter()
    if start == goal:
        return _format_result(True, [start], [start], [[]], start_time, grid, "Uniform-Cost Search (UCS)")

    counter = 0
    pq: List[Tuple[int, int, Coord]] = [(0, counter, start)]
    came_from: Dict[Coord, Optional[Coord]] = {start: None}
    cost_so_far: Dict[Coord, int] = {start: 0}
    explored: Set[Coord] = set()
    explored_order: List[Coord] = []
    frontier_snapshots: List[List[Coord]] = []

    while pq:
        curr_cost, _, current = heapq.heappop(pq)
        if current in explored:
            continue

        explored.add(current)
        explored_order.append(current)

        if current == goal:
            frontier_snapshots.append([item[2] for item in pq])
            path = reconstruct_path(came_from, start, goal)
            return _format_result(True, path, explored_order, frontier_snapshots, start_time, grid, "Uniform-Cost Search (UCS)")

        for neighbor in get_neighbors(grid, current):
            new_cost = curr_cost + get_step_cost(grid, neighbor)
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current
                counter += 1
                heapq.heappush(pq, (new_cost, counter, neighbor))

        frontier_snapshots.append([item[2] for item in pq])

    return _format_result(False, [], explored_order, frontier_snapshots, start_time, grid, "Uniform-Cost Search (UCS)")


def greedy_best_first(
    grid: Grid,
    start: Coord,
    goal: Coord,
    heuristic: Optional[Callable[[Coord, Coord], float]] = None,
) -> Dict:
    """
    Greedy Best-First Search:
    Expands the node that appears closest to the goal according to h(n).
    Fast in open spaces, but neither optimal nor immune to dead-end traps.
    """
    start_time = time.perf_counter()
    h_func = heuristic or manhattan_distance
    if start == goal:
        return _format_result(True, [start], [start], [[]], start_time, grid, "Greedy Best-First Search")

    counter = 0
    pq: List[Tuple[float, int, Coord]] = [(h_func(start, goal), counter, start)]
    came_from: Dict[Coord, Optional[Coord]] = {start: None}
    visited: Set[Coord] = {start}
    explored_order: List[Coord] = []
    frontier_snapshots: List[List[Coord]] = []

    while pq:
        _, _, current = heapq.heappop(pq)
        explored_order.append(current)

        if current == goal:
            frontier_snapshots.append([item[2] for item in pq])
            path = reconstruct_path(came_from, start, goal)
            return _format_result(True, path, explored_order, frontier_snapshots, start_time, grid, "Greedy Best-First Search")

        for neighbor in get_neighbors(grid, current):
            if neighbor not in visited:
                visited.add(neighbor)
                came_from[neighbor] = current
                counter += 1
                heapq.heappush(pq, (h_func(neighbor, goal), counter, neighbor))

        frontier_snapshots.append([item[2] for item in pq])

    return _format_result(False, [], explored_order, frontier_snapshots, start_time, grid, "Greedy Best-First Search")


def astar(
    grid: Grid,
    start: Coord,
    goal: Coord,
    heuristic: Optional[Callable[[Coord, Coord], float]] = None,
) -> Dict:
    """
    A* Search:
    Evaluates nodes using f(n) = g(n) + h(n).
    Optimal and optimally efficient when h(n) is admissible and consistent.
    """
    start_time = time.perf_counter()
    h_func = heuristic or manhattan_distance
    if start == goal:
        return _format_result(True, [start], [start], [[]], start_time, grid, "A* Search")

    counter = 0
    pq: List[Tuple[float, int, Coord]] = [(h_func(start, goal), counter, start)]
    came_from: Dict[Coord, Optional[Coord]] = {start: None}
    g_score: Dict[Coord, int] = {start: 0}
    explored: Set[Coord] = set()
    explored_order: List[Coord] = []
    frontier_snapshots: List[List[Coord]] = []

    while pq:
        _, _, current = heapq.heappop(pq)
        if current in explored:
            continue

        explored.add(current)
        explored_order.append(current)

        if current == goal:
            frontier_snapshots.append([item[2] for item in pq])
            path = reconstruct_path(came_from, start, goal)
            return _format_result(True, path, explored_order, frontier_snapshots, start_time, grid, "A* Search")

        for neighbor in get_neighbors(grid, current):
            tentative_g = g_score[current] + get_step_cost(grid, neighbor)
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                came_from[neighbor] = current
                f_score = tentative_g + h_func(neighbor, goal)
                counter += 1
                heapq.heappush(pq, (f_score, counter, neighbor))

        frontier_snapshots.append([item[2] for item in pq])

    return _format_result(False, [], explored_order, frontier_snapshots, start_time, grid, "A* Search")


ALGORITHMS: Dict[str, Callable] = {
    "Breadth-First Search (BFS)": bfs,
    "Depth-First Search (DFS)": dfs,
    "Uniform-Cost Search (UCS)": ucs,
    "Greedy Best-First Search": greedy_best_first,
    "A* Search": astar,
}
