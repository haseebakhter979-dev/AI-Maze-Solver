"""
Unit tests verifying correctness, optimality, and edge-case handling
for BFS, DFS, UCS, Greedy Best-First Search, and A* Search.
"""

import unittest
from algorithms import bfs, dfs, ucs, greedy_best_first, astar, ALGORITHMS
from utils.maze_generator import (
    create_empty_grid,
    generate_recursive_backtracker_maze,
    generate_weighted_terrain_maze,
)


class TestSearchAlgorithms(unittest.TestCase):
    def setUp(self):
        # 5x5 grid with two routes:
        # Top route: longer (8 steps), bottom route: shorter (6 steps)
        self.grid = [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 1, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 0, 1, 0],
        ]
        self.start = (2, 0)
        self.goal = (2, 4)

    def test_all_algorithms_find_valid_path(self):
        for name, fn in ALGORITHMS.items():
            res = fn(self.grid, self.start, self.goal)
            self.assertTrue(res["found"], f"{name} failed to find a valid path")
            self.assertEqual(res["path"][0], self.start)
            self.assertEqual(res["path"][-1], self.goal)
            # Verify path continuity and no wall collisions
            for i in range(len(res["path"]) - 1):
                r1, c1 = res["path"][i]
                r2, c2 = res["path"][i + 1]
                self.assertEqual(abs(r1 - r2) + abs(c1 - c2), 1)
                self.assertNotEqual(self.grid[r2][c2], 1)

    def test_optimal_algorithms_find_shortest_unweighted_path(self):
        # Shortest path from (2,0) to (2,4):
        # (2,0)->(2,1)->(2,2)->(3,2)->(3,3)->(3,4)->(2,4) = 6 steps
        for fn in (bfs, ucs, astar):
            res = fn(self.grid, self.start, self.goal)
            self.assertEqual(res["path_length"], 6)

    def test_weighted_grid_optimality_ucs_and_astar(self):
        # Direct row 0 has weighted cells (cost 5 each), detour via row 2 costs 1 each
        weighted_grid = [
            [0, 2, 2, 0],
            [0, 1, 1, 0],
            [0, 0, 0, 0],
        ]
        s, g = (0, 0), (0, 3)
        # Direct path cost = 5 + 5 + 1 = 11; Detour path cost = 1 + 1 + 1 + 1 + 1 + 1 + 1 = 7
        for fn in (ucs, astar):
            res = fn(weighted_grid, s, g)
            self.assertTrue(res["found"])
            self.assertEqual(res["total_cost"], 7)

    def test_unreachable_goal(self):
        blocked_grid = [
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 0],
        ]
        for name, fn in ALGORITHMS.items():
            res = fn(blocked_grid, (0, 0), (2, 2))
            self.assertFalse(res["found"], f"{name} should report found=False when blocked")
            self.assertEqual(res["path"], [])

    def test_start_equals_goal(self):
        grid = create_empty_grid(4, 4)
        for name, fn in ALGORITHMS.items():
            res = fn(grid, (1, 1), (1, 1))
            self.assertTrue(res["found"])
            self.assertEqual(res["path"], [(1, 1)])
            self.assertEqual(res["path_length"], 0)

    def test_maze_generators(self):
        maze = generate_recursive_backtracker_maze(15, 15, (0, 0), (14, 14), seed=10)
        self.assertEqual(len(maze), 15)
        self.assertEqual(len(maze[0]), 15)
        self.assertEqual(maze[0][0], 0)
        self.assertEqual(maze[14][14], 0)


if __name__ == "__main__":
    unittest.main()
