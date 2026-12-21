import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from game_ai_engine.grid import Grid
from game_ai_engine import pathfinding
from game_ai_engine.search import (TicTacToe, TakeAwayGame,
                                   best_tictactoe_move, minimax, negamax)
from game_ai_engine.mcts import MCTS
from game_ai_engine.vectors import Vec2, clamp, manhattan


class TestVectors(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(Vec2(1, 2) + Vec2(3, 4), Vec2(4, 6))
        self.assertEqual(Vec2(3, 4) - Vec2(1, 1), Vec2(2, 3))
        self.assertEqual(Vec2(1, 2) * 3, Vec2(3, 6))
        self.assertEqual(-Vec2(1, -2), Vec2(-1, 2))

    def test_length_normalize(self):
        self.assertAlmostEqual(Vec2(3, 4).length, 5.0)
        self.assertAlmostEqual(Vec2(3, 4).normalized().length, 1.0)
        self.assertEqual(Vec2(0, 0).normalized(), Vec2(0, 0))

    def test_dot_cross_clamp(self):
        self.assertEqual(Vec2(1, 0).dot(Vec2(0, 1)), 0)
        self.assertEqual(Vec2(1, 0).cross(Vec2(0, 1)), 1)
        self.assertAlmostEqual(Vec2(10, 0).clamped(4).length, 4.0)
        self.assertEqual(clamp(5, 0, 3), 3)
        self.assertEqual(manhattan((0, 0), (3, 4)), 7)

    def test_rotate_lerp(self):
        v = Vec2(1, 0).rotated(3.141592653589793 / 2)
        self.assertAlmostEqual(v.x, 0, places=6)
        self.assertAlmostEqual(v.y, 1, places=6)
        self.assertEqual(Vec2(0, 0).lerp(Vec2(10, 0), 0.5), Vec2(5, 0))


class TestGrid(unittest.TestCase):
    def test_neighbors_and_walls(self):
        g = Grid(3, 3, walls={(1, 0)})
        cells = [c for c, _ in g.neighbors((0, 0))]
        self.assertIn((0, 1), cells)
        self.assertNotIn((1, 0), cells)

    def test_flood_fill_blocked(self):
        g = Grid(3, 3, walls={(1, 0), (1, 1), (1, 2)})
        self.assertEqual(len(g.flood_fill((0, 0))), 3)

    def test_line_of_sight(self):
        g = Grid(5, 1, walls={(2, 0)})
        self.assertFalse(g.line_of_sight((0, 0), (4, 0)))
        self.assertTrue(Grid(5, 1).line_of_sight((0, 0), (4, 0)))

    def test_ascii_and_roundtrip(self):
        g = Grid.from_ascii(["...", ".#.", "..."])
        self.assertIn((1, 1), g.walls)
        g2 = Grid.from_dict(g.to_dict())
        self.assertEqual(g2.walls, g.walls)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Grid(0, 5)
        with self.assertRaises(ValueError):
            Grid(3, 3, walls={(9, 9)})


class TestPathfinding(unittest.TestCase):
    def setUp(self):
        self.grid = Grid(10, 10, walls={(5, y) for y in range(8)})

    def test_astar_finds_optimal(self):
        r = pathfinding.astar(self.grid, (0, 0), (9, 0))
        self.assertTrue(r.found)
        self.assertEqual(r.path[0], (0, 0))
        self.assertEqual(r.path[-1], (9, 0))
        # Must detour down to y=8: 9 right + 16 vertical = 25
        self.assertEqual(r.cost, 25)

    def test_all_algorithms_agree_on_open_grid(self):
        g = Grid(6, 6)
        for algo in ("astar", "dijkstra", "bfs"):
            r = pathfinding.find_path(g, (0, 0), (5, 5), algorithm=algo)
            self.assertEqual(r.cost, 10, algo)

    def test_unreachable(self):
        g = Grid(3, 3, walls={(1, 0), (1, 1), (1, 2)})
        r = pathfinding.astar(g, (0, 0), (2, 0))
        self.assertFalse(r.found)

    def test_weighted_costs(self):
        g = Grid(3, 2, costs={(1, 0): 10.0})
        r = pathfinding.dijkstra(g, (0, 0), (2, 0))
        self.assertEqual(r.cost, 4)  # detour via bottom row

    def test_diagonal(self):
        g = Grid(5, 5)
        r = pathfinding.astar(g, (0, 0), (4, 4), heuristic="chebyshev",
                              diagonal=True)
        self.assertEqual(r.length, 4)

    def test_flow_field_reaches_goal(self):
        field_map = pathfinding.flow_field(self.grid, (9, 9))
        cell, steps = (0, 0), 0
        while cell != (9, 9) and steps < 100:
            cell = field_map[cell]
            steps += 1
        self.assertEqual(cell, (9, 9))

    def test_smooth_path(self):
        g = Grid(6, 6)
        path = [(i, i) for i in range(6)]
        self.assertEqual(pathfinding.smooth_path(g, path), [(0, 0), (5, 5)])

    def test_unknown_algorithm(self):
        with self.assertRaises(ValueError):
            pathfinding.find_path(self.grid, (0, 0), (1, 1), algorithm="nope")


class TestSearch(unittest.TestCase):
    def test_tictactoe_winning_move(self):
        self.assertEqual(best_tictactoe_move("XX.OO....").move, 2)

    def test_tictactoe_blocks(self):
        # O to move must block X at 2
        self.assertEqual(best_tictactoe_move("XX..O....").move, 2)

    def test_tictactoe_never_loses_as_second(self):
        game = TicTacToe()
        state = "X........"
        result = minimax(game, state, depth=9)
        self.assertGreaterEqual(result.score, 0)  # draw or better for O

    def test_alpha_beta_expands_less(self):
        game = TicTacToe()
        plain = minimax(game, ".........", depth=9, alpha_beta=False)
        pruned = minimax(game, ".........", depth=9, alpha_beta=True)
        self.assertLess(pruned.nodes, plain.nodes)
        self.assertEqual(plain.score, pruned.score)

    def test_negamax_takeaway(self):
        game = TakeAwayGame(max_take=3)
        # 4 tokens: take any -> opponent faces 1..3 and takes last, so losing;
        # 5 tokens: take 1 -> opponent faces 4 (losing) so winning.
        self.assertLess(negamax(game, (4, 1), depth=10).score, 0)
        result = negamax(game, (5, 1), depth=10)
        self.assertGreater(result.score, 0)
        self.assertEqual(result.move, 1)

    def test_mcts_finds_winning_move(self):
        game = TicTacToe()
        move, stats = MCTS(game, iterations=600, seed=3).search("XX.OO....")
        self.assertEqual(move, 2)
        self.assertIn(2, stats)

    def test_mcts_terminal(self):
        move, _ = MCTS(TicTacToe(), iterations=10, seed=1).search("XXXOO....")
        self.assertIsNone(move)


if __name__ == "__main__":
    unittest.main()
