import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from game_ai_engine import GameAIEngine
from game_ai_engine.cli import main as cli_main
from game_ai_engine.genetic import GeneticAlgorithm, sphere_fitness
from game_ai_engine.markov import MarkovChain, OpponentModel
from game_ai_engine.neural import MLP, XOR_DATASET
from game_ai_engine.persistence import (load_grid, load_json, load_network,
                                        save_grid, save_json, save_network)
from game_ai_engine.grid import Grid
from game_ai_engine.procedural import (bsp_dungeon, cellular_cave,
                                       heightmap_to_grid,
                                       largest_open_region, value_noise)
from game_ai_engine.reporting import Report, benchmark
from game_ai_engine.validation import (validate_board, validate_context,
                                       validate_grid_request)


class TestGenetic(unittest.TestCase):
    def test_evolution_improves(self):
        ga = GeneticAlgorithm(sphere_fitness, genome_length=5, low=-5, high=5,
                              population_size=40, seed=11)
        result = ga.evolve(60)
        self.assertGreater(result.best.fitness, -1.0)
        self.assertEqual(result.history, sorted(result.history))  # elitism
        self.assertEqual(len(result.history), 61)

    def test_mutation_bounds(self):
        ga = GeneticAlgorithm(sphere_fitness, 4, low=0, high=1,
                              mutation_rate=1.0, seed=2)
        for gene in ga.mutate([0.5] * 4):
            self.assertTrue(0 <= gene <= 1)

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            GeneticAlgorithm(sphere_fitness, 0)


class TestNeural(unittest.TestCase):
    def test_learns_xor(self):
        net = MLP([2, 8, 1], learning_rate=0.5, seed=5)
        loss = net.train(XOR_DATASET, epochs=1200, seed=5)
        self.assertLess(loss, 0.05)
        for inputs, targets in XOR_DATASET:
            self.assertAlmostEqual(net.predict(inputs)[0], targets[0],
                                   delta=0.25)

    def test_serialization_roundtrip(self):
        net = MLP([3, 4, 2], seed=1)
        clone = MLP.from_dict(net.to_dict())
        self.assertEqual(net.predict([0.1, 0.2, 0.3]),
                         clone.predict([0.1, 0.2, 0.3]))

    def test_input_validation(self):
        net = MLP([2, 2, 1])
        with self.assertRaises(ValueError):
            net.predict([1.0])


class TestMarkov(unittest.TestCase):
    def test_predicts_pattern(self):
        chain = MarkovChain(order=1, seed=1)
        chain.train(["rock", "paper"] * 20)
        self.assertEqual(chain.predict(["rock"]), "paper")
        self.assertAlmostEqual(chain.probabilities(["rock"])["paper"], 1.0)

    def test_generate_and_accuracy(self):
        chain = MarkovChain(order=1, seed=1).train([1, 2, 1, 2, 1, 2])
        self.assertEqual(chain.generate([1], 5), [1, 2, 1, 2, 1])
        self.assertEqual(chain.accuracy([1, 2, 1, 2]), 1.0)

    def test_opponent_counter(self):
        model = OpponentModel(seed=1)
        model.observe_many(["rock", "paper"] * 5 + ["rock"])
        self.assertEqual(model.predict_next(), "paper")
        self.assertEqual(model.suggest_counter(), "scissors")


class TestProcedural(unittest.TestCase):
    def test_cave_border_and_region(self):
        cave = cellular_cave(30, 20, seed=4)
        for x in range(30):
            self.assertIn((x, 0), cave.walls)
            self.assertIn((x, 19), cave.walls)
        self.assertGreater(len(largest_open_region(cave)), 20)

    def test_cave_deterministic(self):
        a = cellular_cave(20, 12, seed=9)
        b = cellular_cave(20, 12, seed=9)
        self.assertEqual(a.walls, b.walls)

    def test_bsp_dungeon_connected_rooms(self):
        grid, rooms = bsp_dungeon(48, 32, seed=3)
        self.assertGreaterEqual(len(rooms), 4)
        region = largest_open_region(grid)
        open_cells = {(x, y) for y in range(32) for x in range(48)
                      if grid.passable((x, y))}
        self.assertEqual(region, open_cells)  # corridors connect everything

    def test_value_noise_range(self):
        hm = value_noise(24, 16, seed=2)
        self.assertEqual(len(hm), 16)
        for row in hm:
            for v in row:
                self.assertTrue(0.0 <= v <= 1.0)
        grid = heightmap_to_grid(hm, water_level=0.4)
        self.assertEqual((grid.width, grid.height), (24, 16))


class TestValidationPersistenceReporting(unittest.TestCase):
    def test_grid_validation(self):
        self.assertTrue(validate_grid_request(5, 5, (0, 0), (4, 4)).ok)
        bad = validate_grid_request(5, 5, (0, 0), (9, 9), walls={(0, 0)})
        self.assertFalse(bad.ok)
        self.assertGreaterEqual(len(bad.errors), 2)

    def test_board_validation(self):
        self.assertTrue(validate_board("XX.OO....").ok)
        self.assertFalse(validate_board("XX").ok)
        self.assertFalse(validate_board("OOO......").ok)

    def test_context_validation(self):
        self.assertFalse(validate_context({"a": float("nan")}).ok)
        self.assertFalse(validate_context({}, required=["x"]).ok)

    def test_persistence_roundtrips(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.json")
            save_json({"a": [1, 2]}, path)
            self.assertEqual(load_json(path), {"a": [1, 2]})
            gpath = os.path.join(tmp, "grid.json")
            save_grid(Grid(4, 4, walls={(1, 1)}), gpath)
            self.assertEqual(load_grid(gpath).walls, {(1, 1)})
            npath = os.path.join(tmp, "net.json")
            net = MLP([2, 3, 1], seed=7)
            save_network(net, npath)
            self.assertEqual(load_network(npath).predict([0, 1]),
                             net.predict([0, 1]))

    def test_report_formats(self):
        report = Report().add("stats", {"wins": 3}).add("notes", ["a", "b"])
        parsed = json.loads(report.to_json())
        self.assertEqual(parsed["sections"]["stats"]["wins"], 3)
        self.assertIn("## stats", report.to_markdown())

    def test_benchmark(self):
        result = benchmark(lambda: sum(range(100)), repeats=3)
        self.assertEqual(result["result"], 4950)
        self.assertGreaterEqual(result["mean_s"], result["min_s"])


class TestEngineAndCLI(unittest.TestCase):
    def test_engine_path_and_move(self):
        engine = GameAIEngine(seed=42)
        result = engine.find_path(10, 10, (0, 0), (9, 9),
                                  walls={(5, y) for y in range(8)})
        self.assertTrue(result.found)
        self.assertEqual(engine.best_tictactoe_move("XX.OO...."), 2)
        self.assertEqual(engine.stats["paths_found"], 1)

    def test_engine_decisions(self):
        engine = GameAIEngine(seed=1)
        self.assertEqual(engine.behavior_action(
            {"health": 90, "enemy_distance": 1}), "attack")
        self.assertGreater(engine.aggression(1, 90),
                           engine.aggression(40, 90))
        self.assertEqual(engine.plan({"inside": True}).names[0], "get_key")

    def test_engine_validation_errors(self):
        engine = GameAIEngine()
        with self.assertRaises(ValueError):
            engine.find_path(5, 5, (0, 0), (99, 99))
        with self.assertRaises(ValueError):
            engine.best_tictactoe_move("bad")

    def test_engine_report_and_snapshot(self):
        engine = GameAIEngine(seed=3)
        report = engine.report()
        self.assertIn("inventory", report.sections)
        self.assertEqual(engine.snapshot()["seed"], 3)

    def test_engine_evolve_and_xor(self):
        engine = GameAIEngine(seed=8)
        evolved = engine.evolve(generations=25, genome_length=4)
        self.assertGreater(evolved.best.fitness, evolved.history[0] - 1e-9)
        xor = engine.train_xor(epochs=600)
        self.assertEqual(len(xor["predictions"]), 4)

    def test_cli_commands(self):
        self.assertEqual(cli_main(["--seed", "1", "inventory"]), 0)
        self.assertEqual(cli_main(["tictactoe", "--board", "XX.OO...."]), 0)
        self.assertEqual(cli_main(["plan", "--goal", "inside"]), 0)
        self.assertEqual(cli_main(["fuzzy", "--distance", "2"]), 0)
        self.assertEqual(cli_main(["pathfind", "--goal", "3,3",
                                   "--width", "4", "--height", "4"]), 0)

    def test_cli_report_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "report.json")
            self.assertEqual(cli_main(["report", "--output", out]), 0)
            self.assertIn("sections", load_json(out))


if __name__ == "__main__":
    unittest.main()
