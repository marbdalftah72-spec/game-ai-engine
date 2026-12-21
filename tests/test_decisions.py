import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from game_ai_engine import behavior_tree as bt
from game_ai_engine.fsm import StateMachine, guard_agent_machine
from game_ai_engine.fuzzy import (aggression_system, left_shoulder,
                                  right_shoulder, triangular)
from game_ai_engine.goap import default_actions, default_start, plan
from game_ai_engine.steering import (Agent, arrive, flee, flock_step, seek)
from game_ai_engine.utility import survival_brain, logistic, bell
from game_ai_engine.vectors import Vec2


class TestFSM(unittest.TestCase):
    def test_basic_transitions_and_history(self):
        fsm = StateMachine("idle")
        fsm.add_transition("idle", "start", "run")
        fsm.add_transition("run", "stop", "idle")
        fsm.start()
        self.assertTrue(fsm.fire("start"))
        self.assertEqual(fsm.current, "run")
        self.assertFalse(fsm.fire("start"))
        self.assertTrue(fsm.fire("stop"))
        self.assertEqual(fsm.history, ["idle", "run", "idle"])

    def test_guard_blocks(self):
        ctx = {"ready": False}
        fsm = StateMachine("a", ctx)
        fsm.add_transition("a", "go", "b", guard=lambda c: c["ready"])
        fsm.start()
        self.assertFalse(fsm.can("go"))
        self.assertFalse(fsm.fire("go"))
        ctx["ready"] = True
        self.assertTrue(fsm.fire("go"))

    def test_callbacks(self):
        events = []
        fsm = StateMachine("a")
        fsm.add_state("b", on_enter=lambda c: events.append("enter_b"))
        fsm.add_transition("a", "go", "b",
                           action=lambda c: events.append("action"))
        fsm.start()
        fsm.fire("go")
        self.assertEqual(events, ["action", "enter_b"])

    def test_guard_agent(self):
        ctx = {"health": 100, "enemy_seen": True, "in_range": False}
        fsm = guard_agent_machine(ctx)
        fsm.fire("tick")
        self.assertEqual(fsm.current, "chase")
        ctx["in_range"] = True
        fsm.fire("tick")
        self.assertEqual(fsm.current, "attack")
        ctx["health"] = 10
        fsm.fire("tick")
        self.assertEqual(fsm.current, "flee")


class TestBehaviorTree(unittest.TestCase):
    def test_sequence_and_selector(self):
        tree = bt.Selector("root", [
            bt.Sequence("s", [bt.Condition("no", lambda bb: False),
                              bt.Action("a", lambda bb: True)]),
            bt.Action("fallback", lambda bb: True),
        ])
        self.assertIs(tree.tick(bt.Blackboard()), bt.Status.SUCCESS)

    def test_sequence_failure(self):
        tree = bt.Sequence("s", [bt.Action("ok", lambda bb: True),
                                 bt.Action("bad", lambda bb: False)])
        self.assertIs(tree.tick(bt.Blackboard()), bt.Status.FAILURE)

    def test_running_memory(self):
        calls = []

        def slow(bb):
            calls.append(1)
            return bt.Status.RUNNING if len(calls) < 3 else bt.Status.SUCCESS

        tree = bt.Sequence("s", [bt.Action("first", lambda bb: True),
                                 bt.Action("slow", slow)])
        bb = bt.Blackboard()
        self.assertIs(tree.tick(bb), bt.Status.RUNNING)
        self.assertIs(tree.tick(bb), bt.Status.RUNNING)
        self.assertIs(tree.tick(bb), bt.Status.SUCCESS)

    def test_decorators(self):
        bb = bt.Blackboard()
        self.assertIs(bt.Inverter(bt.Action("x", lambda b: True)).tick(bb),
                      bt.Status.FAILURE)
        self.assertIs(bt.Succeeder(bt.Action("x", lambda b: False)).tick(bb),
                      bt.Status.SUCCESS)
        counter = {"n": 0}

        def inc(b):
            counter["n"] += 1
            return True

        self.assertIs(bt.Repeat(bt.Action("inc", inc), 3).tick(bb),
                      bt.Status.SUCCESS)
        self.assertEqual(counter["n"], 3)

    def test_cooldown(self):
        node = bt.Cooldown(bt.Action("x", lambda b: True), ticks=2)
        bb = bt.Blackboard()
        self.assertIs(node.tick(bb), bt.Status.SUCCESS)
        self.assertIs(node.tick(bb), bt.Status.FAILURE)
        self.assertIs(node.tick(bb), bt.Status.FAILURE)
        self.assertIs(node.tick(bb), bt.Status.SUCCESS)

    def test_parallel(self):
        tree = bt.Parallel("p", [bt.Action("a", lambda b: True),
                                 bt.Action("b", lambda b: False)],
                           success_threshold=1)
        self.assertIs(tree.tick(bt.Blackboard()), bt.Status.SUCCESS)

    def test_guard_tree(self):
        for bb, expected in [
                ({"health": 10, "enemy_distance": 1}, "flee"),
                ({"health": 90, "enemy_distance": 1}, "attack"),
                ({"health": 90, "enemy_distance": 50}, "patrol")]:
            board = bt.Blackboard(bb)
            bt.guard_tree().tick(board)
            self.assertEqual(board["action"], expected)


class TestSteering(unittest.TestCase):
    def test_seek_moves_toward_target(self):
        agent = Agent(position=Vec2(0, 0))
        for _ in range(30):
            agent.apply_force(seek(agent, Vec2(10, 0)))
        self.assertGreater(agent.position.x, 5)

    def test_flee_moves_away(self):
        agent = Agent(position=Vec2(0, 0))
        for _ in range(10):
            agent.apply_force(flee(agent, Vec2(1, 0)))
        self.assertLess(agent.position.x, 0)

    def test_arrive_slows_near_target(self):
        far = Agent(position=Vec2(0, 0), velocity=Vec2(4, 0))
        near = Agent(position=Vec2(9.5, 0), velocity=Vec2(4, 0))
        self.assertLess(arrive(near, Vec2(10, 0)).x,
                        arrive(far, Vec2(10, 0)).x + 10)  # braking force
        self.assertLess(arrive(near, Vec2(10, 0)).x, 0)

    def test_flock_stays_bounded_speed(self):
        rng = random.Random(1)
        agents = [Agent(position=Vec2(rng.uniform(0, 10), rng.uniform(0, 10)),
                        velocity=Vec2(rng.uniform(-1, 1), rng.uniform(-1, 1)))
                  for _ in range(15)]
        for _ in range(20):
            flock_step(agents)
        for a in agents:
            self.assertLessEqual(a.velocity.length, a.max_speed + 1e-9)


class TestUtility(unittest.TestCase):
    def test_curves(self):
        self.assertAlmostEqual(logistic(0.5), 0.5)
        self.assertAlmostEqual(bell(0.5), 1.0)
        self.assertLess(bell(0.0), bell(0.5))

    def test_hungry_agent_eats(self):
        brain = survival_brain()
        ctx = {"hunger": 0.95, "food_available": 1.0, "tiredness": 0.1,
               "danger": 0.0, "health": 1.0, "curiosity": 0.2}
        self.assertEqual(brain.decide(ctx), "eat")

    def test_danger_agent_flees(self):
        brain = survival_brain()
        ctx = {"hunger": 0.1, "food_available": 0.0, "tiredness": 0.1,
               "danger": 1.0, "health": 0.2, "curiosity": 0.0}
        self.assertEqual(brain.decide(ctx), "flee")

    def test_scores_in_range(self):
        brain = survival_brain()
        ctx = {"hunger": 0.5, "food_available": 0.5, "tiredness": 0.5,
               "danger": 0.5, "health": 0.5, "curiosity": 0.5}
        for score in brain.scores(ctx).values():
            self.assertGreaterEqual(score, 0)
            self.assertLessEqual(score, 1.5)


class TestGOAP(unittest.TestCase):
    def test_locked_door_plan(self):
        result = plan(default_start(), {"inside": True}, default_actions())
        self.assertTrue(result.found)
        self.assertEqual(result.names,
                         ["get_key", "unlock_door", "enter_room"])
        self.assertEqual(result.cost, 4)

    def test_already_satisfied(self):
        result = plan({"inside": True}, {"inside": True}, default_actions())
        self.assertEqual(result.actions, [])
        self.assertEqual(result.cost, 0)

    def test_impossible_goal(self):
        result = plan(default_start(), {"flying": True}, default_actions())
        self.assertFalse(result.found)


class TestFuzzy(unittest.TestCase):
    def test_membership_functions(self):
        self.assertEqual(triangular(5, 0, 5, 10), 1.0)
        self.assertEqual(triangular(0, 0, 5, 10), 0.0)
        self.assertEqual(left_shoulder(0, 2, 8), 1.0)
        self.assertEqual(right_shoulder(20, 5, 15), 1.0)

    def test_aggression_ordering(self):
        system = aggression_system()
        near = system.evaluate({"distance": 1, "health": 95})
        far = system.evaluate({"distance": 40, "health": 95})
        self.assertGreater(near, far)
        self.assertGreater(near, 50)
        self.assertLess(far, 30)


if __name__ == "__main__":
    unittest.main()
