"""Game AI Engine — dependency-free game AI toolkit."""
from .behavior_tree import (Action, Blackboard, Condition, Selector, Sequence,
                            Status, guard_tree)
from .engine import GameAIEngine
from .fsm import StateMachine, guard_agent_machine
from .fuzzy import FuzzySystem, aggression_system
from .genetic import GeneticAlgorithm
from .goap import Action as GoapAction
from .goap import plan as goap_plan
from .grid import Grid
from .markov import MarkovChain, OpponentModel
from .mcts import MCTS
from .neural import MLP
from .pathfinding import astar, bfs, dijkstra, find_path, flow_field
from .search import TicTacToe, best_tictactoe_move, minimax, negamax
from .steering import Agent, flock_step, seek
from .utility import UtilityAction, UtilityBrain, survival_brain
from .vectors import Vec2

__version__ = "1.0.0"

__all__ = [
    "GameAIEngine", "Vec2", "Grid", "astar", "bfs", "dijkstra", "find_path",
    "flow_field", "minimax", "negamax", "TicTacToe", "best_tictactoe_move",
    "MCTS", "StateMachine", "guard_agent_machine", "Status", "Blackboard",
    "Action", "Condition", "Sequence", "Selector", "guard_tree", "Agent",
    "seek", "flock_step", "UtilityBrain", "UtilityAction", "survival_brain",
    "GoapAction", "goap_plan", "FuzzySystem", "aggression_system",
    "GeneticAlgorithm", "MLP", "MarkovChain", "OpponentModel", "__version__",
]
