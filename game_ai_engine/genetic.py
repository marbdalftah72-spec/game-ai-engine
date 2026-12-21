"""Genetic algorithm over real-valued or binary genomes."""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Individual:
    genome: list
    fitness: float = float("-inf")


@dataclass
class EvolutionResult:
    best: Individual
    history: list = field(default_factory=list)  # best fitness per generation
    generations: int = 0


class GeneticAlgorithm:
    def __init__(self, fitness_fn, genome_length: int, low: float = 0.0,
                 high: float = 1.0, population_size: int = 50,
                 mutation_rate: float = 0.1, mutation_scale: float = 0.2,
                 crossover_rate: float = 0.8, elite: int = 2,
                 tournament_size: int = 3, seed=None):
        if genome_length <= 0 or population_size < 2:
            raise ValueError("genome_length/population_size too small")
        if not 0 <= mutation_rate <= 1 or not 0 <= crossover_rate <= 1:
            raise ValueError("rates must be in [0,1]")
        self.fitness_fn = fitness_fn
        self.genome_length = genome_length
        self.low, self.high = low, high
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.mutation_scale = mutation_scale
        self.crossover_rate = crossover_rate
        self.elite = min(elite, population_size)
        self.tournament_size = tournament_size
        self.rng = random.Random(seed)
        self.population = []

    def _random_genome(self):
        return [self.rng.uniform(self.low, self.high)
                for _ in range(self.genome_length)]

    def _evaluate(self, population):
        for ind in population:
            ind.fitness = self.fitness_fn(list(ind.genome))
        population.sort(key=lambda i: -i.fitness)
        return population

    def _tournament(self):
        contenders = [self.rng.choice(self.population)
                      for _ in range(self.tournament_size)]
        return max(contenders, key=lambda i: i.fitness)

    def crossover(self, a: list, b: list) -> list:
        if self.rng.random() > self.crossover_rate or len(a) < 2:
            return list(a)
        point = self.rng.randrange(1, len(a))
        return a[:point] + b[point:]

    def mutate(self, genome: list) -> list:
        out = []
        span = self.high - self.low
        for gene in genome:
            if self.rng.random() < self.mutation_rate:
                gene += self.rng.gauss(0, self.mutation_scale * span)
                gene = max(self.low, min(self.high, gene))
            out.append(gene)
        return out

    def evolve(self, generations: int) -> EvolutionResult:
        if generations <= 0:
            raise ValueError("generations must be positive")
        self.population = self._evaluate(
            [Individual(self._random_genome())
             for _ in range(self.population_size)])
        history = [self.population[0].fitness]
        for _ in range(generations):
            next_pop = [Individual(list(i.genome), i.fitness)
                        for i in self.population[:self.elite]]
            while len(next_pop) < self.population_size:
                p1, p2 = self._tournament(), self._tournament()
                child = self.mutate(self.crossover(p1.genome, p2.genome))
                next_pop.append(Individual(child))
            self.population = self._evaluate(next_pop)
            history.append(self.population[0].fitness)
        return EvolutionResult(best=self.population[0], history=history,
                               generations=generations)


def sphere_fitness(genome) -> float:
    """Maximize: 0 at origin, negative elsewhere."""
    return -sum(g * g for g in genome)


def target_fitness(target):
    def fn(genome):
        return -sum((g - t) ** 2 for g, t in zip(genome, target))
    return fn
