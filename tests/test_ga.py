import configparser
import itertools
from pathlib import Path
from typing import List
import unittest

import numpy as np
import pygad

from timor import ModulesDB
from timor.configuration_search.AssemblyFilter import default_filters, eval_with_filters
from timor.task import Task
from timor.task.GA import GA
from timor.utilities import module_classification


class TestGAProperties(unittest.TestCase):
    """Test properties of GA"""

    def setUp(self) -> None:
        np.random.seed(2022)
        self.module = 'modrob-gen2'
        self.task_file = "user_study/task_seed_28.json"
        self.db = ModulesDB.from_name(self.module)
        self.bases, self.links, self.joints, self.eefs = map(lambda DB: sorted(DB, key=lambda m: m.id),
                                                             module_classification.divide_db_in_types(self.db))
        self.num2id: dict = {i: m.id for i, m in zip(range(1, len(self.db) + 1),
                                                     itertools.chain(self.bases, self.eefs, self.joints, self.links))}

        self.task = Task.Task.from_json_file(Path(__file__).parent.parent.joinpath(self.task_file), None)
        self.filters = default_filters(self.task)
        self.ga = GA(self.module, self.fitness)
        self.ga_ins = self.ga.solution()

        config = configparser.ConfigParser()
        config.read('timor.config')
        section = 'ga_hp'
        # Check if the hp variable is defined in the config
        if section in config.sections():
            self.hp = {}
            for option in config.options(section):
                self.hp[option] = config.get(section, option)

    def fitness(self, ga_instance, solution: List[int], solution_idx: int) -> float:
        """Helper function to define fitness for the GA class."""
        assembly = self.ga.pre_computation_fitness(solution)
        results, suc = eval_with_filters(assembly, self.task, self.filters)
        if suc:
            f = 1 / assembly.mass
        else:
            f = 1 / float('inf')
        return f

    def test_solution_type(self):
        """Test if ga_instance is of type pygad.pygad.GA."""
        self.assertEqual(type(self.ga_ins), pygad.pygad.GA)

    def test_offspring_is_valid(self):
        """Test if the whole offspring and the best solution of each generation step is valid."""
        for i in self.ga_ins.population:
            self.assertTrue(self.ga.check_offspring(i))

        for i in self.ga_ins.best_solutions:
            self.assertTrue(self.ga.check_offspring(i))

    def test_population_initialization(self):
        """Test if the initial population is valid."""
        # Check if the initial population is valid
        for i in self.ga_ins.initial_population:
            self.assertTrue(self.ga.check_offspring(i))

    def test_crossover(self):
        """Test if the functionality of single crossover is valid."""
        test_parents = self.ga_ins.initial_population
        offspring_size = np.array(self.ga_ins.initial_population.shape)
        crossover = self.ga.single_crossover(test_parents, offspring_size, self.ga_ins)
        # Check if the shape of the offspring is correct
        self.assertEqual(crossover.shape, tuple(offspring_size))

        # Check if the crossover offspring is valid
        for i in range(len(crossover)):
            self.assertTrue(self.ga.check_offspring(crossover[i]))

    def test_mutation(self):
        """Test if the functionality of mutation is valid."""
        test_offspring = self.ga_ins.initial_population
        mutated_offspring = self.ga.mutation(test_offspring, self.ga_ins)
        # Check if the shape of the offspring remains the same after mutation
        self.assertEqual(test_offspring.shape, mutated_offspring.shape)

        for i in range(len(mutated_offspring)):
            # Check if the offspring is valid
            self.assertTrue(self.ga.check_offspring(mutated_offspring[i]))
            # Check if at most one element has been mutated
            mutated_indices = np.where(test_offspring[i] != mutated_offspring[i])[0]
            self.assertLessEqual(len(mutated_indices), 1)


if __name__ == '__main__':
    unittest.main()
