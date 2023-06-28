import configparser
import itertools
from pathlib import Path
import unittest

import numpy as np
import pygad

from timor import ModuleAssembly, ModulesDB
from timor.configuration_search.AssemblyFilter import default_filters
from timor.task import Task
from timor.task.GA import GA
from timor.utilities import module_classification


class TestGAProperties(unittest.TestCase):
    """Test properties of GA"""

    def setUp(self) -> None:
        np.random.seed(2022)
        self.module = 'modrob-gen2'
        self.task_file = "tests/data/sample_tasks/simple/traj_1.json"
        self.db = ModulesDB.from_name(self.module)
        self.bases, self.links, self.joints, self.eefs = map(lambda DB: sorted(DB, key=lambda m: m.id),
                                                             module_classification.divide_db_in_types(self.db))
        self.num2id: dict = {i: m.id for i, m in zip(range(1, len(self.db) + 1),
                                                     itertools.chain(self.bases, self.eefs, self.joints, self.links))}
        self.task = Task.Task.from_json_file(Path(__file__).parent.parent.joinpath(self.task_file), None)
        self.filters = default_filters(self.task)
        self.hp = {'population_size': 10,
                   'num_generations': 2,
                   'mutation_probability': 0.2,
                   'num_parents_mating': 6,
                   'keep_parents': 3,
                   'keep_elitism': 3,
                   'save_best_solutions': True,
                   'save_solutions': True}
        config = configparser.ConfigParser()
        config.read('timor.config')
        section = 'ga_hp'
        if section in config.sections():
            self.hp = {}
            for option in config.options(section):
                self.hp[option] = config.get(section, option)

    @staticmethod
    def _fitness_func(assembly: ModuleAssembly, ga_instance: pygad.GA, solution_idx: int) -> float:
        """Fitness function for the genetic algorithm."""
        return assembly.mass

    def test_offspring_is_valid(self):
        """Test if the whole offspring and the best solution of each generation step is valid."""
        ga = GA(self.module)
        ga_ins = ga.optimize(self._fitness_func, hp=self.hp)
        for i in ga_ins.population:
            self.assertTrue(ga.check_offspring(i))

        for i in ga_ins.best_solutions:
            self.assertTrue(ga.check_offspring(i))

    def test_population_initialization(self):
        """Test if the initial population is valid."""
        ga = GA(self.module)
        ga_ins = ga.optimize(self._fitness_func, hp=self.hp)
        # Check if the initial population is valid
        for i in ga_ins.initial_population:
            self.assertTrue(ga.check_offspring(i))

    def test_crossover(self):
        """Test if the functionality of single crossover is valid."""
        ga = GA(self.module)
        ga_ins = ga.optimize(self._fitness_func, hp=self.hp)
        for _ in range(10):
            test_parents = ga_ins.initial_population
            offspring_size = ga_ins.initial_population.shape
            crossover = ga.single_crossover(test_parents, offspring_size, ga_ins)
            # Check if the shape of the offspring is correct
            self.assertEqual(crossover.shape, tuple(offspring_size))

            # Check if the crossover offspring is valid
            for i in range(len(crossover)):
                self.assertTrue(ga.check_offspring(crossover[i]))

    def test_mutation(self):
        """Test if the functionality of mutation is valid."""
        ga = GA(self.module)
        ga_ins = ga.optimize(self._fitness_func, hp=self.hp)
        for _ in range(10):
            test_offspring = ga_ins.initial_population
            mutated_offspring = ga.mutation(test_offspring, ga_ins)
            # Check if the shape of the offspring remains the same after mutation
            self.assertEqual(test_offspring.shape, mutated_offspring.shape)

            for i in range(len(mutated_offspring)):
                # Check if the offspring is valid
                self.assertTrue(ga.check_offspring(mutated_offspring[i]))
                # Check if at most one element has been mutated
                mutated_indices = np.where(test_offspring[i] != mutated_offspring[i])[0]
                self.assertLessEqual(len(mutated_indices), 1)


if __name__ == '__main__':
    unittest.main()
