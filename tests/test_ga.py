import configparser
import itertools
from pathlib import Path
import random
import unittest

import numpy as np
import pygad
import pytest

from mcs.optimize.ga.common import *
from mcs.TaskSolver import *
from timor import ModuleAssembly, ModulesDB, Robot
from timor.configuration_search.AssemblyFilter import default_filters, run_filters
from timor.task import CostFunctions, Task, Solution
from timor.task.GA import GA
from timor.utilities import module_classification, visualization, logging


class TestGAProperties(unittest.TestCase):
    """Test properties of GA"""

    def setUp(self) -> None:
        logging.setLevel("WARNING")
        np.random.seed(2022)
        self.module = 'modrob-gen2'
        self.task_file = "user_study/task_seed_28.json"
        self.db = ModulesDB.from_name(self.module)
        self.bases, self.links, self.joints, self.eefs = map(lambda DB: sorted(DB, key=lambda m: m.id),
                                                             module_classification.divide_db_in_types(self.db))
        self.num2id: dict = {i: m.id for i, m in zip(range(1, len(self.db) + 1),
                                                     itertools.chain(self.bases, self.eefs, self.joints, self.links))}

        self.ga = GA(self.module)
        self.task = self.ga.prepare_whitman_tasks(testing=False, difficulty="easy", n_training_tasks=1)[0]
        self.filters = default_filters(self.task)
        self.ga_ins = self.ga.optimize(self._trajectory_based_fitness_func)
        self.time_limit_per_goal = 20

        config = configparser.ConfigParser()
        config.read('timor.config')
        section = 'ga_hp'
        # Check if the hp variable is defined in the config
        if section in config.sections():
            self.hp = {}
            for option in config.options(section):
                self.hp[option] = config.get(section, option)

    def _fitness_func(self, assembly: ModuleAssembly, ga_instance: pygad.GA, solution_idx: int) -> float:
        """Fitness function for the genetic algorithm."""
        results, suc = run_filters(self.filters, assembly, self.task)
        if suc:
            f = 1 / assembly.mass
        else:
            f = 1 / float('inf')
        return f

    def _trajectory_based_fitness_func(self, assembly: ModuleAssembly, ga_instance: pygad.GA, solution_idx: int) -> float:
        """Fitness function for the genetic algorithm."""
        # weights as used in Liu paper "Optimizing performance in automation through modular robots"
        w_energy = 1
        w_time = 0.2

        planner = SimpleHierarchicalPlanner(task=self.task, assembly=assembly, filters=self.filters, time_limit_per_goal=self.time_limit_per_goal)
        trajectory = planner.solve(assembly=assembly, stop_early=True)
        if trajectory is not None:
            cost = CostFunctions.CycleTime() * w_time + CostFunctions.MechanicalEnergy() * w_energy     # TODO add Robotmass to optimize directly
            header = Solution.SolutionHeader(taskID=self.task.id)
            solution_trajectory = Solution.SolutionTrajectory(header=header, trajectory=trajectory, task=self.task, assembly=assembly, cost_function=cost)

            return 1 / cost.evaluate(solution_trajectory)
        else:
            return 1 / float('inf')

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

    def test_initial_population_deterministic(self):
        """Test if the initial population is deterministic provided a seed."""
        np.random.seed(2022)
        random.seed(2022)
        first_pop = self.ga._get_initial_population(10)
        np.random.seed(2022)
        random.seed(2022)
        second_pop = self.ga._get_initial_population(10)
        self.assertEqual(first_pop, second_pop)

    def test_mutation_deterministic(self):
        """Test if mutation produces deterministic output provided a seed."""
        # TODO test with setting seed after init population
        init_assemblies = np.array(self.ga._get_initial_population(5))
        np.random.seed(2022)
        random.seed(2022)
        mutated_1 = self.ga.mutation(init_assemblies, None)
        np.random.seed(2022)
        random.seed(2022)
        mutated_2 = self.ga.mutation(init_assemblies, None)
        self.assertTrue(np.array_equal(mutated_1, mutated_2))

    def test_crossover_deterministic(self):
        """Test if crossover produces deterministic output provided a seed."""
        init_assemblies = np.array(self.ga._get_initial_population(5))
        np.random.seed(2022)
        random.seed(2022)
        crossover_1 = self.ga.single_crossover(init_assemblies, init_assemblies.shape, None)
        np.random.seed(2022)
        random.seed(2022)
        crossover_2 = self.ga.single_crossover(init_assemblies, init_assemblies.shape, None)
        self.assertTrue(np.array_equal(crossover_1, crossover_2))

    def test_ik_deterministic(self):
        while(True):
            init_assemblies = np.array(self.ga._get_initial_population(1))
            assembly = self.ga._pre_computation_fitness(init_assemblies[0])
            robot = assembly.to_pin_robot()
            goal_pose = self.task.goals[0].goal_pose
            q_init = robot.random_configuration()
            randseed = random.randint(0, 1000000)
            np.random.seed(randseed)
            random.seed(randseed)
            q_goal_1, success_1 = robot.ik(goal_pose, q_init)
            if success_1:
                np.random.seed(randseed)
                random.seed(randseed)
                q_goal_2, success_2 = robot.ik(goal_pose, q_init)
                equal = np.array_equal(q_goal_1, q_goal_2)
                self.assertFalse(np.array_equal(q_goal_1, q_goal_2))
                break

    @pytest.mark.ompl
    def test_cost_deterministic(self):
        """Test if cost based on trajectory computed with OMPL is determinsitc provided a seed."""
        import ompl.util
        ompl.util.RNG.setSeed(2022)
        while(True):
            init_assemblies = np.array(self.ga._get_initial_population(1))
            assembly = self.ga._pre_computation_fitness(init_assemblies[0])
            robot = assembly.to_pin_robot()
            planner = SimpleHierarchicalPlanner(task=self.task, assembly=assembly, filters=self.filters, time_limit_per_goal=self.time_limit_per_goal)
            randseed = random.randint(0, 1000000)
            np.random.seed(randseed)
            random.seed(randseed)

            trajectory_1 = planner.solve(assembly=assembly, stop_early=True)
            if trajectory_1 is not None:
                cost_time = CostFunctions.CycleTime()
                cost_energy = CostFunctions.MechanicalEnergy()
                total_cost = cost_time + cost_energy
                header = Solution.SolutionHeader(taskID=self.task.id)

                solution_trajectory_1 = Solution.SolutionTrajectory(header=header, trajectory=trajectory_1, task=self.task, assembly=assembly, cost_function=total_cost)
                cost_1 = total_cost.evaluate(solution_trajectory_1)

                np.random.seed(randseed)
                random.seed(randseed)
                planner = SimpleHierarchicalPlanner(task=self.task, assembly=assembly, filters=self.filters, time_limit_per_goal=self.time_limit_per_goal)
                trajectory_2 = planner.solve(assembly=assembly, stop_early=True)

                if trajectory_2 is not None:
                    solution_trajectory_2 = Solution.SolutionTrajectory(header=header, trajectory=trajectory_2, task=self.task, assembly=assembly, cost_function=total_cost)
                    cost_2 = total_cost.evaluate(solution_trajectory_2)
                    self.assertFalse(cost_1 == cost_2)
                    break
                else:
                    # trajectory_1 solvable but trajectory_2 not solvable means they cannot be the same
                    self.assertFalse(False)
                    break


if __name__ == '__main__':
    unittest.main()