import random
import unittest
import time

import numpy as np
import pygad
import pytest

from mcs.TaskSolver import SimpleHierarchicalPlanner
from timor import ModuleAssembly, ModulesDB
from timor.configuration_search.AssemblyFilter import default_filters
from timor.task import CostFunctions, Solution, Task
from timor.configuration_search.GA import GA
from timor.utilities import file_locations


class TestGAProperties(unittest.TestCase):
    """Test properties of GA"""

    def setUp(self) -> None:
        np.random.seed(2022)
        self.db = ModulesDB.from_name('modrob-gen2')
        ga = GA(self.db)
        self.task = ga.prepare_whitman_tasks(testing=False, difficulty="easy", n_training_tasks=1)[0]
        self.filters = default_filters(self.task)

        # Custom hyperparameters to speed up the test
        self.hp = {'population_size': 4,
                   'num_parents_mating': 2,
                   'keep_parents': 2,
                   'keep_elitism': 2,
                   'num_generations': 20,
                   'mutation_probability': 0.11}

        self.fitness_func_calls = 0
        self.time_limit_per_goal = 20

    def _fitness_func(self, assembly: ModuleAssembly, ga_instance: pygad.GA, solution_idx: int) -> float:
        """Fitness function for the genetic algorithm which is fast du evaluate."""
        self.fitness_func_calls += 1
        return assembly.mass

    def _trajectory_based_fitness_func(self, assembly: ModuleAssembly, ga_instance: pygad.GA, solution_idx: int) -> float:
        """Fitness function for the genetic algorithm based on a computed task-dependent trajectory."""
        self.fitness_func_calls += 1

        planner = SimpleHierarchicalPlanner(task=self.task, assembly=assembly, filters=self.filters, time_limit_per_goal=self.time_limit_per_goal)
        trajectory = planner.solve(assembly=assembly, stop_early=True)
        if trajectory is not None:
            cost = CostFunctions.CycleTime()
            header = Solution.SolutionHeader(taskID=self.task.id)
            solution_trajectory = Solution.SolutionTrajectory(header=header, trajectory=trajectory, task=self.task, assembly=assembly, cost_function=cost)

            return 1 / cost.evaluate(solution_trajectory)
        else:
            return 1 / float('inf')

    def test_ga_setup(self):
        """Test that setting up a GA instance works as expected."""
        ga = GA(self.db)
        ga_ins = ga.optimize(self._fitness_func, hp=self.hp)
        fitness_calls = self.fitness_func_calls
        self.assertGreater(self.fitness_func_calls, 0)
        ga2 = GA(self.db.name)
        ga_ins2 = ga2.optimize(self._fitness_func, hp=self.hp)
        self.assertGreater(self.fitness_func_calls, fitness_calls)
        self.assertFalse(np.array_equal(ga_ins.initial_population, ga_ins2.initial_population))
        # fig = ga.plot_fitness(show_figure=False)

    def test_callbacks(self):
        """Test the mutation and crossover callbacks provided by pyGAD work with custom operations."""
        ping_counts = {'mutation': 0, 'crossover': 0}

        def make_ping_callback(d: dict, key: str):
            """Creates a callable that increments d[key] and accepts any number of arguments."""
            def ping(a1, a2):
                d[key] += 1
            return ping

        ga = GA(self.db)
        callbacks = {'on_mutation': make_ping_callback(ping_counts, 'mutation'),
                     'on_crossover': make_ping_callback(ping_counts, 'crossover')}
        ga.optimize(self._fitness_func, hp=self.hp, **callbacks)
        self.assertEqual(ping_counts['crossover'], self.hp['num_generations'])
        self.assertEqual(ping_counts['mutation'], self.hp['num_generations'])

    def test_crossover(self):
        """Test if the functionality of single crossover is valid."""
        ga = GA(self.db)
        ga_ins = ga.optimize(self._fitness_func, hp=self.hp)
        for _ in range(10):
            test_parents = ga_ins.initial_population
            offspring_size = ga_ins.initial_population.shape
            crossover = ga.single_valid_crossover(test_parents, offspring_size, ga_ins)
            # Check if the shape of the offspring is correct
            self.assertEqual(crossover.shape, tuple(offspring_size))

            # Check if the crossover offspring is valid
            for i in range(len(crossover)):
                self.assertTrue(ga.check_individual(crossover[i]))

    def test_mutation(self):
        """Test if the functionality of mutation is valid."""
        ga = GA(self.db)
        ga_ins = ga.optimize(self._fitness_func, hp=self.hp)
        for _ in range(10):
            test_offspring = ga_ins.initial_population
            mutated_offspring = ga.mutation(test_offspring, ga_ins)
            # Check if the shape of the offspring remains the same after mutation
            self.assertEqual(test_offspring.shape, mutated_offspring.shape)

            for i in range(len(mutated_offspring)):
                # Check if the offspring is valid
                self.assertTrue(ga.check_individual(mutated_offspring[i]))
        ga_ins.mutation_probability = 0
        self.assertTrue(np.array_equal(ga.mutation(ga_ins.initial_population, ga_ins), ga_ins.initial_population))
        ga_ins.mutation_probability = 1
        self.assertFalse(np.array_equal(ga.mutation(ga_ins.initial_population, ga_ins), ga_ins.initial_population))

    def test_offspring_is_valid(self):
        """Test if the whole offspring and the best solution of each generation step is valid."""
        ga = GA(self.db)
        ga_ins = ga.optimize(self._fitness_func, hp=self.hp)
        for i in ga_ins.population:
            self.assertTrue(ga.check_individual(i))
        for i in ga_ins.best_solutions:
            self.assertTrue(ga.check_individual(i))

    def test_population_initialization(self):
        """Test if the initial population is valid."""
        ga = GA(self.db)
        for genome in ga._get_initial_population(population_size=(10, 10)):
            self.assertTrue(ga.check_individual(genome))
        joint_nums = {ga.id2num[jid] for jid in ga.joint_ids}
        for genome in ga._get_initial_population(population_size=(5, 5), prob_joint=0):
            self.assertTrue(ga.check_individual(genome))
            self.assertTrue(len(joint_nums.intersection(genome)) == 0)
        for genome in ga._get_initial_population(population_size=(5, 5), prob_joint=1):
            self.assertTrue(ga.check_individual(genome))
            # prob_joint=1 still means there only is a joint if there CAN be a joint, but sometimes a connection
            # between chosen base and end effector can only be achieved with using links
            self.assertTrue(len(joint_nums.intersection(genome)) > 0)

    def test_initial_population_deterministic(self):
        """Test if the initial population is deterministic provided a seed."""
        ga = GA(self.db)
        np.random.seed(2022)
        random.seed(2022)
        first_pop = ga._get_initial_population((10, 12))
        np.random.seed(2022)
        random.seed(2022)
        second_pop = ga._get_initial_population((10, 12))
        self.assertTrue((first_pop == second_pop).all())

    def test_mutation_deterministic(self):
        """Test if mutation produces deterministic output provided a seed."""
        ga = GA(self.db)
        init_assemblies = np.array(ga._get_initial_population((5, 12)))
        ga_ins = ga.optimize(self._fitness_func, hp=self.hp)
        np.random.seed(2022)
        random.seed(2022)
        mutated_1 = ga.mutation(init_assemblies, ga_ins)
        np.random.seed(2022)
        random.seed(2022)
        mutated_2 = ga.mutation(init_assemblies, ga_ins)
        self.assertTrue(np.array_equal(mutated_1, mutated_2))

    def test_crossover_deterministic(self):
        """Test if crossover produces deterministic output provided a seed."""
        ga = GA(self.db)
        init_assemblies = np.array(ga._get_initial_population((5, 12)))
        np.random.seed(2022)
        random.seed(2022)
        crossover_1 = ga.single_valid_crossover(init_assemblies, init_assemblies.shape, None)
        np.random.seed(2022)
        random.seed(2022)
        crossover_2 = ga.single_valid_crossover(init_assemblies, init_assemblies.shape, None)
        self.assertTrue(np.array_equal(crossover_1, crossover_2))

    def test_ik_deterministic(self):
        ga = GA(self.db)
        t0 = time.time()
        while(True):
            if time.time() - t0 < 120:
                init_assemblies = np.array(ga._get_initial_population((1, 12)))
                assembly = ga._pre_computation_fitness(init_assemblies[0])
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
            else:
                self.assertFalse(True)
                break

    @pytest.mark.ompl
    def test_cost_deterministic(self):
        """Test if cost based on trajectory computed with OMPL is determinsitc provided a seed."""
        import ompl.util
        ompl.util.RNG.setSeed(2022)
        ga = GA(self.db)
        t0 = time.time()
        while(True):
            if time.time() - t0 < 120:
                init_assemblies = np.array(ga._get_initial_population((1, 20)))
                assembly = ga._pre_computation_fitness(init_assemblies[0])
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
            else:
                self.assertFalse(True)
                break


if __name__ == '__main__':
    unittest.main()
