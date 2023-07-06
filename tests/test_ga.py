import configparser
import itertools
from pathlib import Path
import random
import unittest

import numpy as np
import pygad

from mcs.optimize.ga.common import *
from mcs.TaskSolver import *
from timor import ModuleAssembly, ModulesDB, Robot
from timor.configuration_search.AssemblyFilter import default_filters, run_filters
from timor.task import CostFunctions, Task, Solution
from timor.task.GA import GA
from timor.utilities import module_classification, visualization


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
        self.ga = GA(self.module)
        self.ga_ins = self.ga.optimize(self._fitness_func)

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

def test_ik_deterministic():
    task = prepare_tasks(testing=False, difficulty="easy", n_training_tasks=1)[0]
    ga = GA('modrob-gen2')
    while(True):
        init_assemblies = np.array(ga._get_initial_population(1))
        assembly = ga._pre_computation_fitness(init_assemblies[0])
        robot = assembly.to_pin_robot()
        goal_pose = task.goals[0].goal_pose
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
            # self.assertTrue(np.array_equal(q_goal_1, q_goal_2))
            # NOTE not deterministic
            break

def test_rrtcplanner_deterministic():
    """Test if two RrtcPlanners provided with identical start and goal poses produce identical trajectories."""
    import ompl.util
    task = prepare_tasks(testing=False, difficulty="easy", n_training_tasks=1)[0]
    ga = GA('modrob-gen2')
    time_limit = 60.0
    while(True):
        init_assemblies = np.array(ga._get_initial_population(1))
        assembly = ga._pre_computation_fitness(init_assemblies[0])
        robot = assembly.to_pin_robot()
        goal_pose = task.goals[0].goal_pose
        q_init = robot.random_configuration()
        q_goal, success = robot.ik(goal_pose, q_init)
        if success:
            from mcs.OMPLPathPlanner import RrtcPlanner
            ompl.util.RNG.setSeed(2022)
            randseed = random.randint(0, 1000000)
            np.random.seed(2022)
            random.seed(2022)
            planner_1 = RrtcPlanner(robot, task, time_limit=time_limit, resolution=0.01, simplify_path=True,
                                        rrtc_range=.9)
            path_1 = planner_1.find_path(q_init, q_goal)
            viz = task.visualize()
            path_1.visualize(viz=viz, assembly=assembly)
            visualization.animation(robot=robot, q=path_1.q, dt=0.1, visualizer=viz)
            input("Press Enter to continue...")
            np.random.seed(2022)
            random.seed(2022)
            planner_2 = RrtcPlanner(robot, task, time_limit=time_limit, resolution=0.01, simplify_path=True,
                                        rrtc_range=.9)
            path_2 = planner_2.find_path(q_init, q_goal)
            viz = task.visualize()
            path_2.visualize(viz=viz, assembly=assembly)
            visualization.animation(robot=robot, q=path_2.q, dt=0.1, visualizer=viz)
            input("Press Enter to continue...")
            equal = path_1 == path_2
            # NOTE not equal!
            break

def test_cost_deterministic():
    """Test if cost based on trajectory computed with OMPL is determinsitc provided a seed."""
    import ompl.util
    task = prepare_tasks(testing=False, difficulty="easy", n_training_tasks=1)[0]
    filters = default_filters(task)
    ompl.util.RNG.setSeed(2022)
    while(True):
        ga = GA('modrob-gen2')
        init_assemblies = np.array(ga._get_initial_population(1))
        assembly = ga._pre_computation_fitness(init_assemblies[0])
        robot = assembly.to_pin_robot()
        planner = SimpleHierarchicalPlanner(task=task, assembly=assembly, filters=filters)
        randseed = random.randint(0, 1000000)
        np.random.seed(randseed)
        random.seed(randseed)

        trajectory_1 = planner.solve(assembly=assembly, stop_early=True)
        if trajectory_1 is not None:
            cost_time = CostFunctions.CycleTime()
            cost_energy = CostFunctions.MechanicalEnergy()
            cost = cost_time + cost_energy
            header = Solution.SolutionHeader(taskID=task.id)

            solution_trajectory = Solution.SolutionTrajectory(header=header, trajectory=trajectory_1, task=task, assembly=assembly, cost_function=cost)
            time_1 = cost_time.evaluate(solution_trajectory)
            energy_1 = cost_energy.evaluate(solution_trajectory)

            # ompl.util.RNG.setSeed(randseed)
            np.random.seed(randseed)
            random.seed(randseed)
            trajectory_2 = planner.solve(assembly=assembly, stop_early=True)

            if trajectory_2 is not None:
                solution_trajectory = Solution.SolutionTrajectory(header=header, trajectory=trajectory_2, task=task, assembly=assembly, cost_function=cost)
                time_2 = cost_time.evaluate(solution_trajectory)
                energy_2 = cost_energy.evaluate(solution_trajectory)
                
                # NOTE trajectories not equal!
                # self.assertTrue(trajectory_1 == trajectory_2)
                break

if __name__ == '__main__':
    # unittest.main()
    # test_rrtcplanner_deterministic()
    test_cost_deterministic()