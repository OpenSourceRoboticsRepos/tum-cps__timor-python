import configparser
from copy import deepcopy
import csv
import itertools
from pathlib import Path
import random
from typing import Callable, Dict, List, Optional, Tuple, Union

from matplotlib import pyplot as plt
from networkx import MultiDiGraph
import networkx as nx
import numpy as np
import pygad

from mcs.optimize.ga.common import *
from mcs.TaskSolver import *
from timor import AtomicModule, Connector, ModuleAssembly, ModulesDB
from timor.configuration_search.AssemblyFilter import default_filters, run_filters
from timor.task import CostFunctions
from timor.task import Solution
from timor.task import Task
from timor.utilities import logging, module_classification, visualization


class GA:
    """
    Set up a GA solver to optimize the solution for the module assembly problem.

    The idea of a genetic algorithm is to mimic the process of natural selection and evolution to solve optimization
    problems. It involves creating a population of potential solutions (chromosomes), applying genetic operators
    like crossover and mutation to generate offsprings, evaluating their fitness, and selecting the fittest individuals
    for the next generation. In this solver, our target is to select candidate modules from a module base and assemble
    them in a sequence aiming to minimize a pre-given fitness function.The iterative process ends after a pre-defined
    number of iterations. Notice that our solver is only written for modules with exactly two connectors!
    """

    # Define toolbox-level default hyperparameters which can be overwritten by user preferences.
    hp: dict = {'population_size': 20,
                'num_generations': 1,
                'mutation_probability': 0.237,
                'num_parents_mating': 5,
                'keep_parents': 4,
                'keep_elitism': 5,
                'save_best_solutions': True,
                'save_solutions': True
                }

    def __init__(self, mod: Union[str, ModulesDB]):
        """
        Define several variables.

        :param mod: Either the name of the module or a module instance that will be analyzed.
        """
        if isinstance(mod, str):
            self.db: ModulesDB = ModulesDB.from_name(mod)
        elif isinstance(mod, ModulesDB):
            self.db: ModulesDB = mod

        # divide the database into different types of modules
        self.bases: Tuple[AtomicModule]
        self.links: Tuple[AtomicModule]
        self.joints: Tuple[AtomicModule]
        self.eefs: Tuple[AtomicModule]
        self.bases, self.links, self.joints, self.eefs = map(
            lambda DB: sorted(DB, key=lambda m: m.id),
            module_classification.divide_db_in_types(self.db)
        )
        self.base_ids: Tuple[str, ...] = tuple(m.id for m in self.bases)
        self.link_ids: Tuple[str, ...] = tuple(m.id for m in self.links)
        self.joint_ids: Tuple[str, ...] = tuple(m.id for m in self.joints)
        self.eef_ids: Tuple[str, ...] = tuple(m.id for m in self.eefs)

        # transform num and id to each other. Notice that 'id' is the module property in the database while 'num' is the
        # index of the module in the database starting from 1.
        self.num2id: dict = {i: m.id for i, m in zip(range(1, len(self.db) + 1),
                                                     itertools.chain(self.bases, self.eefs, self.joints, self.links))}
        self.id2num: dict = {ID: i for i, ID in self.num2id.items()}

        # get the connectivity graph based on the database
        self.G: MultiDiGraph = self.db.connectivity_graph

        # the length of the initial genetic section, including a base, multiple links and joints, and an end effector.
        self.gene_len: int = 15
        # The probability of adding a joint in the func get_initial_population aiming to increase Dof of the robot.
        self.prob_joint: float = 0.5

        # get gene space by initially adding the base, then the links and joints, finally the end effector
        self.gene_space: list = [[self.id2num[_id] for _id in self.base_ids]]
        for _ in range(self.gene_len - 2):
            self.gene_space.append([self.id2num[_id] for _id in self.joint_ids + self.link_ids])
        self.gene_space.append([self.id2num[_id] for _id in self.eef_ids])

        # store connectors in a dictionary with the id as the key, with each id corresponding to two connectors.
        self.id_to_connectors: Dict[str, List[Connector, Connector]] = {}
        for connector in self.db.all_connectors:
            id_num = connector.parent.in_module.id
            # Check if the id is already in the dictionary.
            # Notice that this particular part actually works for more than 2 connectors.
            if id_num in self.id_to_connectors:
                self.id_to_connectors[id_num].append(connector)
            else:
                self.id_to_connectors[id_num] = [connector]

        # check the number of connectors for each key
        for key, value in self.id_to_connectors.items():
            if len(value) != 2:
                raise ValueError("Our module base only supports modules with exactly two connectors.")

        # get the hyperparameters from the config file. They will overwrite the class defaults if given.
        config = configparser.ConfigParser()
        config.read('timor.config')
        section = 'ga_hp'
        if section in config.sections():
            self.hp: dict = {}
            for option in config.options(section):
                self.hp[option] = config.get(section, option)

        self._last_ga_instance: Optional[pygad.GA] = None

    def check_offspring(self, offspring: np.ndarray) -> bool:
        """
        Serves as a testing-helper function to check whether all the modules in an offspring can be connected.

        :param offspring: The offspring to be checked. Notice, offspring consists of "num", not "id".
        """
        id_list = tuple(map(self.num2id.get, offspring))
        # Create a dictionary to keep track of used connectors
        most_recently_used_connector = None

        for i in range(len(id_list) - 1):
            curr_id = id_list[i]
            next_id = id_list[i + 1]
            # get the connectors for the current and next ids
            curr_connectors = self.id_to_connectors[curr_id]
            next_connectors = self.id_to_connectors[next_id]
            # check each pair of neighboring connectors
            found_connection = False
            for curr_connector, next_connector in itertools.product(curr_connectors, next_connectors):
                if curr_connector.id == most_recently_used_connector:
                    continue
                if curr_connector.connects(next_connector):
                    found_connection = True
                    most_recently_used_connector = next_connector.id
                    break
            if not found_connection:
                return False
        return True

    def single_crossover(self, parents: np.ndarray, offspring_size: Tuple, ga_instance: pygad.GA) -> np.ndarray:
        """
        Performs single-point crossover between parents to create new offspring, which is returned when it is valid.

        Generally speaking, the genetic section after the split point in 'parent1' is replaced with the genetic section
        after the same split point in 'parent2'. Notice parents consists of "num" not "id".

        :params parents: Indicates the whole parental generation of genetic sections. The shape is (N,M).
        :params offspring_size: Indicates the size of the offspring to be produced. It is a tuple (N,M).
        :params ga_instance: The instance of pygad.GA class.
        """
        offspring = []  # store the generated offspring
        while len(offspring) != offspring_size[0]:
            parent1 = parents[random.randint(0, parents.shape[0] - 1), :].copy()
            parent2 = parents[random.randint(0, parents.shape[0] - 1), :].copy()
            random_split_point = np.random.choice(range(offspring_size[1]))
            # assemble the two sections of the parents
            parent1[random_split_point:] = parent2[random_split_point:]
            # if self.check_split_point(random_split_point, parent1):
            if self.check_offspring(parent1):
                offspring.append(parent1)
        return np.array(offspring)

    def _find_modules_with_same_connectors(self, key: str) -> List[str]:
        """
        Serves as a helper function for mutation.

        Find all keys in id_to_connectors that contain the same value, since a module can only be replaced by a module
        with the same connectors regarding its type, size and gender, not necessarily the same id.

        :param key: The key to be checked
        """
        same_connectors = self.id_to_connectors[key]
        modules_with_same_connectors = []
        for k, connectors in self.id_to_connectors.items():
            # check if the two connectors are the same
            connector_1 = (connectors[0].type, connectors[0].size, connectors[0].gender)
            connector_2 = (connectors[1].type, connectors[1].size, connectors[1].gender)
            same_connector_1 = (same_connectors[0].type, same_connectors[0].size, same_connectors[0].gender)
            same_connector_2 = (same_connectors[1].type, same_connectors[1].size, same_connectors[1].gender)

            if (connector_1 == same_connector_1 and connector_2 == same_connector_2) or \
                    (connector_1 == same_connector_2 and connector_2 == same_connector_1):
                modules_with_same_connectors.append(k)
        return modules_with_same_connectors

    def mutation(self, offspring: np.ndarray, ga_instance: pygad.GA) -> np.ndarray:
        """
        Performs mutation on each chromosome of the offspring by randomly selecting a gene and replacing it.

        The replacement is based on finding modules with the same connectors as the initial module, and the
        replacement candidate is chosen randomly. Notice offspring contains "num" not "id".

        :param offspring: The offspring to be mutated.
        :param ga_instance: The instance of pygad.GA class.
        """
        for chromosome_idx in range(offspring.shape[0]):
            # get random mutated gene location
            random_gene_idx = np.random.choice(range(offspring.shape[1]))
            gene_initial_num = offspring[chromosome_idx, random_gene_idx]
            gene_initial_id = self.num2id[gene_initial_num]
            # find all modules with the same connectors as the initial module
            replacement_candidates = self._find_modules_with_same_connectors(gene_initial_id)
            # choose a random module from the candidates
            gene_new_id = np.random.choice(replacement_candidates)
            gene_new_num = self.id2num[gene_new_id]
            # replace the gene
            offspring[chromosome_idx, random_gene_idx] = gene_new_num
        return offspring

    def _get_initial_population(self, population_size) -> List[Union[list, dict]]:
        """
        Generates the initial population for the genetic algorithm.

        It returns a list of chromosomes, where each chromosome represents a potential solution.
        Each chromosome is a list of genes, where each gene represents a module. The first gene is the base,
        the last gene is the end effector, and the genes in between are links and joints. The length of the chromosome
        equals to the gene_len.

        :param population_size: The number of chromosomes in the initial population.
        """
        initial_population = []
        for _ in range(population_size):
            # randomly choose a base and an end effector, and get the shortest path between them initially
            B = self.db.by_id[random.choice(self.base_ids)]
            E = self.db.by_id[random.choice(self.eef_ids)]
            path = nx.shortest_path(self.G, B, E)
            while len(path) < self.gene_len:
                # return edge connecting the two modules in the randomly selected location
                loc = random.randint(0, len(path) - 2)
                if path[loc] is path[loc + 1]:
                    num_edges = self.G.number_of_edges(path[loc], path[loc + 1])
                    rand_edge = random.randint(0, num_edges - 1)
                    shortest_path = [[(path[loc], path[loc + 1], rand_edge)]]
                else:
                    shortest_path = list(nx.all_simple_edge_paths(self.G, path[loc], path[loc + 1], cutoff=1))
                # c_p,c_f are connectors on previous edges
                c_p = self.G.edges[shortest_path[0][0]]['connectors'][0]
                c_f = self.G.edges[shortest_path[0][0]]['connectors'][1]
                # P_n,F_n are the modules that are connected to the previous and following modules
                P_n = list(self.G.neighbors(path[0]))
                F_n = list(self.G.neighbors(path[1]))
                # shared_n are the modules that are shared by the two modules
                shared_n = [m for m in P_n if m in F_n]
                # remove the modules that are base or end effector modules.
                shared_n = [m for m in shared_n if not any(
                    con.type == 'eef' or con.type == 'base' for con in
                    m.available_connectors.values())]
                # shuffle the shared_n to avoid the same module being selected
                random.shuffle(shared_n)
                # loop through the shared_n and stops when the first joint is found
                loc_joint = 0
                for i in range(len(shared_n)):
                    if shared_n[i].id in self.joint_ids:
                        loc_joint = i
                        break
                if random.random() < self.prob_joint:
                    shared_n = shared_n[loc_joint:] + shared_n[:loc_joint]
                # loop through the shared_n to find the compatible module
                for m in shared_n:
                    # c1,c2 are connectors on X(inserted module)
                    c_x1 = list(m.available_connectors.values())[0]
                    c_x2 = list(m.available_connectors.values())[1]
                    # check if the two connectors are compatible
                    if (c_p.connects(c_x2) and c_f.connects(c_x1)) or (c_p.connects(c_x1) and c_f.connects(c_x2)):
                        path.insert(1, m)
                        break
            for i in range(len(path)):
                path[i] = self.id2num[path[i].id]
            initial_population.append(path)

        # remove population_size from hp to avoid error in pygad
        return initial_population

    def _pre_computation_fitness(self, solution: List[int]) -> ModuleAssembly:
        """
        Perform pre-computation for the fitness function.

        It converts the solution from "num" to "id" and assembles the modules in a chain.

        :param solution: The solution to be evaluated, which consists of "num" not "id".
        """
        robot = map(self.num2id.get, solution)
        assembly = ModuleAssembly.from_serial_modules(self.db, robot)
        return assembly

    def optimize(self, fitness_function: Callable[[ModuleAssembly, pygad.GA, int], float], hp: dict = None) -> pygad.GA:
        """
        Optimize the solution for the GA solver.

        Users can specify the hyperparameters for the GA. If not specified, the default hyperparameters will be used.
        :param fitness_function: the fitness function for the GA. It should take three arguments: a ModuleAssembly
            which is to be evaluated as well as the GA instance and the index of the solution in the population. It is
            up to the user which of these arguments are used in the fitness function.
        :param hp: Optional hyperparameters overriding the user and default hyperparameters.
        """
        if hp is None:
            hp = {}
        run_hp = deepcopy(self.hp)
        run_hp.update(hp)

        def fitness(_ga: pygad.GA, solution: List[int], solution_idx: int) -> float:
            """Fitness function for the genetic algorithm."""
            assembly = self._pre_computation_fitness(solution)
            return fitness_function(assembly, _ga, solution_idx)

        ga_instance = pygad.GA(
            num_genes=self.gene_len,
            fitness_func=fitness,
            gene_space=self.gene_space,
            gene_type=int,
            initial_population=self._get_initial_population(run_hp.pop('population_size')),
            crossover_type=self.single_crossover,
            mutation_type=self.mutation,
            **run_hp
        )
        ga_instance.run()
        self._last_ga_instance = ga_instance
        return ga_instance

    def visualize_fitness_history(self, **kwargs):
        """Visualize the fitness values over generations."""
        if self._last_ga_instance is None:
            logging.warning('No GA instance has been run yet.')
            return
        plt.plot(self._last_ga_instance.best_solutions_fitness)
        plt.xlabel('Generation')
        plt.ylabel('Fitness')
        plt.title('Fitness values over generations')
        if "idx" in kwargs:
            plt.savefig('fitness' + str(kwargs["idx"]) + '.png')
        else:
            plt.savefig('fitness.png')
        # plt.show()


if __name__ == '__main__':
    logging.setLevel("WARNING")
    # task_file = 'user_study/task_seed_28.json'
    # task = Task.Task.from_json_file(Path(__file__).parent.parent.parent.parent.joinpath(task_file), None)
    tasks = prepare_tasks(testing=True, difficulty="easy", n_training_tasks=1)

    with open('cost_scores.csv', 'w') as csv_file:  
        writer = csv.writer(csv_file)
        writer.writerow(["idx", "dof", "cycleTime", "QDist", "energy"])

    for idx, task in enumerate(tasks):
        filters = default_filters(task)
        def _fitness_func(assembly: ModuleAssembly, ga_instance: pygad.GA, solution_idx: int) -> float:
            """Fitness function for the genetic algorithm."""
            results, suc = run_filters(filters, assembly, task)
            if suc:
                f = 1 / assembly.mass
            else:
                f = 1 / float('inf')
            return f

        def _trajectory_based_fitness_func(assembly: ModuleAssembly, ga_instance: pygad.GA, solution_idx: int) -> float:
            """Fitness function for the genetic algorithm."""
            # gathered from initial population over one "easy" task
            mean_cycle_time = 12.08
            mean_qdist = 43.42
            mean_energy = 1123.62

            # weights as used in Liu paper "Optimizing performance in automation through modular robots"
            w_energy = 1
            w_time = 0.2

            planner = SimpleHierarchicalPlanner(task=task, assembly=assembly, filters=filters)
            trajectory = planner.solve(assembly=assembly, stop_early=True)
            if trajectory is not None:
                cost = CostFunctions.CycleTime() * w_time + CostFunctions.MechanicalEnergy() * w_energy
                header = Solution.SolutionHeader(taskID=task.id)
                solution_trajectory = Solution.SolutionTrajectory(header=header, trajectory=trajectory, task=task, assembly=assembly, cost_function=cost)
                cycle_cost = CostFunctions.CycleTime().evaluate(solution_trajectory)
                qdist_cost = CostFunctions.QDist().evaluate(solution_trajectory)
                energy_cost = CostFunctions.MechanicalEnergy().evaluate(solution_trajectory)

                # debugging
                with open('cost_scores.csv', 'a+') as csv_file:  
                    writer = csv.writer(csv_file)
                    writer.writerow([solution_idx, assembly.nJoints, cycle_cost, qdist_cost,energy_cost])

                return 1 / cost.evaluate(solution_trajectory)
            else:
                # give flat penalty
                # TODO give score based on fine-grained filter results?
                return 1 / float('inf')
            
        def _enhanced_fitness_func(assembly: ModuleAssembly, ga_instance: pygad.GA, solution_idx: int) -> float:
            """Fitness function for the genetic algorithm."""

            # some ugly hyperparameters for pseudo-normalization
            max_mass = 50
            max_l2_norm = 10
            max_angle = np.pi
            penalty = 1
            fitness = 0

            robot = assembly.to_pin_robot()
            filters = [RobotCreationFilter(), InverseKinematicsSolvable(task=task), StaticTorquesValid()]
            planner = SimpleHierarchicalPlanner(task=task, assembly=assembly, filters=filters)
            # TODO deactivate trajectory calculation for now
            if planner.solve(assembly=assembly, stop_early=False):
                return -(assembly.mass / max_mass)
            else:
                # TODO where retries for ik() performed?
                ik_score = []
                penalty_score = []
                for goal in task.goals:
                    if not intermediate_results.goal_ik_success[goal.id]:  # case: ik() fail, with or without self collisions
                        # calculate scores for ik()
                        pose_closest = robot.fk(intermediate_results.q_goal_pose[goal.id])
                        t_goal = goal.goal_pose[:3, 3]
                        r_goal = goal.goal_pose[:3, :3]
                        t_closest = pose_closest[:3, 3]
                        r_closest = pose_closest[:3, :3]
                        axisangle = rot_mat2axis_angle(
                            r_goal @ r_closest.T)
                        angle = abs(axisangle[-1])
                        l2_norm = np.linalg.norm(t_goal - t_closest)
                        ik_score.append(l2_norm / max_l2_norm + angle / max_angle)
                    else:
                        ik_score.append(0)

                    # calculate score resulting from torque violations or obstacle collisions
                    torques = intermediate_results.tau_static[goal.id]
                    max_torques = robot.joint_torque_limits
                    torque_violation = np.any(np.greater(torques, max_torques))
                    collision = not intermediate_results.avoid_obstcl_collision[goal.id]
                    if torque_violation or collision:
                        penalty_score.append(penalty)
                    else:
                        penalty_score.append(0)

                # calculate final score
                scores_per_goal = np.sum(ik_score, penalty_score)   # TODO ensure elementwise sum
                fitness = np.sum(scores_per_goal)
                return -(assembly.mass / max_mass + fitness)

        ga = GA('modrob-gen2')
        ga_ins = ga.optimize(_trajectory_based_fitness_func)
        # TODO log if task was solvable/ with what fitness
        # ga.visualize_fitness_history(idx=idx)

    # visualize trajectory of best solution
    assembly = ga._pre_computation_fitness(ga_ins.best_solutions[0])
    robot = assembly.to_pin_robot()
    planner = SimpleHierarchicalPlanner(task=task, assembly=assembly, filters=filters)
    trajectory = planner.solve(assembly=assembly, stop_early=True)

    if trajectory is not None:
        viz = task.visualize()
        trajectory.visualize(viz=viz, assembly=assembly)
        visualization.animation(robot=robot, q=trajectory.q, dt=0.1, visualizer=viz)
        input("Press Enter to continue...")

