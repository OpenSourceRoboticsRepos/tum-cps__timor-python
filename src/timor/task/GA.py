import configparser
from copy import deepcopy
import itertools
from pathlib import Path
import random
from typing import Callable, List, Optional, Union

from matplotlib import pyplot as plt
from networkx import MultiDiGraph
import networkx as nx
import numpy as np
import pygad

from mcs.optimize.ga.common import *
from timor import AtomicModule, ModuleAssembly, ModulesDB
from timor.configuration_search.AssemblyFilter import default_filters, eval_with_filters, \
                                    RobotCreationFilter, InverseKinematicsSolvable, StaticTorquesValid
from timor.task import Task
from timor.utilities import logging, module_classification


class GA:
    """
    Create a genetic algorithm to solve the module assembly problem.

    The idea of a genetic algorithm is to mimic the process of natural selection and evolution to solve optimization
    problems. It involves creating a population of potential solutions (chromosomes), applying genetic operators
    like crossover and mutation to generate offsprings, evaluating their fitness, and selecting the fittest individuals
    for the next generation. This iterative process continues until a satisfactory solution is found.
    """

    # Define ga hyperparameters as class variables.
    hp = {'population_size': 50,
          'num_generations': 10,
          'mutation_probability': 0.237,
          'num_parents_mating': 5,
          'keep_parents': 4,
          'keep_elitism': 5,
          'save_best_solutions': True,
          'save_solutions': True
          }

    # The length of the initial genetic section, including a base, multiple links and joints, and an end effector.
    gene_len: int = 15
    # The probability of adding a joint in the func get_initial_population aiming to increase Dof of the robot.
    prob_joint: float = 0.5

    def __init__(self, mod: Union[str, ModulesDB]):
        """
        Define several variables.

        :param mod: The input name of the module that will be analyzed.
        """
        if isinstance(mod, str):
            self.module: str = mod
            self.db: ModulesDB = ModulesDB.from_name(self.module)
        elif isinstance(mod, ModulesDB):
            self.db: ModulesDB = mod

        # divide the database into different types of modules
        self.bases: List[AtomicModule]
        self.links: List[AtomicModule]
        self.joints: List[AtomicModule]
        self.eefs: List[AtomicModule]
        self.bases, self.links, self.joints, self.eefs = map(
            lambda DB: sorted(DB, key=lambda m: m.id),
            module_classification.divide_db_in_types(self.db)
        )
        self.base_ids: tuple = tuple(m.id for m in self.bases)
        self.link_ids: tuple = tuple(m.id for m in self.links)
        self.joint_ids: tuple = tuple(m.id for m in self.joints)
        self.eef_ids: tuple = tuple(m.id for m in self.eefs)

        # transform the module id to a number and reverse
        self.num2id: dict = {i: m.id for i, m in zip(range(1, len(self.db) + 1),
                                                     itertools.chain(self.bases, self.eefs, self.joints, self.links))}
        self.id2num: dict = {ID: i for i, ID in self.num2id.items()}

        # get the connectivity graph based on the database
        self.G: MultiDiGraph = self.db.connectivity_graph

        # get gene space by initially adding the base, then the links and joints, finally the end effector
        self.gene_space: list = [list(map(self.id2num.get, self.base_ids))]
        for _ in range(self.gene_len - 2):
            self.gene_space.append(list(map(self.id2num.get, self.link_ids + self.joint_ids)))
        self.gene_space.append(list(map(self.id2num.get, self.eef_ids)))

        # store connectors in a dictionary with the id as the key, with each id corresponding to two connectors.
        self.id_to_connectors: dict = {}
        for connector in tuple(self.db.all_connectors):
            id_num = connector.id[0]
            # Check if the id is already in the dictionary.
            if id_num in self.id_to_connectors:
                self.id_to_connectors[id_num].append(connector)
            else:
                self.id_to_connectors[id_num] = [connector]

        # Check the number of connectors for each key
        for key, value in self.id_to_connectors.items():
            if len(value) != 2:
                raise ValueError("Our module base only supports modules with exactly two connectors.")

        # get the hyperparameters from the config file
        config = configparser.ConfigParser()
        config.read('timor.config')
        section = 'ga_hp'
        # Check if the hp variable is defined in the config
        if section in config.sections():
            self.hp: dict = {}
            for option in config.options(section):
                self.hp[option] = config.get(section, option)

        self._last_ga_instance: Optional[pygad.GA] = None

    def check_offspring(self, offspring: np.ndarray) -> bool:
        """
        Served as a testing-helper function to check whether all the modules in an offspring can be connected.

        Notice that offspring is a list of numbers, not module ids.

        :param offspring: The offspring to be checked.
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

    def check_split_point(self, loc: int, offspring: np.ndarray) -> bool:
        """Check whether the connection surrounding the split point is valid. Served as a helper function for crossover.

        Notice that offspring is a list of numbers, not module ids.

        :param loc: The split point.
        :param offspring: The whole offspring to be checked.
        """
        id_list = tuple(map(self.num2id.get, offspring))
        # Create a dictionary to keep track of used connectors
        most_recently_used_connector = None

        # check the connection between the module before and after the split point
        before_id = id_list[loc - 1]
        after_id = id_list[loc]
        # get the connectors for the current and next ids
        curr_connectors = self.id_to_connectors[before_id]
        next_connectors = self.id_to_connectors[after_id]
        # check each pair of neighboring connectors
        found_connection = False
        for curr_connector, next_connector in itertools.product(curr_connectors, next_connectors):
            if curr_connector.id == most_recently_used_connector:
                continue
            if curr_connector.connects(next_connector):
                found_connection = True
                break
        return found_connection

    def single_crossover(self, parents: np.ndarray, offspring_size: np.ndarray, ga_instance: pygad.GA) -> np.ndarray:
        """
        Performs single-point crossover between parents to create new offspring, which is returned when it is valid.

        Generally speaking, the genetic section after the split point in 'parent1' is replaced with the genetic section
        after the same split point in 'parent2'. Notice parents are lists of numbers.

        :params: parents, indicates the whole parental generation of genetic sections. The shape is (N,M).
        :params: offspring_size, indicates the size of the offspring to be produced. It is a numpy array (N,M).
        :params: ga_instance, instance of pygad.GA class
        """
        offspring = []  # store the generated offspring
        idx = 0  # keep track of which parents to use
        while len(offspring) != offspring_size[0]:
            parent1 = parents[idx % parents.shape[0], :].copy()
            parent2 = parents[(idx + 1) % parents.shape[0], :].copy()
            random_split_point = np.random.choice(range(offspring_size[1]))
            # assemble the two sections of the parents
            parent1[random_split_point:] = parent2[random_split_point:]

            # if self.check_split_point(random_split_point, parent1):
            if self.check_offspring(parent1):
                offspring.append(parent1)
                idx += 1
        return np.array(offspring)

    def find_modules_with_same_connectors(self, key: str) -> List[str]:
        """
        Find all keys in id_to_connectors that contain the same two connectors as id_to_connectors[key].

        Served as a helper function for mutation.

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
        replacement candidate is chosen randomly. Notice offspring is a list of numbers.

        :param offspring: The offspring to be mutated.
        :param ga_instance: The genetic algorithm instance.
        """
        for chromosome_idx in range(offspring.shape[0]):
            # get random mutated gene location
            random_gene_idx = np.random.choice(range(offspring.shape[1]))
            gene_initial_num = offspring[chromosome_idx, random_gene_idx]
            gene_initial_id = self.num2id[gene_initial_num]
            # find all modules with the same connectors as the initial module
            replacement_candidates = self.find_modules_with_same_connectors(gene_initial_id)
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

        Notice that this function is a private function, and should not be called from outside.
        """
        initial_population = []
        for _ in range(population_size):
            # randomly choose a base and an end effector, and get the shortest path between them initially
            B = self.db.by_id[random.choice(self.base_ids)]
            E = self.db.by_id[random.choice(self.eef_ids)]
            path = nx.shortest_path(self.G, B, E)
            # Each path length equals to gene_len.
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

    def pre_computation_fitness(self, solution: List[int]) -> ModuleAssembly:
        """Preform pre-computation for the fitness function."""
        robot = map(self.num2id.get, solution)
        assembly = ModuleAssembly.from_serial_modules(self.db, robot)
        return assembly

    def solution(self, fitness_function: Callable[[ModuleAssembly, pygad.GA, int], float], hp: dict = None) -> pygad.GA:
        """
        Get the solution for the GA.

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
            assembly = self.pre_computation_fitness(solution)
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

    def visualize_solution(self):
        """Visualize the fitness values over generations."""
        if self._last_ga_instance is None:
            logging.warning('No GA instance has been run yet.')
            return
        plt.plot(self._last_ga_instance.best_solutions_fitness)
        plt.xlabel('Generation')
        plt.ylabel('Fitness')
        plt.title('Fitness values over generations')
        plt.show()


if __name__ == '__main__':
    logging.setLevel("WARNING")
    task_file = 'user_study/task_seed_28.json'
    task = Task.Task.from_json_file(Path(__file__).parent.parent.parent.parent.joinpath(task_file), None)
    tasks = prepare_tasks(testing=False, difficulty="easy", n_training_tasks=10)
    filters = default_filters(task)

    def _fitness_func(assembly: ModuleAssembly, ga_instance: pygad.GA, solution_idx: int) -> float:
        """Fitness function for the genetic algorithm."""
        results, suc = eval_with_filters(assembly, task, filters)
        if suc:
            f = 1 / assembly.mass
        else:
            f = 1 / float('inf')
        return f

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
            # TODO calculate fitness based on trajectory
            # * eef travel distance
            # * eef travel time
            # * energy consumption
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
    ga_ins = ga.solution(_fitness_func)

    # visualize the best solution
    best_solution = ga_ins.best_solutions[0]
    viz = task.visualize()
    best_assembly = ga.pre_computation_fitness(best_solution)
    best_robot = best_assembly.to_pin_robot()
    best_robot.visualize(viz)