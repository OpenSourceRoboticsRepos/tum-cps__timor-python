from datetime import datetime
import itertools
import json
from pathlib import Path
import pickle
import random
from typing import Callable, Iterable, List, Tuple

import numpy as np
import optuna
import pygad

from timor import Goals, ModuleAssembly, ModulesDB, Task
from timor.configuration_search import AssemblyFilter
from timor.utilities import logging, module_classification

hp_defaults = {  # These are the result of a previous optimization
    'population_size': 50,
    'num_generations': 500,
    'mutation_probability': 0.237,
    'num_parents_mating': 5,
    'keep_parents': 4,
    'crossover_type': 'single_point',
    'keep_elitism': 5,
    'save_best_solutions': True,
    'save_solutions': True
}

OPTUNA_NUM_GENERATIONS = 100
GA_FILE = Path(__file__).parent.joinpath('GA_results.log')
HISTORY = Path(__file__).parent.joinpath('fitness_history')
STUDY_FILE = Path(__file__).parent / 'hp_optim.pkl'

BASE_MODULE = '103'
DB = 'modrob-gen2'
EEF_MODULE = 'GEP2010IL'
TASK_FILE = Path(__file__).parent.parent.parent.parent.joinpath("user_study/user_study_task.json")


class Common:
    """Define several methods that are used in the ga optimizer."""

    @staticmethod
    def prepare_for_user_study(db: ModulesDB) -> ModulesDB:
        """Prepares the database for the user study by adding a base module."""
        keep_connectors = {c.id for c in db.all_connectors if c.size in ([80], [])}
        removed_bases = {'104', '105'}
        removed_links = {'21', '22', '10', '17', '8', '15', '14'}  # There are a lot of links that are quite similar
        discard = removed_bases | removed_links | {'61'}  # 61 is a test module
        modules = {m for m in db if all(c in keep_connectors for c in m.available_connectors) and m.id not in discard}
        return ModulesDB(modules, name='User Study Modules', package_dir=db._package_dir)

    @staticmethod
    def default_filters(task: Task.Task) -> Tuple[AssemblyFilter.AssemblyFilter, ...]:
        """Returns the default filters used in the user study."""
        create_robot = AssemblyFilter.RobotCreationFilter()
        ik_simple = AssemblyFilter.InverseKinematicsSolvable(ignore_self_collision=True, max_iter=150, max_n_tries=3)
        ik_complex = AssemblyFilter.InverseKinematicsSolvable(task=task, max_iter=5000, max_n_tries=100,
                                                              check_static_torques=True)
        return create_robot, ik_simple, ik_complex

    @staticmethod
    def evaluate(assembly: ModuleAssembly, task: Task.Task, info: bool = True) -> Tuple[List[np.ndarray], int, float]:
        """Evaluates a user guess and prints the result."""
        q_goals = []
        successes = 0
        cost = sum(m.mass for m in assembly.module_instances)
        for goal in task.goals:
            assert isinstance(goal, Goals.At), "Error in the user study, unexpected goal."
            q, success = assembly.robot.ik(goal.goal_pose, max_iter=1000, ignore_self_collision=True)
            if success:  # We don't even try if we do not find a solution without collisions
                q, success = assembly.robot.ik(goal.goal_pose, task=task, q_init=q, max_iter=5000, max_n_tries=100)
            if success:
                successes += 1
                if info:
                    print("You found a valid configuration for goal {}!".format(goal.id))
            else:
                if info:
                    print("You did not find a valid configuration for goal {}.".format(goal.id))
            q_goals.append(q)
        if info:
            print("The total cost of your configuration is {}.".format(cost))
            print("You can see your configuration in the meshcat viewer.")
        return q_goals, successes, cost

    def eval_with_filters(self, assembly: ModuleAssembly, task: Task.Task,
                          filters: Tuple[AssemblyFilter.AssemblyFilter, ...],
                          verbose: bool = False) -> Tuple[AssemblyFilter.IntermediateFilterResults, int]:
        """Evaluates whether the assembly is a valid solution for the task.

        :param assembly: The assembly to evaluate
        :param task: The task to evaluate the assembly for
        :param filters: The filters to apply to the assembly in evaluation
        :param verbose: Whether to print information to the console
        """
        success, results = self.run_filters(filters, assembly, task)
        if verbose:
            raise NotImplementedError("Verbose mode not implemented")
        return results, success

    @staticmethod
    def run_filters(filters: Iterable[AssemblyFilter.AssemblyFilter],
                    assembly: ModuleAssembly,
                    task: Task.Task) -> Tuple[bool, AssemblyFilter.IntermediateFilterResults]:
        """
        Runs a sequence of filters on an assembly.

        :param filters: A sequence of filter types
        :param assembly: The assembly to be checked
        :param task: The task to be evaluated
        :return: True, if the assembly passes all filters + all results generated by the filters
        """
        AssemblyFilter.assert_filters_compatible((type(f) for f in filters))
        results = AssemblyFilter.IntermediateFilterResults()
        for fltr in filters:
            if not fltr.check(assembly, task, results):
                return False, results
        return True, results

    def local_log(*msg, console=True):
        """Log to file and console"""
        msg = ' '.join(map(str, msg))
        dt = datetime.today().strftime('%m-%d-%H-%M-%S')
        with GA_FILE.open('a') as f:
            f.write(f"{dt}: {msg}")
            f.write('\n')
        if console:
            print(msg)


class GA:
    """
    Define a generic algorithm interface to search for the optimal solution.
    """

    def __init__(self):
        """Define several local varibales."""
        self.utils = Common()
        self.db = self.utils.prepare_for_user_study(ModulesDB.from_name(DB))
        self.task = Task.Task.from_json_file(TASK_FILE, None)
        self.filters = self.utils.default_filters(self.task)
        self.bases, self.links, self.joints, self.eefs = map(lambda DB: sorted(DB, key=lambda m: m.id),
                                                             module_classification.divide_db_in_types(self.db))
        self.num2id = {i: m.id for i, m in zip(range(1, len(self.db) + 1),
                                               itertools.chain(self.bases, self.eefs, self.joints, self.links))}
        self.trial = None
        # self.num_iter = 0

    @staticmethod
    def optimize(db: ModulesDB,
                 fitness_func: Callable[[List[int], int], float],
                 genome_structure: str = 'B-L-J-L-J-L-J-L-J-L-J-L-J-L-E',
                 hyperparameters: dict = None) -> pygad.GA:
        """
        Takes a modules db and optimizes assemblies given a fitness function.

        :param db: The modules db
        :param fitness_func: Takes a solution (list of module ids) and a solution_index (int), returns a fitness value
        :param genome_structure: A string of the form 'X-...X', X can be B (base), L (link), J (joint), E (end effector)
        :param hyperparameters: A dictionary of hyperparameters to override the defaults
        """
        bases, links, joints, eefs = map(lambda DB: sorted(DB, key=lambda m: m.id),
                                         module_classification.divide_db_in_types(db))
        link_ids = tuple(m.id for m in links)
        joint_ids = tuple(m.id for m in joints)

        genes = genome_structure.split('-')[1:-1]  # remove B and E which are not part of the optimization
        num2id = {i: m.id for i, m in zip(range(1, len(db) + 1), itertools.chain(bases, eefs, joints, links))}
        id2num = {ID: i for i, ID in num2id.items()}
        id2num['000'] = 0  # this encodes the "no module" option

        def get_gene_space(genome: str) -> List[int]:
            """Maps L: link or nothing and J: joint or nothing"""
            if genome == 'L':
                return [0] + list(map(id2num.get, link_ids))
            elif genome == 'J':
                return [0] + list(map(id2num.get, joint_ids))

        J = id2num[joint_ids[0]]
        L = lambda: id2num[random.choice(link_ids + ('000',))]  # Link ID

        hp = hp_defaults.copy()
        if hyperparameters is not None:
            hp.update(hyperparameters)

        initial_population = [  # Create a couple random solutions that do have modules at all positions
            [L(), J, L(), J, L(), J, L(), J, L(), J, L(), J, L()] for _ in range(hp.pop('population_size'))
        ]
        ga_instance = pygad.GA(
            num_genes=len(genes),
            fitness_func=fitness_func,
            gene_space=[get_gene_space(g) for g in genes],
            gene_type=int,
            initial_population=initial_population,
            **hp
        )
        ga_instance.run()
        return ga_instance

    def fitness(self, solution: List[int], solution_idx: int) -> float:
        """The fitness function."""
        # nonlocal num_iter
        # num_iter += 1
        solution = [1] + [i for i in solution if i != 0] + [2]  # add B and E
        robot = map(self.num2id.get, solution)
        assembly = ModuleAssembly.from_serial_modules(self.db, robot)
        results, suc = self.utils.eval_with_filters(assembly, self.task, self.filters)
        if suc:
            f = 1 / assembly.mass
        else:
            f = 1 / float('inf')
        if self.trial is not None:
            self.trial.report(f)
            if self.trial.should_prune():
                raise optuna.TrialPruned()
        return f

    def solution(self):
        """Iterate over all assemblies with at most 6 DOF"""
        self.utils.local_log("---------- Starting new run ----------", console=False)
        logging.setLevel('WARN')

        if self.trial is not None:
            hp = {
                'population_size': self.trial.suggest_int('population_size', 5, 50),
                'num_generations': OPTUNA_NUM_GENERATIONS,
                'mutation_probability': self.trial.suggest_float('mutation_probability', 0.005, 0.3),
                'num_parents_mating': self.trial.suggest_int('num_parents_mating', 1, 5),
                'crossover_type': self.trial.suggest_categorical('crossover_type', ['single_point', 'two_points']),
                'keep_elitism': self.trial.suggest_int('keep_elitism', 1, 5),
                'save_best_solutions': False,
                'save_solutions': False,
            }
            hp['keep_parents'] = self.trial.suggest_int('keep_parents', 1, hp['num_parents_mating'])
            self.utils.local_log(json.dumps(hp), console=False)
        else:
            hp = None

        ga_instance = self.optimize(self.db, fitness_func=self.fitness, hyperparameters=hp)

        to_console = True if self.trial is None else False  # Only log to console if we are not in optuna
        names_for_best_solution = \
            tuple(self.db.by_id[self.num2id[i]].name for i in ga_instance.best_solution()[0] if i != 0)
        self.utils.local_log("Best solution:", ', '.join(names_for_best_solution), console=to_console)
        self.utils.local_log("Best solution cost:", 1 / ga_instance.best_solution()[1], console=to_console)
        self.utils.local_log("Best solution found in generation:",
                             ga_instance.best_solution_generation, console=to_console)

        fitness_hist = ga_instance.best_solutions_fitness
        savefile = HISTORY.joinpath('best_solutions_fitness_' + datetime.now().strftime('%m-%d-%H-%M-%S') + '.pkl')
        with savefile.open('wb') as f:
            pickle.dump(fitness_hist, f)

        return 1 / ga_instance.best_solution()[1]


if __name__ == '__main__':
    HISTORY.mkdir(exist_ok=True)
    for _ in range(1):
        ga = GA()
        ga.solution()
