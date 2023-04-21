#!/usr/bin/env python3
# Author: Jonathan Külz
# Date: 23.01.23
from datetime import datetime
import itertools
import json
import multiprocessing
import pickle
from typing import Union

import matplotlib.pyplot as plt
import optuna
import random
import pygad
import ray
import ray.util.actor_pool

from timor import Transformation
from timor.utilities import logging, module_classification

from common import *
from ga_optimize import optimize

OPTUNA_NUM_GENERATIONS = 100
GA_FILE = Path(__file__).parent.joinpath('GA_results.log')
HISTORY = Path(__file__).parent.joinpath('fitness_history')
STUDY_FILE = Path(__file__).parent / 'hp_optim.pkl'


@ray.remote
class FitnessActor:
    """A ray actor that can be used to calculate fitness values for individual robots in parallel."""

    def __init__(self, task_file: str, filters: Tuple[AssemblyFilter.AssemblyFilter, ...], db_name: str):
        """Create Fitness Actor for a specific task, filters, and module database."""
        self.task = Task.Task.from_json_file(task_file, None)
        self.filters = filters
        self.db = prepare_for_user_study(ModulesDB.from_name(db_name))
        bases, links, joints, eefs = \
            map(lambda DB: sorted(DB, key=lambda m: m.id), module_classification.divide_db_in_types(self.db))
        self.num2id = {i: m.id for i, m in zip(range(1, len(self.db) + 1), itertools.chain(bases, eefs, joints, links))}

    def calc_fitness(self, genome: List[Union[float, int]], genome_structure: str):
        """Calc fitness of a single genome defining a robot."""
        genes = genome_structure.split('-')
        # Find index of last X in genes
        try:
            last_X = len(genes) - 1 - genes[::-1].index('X')
        except ValueError:
            last_X = 0
        modules = [1] + [i for i in genome[last_X+1:] if i != 0] + [2]  # add B and E
        if last_X == 2:
            base_pose = Transformation.from_translation(genome[:3])
        elif last_X == 0:
            base_pose = Transformation.neutral()  # No base pose
        else:
            raise NotImplementedError(f"Cannot interpret a first {last_X} genes as a base pose")
        robot = map(self.num2id.get, modules)
        assembly = ModuleAssembly.from_serial_modules(self.db, robot)
        assembly.robot.set_base_placement(base_pose)

        results, suc = eval_with_filters(assembly, self.task, self.filters)
        if suc:
            f = 1 / assembly.mass
        else:
            f = 1 / float('inf')
        return f


def local_log(*msg, console=True):
    """Log to file and console"""
    msg = ' '.join(map(str, msg))
    dt = datetime.today().strftime('%m-%d-%H-%M-%S')
    with GA_FILE.open('a') as f:
        f.write(f"{dt}: {msg}")
        f.write('\n')
    if console:
        print(msg)


def main(trial=None) -> float:
    """
    Iterate over all assemblies with at most 6 DOF

    :param trial: An optuna trial object if this main function is used for HP optimization
    """
    local_log("---------- Starting new run ----------", console=False)
    logging.setLevel('WARN')
    db = prepare_for_user_study(ModulesDB.from_name(DB))
    task = Task.Task.from_json_file(TASK_FILE, None)
    filters = default_filters(task)
    bases, links, joints, eefs = map(lambda DB: sorted(DB, key=lambda m: m.id), module_classification.divide_db_in_types(db))
    num2id = {i: m.id for i, m in zip(range(1, len(db) + 1), itertools.chain(bases, eefs, joints, links))}
    num_iter = 0

    def fitness(solution: List[int], solution_idx: int,
                genome_structure: str = 'B-L-J-L-J-L-J-L-J-L-J-L-J-L-E') -> float:
        """The fitness function."""
        nonlocal num_iter
        num_iter += 1
        genes = genome_structure.split('-')
        # Find index of last X in genes
        try:
            last_X = len(genes) - 1 - genes[::-1].index('X')
        except ValueError:
            last_X = 0
        modules = [1] + [i for i in solution[last_X+1:] if i != 0] + [2]  # add B and E
        if last_X == 2:
            base_pose = Transformation.from_translation(solution[:3])
        elif last_X == 0:
            base_pose = Transformation.neutral()  # No base pose
        else:
            raise NotImplementedError(f"Cannot interpret a first {last_X} genes as a base pose")
        robot = map(num2id.get, modules)
        assembly = ModuleAssembly.from_serial_modules(db, robot)
        assembly.robot.set_base_placement(base_pose)

        results, suc = eval_with_filters(assembly, task, filters)
        if suc:
            f = 1 / assembly.mass
        else:
            f = 1 / float('inf')
        if trial is not None:
            trial.report(f, num_iter)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return f

    if trial is not None:
        hp = {
            'population_size': trial.suggest_int('population_size', 5, 50),
            'num_generations': OPTUNA_NUM_GENERATIONS,
            'mutation_probability': trial.suggest_float('mutation_probability', 0.005, 0.3),
            'num_parents_mating': trial.suggest_int('num_parents_mating', 1, 5),
            'crossover_type': trial.suggest_categorical('crossover_type', ['single_point', 'two_points']),
            'keep_elitism': trial.suggest_int('keep_elitism', 1, 5),
            'save_best_solutions': False,
            'save_solutions': False,
        }
        hp['keep_parents'] = trial.suggest_int('keep_parents', 1, hp['num_parents_mating'])
        local_log(json.dumps(hp), console=False)
    else:
        hp = None

    genome_structure = 'X-X-X-B-L-J-L-J-L-J-L-J-L-J-L-J-L-E'  # position + base + up to 6 DOF

    def ga_fitness(ga_instance, solution, solution_idx):
        """Helper to make pickle happy"""
        return tuple(pool.map(lambda a, v: a.calc_fitness.remote(*v),
                              zip(solution, itertools.repeat(genome_structure))))
        # return tuple(fitness(sol, idx, genome_structure) for sol, idx in zip(solution, solution_idx))

    pool = ray.util.actor_pool.ActorPool(
        [FitnessActor.remote(TASK_FILE, filters, DB) for _ in range(multiprocessing.cpu_count())])
    ga_instance = optimize(db,
                           fitness_func=ga_fitness,
                           hyperparameters=hp,
                           genome_structure=genome_structure)

    to_console = True if trial is None else False  # Only log to console if we are not in optuna
    local_log(f"Best genome: {ga_instance.best_solution()[0]} with fitness {1 / ga_instance.best_solution()[1]}")
    names_for_best_solution = \
        tuple(db.by_id[num2id[i]].name for i in ga_instance.best_solution()[0] if i != 0 and isinstance(i, int))
    local_log("Best solution:", ', '.join(names_for_best_solution), console=to_console)
    local_log("Best solution cost:", 1 / ga_instance.best_solution()[1], console=to_console)
    local_log("Best solution found in generation:", ga_instance.best_solution_generation, console=to_console)

    fitness_hist = ga_instance.best_solutions_fitness
    savefile = HISTORY.joinpath('best_solutions_fitness_' + datetime.now().strftime('%m-%d-%H-%M-%S') + '.pkl')
    with savefile.open('wb') as f:
        pickle.dump(fitness_hist, f)

    # if to_console:
        # Let's see some visuals
        # plt.close('all')
        # ga_instance.plot_fitness()
        # ga_instance.plot_genes()
        # ga_instance.plot_new_solution_rate()

    return 1 / ga_instance.best_solution()[1]  # Return a "reward" for optuna


def hp_tuning():
    """Optimize hyperparameters with optuna"""
    hyperband_pruner = optuna.pruners.HyperbandPruner(min_resource=500)
    study = optuna.create_study(direction='minimize', pruner=hyperband_pruner)
    try:
        # Parallelization can be done, for instructions, see:
        # https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/004_distributed.html
        study.optimize(main, n_trials=200, n_jobs=1)
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        print("Best trial:")
        print(study.best_trial)
        print("Saving study at {}".format(str(STUDY_FILE)))
        with STUDY_FILE.open('wb') as f:
            pickle.dump(study, f)

    from optuna.visualization import plot_contour
    fig = plot_contour(study)
    fig.write_html(str(STUDY_FILE) + '.html')


if __name__ == '__main__':
    """Run the evolutionary algorithm."""
    # hp_tuning()  # Runs the hyperparameter tuning, but be aware that it takes a long time
    HISTORY.mkdir(exist_ok=True)
    for _ in range(50):
        main()  # Runs the main function with default hyperparameters
