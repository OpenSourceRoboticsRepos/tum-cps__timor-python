from pathlib import Path
import pickle

import pandas as pd
from pygad import pygad

import numpy as np
import optuna

from timor.task.GA import GA
from timor import ModuleAssembly
from timor.configuration_search.AssemblyFilter import default_filters, run_filters
from timor.task.Task import Task

# Set up the benchmark parameters
num_runs = 1
num_individuals = 100
# best_fitness = np.inf
# TODO:

task_file = 'random/task_seed_28.json'
task = Task.from_json_file(Path(__file__).parent.joinpath(task_file), None)
filters = default_filters(task)


def _fitness_func(assembly: ModuleAssembly, ga_instance: pygad.GA, solution_idx: int) -> float:
    """Fitness function for the genetic algorithm."""
    _, suc = run_filters(filters, assembly, task)
    if suc:
        fitness = 1 / assembly.mass
    else:
        fitness = 1 / np.inf
    return fitness
    # TODO: #joints, multiple objective functions


def objective(trial):
    """Define an objective function to be minimized."""
    population_size = trial.suggest_int('population_size', 10, 50)
    mutation_probability = trial.suggest_float('mutation_probability', 0.05, 0.3)

    ga = GA('modrob-gen2')
    hp = {'population_size': population_size,
          'mutation_probability': mutation_probability,
          'num_generations': num_individuals // population_size}

    def on_generation_callback(ga: pygad.GA) -> None:
        last_fitness = ga.last_generation_fitness
        trial.report(last_fitness, ga.generations_completed)

    ga_ins = ga.optimize(_fitness_func, hp, on_generation=on_generation_callback)
    # TODO: merge
    best_solution = ga_ins.best_solutions
    mass = ga.pre_computation_fitness(list(best_solution[-1])).mass
    return mass


def optuna_callback(study_case, trial):
    """Callback for Optuna to save the best fitness."""
    # global best_fitness
    best_fitness = np.inf
    if study_case.best_value is not None and study.best_value < best_fitness:
        best_fitness = study_case.best_value
        print(f"New best fitness: {best_fitness}")


results = []
study_df = None
study = None
for run in range(num_runs):
    hyperband_pruner = optuna.pruners.HyperbandPruner(min_resource=500)
    study = optuna.create_study(storage="sqlite:///db.sqlite3", direction='minimize', pruner=hyperband_pruner)
    study.optimize(objective, n_trials=10, callbacks=[optuna_callback])
    study_df = study.trials_dataframe()

    for t in study.trials:
        results.append({
            'Run': run,
            'Population Size': t.params['population_size'],
            'Mutation Probability': t.params['mutation_probability'],
            'Best Mass': t.value
        })

with open('study.pickle', 'wb') as f:
    pickle.dump(study, f)

with open('results.pickle', 'wb') as f:
    pickle.dump(results, f)

print(study_df)
results_df = pd.DataFrame(results, index=range(len(results)))
print(results_df)
# results_df.to_csv('benchmark_results.csv', index=False)
