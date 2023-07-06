from pathlib import Path

import pandas as pd
from pygad import pygad

import numpy as np
import optuna

from timor.task.GA import GA
from timor import ModuleAssembly
from timor.configuration_search.AssemblyFilter import default_filters, run_filters
from timor.task.Task import Task

# Set up the benchmark parameters
num_runs = 2  # Number of benchmark runs
# num_generations = 20  # Number of generations per run
num_individuals = 1000

task_file = 'random/task_seed_28.json'
task = Task.from_json_file(Path(__file__).parent.joinpath(task_file), None)
filters = default_filters(task)


def _fitness_func(assembly: ModuleAssembly, ga_instance: pygad.GA, solution_idx: int) -> float:
    """Fitness function for the genetic algorithm."""
    _, suc = run_filters(filters, assembly, task)
    if suc:
        f = 1 / assembly.mass
    else:
        f = 1 / np.inf
    return f


def objective(trial):
    """Define an objective function to be minimized."""
    # tODO: suggest_int/suggest_uniform
    population_size = trial.suggest_categorical('population_size', [10, 20, 30])
    mutation_probability = trial.suggest_categorical('mutation_probability', [0.15, 0.2, 0.25])

    ga = GA('modrob-gen2')
    hp = {'population_size': population_size,
          'mutation_probability': mutation_probability,
          'num_generations': num_individuals // population_size}
    ga_ins = ga.optimize(_fitness_func, hp)
    best_solution = ga_ins.best_solutions
    mass = ga.pre_computation_fitness(list(best_solution[-1])).mass
    # TODO: optuna.pruners:stop early for bad hp
    # TODO: current performance, include in the fitness function(video in the tutorial, call_back function)
    # TODO: hyperband, bootstrap(quarter of the data)

    return mass


results = []

for run in range(num_runs):
    # TODO: built-in in optuna, study summary for optuna
    # TODO: dashboard
    # TODO: optuna study(pickle)
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=10)

    for t in study.trials:
        results.append({
            'Run': run,
            'Population Size': t.params['population_size'],
            'Mutation Probability': t.params['mutation_probability'],
            'Best Mass': t.value
        })

results_df = pd.DataFrame(results, index=range(len(results)))
# results_df = pd.concat([pd.DataFrame(data) for data in results], ignore_index=True)
# Print the benchmark results
print(results_df)

# Save the benchmark results to a CSV file
results_df.to_csv('benchmark_results_2.csv', index=False)
