import sys

from mcs.optimize.Sampler import CartesianSampler
from mcs.optimize.TaskGenerator import GoalBasedTaskGenerator
import numpy as np
from pygad import pygad

from timor import ModuleAssembly
from timor.configuration_search.AssemblyFilter import default_filters, run_filters
from timor.task.GA import GA

sys.path.append('/home/drla/Documents/hiwi/mcs/src')


default_limits = np.hstack([-np.ones((3, 1)), np.ones((3, 1))])
sampler = CartesianSampler(default_limits)
gen_2 = GoalBasedTaskGenerator(n_goals=3, pose_sampler=sampler, seed=1, goals_ordered=True)
task = gen_2.__next__()
filters = default_filters(task)


def _fitness_func(assembly: ModuleAssembly, ga_instance: pygad.GA, solution_idx: int) -> float:
    """Fitness function for the genetic algorithm."""
    results, suc = run_filters(filters, assembly, task)
    if suc:
        # f = 1 / np.exp(assembly.mass)
        f = 1 / assembly.mass
        # f = np.exp(-assembly.mass)
    else:
        f = 1 / np.inf
    return f


ga = GA('modrob-gen2')
ga_ins = ga.optimize(_fitness_func, hp={'num_generations': 20})

best_solution = ga_ins.best_solutions
best_fitness = ga_ins.best_solutions_fitness

mass = ga.pre_computation_fitness(list(best_solution[-1])).mass

print("Best Fitness:", best_fitness)
print("Best Solution:", best_solution)
print("Final mass:", mass)
