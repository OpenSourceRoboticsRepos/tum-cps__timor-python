from pathlib import Path
from typing import List, Tuple

import numpy as np

from timor import ModulesDB, ModuleAssembly, Task
from timor.task import Goals

BASE_MODULE = '103'
DB = 'modrob-gen2'
EEF_MODULE = 'GEP2010IL'
TASK_FILE = Path(__file__).parent.joinpath("user_study_task.json")


def prepare_for_user_study(db: ModulesDB) -> ModulesDB:
    """Prepares the database for the user study by adding a base module."""
    keep_connectors = {c.id for c in db.all_connectors if c.size in ([80], [])}
    removed_bases = {'104', '105', '105'}
    removed_links = {'21', '22', '10', '17', '8', '15', '14', '8'}  # There are a lot of links that are quite similar
    discard = removed_bases | removed_links | {'61'}  # 61 is a test module
    modules = {m for m in db if all(c in keep_connectors for c in m.available_connectors) and m.id not in discard}
    return ModulesDB(modules, name='User Study Modules', package_dir=db._package_dir)


def evaluate(assembly: ModuleAssembly, task: Task.Task, info: bool = True, strict: bool = False
             ) -> Tuple[List[np.ndarray], int, float]:
    """Evaluates a user guess and prints the result.

    :param assembly: The assembly to evaluate
    :param task: The task to evaluate the assembly for
    :param info: Whether to print the result to the console
    :param strict: Whether to interrupt the evaluation if at least one goal is not met
    """
    q_goals = []
    successes = 0
    cost = sum(m.mass for m in assembly.module_instances)
    for goal in task.goals:
        assert isinstance(goal, Goals.At), "Error in the user study, unexpected goal."
        q, success = assembly.robot.ik(goal.goal_pose, max_iter=100, ignore_self_collision=True)
        if success:  # We don't even try if we do not find a solution without collisions
            q, success = assembly.robot.ik(goal.goal_pose, task=task, q_init=q, max_iter=5000, max_n_tries=100)
        if success:
            successes += 1
            if info:
                print("You found a valid configuration for goal {}!".format(goal.id))
        else:
            if info:
                print("You did not find a valid configuration for goal {}.".format(goal.id))
            if strict:
                return q_goals, successes, cost
        q_goals.append(q)
    if info:
        print("The total cost of your configuration is {}.".format(cost))
        print("You can see your configuration in the meshcat viewer.")
    return q_goals, successes, cost
