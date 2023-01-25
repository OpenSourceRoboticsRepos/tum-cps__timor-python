#!/usr/bin/env python3
# Author: Jonathan Külz
# Date: 23.01.23
from pathlib import Path
import sys

import tqdm
from timor.utilities import logging

from common import *
sys.path.append(str(Path(__file__).parent.parent.joinpath('tutorials')))
from improv_iterator import Science2019Iterator


def main():
    """Iterate over all assemblies with at most 6 DOF"""
    logging.setLevel('WARN')
    db = prepare_for_user_study(ModulesDB.from_name(DB))
    task = Task.Task.from_json_file(TASK_FILE, None)
    iterator = Science2019Iterator(db, min_dof=0, max_dof=6, max_in_between_link_modules=1)
    best = float('inf')
    for assembly in tqdm.tqdm(iterator, total=len(iterator)):
        if assembly.mass > best:
            continue  # We will not improve
        q, suc, cost = evaluate(assembly, task, info=False, strict=True)
        if suc == len(task.goals):
            print("Found a valid configuration for all goals!")
            if cost < best:
                best = cost
                print(', '.join(assembly.original_module_ids))
                print("New best cost: {}".format(best))
                print("Configurations: {}".format(q))
                print("-" * 80)


if __name__ == '__main__':
    """Run the brute force algorithm"""
    main()
