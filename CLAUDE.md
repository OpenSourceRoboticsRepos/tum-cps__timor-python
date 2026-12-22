# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What it is

Timor Python, the "Toolbox for Industrial Modular Robotics" (Külz, Mayer, Althoff, IROS 2023, doi
10.1109/IROS55552.2023.10341935, arXiv 2209.06758). It assembles robot modules (JSON descriptions), generates the
kinematic, dynamic and collision model (URDF or Pinocchio), and searches for assemblies that solve a task.

## Build and test

```bash
pip install -e .[dev]                                           # builds timor.utilities.ik_cpp against the pin wheels
cd src && python -m pytest -m "not imports and not full" ../tests
```

At import, timor downloads module sets and JSON schemata from cobra.cps.cit.tum.de into `src/cache/`.

## Architecture

- `src/timor/Module.py`: `AtomicModule`, `ModulesDB`, `ModuleAssembly` (`to_urdf`, `to_pin_robot`)
- `src/timor/Robot.py`: `PinRobot` (forward and inverse kinematics, dynamics, collisions)
- `src/timor/configuration_search/`: `LiuIterator.Science2019` (pruning iterator), `AssemblyFilter`, `GA`
- `src/timor/task/`: tasks, goals, tolerances, constraints, cost functions, solutions (CoBRA format)
- `src/timor_sample_robots/`: bundled module sets (IMPROV, geometric primitives, panda)
- `tutorials/experiment_one.ipynb`: experiment 1 of the paper; `user_study/README.md`: where experiment 2 is

## Docker (replication)

`Dockerfile` installs two versions: `/opt/venv-paper` (commit `c15ec61`, tag `IROS_user_study`, which
`user_study/README.md` names as the code of the paper; fetched from the authors' GitHub mirror) and `/opt/venv-main`
(this checkout). Files in `docker/demo/`:

- `run_demo.bash [paper|exp1|cs|ga|summary|verify|tests]`: entry point; settings `CS_RUNS`, `GA_TRIALS`, `GA_JOBS`,
  `GA_FIRST_SEED`, `OUT_DIR`
- `exp1_models.py`: runs the authors' notebook cells, then times the direct Pinocchio conversion
- `ga_trial.py`: one seeded run of the authors' `user_study/ga_solution.py`
- `verify_solution.py`: independent check of a found assembly (pose, limits, collisions, torques at the solution)
- `summary.py`: compares with the paper and prints `[demo] RESULT: PASS|FAIL`
- `fetch_cobra.py`: build-time download of the public CoBRA module sets

CPU only; no display needed.
