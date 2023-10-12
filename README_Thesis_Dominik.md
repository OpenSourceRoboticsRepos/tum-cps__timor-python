# README for reproducing the results from the thesis Automatic Generation and Solving of Assembly Tasks following the NIST Assembly Benchmarks

## Setup

- **Option 1:** Unpack the code from the .zip folder.
- **Option 2:** Clone the 'thesis-dominik' branch from timor-python on GitLab. Note that it is possible that the branch was deleted.

    ```bash
    git clone --branch thesis-dominik --single-branch https://gitlab.lrz.de/tum-cps/timor-python.git .
    ```

Then, install timor-python as described on the [timor-python pypi website](https://pypi.org/project/timor-python/).
In short, navigate to timor-python folder and run:

```bash
pip install -e .
```

(For more details, refer to Timor's README: )

- To obtain the STL files used in this thesis, install Git LFS and pull the items with the following commands:

    ```bash
    git lfs install
    git lfs pull
    ```

- To use the tutorial notebook, install Jupyter Notebook with:

    ```bash
    pip install jupyterlab
    ```

## Using the Code

- Navigate to 'timor-python/tutorials/create_and_solve_taskboard.ipynb'.
- Run the notebook from the tutorials folder using:

    ```bash
    jupyter lab
    ```

    This notebook showcases all the functionality of the code presented in the thesis.

    (Code is tested with Python 3.10.12)

(Contact <dominik.garstenauer@tum.de>)
