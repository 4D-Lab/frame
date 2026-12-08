<p align="center">
  <img height="300" src="https://raw.githubusercontent.com/4D-Lab/logos/refs/heads/main/frame.png"/>
</p>

This repository introduces **FRAME**, a framework for learning **fragment-based molecular representations** to enhance the interpretability of graph neural networks for drug discovery applications. FRAME represents chemically meaningful fragments as graph nodes and is compatible with several GNN architectures, including GCN, GAT, and AttentiveFP. It also integrates Integrated Gradients to generate more transparent and chemically grounded model explanations. FRAME also supports the conventional atom-based GNNs for easier comparison.

If you want to learn more and explore whether fragment-based molecular representation is for you, we encourage you to check out our [*preprint*](https://doi.org/10.48550/ARXIV.2610.29589). 

If you find FRAME useful in your work, please cite

```bib
@misc{lopes_2026_frame,
  author = {Lopes Almeida,  Rafael and P\"{o}hner, Ina},
  title = {Fragment-Level Graph Encoding for Interpretable Molecular Property Prediction},
  publisher = {arXiv},
  year = {2026},
  doi = {10.48550/ARXIV.2610.29589}
}
```

## Table of Contents

- [Installation](#installation)
- [How to prepare your data](#dataset-requirements)
- [Tool configurations: Train, tune, runtime settings](#configuration)
- [Usage examples](#usage)
- [Notebooks](#notebooks)
- [Licence](#licence)

## Installation

We recommend using [`uv`](https://docs.astral.sh/uv/) to install FRAME, which picks the right `torch` wheels (CUDA 13.2) for you.

1. Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) if you don't already have it.
2. Clone the repo.
3. From the project root, run:

    ```console
    uv sync
    ```

    That creates a `.venv/` with Python 3.12+ and installs FRAME along with everything it depends on. You can use prefix commands with `uv run` (e.g. `uv run frame_tune -c parameters.yaml`).


    To install the `frame_*` commands globally (isolated in their own environment, available on your `PATH` without having to activate a venv), use `uv tool install`:

    ```console
    uv tool install .
    ```

### Prefer not to use `uv`?

If you'd rather not use `uv`, you can also install the dependencies declared in [pyproject.toml](pyproject.toml) directly with `pip`, e.g.,
in a `conda` environment with Python 3.12+:


```console
conda create -n frame python=3.13 -c conda-forge
conda activate frame
```

If your CUDA version differs from the example below (CUDA 13.2), you may need to adjust the wheels for `torch` and `torch-scatter` manually to match your CUDA version:

```console
pip install torch==2.12.1+cu132 --index-url "https://download.pytorch.org/whl/cu132"
pip install torch_scatter==2.1.2+pt212cu132 --no-index --find-links "https://data.pyg.org/whl/torch-2.12.1+cu132.html" --only-binary=:all:
```

Then, from the FRAME project root, run:

```console
pip install .
```

## Dataset Requirements
The CSV file used in FRAME **must** include the following columns:

- **`id`** – A unique identifier for each entry.  
- **`smiles`** – The SMILES representation of the molecule.  
- **`label`** – The target value or class associated with each molecule.  
- **`set`** – Indicates the data split for each entry. This column must contain one of the following values:  
  - `train` (training data) 
  - `valid` (data used for early stopping) 
  - `test` (external test data)

Please ensure that all entries follow this structure so the dataset can be correctly loaded and processed by the pipeline.


## Configuration
All model parameters and runtime settings are defined in a YAML configuration file.  
An example file, [`parameters.yaml`](./parameters.yaml), is provided.

### Example: Defining hyperparameter ranges for tuning
To enable hyperparameter optimization, define parameters using `min` and `max`:

```yaml
Tune:
  hidden_channels:
    min: 64
    max: 128
```

### Example: Setting fixed parameter values
If you want to specify fixed values without optimization, use `value`:

```yaml
Tune:
  hidden_channels:
    value: 64
```

## **Usage**
All entry points accept a `-c/--config` parameter pointing to the YAML config file.

- Generate a processed dataset:
```bash
frame_gen -c parameters.yaml
```

- Run Optuna hyperparameter tuning:
```bash
frame_tune -c parameters.yaml
```

- Train a single model using values in the `Tune` section:
```bash
frame_train -c parameters.yaml
```

- Evaluate trained with the test set:
```bash
frame_eval -c parameters.yaml
```

- Explain and run model prediction:
```bash
frame_explain -c parameters.yaml
```

## Notebooks

Two walkthrough notebooks in [`notebooks/`](notebooks) run the whole
pipeline end to end on a public benchmark dataset:

- [`classification_walkthrough.ipynb`](notebooks/classification_walkthrough.ipynb)
  — binary classification on BRICS fragment graphs.
- [`regression_walkthrough.ipynb`](notebooks/regression_walkthrough.ipynb)
  — regression on atom-level graphs.

Both read `notebooks/bace.csv`, a reduced copy of the MoleculeNet BACE
dataset. That file is third-party data, not covered by this
repository's licence; see [`notebooks/DATA.md`](notebooks/DATA.md) for
its origin, the changes made to it, and how to cite it.

## Licence

The FRAME source code is released under the MIT Licence; see
[`LICENSE`](LICENSE). The benchmark dataset redistributed under
[`notebooks/`](notebooks) is third-party data covered separately, as
documented in [`notebooks/DATA.md`](notebooks/DATA.md).
