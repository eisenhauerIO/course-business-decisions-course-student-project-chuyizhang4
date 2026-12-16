# Which Home Improvements Pay Off?

Chuyi Zhang · ECON 481 · Business Decisions

I use Ames home sales to predict prices for the [Kaggle House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques). I then ask whether a seller could expect to recover a hypothetical $6,000 deck installation cost. I compare similar homes and look at how the answer changes with the assumptions behind a $15,000 budget.

Open [project.ipynb](project.ipynb) to read the analysis with saved results. Section 5 covers model selection and prediction. Sections 6–9 compare home improvements and explain my recommendation. The data show which features homes had at sale, so the estimated price gaps alone cannot establish the return from adding a feature.

## Run the notebook

From the project root, create the Conda environment once.

```bash
conda env create -f environment.yml
conda activate ames481
jupyter lab project.ipynb
```

If you already have the environment, start with the activation command. Choose the `ames481` Python environment and run the cells in order. The model searches and bootstrap calculations can take several minutes. Keep `auxiliary/` beside the notebook for the prediction, estimation, plotting and table functions.

## Data and results

The [Kaggle data](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) in `data/` include `train.csv`, `test.csv`, `sample_submission.csv` and `data_description.txt`. Dean De Cock assembled the original Ames data.

Running the notebook replaces three files in `files/`.

| File | Contents |
|---|---|
| `submission.csv` | Predicted sale prices for 1,459 test homes in the original ID order |
| `estimates.csv` | Price gaps for all five projects, with intervals where available |
| `decisions.csv` | Budget choices under each set of assumptions |

## Checks

To run the same checks as [the GitHub workflow](.github/workflows/run-notebook.yml), use the active environment from the project root.

```bash
ruff check .
ruff format --check .
python -m pytest --nbmake --nbmake-timeout=900 project.ipynb
python -m pytest -q tests
```

This project follows the [course repository template](https://github.com/eisenhauerIO/projects-student-template).
