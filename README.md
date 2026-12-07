# Daily electricity peak forecasting in Île-de-France

ML project, ESILV A4 (Machine Learning course, Nédra Mellouli).
Group: Colin BERNARD, Théo BOUCHON, Arthur JOSSET, Loan PARISOT.

We try to predict the daily peak of electricity consumption of Île-de-France (max of the half-hourly values of the day, in MW) from the weather and the calendar, and to detect the high demand days (peak above the 90th percentile of the train set).

## Folders

```
data/
  processed/daily_clean.csv     clean daily dataset (made by notebook 02)
  jours_feries_metropole.csv    public holidays
  fr-en-calendrier-scolaire.csv school holidays (official, from 2017-18)
  vacances-scolaires-data.csv   school holidays before 2017 (community file)
project/
  notebooks/                    our notebooks, run them in order
  report/                       final report (PDF) and the result tables (CSV) written by the notebooks
  ai_governance/                CONTRIBUTIONS.md, PROMPT_LOG.md, AI_AUDIT.md
                                and first_versions/ (first AI versions of notebooks 04-07)
```

Notebooks:
- `01_initial_eda.ipynb`: small first EDA from week 1 (train years only)
- `02_data_cleaning_daily_dataset.ipynb`: cleaning of the consumption and weather data, calendar features, creation of `daily_clean.csv`
- `03_baselines.ipynb`: analysis of the target and features, train / validation / test split, baselines
- `04_feature_selection.ipynb`: feature selection (filter, RFE, Lasso), CV on train only
- `05_models_tuning.ipynb`: 6 models tuned with GridSearchCV and TimeSeriesSplit, compared on validation
- `06_ensembles_advanced.ipynb`: voting, bagging, stacking, MLP, and high demand days
- `07_error_analysis.ipynb`: errors of the chosen model on validation, bootstrap confidence intervals
- `08_final_evaluation.ipynb`: final model refit on train + validation, evaluated once on the test set

## Data

The raw files are too big for GitHub (about 2.6 GB), so they are not in the repo. To run 01 and 02 you need to download them into `data/`:
- RTE eco2mix regional consumption (consolidated and definitive): https://odre.opendatasoft.com/explore/dataset/eco2mix-regional-cons-def/ (also on https://www.data.gouv.fr/datasets/donnees-eco2mix-regionales-consolidees-et-definitives), file `eco2mix-regional-cons-def.csv`
- Météo-France hourly weather, files `H_XX_2010-2019.csv`, `H_XX_previous-2020-2024.csv` and `H_XX_latest-2025-2026.csv` for XX = 75, 77, 78, 91, 92, 93, 94, 95: https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires
- the holiday files are already in `data/` (sources: https://www.data.gouv.fr/datasets/jours-feries-en-france and https://www.data.gouv.fr/datasets/le-calendrier-scolaire)

Notebooks 03 to 08 only need `data/processed/daily_clean.csv`, which is in the repo.

## How to run

```
pip install -r requirements.txt
```
Then open the notebooks from `project/notebooks/` (the paths are relative, `../../data`).

Split: train 2013-2022, validation 2023-2024, test 2025-01 to 2026-08. The test period is kept for the final evaluation only.
