# Contributions

We split the project in 4 modules with one owner each. The owner wrote the prompts of his module, checked the results. We still talked about every step together, and the final evaluation (notebook 08) was decided by all of us.

| Module | Owner | Files | What was done |
|---|---|---|---|
| M1 - Data and error analysis | Colin BERNARD | `02_data_cleaning_daily_dataset.ipynb`, `07_error_analysis.ipynb`, `report/bootstrap_ci_val.csv`, `report/errors_by_group_val.csv`, README, requirements | eco2mix and Météo-France data, 8 weather stations, time zones, spikes, school calendars, daily dataset; errors by month and type of day, bootstrap intervals, limitations; GitHub repository |
| M2 - EDA and feature selection | Arthur JOSSET | `01_initial_eda.ipynb`, `04_feature_selection.ipynb`, `report/selected_features.csv` | first EDA on train, correlation and mutual information, RFE and Lasso with time series CV, HDD base, regional temperature vs Montsouris |
| M3 - Baselines and models | Théo BOUCHON | `03_baselines.ipynb`, `05_models_tuning.ipynb`, `report/baseline_results_val.csv`, `report/best_params.csv`, `report/models_results_val.csv` | D-7 / D-1 persistence and linear baselines, majority class and logistic regression, GridSearchCV with TimeSeriesSplit on 6 models of the course |
| M4 - Ensembles and high demand days | Loan PARISOT | `06_ensembles_advanced.ipynb`, `report/ensembles_results_val.csv`, `report/high_demand_results_val.csv` | voting, bagging, stacking, MLP with the Hippert et al. (2001) paper, detection of high demand days with precision / recall / F1 |
| Final evaluation | All | `08_final_evaluation.ipynb`, `report/final_test_results.csv` | one run of the final model on the test set |

Entries in the governance files:
- Colin: PROMPT_LOG 1 and 5, AI_AUDIT 1 and 6
- Arthur: PROMPT_LOG 2, AI_AUDIT 3
- Théo: PROMPT_LOG 3, AI_AUDIT 2 and 4
- Loan: PROMPT_LOG 4, AI_AUDIT 5
- All: PROMPT_LOG 6, report and presentation
