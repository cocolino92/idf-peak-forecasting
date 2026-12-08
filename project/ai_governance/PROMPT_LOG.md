# Prompt log

We used Claude to write the code of the main steps. Each time we wrote a first prompt, ran the code on our data and looked at the outputs. When something was wrong we wrote a second prompt in the same chat to fix it, with more constraints: which data to use for what (train / validation / test), which columns, which methods and what we wanted as output. Most of these constraints are things we had decided together before, like keeping the test set for the very end or using our 8 weather stations. The errors we found are explained in AI_AUDIT.md. The first versions of the notebooks are in `first_versions/` and the corrected ones in `notebooks/`.

## 1. Data cleaning and daily dataset
Author: Colin BERNARD - 22/11/2026

Goal: We needed one row per day with the peak, the weather and the calendar, without using validation or test years to make cleaning choices.

First prompt:

```
For our ML project we want to predict the daily peak electricity consumption of Île-de-France one day ahead. I have eco2mix-regional-cons-def.csv from RTE (half-hourly, all regions), the Météo-France hourly weather files for the 8 departments of Île-de-France (H_75 to H_95, each in 3 files: 2010-2019, previous-2020-2024, latest-2025-2026), jours_feries_metropole.csv and fr-en-calendrier-scolaire.csv. Can you write a Jupyter notebook that cleans the data and builds a daily dataset (one row per day with the target and the features) ready for modelling? The data files are in ../../data relative to the notebook.
```

What was wrong: The code ran but the AI picked the weather stations by itself (Suresnes with 42% of data, Neuilly-sur-Marne with 25%), corrected them with offsets computed on 2021-2026, and the school holidays were empty before 2017. It also created 42 features. See flaw 1 in AI_AUDIT.

Second prompt:

```
I ran your notebook on our real files. It runs, but several things are wrong for our project: the automatic station choice picked Suresnes (42% coverage) for the 92 and Neuilly-sur-Marne (25%) for the 93 without any warning, and the offsets are estimated only on hours where all 8 stations exist, so from the end of 2021; the station choice and the offsets use 2023-2024 (our validation) and even check 2025-2026 (our test); the official school calendar starts in October 2017, so is_school_holiday is 0 for 2013-2016 and your check did not catch it; the spike filter prints a robust std of 0 MW, so the "8 std" rule does nothing; the departments have equal weights; and 42 features is much more than we planned. Please rewrite the notebook with these constraints:

1. Split: train 2013-01-01 to 2022-12-31, validation 2023-2024, test 2025-01-01 to 2026-08-31. Anything chosen or estimated from the data uses the train period only. For validation and test the notebook only builds and counts the rows, it prints no statistics on them.
2. Consumption: print the duplicated timestamps with their values and say if one of them is a daily peak. Set 0 MW values to missing. A spike is a half-hour more than 1,500 MW away from both of its neighbours: print each one with its timestamp and neighbours, then set it to missing. Daily peak = max over the local day (Europe/Paris). Print the days with missing half-hours.
3. Weather: use exactly these 8 stations, selected by NUM_POSTE across all files (two of them are in another department's file): 75114001 Paris-Montsouris (75), 77306001 Melun (77), 78646002 Versailles-INRAE (78), 91103001 Brétigny (91), 75116008 Paris-Longchamp (for the 92), 95088001 Le Bourget (for the 93), 94068001 Saint-Maur (94), 95078001 Pontoise-Aéro (95). No automatic selection and no offsets. Print the temperature coverage of each station on the train period and raise an error if a station is not found.
4. AAAAMMJJHH is in UTC: convert to Europe/Paris before grouping by day. A station-day counts only if it has at least 20 hourly temperatures. Regional T_mean, T_min and T_max = mean of the available stations weighted by the department population (INSEE 2022 populations municipales: 75: 2113705, 77: 1452399, 78: 1470778, 91: 1324546, 92: 1647435, 93: 1681725, 94: 1419531, 95: 1270845), with the weights renormalised on the stations available that day. Print how many days have fewer than 8 stations. Also keep the T_mean of Paris-Montsouris alone as a separate column, for comparison.
5. Humidity (U), wind (FF), rain (RR1), sunshine (INS) and global radiation (GLO) come from Paris-Montsouris only.
6. School holidays, zone C: use fr-en-calendrier-scolaire.csv (dates are UTC strings, the end date is the day classes start again), and for the days before 2017-09-01 use vacances-scolaires-data.csv (columns date, vacances_zone_c, nom_vacances). Print how often the two files agree on the years where both exist. Raise an error if any year from 2013 to 2026 has zero school holiday days.
7. Features, only these: T_mean, T_min, T_max, HDD (base 18 °C), humidity, wind, rain, sunshine, radiation, day of week, month, public holiday, school holiday, bridge day, peak of D-1 and peak of D-7. The target is the peak of day D. Keep the split label as a column.
8. Save one file only: ../../data/processed/daily_clean.csv. No parquet, no correlation table, no plots and no generic notes in this notebook (the analysis is the next step).
9. One step per cell, a short markdown cell before each code cell, simple prints.
```

Result: It worked: `data/processed/daily_clean.csv`, 4991 days and 19 columns, with our 8 stations (98.9% to 100% of data on train) and 123 to 130 school holiday days per year. There was still one mistake from us: we wrote 2017-09-01 for the switch between the two school calendars but the official file starts on 2017-10-21, so we fixed this date by hand.

## 2. Feature selection
Author: Arthur JOSSET - 27/11 to 30/11/2026

Goal: We wanted to know which features to keep, and to check two questions from our spec: the base temperature of the HDD and regional temperature vs Paris-Montsouris.

First prompt:

```
I have a daily dataset of the electricity peak consumption in Ile-de-France (file ../../data/processed/daily_clean.csv). Columns: date, split (train/val/test), peak_mw, T_mean, T_min, T_max, HDD, U_mean, FF_mean, RR_sum, INS_sum, GLO_sum, day_of_week, month, is_holiday, is_school_holiday, is_bridge, peak_lag1, peak_lag7, T_mean_montsouris. Write a Jupyter notebook that does feature selection to find the best features to predict peak_mw.
```

What was wrong: The notebook crashed at the mutual information cell because of missing weather values, the selection was made on the validation set, the final subsets were tested on the test set and T_mean_montsouris was used as a feature. See flaw 3.

Second prompt:

```
Your notebook has several problems. Please rewrite it completely with these constraints.

Data and leakage:
- Path: DATA_DIR = Path("../../data"), file DATA_DIR / "processed" / "daily_clean.csv".
- Right after loading, print the number of rows per split, then drop the test rows. Never plot, describe, fit or evaluate anything on the test period (2025-2026).
- Every imputer (median), scaler and selector must be inside a scikit-learn Pipeline fitted on train only. The weather columns have some missing values: print the number of NaN per column on train and impute them in the pipeline, do not drop rows silently (only the first 7 days of 2013, where peak_lag7 is missing, can be dropped, and print how many rows are dropped).
- All feature selection decisions use TimeSeriesSplit(n_splits=5) on the train split only (no shuffling). The validation split is used only once at the end, to compare the final subsets.

Columns:
- Candidate features: T_mean, T_min, T_max, HDD, U_mean, FF_mean, RR_sum, INS_sum, GLO_sum, day_of_week, month, is_holiday, is_school_holiday, is_bridge, peak_lag1, peak_lag7.
- day_of_week (0 = Monday ... 6 = Sunday, check it by printing the weekday name of the first date) and month (1-12) are categorical: one-hot encode them in the pipeline. Do not create other features except in step 5.
- T_mean_montsouris is NOT a candidate feature (it is Paris only, T_mean is the population-weighted regional mean). Use it only in step 6.

Steps (only these methods, as in our course):
1. Filter: Pearson correlation of each numeric feature with peak_mw on train, and the pairs of features with |r| > 0.9. Then mutual_info_regression (random_state=42) on the imputed train features.
2. Wrapper: RFE with LinearRegression for k in [3, 5, 8, 10, all], CV MAE with TimeSeriesSplit (RFE inside the pipeline).
3. Embedded: LassoCV with cv=TimeSeriesSplit(n_splits=5) on standardized features, print the non-zero coefficients.
4. Do steps 2 and 3 twice: with the lags and without the lags (weather + calendar only), because peak_lag1 is only available if the forecast is made after the peak of the previous day.
5. HDD base: compute HDD = max(0, base - T_mean) for base = 15, 16, 17, 18 °C and compare them with the CV MAE (TimeSeriesSplit, train only) of a LinearRegression on weather + calendar without lags. Print the table.
6. Regional temperature vs Montsouris: same LinearRegression (weather + calendar, no lags), CV MAE on train once with T_mean and once with T_mean_montsouris instead.
7. Final: compare at most 3 subsets (all features, best subset with lags, best subset without lags) with a LinearRegression fitted on train, MAE on validation, next to the persistence D-7 baseline MAE on validation (peak_lag7 as prediction). Save the subsets to ../report/selected_features.csv (columns: subset, feature).

Style:
- Only numpy, pandas, matplotlib and scikit-learn (no seaborn). random_state=42 everywhere.
- One step per cell, few simple plots, short comments.
- After each result, a short markdown in plain English based on the printed numbers (no markdown tables, no "fill in after running").
```

Result: The new version runs to the end. The best RFE subset (20 columns, CV MAE 234.9 MW) is as good as all the features (235.2), so we kept all of them. HDD with base 15-16 °C is a bit better than 18 °C (444 vs 454 MW without lags) and Montsouris is a bit better than the regional mean on train (441.6 vs 454.2). We sent a short third prompt because our list of k for RFE was too small (31 columns after one-hot) and the Montsouris test still used the regional HDD.

## 3. Models and hyperparameter tuning
Author: Théo BOUCHON - 01/12/2026

Goal: Tune the models of the course with a time series cross-validation and compare them with our baselines.

First prompt:

```
I have a daily dataset of the electricity peak consumption in Ile-de-France (file ../../data/processed/daily_clean.csv). Columns: date, split (train/val/test), peak_mw, T_mean, T_min, T_max, HDD, U_mean, FF_mean, RR_sum, INS_sum, GLO_sum, day_of_week, month, is_holiday, is_school_holiday, is_bridge, peak_lag1, peak_lag7, T_mean_montsouris. We already have baselines (persistence D-7 and a linear regression). Write a Jupyter notebook that trains several machine learning models to predict peak_mw, tunes their hyperparameters and compares them with the baselines.
```

What was wrong: The hyperparameters were chosen on the validation set and the same scores were given as results, the models were evaluated on the test set, the baseline was changed to a linear model with lags, 79 rows were dropped and there were models from outside the course. See flaw 4.

Second prompt:

```
Your notebook has several problems. Please rewrite it completely with these constraints.

Data and leakage:
- Path: DATA_DIR = Path("../../data"), file DATA_DIR / "processed" / "daily_clean.csv".
- Right after loading, print the number of rows per split, then drop the test rows. Never fit, predict, plot or save anything on the test period (2025-2026). No refit on train + val.
- Drop only the first 7 days of 2013 (peak_lag7 missing) and print how many rows are dropped. The other missing weather values are imputed with the median inside a scikit-learn Pipeline fitted on train only. Every imputer, encoder and scaler is inside the Pipeline.
- Hyperparameters are tuned with GridSearchCV(cv=TimeSeriesSplit(n_splits=5), scoring="neg_mean_absolute_error") on the train split only. The validation split (2023-2024) is used only once at the end to compare the tuned models with the baselines.

Features (our feature selection notebook already showed that keeping all of them is as good as the RFE subsets):
- with lags: T_mean, T_min, T_max, HDD, U_mean, FF_mean, RR_sum, INS_sum, GLO_sum, day_of_week, month, is_holiday, is_school_holiday, is_bridge, peak_lag1, peak_lag7
- without lags: the same without peak_lag1 and peak_lag7 (peak_lag1 is only known if the forecast is made after the peak of the previous day)
- day_of_week (0 = Monday) and month are one-hot encoded. Do not use T_mean_montsouris and do not create any other feature.

Models (only models from our course): Ridge, Lasso, KNeighborsRegressor, DecisionTreeRegressor, RandomForestRegressor, SVR with RBF kernel. No MLP, no gradient boosting, no LightGBM or XGBoost. For SVR, scale the target with TransformedTargetRegressor(transformer=StandardScaler()). Use these small grids:
- Ridge and Lasso: alpha in [0.1, 1, 10, 100]
- KNN: n_neighbors in [5, 10, 20, 50], weights in ["uniform", "distance"]
- Decision tree: max_depth in [3, 5, 8, 12, None], min_samples_leaf in [1, 5, 20]
- Random forest: n_estimators = 300, max_depth in [8, 12, None], min_samples_leaf in [1, 5], max_features in [0.5, 1.0]
- SVR: C in [1, 10, 100], gamma in ["scale", 0.01, 0.1], epsilon in [0.01, 0.1]
random_state=42 everywhere it exists. Run the whole tuning twice: with lags and without lags.

Results:
- For each model and feature set: best parameters and CV MAE on train (print one table).
- Then each best model (refitted on train by GridSearchCV) predicts the validation set: MAE, RMSE, MAPE and bias (mean of prediction - actual).
- On the same validation rows, the baselines: persistence D-7 (peak_lag7 as prediction, our official baseline), LinearRegression without lags (our week 2 baseline) and persistence D-1 (reference only).
- One bar chart of the validation MAE (models and baselines), and one plot of actual vs predicted on validation for the best model and D-7.
- Save the validation table to ../report/models_results_val.csv and the best parameters to ../report/best_params.csv. Do not save the models, do not create other folders.

Style:
- Only numpy, pandas, matplotlib and scikit-learn. No statistical tests, no permutation importance.
- One step per cell, short comments, simple prints (no Styler, no display of long dicts).
- After each important result, a short markdown cell (1 to 3 sentences, simple student English, no tables) based only on the printed numbers.
```

Result: Best CV MAE with lags: SVR 196.6 MW, Lasso 232.9, Ridge 235.2, random forest 249.7. On validation the random forest gets 251.5 and the SVR 255.9, against 667.7 for D-7 and 420.2 for D-1. Without lags no model beats D-7 (777 to 813 MW) because consumption dropped after 2022. Saved in `report/best_params.csv` and `report/models_results_val.csv`.

## 4. Ensembles, MLP and high demand days
Author: Loan PARISOT - 01/12/2026

Goal: Try voting, bagging and stacking on our tuned models, add one model that is not in the course with a paper to justify it, and detect the high demand days.

First prompt:

```
I have a daily dataset of the electricity peak consumption in Ile-de-France (file ../../data/processed/daily_clean.csv). Columns: date, split (train/val/test), peak_mw, T_mean, T_min, T_max, HDD, U_mean, FF_mean, RR_sum, INS_sum, GLO_sum, day_of_week, month, is_holiday, is_school_holiday, is_bridge, peak_lag1, peak_lag7, T_mean_montsouris. Write a Jupyter notebook that uses ensemble methods (voting, bagging, stacking) and a more advanced model to predict peak_mw and the high demand days (peak above the 90th percentile).
```

What was wrong: The decision thresholds were tuned on the 18 high demand days of the validation set, the "advanced model" was boosting (which is in our course) with no paper, there were 12 new features we did not ask for and everything was also tested on the test set. See flaw 5.

Second prompt:

```
Thanks, but I need to change a lot of things. Please rewrite the whole notebook with these constraints:

1. Setup: first cell with `import os; os.environ["LOKY_MAX_CPU_COUNT"] = "4"` before the other imports. Only numpy, pandas, matplotlib and scikit-learn (no lightgbm, xgboost, seaborn). `DATA_DIR = Path("../../data")`, `REPORT_DIR = Path("../report")`, `RANDOM_STATE = 42`. No warnings.filterwarnings.
2. The test period must never be used, not even for a plot. Right after loading the csv, remove the rows with split == "test". No refit on train+val, no test evaluation, no permutation importance.
3. Drop the first 7 days of 2013 (peak_lag7 is missing). Do not dropna on the weather columns: impute them with the median inside a Pipeline fitted on train only.
4. No new features. Use exactly these: T_mean, T_min, T_max, HDD, U_mean, FF_mean, RR_sum, INS_sum, GLO_sum, is_holiday, is_school_holiday, is_bridge, peak_lag1, peak_lag7, and day_of_week + month one-hot encoded (ColumnTransformer). Not T_mean_montsouris. Numerical columns are standardized.
5. All decisions (hyperparameters, choice of model) are made with TimeSeriesSplit(n_splits=5) on the train set only (GridSearchCV or cross_validate, scoring = MAE). The validation set (2023-2024) is used only once at the end to evaluate the final models. No threshold or parameter tuned on validation.
6. Regression part. Base models already tuned in our previous notebook (keep these values): SVR rbf C=10, epsilon=0.01, gamma=0.01 with the target standardized (TransformedTargetRegressor); Ridge alpha=1; RandomForestRegressor(n_estimators=300, max_features=1.0, min_samples_leaf=1, random_state=42). Then:
   - VotingRegressor with SVR + Ridge + random forest
   - BaggingRegressor of decision trees, small grid on n_estimators [50, 100, 300] and max_samples [0.5, 1.0]
   - StackingRegressor with the same 3 base models and Ridge as final estimator (inner cv = KFold(5) without shuffle)
   For each: CV MAE on train, then MAE, RMSE and bias (mean of prediction - actual) on validation.
7. One algorithm that is not in our course: a neural network (MLPRegressor), inputs and target standardized, small grid on hidden_layer_sizes [(50,), (100,), (50, 50)] and alpha [0.0001, 0.01, 1], max_iter=2000, random_state=42, same CV as above. Add a short markdown that explains how an MLP works and why it makes sense for load forecasting, with this reference only (do not add others): Hippert, H. S., Pedreira, C. E., & Souza, R. C. (2001). Neural networks for short-term load forecasting: a review and evaluation. IEEE Transactions on Power Systems, 16(1), 44-55.
8. Comparison table on validation with: persistence D-7 (our official baseline), persistence D-1, the best single model from before (random forest), the 3 ensembles and the MLP. Save it to REPORT_DIR / "ensembles_results_val.csv".
9. High demand days: threshold = 90th percentile of peak_mw on train only. Print how many high demand days there are in train and in validation. Compare 2 approaches: (a) the best regression model from the CV, flag a day when its prediction is above the threshold; (b) a RandomForestClassifier with class_weight="balanced" (decision threshold 0.5, not tuned). Metrics: confusion matrix, precision, recall and F1 of the high demand class, CV on train then validation once. No accuracy. Save to REPORT_DIR / "high_demand_results_val.csv".
10. Style: one step per cell, short comments, simple prints like print("MAE:", mae). Markdown cells only as short titles before each step, I will write the interpretations myself after running. No markdown tables, no "fill in after running".
```

Result: CV MAE: stacking 193.7, voting 195.0, MLP 219.9, random forest 249.2, bagging 249.6. On validation: voting 241.0, stacking 246.2, random forest 251.5, MLP 265.0. We kept the stacking because it was the best in CV. High demand days on validation: the stacking finds the 18 days with 7 false alarms (F1 0.837), the random forest classifier finds 16 (F1 0.821).

## 5. Error analysis and confidence intervals
Author: Colin BERNARD - 01/12/2026

Goal: See where our model makes the biggest errors and get a confidence interval on the gain compared to D-7, without the test set.

First prompt:

```
I have a daily dataset of the electricity peak consumption in Ile-de-France (file ../../data/processed/daily_clean.csv). Columns: date, split (train/val/test), peak_mw, T_mean, T_min, T_max, HDD, U_mean, FF_mean, RR_sum, INS_sum, GLO_sum, day_of_week, month, is_holiday, is_school_holiday, is_bridge, peak_lag1, peak_lag7, T_mean_montsouris. Our best model is a stacking of SVR, Ridge and random forest, and our baseline is the persistence D-7 (peak of the same day last week). Write a Jupyter notebook that analyses the errors of our model, compares it with the baseline with confidence intervals and discusses the limitations.
```

What was wrong: Everything was computed on the test set, the stacking had other hyperparameters than ours, the error was actual minus prediction (so the bias had the wrong sign) and it used scipy and statsmodels which are not in our requirements. See flaw 6.

Second prompt:

```
Thanks, but I need to change a lot of things. Please rewrite the whole notebook with these constraints:

1. Setup: first cell with `import os; os.environ["LOKY_MAX_CPU_COUNT"] = "4"` before the other imports. Only numpy, pandas, matplotlib and scikit-learn (no scipy, statsmodels, seaborn). `DATA_DIR = Path("../../data")`, `REPORT_DIR = Path("../report")`, `RANDOM_STATE = 42`. No warnings.filterwarnings.
2. The test period must never be used, not even for a plot or a range check. Right after loading the csv, remove the rows with split == "test". The whole analysis is on the validation set (2023-2024) only. No refit on train+val.
3. Drop the first 7 days of 2013 (peak_lag7 is missing). Do not dropna on the weather columns: median imputation inside the Pipeline, fitted on train only.
4. Rebuild exactly our final model, trained on train only, no tuning here:
   - features: T_mean, T_min, T_max, HDD, U_mean, FF_mean, RR_sum, INS_sum, GLO_sum, peak_lag1, peak_lag7 (median imputation + StandardScaler), is_holiday, is_school_holiday, is_bridge (as int, passthrough), day_of_week and month (OneHotEncoder). Not T_mean_montsouris.
   - SVR rbf C=10, epsilon=0.01, gamma=0.01 with the target standardized (TransformedTargetRegressor); Ridge alpha=1; RandomForestRegressor(n_estimators=300, max_features=1.0, min_samples_leaf=1, random_state=42); each one in its own Pipeline with the preprocessing.
   - StackingRegressor of these 3 with Ridge(alpha=1.0) as final estimator and cv=KFold(n_splits=5, shuffle=False).
   Baseline = persistence D-7 (peak_lag7). Also show persistence D-1 (peak_lag1) as a reference.
5. Error convention: error = prediction - actual, so a positive bias means the model predicts too high. Print MAE, RMSE and bias on validation for the stacking, D-7 and D-1.
6. Confidence intervals: paired bootstrap on the validation days (same resampled days for the model and for D-7), 1000 replicates, 95% percentile intervals for the MAE of the model, the MAE of D-7 and the difference. Do it twice: resampling single days, then resampling blocks of 7 consecutive days (because errors of consecutive days are correlated), and print both intervals so we can compare their width. Save to REPORT_DIR / "bootstrap_ci_val.csv".
7. Error analysis on validation, with simple bar plots or line plots:
   - MAE and bias by month
   - MAE and bias by day type: normal weekday, weekend, public holiday, bridge day, school holiday weekday
   - Christmas period (20 December to 5 January) vs the rest
   - cold days (T_mean below the 10th percentile of train T_mean) vs the rest
   - high demand days (peak above the 90th percentile of train peak) vs the rest
   - rolling 30-day mean of the error over the validation period, to see the drift
   - the 10 days with the largest absolute error (date, day type, T_mean, actual, prediction, error)
   For each group print the number of days. Save the group table to REPORT_DIR / "errors_by_group_val.csv".
8. Style: one step per cell, short comments, simple prints like print("MAE:", mae). Markdown cells only as short titles before each step, I will write the interpretations and the limitations myself after running. No markdown tables, no "copy into the report".
```

Result: On validation the stacking has 246.2 MW against 667.7 for D-7. The difference is -421.4 MW with a 95% interval of [-502.6, -347.6] when we resample blocks of 7 days (the interval with single days is 1.6 times narrower, too optimistic). The biggest errors are in winter (432 MW in January), at Christmas (422) and on cold days (371), and the bias is positive every month.

## 6. Final evaluation on the test set
Authors: Colin BERNARD, Arthur JOSSET, Théo BOUCHON, Loan PARISOT - 03/12/2026

Goal: test our final model once on 2025-2026.

This time we put all the constraints in the first prompt. Our first prompts in steps 3, 4 and 5 had used the test set, and we can only use it once, so we fixed the final model in the prompt before running it.

```
I have a daily dataset of the electricity peak consumption in Ile-de-France (file ../../data/processed/daily_clean.csv). Columns: date, split (train/val/test), peak_mw, T_mean, T_min, T_max, HDD, U_mean, FF_mean, RR_sum, INS_sum, GLO_sum, day_of_week (0 = Monday), month, is_holiday, is_school_holiday, is_bridge, peak_lag1, peak_lag7, T_mean_montsouris. Train = 2013-2022, val = 2023-2024, test = 2025-01 to 2026-08.

All our choices are already made with time series cross-validation on train and checked on validation. Write the Jupyter notebook for the FINAL evaluation on the test set, with these constraints:

1. Setup: first cell with `import os; os.environ["LOKY_MAX_CPU_COUNT"] = "4"` before the other imports. Only numpy, pandas, matplotlib and scikit-learn. `DATA_DIR = Path("../../data")`, `REPORT_DIR = Path("../report")`, `RANDOM_STATE = 42`. No warnings.filterwarnings.
2. No new choice is made in this notebook: no tuning, no other model, no feature change, no threshold tuned on test. The test is used only once, at the end.
3. Drop the first 7 days of 2013 (peak_lag7 is missing). Do not dropna on the weather columns: median imputation inside the Pipeline.
4. Final model, exactly this one:
   - features: T_mean, T_min, T_max, HDD, U_mean, FF_mean, RR_sum, INS_sum, GLO_sum, peak_lag1, peak_lag7 (median imputation + StandardScaler), is_holiday, is_school_holiday, is_bridge (as int, passthrough), day_of_week and month (OneHotEncoder(handle_unknown="ignore")). Not T_mean_montsouris.
   - SVR rbf C=10, epsilon=0.01, gamma=0.01 with the target standardized (TransformedTargetRegressor); Ridge alpha=1; RandomForestRegressor(n_estimators=300, max_features=1.0, min_samples_leaf=1, random_state=42); each one in its own Pipeline with the preprocessing.
   - StackingRegressor of these 3 with Ridge(alpha=1.0) as final estimator and cv=KFold(n_splits=5, shuffle=False).
   Fit it on train + validation together (2013-01-08 to 2024-12-31), then predict the test period once.
5. Baselines on the same test days: persistence D-7 (peak_lag7, our official baseline) and persistence D-1 (peak_lag1).
6. Error = prediction - actual (positive bias = predicts too high). Print MAE, RMSE and bias on test for the stacking, D-7 and D-1, and the % of MAE reduction of the stacking vs D-7.
7. Confidence interval: paired bootstrap on the test days with blocks of 7 consecutive days (same resampled days for the model and D-7), 1000 replicates, np.random.default_rng(42), 95% percentile interval for the MAE of the stacking, the MAE of D-7 and their difference.
8. MAE and bias of the stacking and D-7 by month on test (print the table with the number of days), and one line plot of actual vs stacking vs D-7 over the test period.
9. High demand days: threshold = 90th percentile of peak_mw on TRAIN only (same definition as before). Print the number of high demand days in test. Flag a day when the stacking prediction is above the threshold. Print the confusion matrix, precision, recall and F1 of the high demand class. No accuracy.
10. Save the main results (MAE, RMSE, bias, bootstrap interval, precision, recall, F1) to REPORT_DIR / "final_test_results.csv".
11. Style: one step per cell, short comments, simple prints like print("MAE:", mae). Markdown cells only as short titles, I will write the interpretations myself. No markdown tables.
```

Result: `08_final_evaluation.ipynb`, run only once. On the test set (608 days) the stacking has a MAE of 191.7 MW (RMSE 252.4, bias +67.5) against 685.3 for D-7 and 443.8 for D-1, so 72% less error than D-7. The difference with D-7 is -493.6 MW, 95% interval [-597.6, -396.9]. All 16 high demand days are detected, with 13 false alarms (precision 0.552, F1 0.711).

## Other AI use
We also used Claude to help us phrase some of our second prompts, to double check some numbers, and for first drafts of the comments in notebooks 05 to 08, of the report and of these files. We reread and changed the text, and all the numbers come from code we ran on our data.
