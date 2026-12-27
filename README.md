# Code and saved results for the paper "Speaker Age as a Shortcut in Machine Learning-Based Voice Disorder Detection: A Two-Database Study"

Saddam Hussain Khan, Talal Saeed, Shams ur Rehman, Qurat-ul-ain Mastoi, Toqeer Ali Syed, Arshad Ali

Run every script from this folder, for example `python scripts/similar_age_auc.py`. All inputs and outputs are in `work/`.

## Data

The audio is not included. The repository contains only measured features, predictions and result tables that we derived from two public databases. Please cite the original databases.

| Database | Source | Licence of the source |
|---|---|---|
| SVD | https://doi.org/10.5281/zenodo.16874898 | CC BY 4.0 |
| VOICED | https://doi.org/10.13026/C25Q2N | Open Data Commons Attribution License 1.0 |

The code is under the MIT License (file `LICENSE`). The derived feature and result files may be used under the licence of their source database in the table above.

## Order of the steps

| Step | Script | What it does | Paper |
|---|---|---|---|
| 1 | `work/up/notebook.ipynb` | Audio, features, model code (`fit_bundle`: cross-fitted ensemble calibration) | Sections 3.2 to 3.5 |
| 1 | `kaggle_speech_embeddings.py`, `kaggle_window_length.py`, `kaggle_bandwidth.py` | HuBERT and wav2vec 2.0 outputs; features for other window lengths, for 60 to 7,800 Hz and for whole recordings (need the audio) | Sections 3.6 and 4.3 |
| 2 | `train_all.py main / restricted / starts / bandwidth 4 [folder with embeddings]` | Trains every model of the paper, one file per run in `work/runs/` (not in the repository, about 1.4 GB) | all results |
| 3 | `collect_results.py` | Predictions of each speaker, performance tables, tests, ablation (`work/res/`, `aud_*.npz`, `run_full.pkl`, `e1.pkl`) | Tables 8, 9 and A10 |
| 4 | `age_sex_reference.py` | Age and sex alone in SVD and VOICED; recording properties | Figure 6, Sections 4.2 and 4.5 |
| 4 | `balancing_seven_models.py`, `similar_age_auc.py` | Effect of balancing; pairs of similar age | Table 5, Figure 7 |
| 4 | `voiced_checks.py` | Shortcut, balancing and changed labels in VOICED | Section 4.5 |
| 4 | `balance_matching_operating_points.py` | Balance, 200 matchings, fixed sensitivity and specificity, subgroups | Tables 4, 8, 12, A6 and A9 |
| 4 | `false_alarms_by_age.py`, `results_within_age_groups.py`, `headline_numbers.py` | Errors by age and other numbers of the text | Sections 4.4 and 4.6 |
| 4 | `added_value.py` | What the voice adds to age and sex; errors by age for all seven types | Tables 7 and A13 |
| 4 | `retraining_summary.py c all excl69 long age40 age30_60 agelt40` / `s` | Restricted groups; five random starts and control models | Tables 6, 10 and A7 |
| 4 | `window_length.py agree` / `trained` | Length of the analysis window | Section 4.3 |
| 4 | `calibration.py separate`, then `models` and `methods` | Calibration of single ensembles; three ways to calibrate | Tables 8 and A11 |
| 4 | `random_forest_new_version.py sk19 4` | Random forest with scikit-learn 1.9.1 | Section 4.6 |
| 4 | `referral_separate_calibration.py 3` | Referral option (`e2.pkl`) | Table 11, Figure 12 |
| 4 | `explanation_and_uncertainty_tests.py values / shap / del / cf / unc / pcs` | Explanations and uncertainty scores | Section 4.9, Table A12 |
| 4 | `physiological_consistency.py <model>` | PCS of one model (needs `work/runs/models/`) | Section 4.9 |
| 5 | `figure_data.py`, `figures_diagrams.py`, `figures_results.py` | All figures as PDF, EPS, SVG and PNG in `figures/` | Figures 1 to 13, A1 |

## Correction of the calibration

In the first version of the notebook, Platt scaling and the decision limit were fitted to scores of single inner networks but applied to the mean of four networks. The present `fit_bundle` calibrates complete ensembles by cross-fitting. All results in the paper and in this repository use the corrected version. `calibration.py methods` compares both versions and a third one with separate calibration speakers (Table A11). Tables of the first version that are no longer used are kept in `work/res/original_code/`.

## Environment and seeds

Python 3.12, then `pip install -r requirements.txt`. Set `OMP_NUM_THREADS=1`. Keep scikit-learn at 1.6.1: since version 1.9 the random forest uses the sample weights also when it draws the speakers for each tree, which changes its results (Section 4.6).

Folds: seeds 42 to 46 (`work/fold_definitions.csv` lists the test fold of each speaker in each repeat). Networks: 1000 × repeat + fold, then × 10 + inner fold; the ensembles for calibration use 10,000,000 + seed × 10 + part. Extra random starts add 100,003 × start.
