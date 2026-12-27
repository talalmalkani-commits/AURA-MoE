# Code and saved results for the paper "Machine Learning for Voice Disorder Detection: Influence of Speaker Age and Sex"

Saddam Hussain Khan, Talal Saeed, Shams ur Rehman, Qurat-ul-ain Mastoi, Toqeer Ali Syed, Arshad Ali

Run every script from this folder, for example `python scripts/similar_age_auc.py`. All inputs and outputs are in `work/`.

## Data

The audio is not included. The repository contains only measured features, predictions and result tables that we derived from two public databases. Please cite the original databases.

| Database | Source | Licence of the source |
|---|---|---|
| SVD | https://doi.org/10.5281/zenodo.16874898 | CC BY 4.0 |
| VOICED | https://doi.org/10.13026/C25Q2N | Open Data Commons Attribution License 1.0 |

The code is under the MIT License (`LICENSE`). The measured features, labels, predictions and results are not covered by it: they stay under the terms of their source database (`DATA_LICENSE.md`).

VOICED label check: `work/res/voiced_labels.csv` lists the diagnosis, sex and age of each of the 208 recordings from both label files, with their SHA-256 values. Both files give 57 healthy and 151 disordered voices for the same recordings; the publication gives 58 and 150 (Section 3.1, Table A1).

Other documents: `ANALYSIS_PLAN_2.md` (plan of the split of the AUC, the models with all recordings and the training within similar age, written before their results were seen), `REPORTING_CHECKLIST.md` (TRIPOD+AI), `AI_USE.md` (use of a generative AI tool for code, analysis and figures).

## Order of the steps

| Step | Script | What it does | Paper |
|---|---|---|---|
| 1 | `work/up/notebook.ipynb` | Audio, features, model code (`fit_bundle`: cross-fitted ensemble calibration) | Sections 3.2 to 3.5 |
| 1 | `kaggle_speech_embeddings.py`, `kaggle_window_length.py`, `kaggle_bandwidth.py` | HuBERT and wav2vec 2.0 outputs; features for other window lengths, for 60 to 7,800 Hz and for whole recordings (need the audio) | Sections 3.6 and 4.5 |
| 1 | `kaggle_voiced_labels.py` | Label of each VOICED recording from both label files (needs the audio database) | Table A1 |
| 1 | `kaggle_end_to_end.py` | Spectrogram network and fine-tuned HuBERT, without and with balancing (needs the audio and two GPUs); writes `work/net_*.npz` | Section 4.5, Table A15 |
| 4 | `networks_from_sound.py <processes>` | The two parts of the AUC for these networks; comparison with AURA-MoE and the frozen HuBERT | Section 4.5 |
| 2 | `train_all.py main / restricted / starts / bandwidth 4 [folder with embeddings]` | Trains every model of the paper, one file per run in `work/runs/` (not in the repository, about 1.4 GB) | all results |
| 3 | `collect_results.py` | Predictions of each speaker, performance tables, tests, ablation (`work/res/`, `aud_*.npz`, `run_full.pkl`, `e1.pkl`) | Tables 9, 10 and A19 |
| 4 | `age_sex_reference.py` | Age and sex alone in SVD and VOICED; recording properties | Figure 6, Sections 4.2 and 4.7 |
| 4 | `balancing_seven_models.py`, `similar_age_auc.py` | Effect of balancing; pairs of similar age | Table 5, Figure 7 |
| 4 | `auc_parts.py`, `auc_parts_simulation.py <processes>`, `auc_parts_planted.py <processes>` | The split of the AUC into an age-sex part and a voice part (function `split(y, score, age, sex)`); its test in simulations and with artificial labels | Sections 3.8 and 4.3, Table A11 |
| 4 | `split_main.py <processes>` | The two parts for all seven types in SVD and VOICED | Section 4.3, Figure 8, Table A10 |
| 1 | `kaggle_all_recordings_features.py`, `kaggle_all_recordings_embeddings.py` | Features and speech model outputs of the 13 recordings of every SVD session (need the audio) | Section 3.9 |
| 2 | `train_all_recordings.py <model> <overlap, none or pairs> <processes> [recordings or all] [file with embeddings]` | One model for each recording; `pairs` trains on people of the same sex and similar age | Section 3.9 |
| 4 | `all_recordings_summary.py <processes>` | Combines the recordings of a speaker; tests against one vowel | Section 4.4, Table 6, Figure 8, Table A12 |
| 4 | `added_value_all_recordings.py <processes>` | What the voice adds to age and sex with all recordings, strictly nested | Section 4.4 |
| 4 | `voiced_checks.py` | Shortcut, balancing and changed labels in VOICED | Section 4.7 |
| 4 | `balance_matching_operating_points.py` | Balance, 200 matchings, fixed sensitivity and specificity, subgroups | Tables 4, 9, 13, A13 and A18 |
| 4 | `false_alarms_by_age.py`, `results_within_age_groups.py`, `headline_numbers.py` | Errors by age and other numbers of the text | Sections 4.6 and 4.8 |
| 4 | `errors_by_age_and_sex.py` | False alarms and sensitivity by age and by sex for all seven types | Tables 8 and A16 |
| 4 | `strict_checks.py nested`, then `strict_summary.py value` | What the voice adds to age and sex, strictly nested | Table A9 |
| 4 | `strict_checks.py fixed` and `parts10`, then `strict_summary.py calibration` | Errors by age and calibration with one fixed ensemble or ten calibration parts | Table A6 |
| 4 | `strict_summary.py folds` | Pooled AUC, AUC of single repeats and of the 25 folds; corrected resampled t intervals | Table A7 |
| 4 | `other_corrections.py`, then `other_summary.py` | Other age-sex corrections and tuned models | Table A15 |
| 4 | `retraining_summary.py c all excl69 long age40 age30_60 agelt40` / `s` | Restricted groups; five random starts and control models | Tables 7, 11 and A14 |
| 4 | `window_length.py agree` / `trained` | Length of the analysis window | Section 4.5 |
| 4 | `calibration.py separate`, then `models` and `methods` | Calibration of single ensembles; three ways to calibrate | Tables 9 and A20 |
| 4 | `random_forest_new_version.py sk19 4` | Random forest with scikit-learn 1.9.1 | Section 4.8 |
| 4 | `random_forest_draw.py` | Random forest with only the draw of the speakers changed, inside version 1.6.1 (AUC 0.777 to 0.750) | Section 4.8 |
| 4 | `referral_separate_calibration.py 3` | Referral option (`e2.pkl`) | Table 12, Figure 13 |
| 4 | `explanation_and_uncertainty_tests.py values / shap / del / cf / unc / pcs` | Explanations and uncertainty scores | Section 4.11, Table A21 |
| 4 | `physiological_consistency.py <model>` | PCS of one model (needs `work/runs/models/`) | Section 4.11 |
| 5 | `figure_data.py`, `figures_diagrams.py`, `figures_results.py` | All figures as PDF, EPS, SVG and PNG in `figures/` | Figures 1 to 14, A1 |

Random forests with weights depend slightly on the computer, even with the same package versions. Eight of the 13 balanced random forests of `train_all_recordings.py` were trained on the computer of the main analysis and the other recordings on Kaggle. With all 13 from Kaggle, no AUC changed by more than 0.002 and no conclusion changed.

## Correction of the calibration

In the first version of the notebook, Platt scaling and the decision limit were fitted to scores of single inner networks but applied to the mean of four networks. The present `fit_bundle` calibrates complete ensembles by cross-fitting. All results in the paper and in this repository use the corrected version. `calibration.py methods` compares both versions and a third one with separate calibration speakers (Table A20). Tables of the first version that are no longer used are kept in `work/res/original_code/`.

## Environment and seeds

Python 3.12, then `pip install -r requirements.txt` (exact versions; tested in a clean environment). Set `OMP_NUM_THREADS=1`. Keep scikit-learn at 1.6.1: in version 1.6.1 the speakers for each tree are drawn with equal chance and the weights act when the tree is grown; in version 1.9.1 the speakers are drawn with a chance proportional to their weight and the tree uses only the number of draws. This is so for the default `max_samples=None`, which the paper uses, and it changes the results of the random forest (Section 4.8).

Folds: seeds 42 to 46 (`work/fold_definitions.csv` lists the test fold of each speaker in each repeat). Networks: 1000 × repeat + fold, then × 10 + inner fold; the ensembles for calibration use 10,000,000 + seed × 10 + part. Extra random starts add 100,003 × start.
