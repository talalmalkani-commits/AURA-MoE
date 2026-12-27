# Code and saved results for the paper "Age Bias in Machine Learning-Based Voice Disorder Detection: Effect of Age-Sex Balancing"

Saddam Hussain Khan, Talal Saeed, Shams ur Rehman, Qurat-ul-ain Mastoi, Toqeer Ali Syed, Arshad Ali

Run every script from this folder, for example `python scripts/similar_age_auc.py`. All inputs and outputs are in `work/`.
The audio is not included. SVD: https://doi.org/10.5281/zenodo.16874898. VOICED: https://doi.org/10.13026/C25Q2N.

| Script | What it does | Paper |
|---|---|---|
| `work/up/notebook.ipynb` | Main study: audio, features, all models, external test | all main results |
| `core.py` | Loads the model code from the notebook and the saved features | - |
| `run_main_model.py` | Trains the main model again (writes `run_full.pkl`) | check |
| `kaggle_speech_embeddings.py`, `speech_model_classifiers.py` | HuBERT and wav2vec 2.0 | Tables 5 and 8 |
| `balancing_seven_models.py`, `balancing_joint_test_figure.py` | With and without balancing | Table 5 |
| `similar_age_auc.py` | AUC within pairs of similar age | Table 5 |
| `balance_matching_operating_points.py` | Balance, 200 matchings, fixed sensitivity and specificity | Tables 4, 7, A6 and A9 |
| `false_alarms_by_age.py`, `results_within_age_groups.py` | Errors by age | Section 4.4 |
| `retraining_experiments.py` | New training in restricted groups, five random starts, control models (`e1.pkl`) | Tables 6, 9 and A7 |
| `retraining_summary.py c all` / `s` | Summary of these runs | Tables 6, 9 and A7 |
| `kaggle_window_length.py`, `window_length.py agree` / `1.0` | Length of the analysis window | Section 4.3 |
| `referral_separate_calibration.py 3` | Referral option (`e2.pkl`) | Table 10, Figure 12 |
| `explanation_and_uncertainty_tests.py shap / del / cf / unc / pcs` | Explanations, uncertainty scores, PCS | Section 4.9, Table A11 |
| `physiological_consistency.py` | PCS of all models | Section 4.9 |
| `figure_data.py`, `figures_diagrams.py`, `figures_results.py` | All figures as PDF, EPS, SVG and PNG in `figures/` | Figures 1 to 13, A1 |

Saved data: `work/res/` (features, predictions of each speaker, result tables of the notebook), `work/fold_definitions.csv` (test fold of each speaker in each repeat), `work/win/` (features for six window lengths), `work/e1.pkl` (predictions of all new training runs).
Install: Python 3.12, then `pip install -r requirements.txt`. Set `OMP_NUM_THREADS=1` for the same speed and results as in the paper.
Data sources: SVD (Zenodo) and VOICED (PhysioNet), under their own licences. The feature and prediction files are derived from them; please cite the original databases.
Seeds: folds 42 to 46; networks 1000 × repeat + fold, then × 10 + inner fold; extra random starts add 100,003 × start.
`speech_model_classifiers.py` also needs the two embedding files (65 MB), which `kaggle_speech_embeddings.py` makes.
