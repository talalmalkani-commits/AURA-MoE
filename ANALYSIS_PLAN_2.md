# Plan of the second set of analyses

Written on 27 December 2026 (UTC), before any of these results were seen. The results of the main analysis (one normal /a/ of each speaker) were known. Every result below will be reported, also if it is not better.

## A. All recordings of a session

1. Input: the 12 vowels of SVD (/a/, /i/, /u/ at normal, high, low and rising-falling pitch) and the spoken sentence, from the same session of the same 1,618 speakers. Preparation and the 35 features are those of the main analysis. The vowels use the middle second, the sentence uses its whole active part. HuBERT and wav2vec 2.0 outputs are averaged over time and layers, as before.
2. Models: the seven types of the main analysis with the same settings, folds, repeats, seeds, ensembles and age-sex weights, with and without balancing.
3. Main combination: one ensemble for each of the 13 recordings; the score of a speaker is the mean of the log-odds over the recordings that exist. The cross-fitted scores of the training speakers are combined in the same way before Platt scaling and the decision limit. No combination weights are learned.
4. Other combinations, for description: the 12 vowels without the sentence, the sentence alone, each recording alone.
5. Main outcome: AUC within pairs of the same sex and at most 2 years apart, models with balancing, all recordings against the normal /a/ alone. 95% CI and P from 2,000 bootstrap samples of speakers, Holm correction over the seven types.
6. Other outcomes: AUC in all speakers, weighted AUC, sensitivity, specificity, errors from the age of 40, link between score and age in healthy speakers.
7. VOICED contains only /a/. There is no external test of the models with all recordings.

## B. Splitting the AUC into an age-sex part and a voice part

1. S is the score, Z age and sex. H(s) is the share of healthy speakers with a score below s (ties count half). A = mean of H(S) in patients is the usual AUC.
2. A_dem = mean over patients of g(Z), where g(z) = E[H(S) | Z = z, healthy]. It is the AUC that the same score would reach if every patient had the voice score of a healthy person of the same age and sex.
3. A - 0.5 = (A_dem - 0.5) + (A - A_dem): the age-sex part and the voice part. Their sum is exact.
4. Estimators to be compared in simulations only: regression of H(S) on age and sex in healthy speakers, weighting of healthy speakers by the odds of being a patient, and the combination of both. The estimator with the smallest error over all simulated cases is then used for every model. Intervals: bootstrap of speakers.
5. Simulations with a known answer: age and sex from SVD and from VOICED; no effect, only age, only disorder, both, non-linear age effect, unequal spread, disorder effect that grows with age. Bias, root mean squared error and coverage of the 95% interval.
6. Test with real voices and planted labels (healthy SVD speakers only): (i) labels that depend only on age and sex, so the voice part must be zero; (ii) a planted change of features in randomly chosen speakers, so the age-sex part must be zero; (iii) both.
7. Application: all seven types with and without balancing, normal /a/ and all recordings, SVD and (for /a/) VOICED.

## C. Training on people of the same age and sex

1. Instead of weights, the loss compares each healthy training speaker with every patient of the same sex who is at most 3 years older or younger: mean of log(1 + exp(-(score of patient - score of healthy speaker))). Each healthy speaker has the same total weight.
2. Two model types: AURA-MoE (same networks, optimiser, epochs) and logistic regression (same penalty, fitted to differences of features).
3. Main outcome: AUC within pairs of similar age against the same model with overlap weights, normal /a/ and all recordings (four comparisons, Holm correction). Also the two parts of B, the AUC and VOICED for /a/.
