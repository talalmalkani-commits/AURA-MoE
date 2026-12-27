# TRIPOD+AI reporting checklist

Machine Learning for Voice Disorder Detection: Influence of Speaker Age and Sex

Items follow the TRIPOD+AI statement (Collins et al., BMJ 2024;385:e078378). The wording of the items is shortened. Numbers in the last column are sections, tables and figures of the manuscript.

| Item | Content | Where in the manuscript |
|---|---|---|
| **Title and abstract** | | |
| 1 | Title: development or evaluation of a prediction model, population and outcome | Title page. The title names the outcome (voice disorder) and the question. "External" is stated in the abstract and in Section 3 |
| 2 | Abstract: structured report of the main items (TRIPOD+AI for abstracts) | Abstract (one paragraph): data, number of speakers, models, validation, AUC with 95% CI in VOICED, errors by age, limits, no clinical readiness |
| **Introduction** | | |
| 3a | Healthcare context and reason for the model; existing models | 1.1, 1.2, Section 2 |
| 3b | Target population, purpose and intended users | 1.1 (possible first test before a specialist visit), 5.4 (not ready for this use) |
| 3c | Known health inequalities between groups | 1.3, 2.2 (age and sex) |
| 4 | Objectives; development, evaluation or both | 1.5; Section 3 (development and external validation) |
| **Methods** | | |
| 5a | Sources of data for development and evaluation, and why they are suitable | 3.1, Table 3; limits in 5.6 |
| 5b | Dates of the data collection | VOICED: 3.1. SVD: recording dates are not analysed or reported |
| 6a | Setting and location | 3.1, Table 3 |
| 6b | Eligibility criteria | 3.1, Figure 2 |
| 6c | Treatments received | Not reported by the databases. Not stated in the paper |
| 7 | Data preparation and quality checks, also across groups | 3.1, 3.2, Tables A1 and A2 |
| 8a | Outcome, how and when it was assessed, same for all groups | 3.1 (diagnosis label of each database, used without change); limit in 5.6 |
| 8b | Qualifications of the persons who assessed the outcome | Not available for each recording. The broad label is named as a limit in 5.6 |
| 8c | Blinding of the outcome assessment | Labels were made before this study, without knowledge of any model |
| 9a | Choice of the predictors | 3.2, Table A3 |
| 9b | Definition and measurement of the predictors | 3.2, Tables A2 and A3 |
| 9c | Qualifications of the persons who assessed the predictors | Not applicable: features are measured by software |
| 10 | Study size | 3.1, Figure 2 (all speakers that met the criteria); effective sample size in Table 4; limits in 5.6 |
| 11 | Missing data | 3.2 (number of missing values; training median), 3.9 and 4.4 (missing recordings) |
| 12a | Use of the data in the analysis, partitions | 3.5, Figure 5 |
| 12b | Handling of predictors | 3.2, Equation 1 |
| 12c | Type of model, building steps, tuning, internal validation | 3.4 to 3.6, Table A4 |
| 12d | Differences between clusters or places | 3.7, 4.3, 4.5, 4.6, 4.7, 4.12 |
| 12e | Performance measures | 3.8, 3.10, 3.12 |
| 12f | Model updating | 3.10 (adjustment of the intercept), 4.10 |
| 12g | Calculation of predictions in the evaluation | 3.5; code in the repository |
| 13 | Class imbalance | 3.3, 3.10, 4.10 (recalibration to 60% patients) |
| 14 | Fairness: methods and reasons | 1.3, 3.3, 3.7, 3.8 |
| 15 | Output of the model and decision limits | 3.5, 3.10 |
| 16 | Differences between development and evaluation data | 3.1, Table 3, 5.3 |
| 17 | Ethics approval and consent | Ethics Statement |
| **Open science** | | |
| 18a | Funding | Funding |
| 18b | Conflicts of interest | Conflict of Interest |
| 18c | Study protocol | No protocol for the main analysis. The split of the AUC, the models with all recordings and the training within similar age followed a written plan that is in the repository. Table A8 lists the status of every analysis |
| 18d | Registration | No registration is reported |
| 18e | Data sharing | Data Availability |
| 18f | Code sharing | Code Availability |
| **Patient and public involvement** | | |
| 19 | Involvement of patients and the public | None reported. 5.6 states that no clinician took part in the evaluation |
| **Results** | | |
| 20a | Flow of participants | Figure 2, 3.1 |
| 20b | Characteristics of the participants | Table 3, Figure 3 |
| 20c | Comparison of development and evaluation data | Table 3, 4.7, Figure A1 |
| 21 | Numbers of participants and events in each analysis | Table 3, Table 7, Table 13 and table notes |
| 22 | Full specification of the model | Equations 1 to 10, Table A4; training code in the repository |
| 23a | Performance with confidence intervals, also in key groups | 4.2 to 4.8, 4.10, 4.12 |
| 23b | Heterogeneity of the performance | 4.6, 4.7, 4.12, Tables 8, 13 and A16 |
| 24 | Results of model updating | 4.10 |
| **Discussion** | | |
| 25 | Interpretation, also of fairness, with earlier studies | 5.1 to 5.3 |
| 26 | Limitations | 5.6 |
| 27a | Handling of poor or missing input data in use | 3.10 and 4.10 (referral of uncertain voices); not studied for poor recordings |
| 27b | Interaction of users with the model, expertise needed | 5.4 (not ready for use) |
| 27c | Next steps for research | 5.4, Section 6 |
