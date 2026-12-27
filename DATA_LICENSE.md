# Licence of the data files

The MIT License in `LICENSE` covers the program code only: `scripts/`, the notebook `work/up/notebook.ipynb` and the figures' source code. It does not cover data.

This repository contains no audio. The files below contain values that we measured in, or calculated from, two public databases. They stay under the terms of their source database, and anyone who uses them should cite that database.

| Files | Source | Terms |
|---|---|---|
| `work/res/svd_features.csv`, `work/res/predictions_internal.csv`, `work/fold_definitions.csv` and all SVD values in the other files of `work/` | Saarbruecken Voice Database, version 2, Pützer and Barry, https://doi.org/10.5281/zenodo.16874898 | Creative Commons Attribution 4.0 (CC BY 4.0). Changes: features measured after resampling and filtering; predictions of our models |
| `work/res/voiced_features.csv`, `work/res/predictions_external.csv`, `work/res/voiced_labels.csv` and all VOICED values in the other files of `work/` | VOICED Database 1.0.0, Cesari et al., https://doi.org/10.13026/C25Q2N | Open Data Commons Attribution License 1.0 (ODC-By 1.0). Changes: as above; the label table lists the diagnosis, sex and age of each recording from the two label files, with their SHA-256 values |

The pretrained speech models (HuBERT base and wav2vec 2.0 base) are not included. Their licences are given by their publishers on Hugging Face.

Speakers appear only under the numbers of the source databases. Please do not try to identify any person.
