# Use of generative AI in the code, the analysis and the figures

Tool: Claude (model Claude Opus 5.6, Anthropic), used in December 2026.

| Part | What the tool was used for |
|---|---|
| Analysis code | Writing and revising the Python code in `scripts/` and parts of the notebook, finding errors (for example the calibration error described in `README.md`) and running the scripts |
| Statistical analysis | Proposing additional checks and writing their code. The status of each analysis (original or added later) is given in Appendix Table "Analyses, status and data" of the paper |
| Figures | Writing the Python code that draws every figure (`scripts/figures_diagrams.py`, `scripts/figures_results.py`). The figures are drawn by this code. No image generator was used |

What the tool was not used for: it did not create, change or complete any recording, label, feature value or prediction. All numbers are the output of the public code on the two public databases and can be calculated again with it.

This file describes the repository only. The use of AI in writing the manuscript has to be stated to the journal separately, as the journal requires. The authors are responsible for the code, the results and the paper.
