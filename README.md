# Analysis code

These are core Methods scripts, not a standalone end-to-end pipeline. No research
data, fitted models, generated tables, or participant identifiers are included.

## Dependencies

Python dependencies include NumPy, pandas, SciPy, scikit-learn, statsmodels,
matplotlib, seaborn, joblib, semopy, pyprocessmacro, tqdm, and Excel backends
(openpyxl and xlsxwriter). The sCCA scripts use the project's sparsemodels
wrapper. The integrated network script requires Python 3.10+, bctpy (imported as
`bct`) and a POSIX environment. The R script additionally uses readxl, readr,
dplyr, stringr, tibble, purrr, igraph, STRINGdb, clusterProfiler, org.Hs.eg.db,
AnnotationDbi and ReactomePA.

The released code is not self-contained: `sparsemodels` is an external runtime
dependency for the sCCA scripts and for scripts that import `utils.py`. Use the
project's compatible build, including its compiled `sparsemodels.cynumstats`
extension. The sCCA wrapper also needs `rpy2` linked to R with RGCCA v3.0.3, as
specified by the manuscript. Install the compatible RGCCA version before running
rather than relying on installation at first import.

Internal code dependencies are bundled:

| Entry point | Bundled code it uses |
| --- | --- |
| `01_scca_env-beha_loco.py` | `centre_clean_helpers.py`: `preprocess` and `PreprocessedSGCCA` (the projection adapter). |
| `01_scca_env-beha.py`, `02_prot-med_env-beha.py`, `04_b_mcl_cluster_cca_brain_mediation.py` | `utils.py`. |
| `03_network_significance/network_mcl_significance_1000.py` | `03_network_significance/network_mcl_significance.py`, which imports the bundled Milisav implementation. |
| `01_scca_loco_permutation.py`, `analyze_loco_stability.py` | No local Python module imports; they require compatible outputs from previous analysis steps. |

The R STRING–MCL script has no local R source dependencies. The `MCL` R package
is optional in `auto` mode (built-in fallback) and required when explicitly
selecting the `MCL` backend. STRING data, enrichment annotations, and
analysis-specific input tables are not bundled; see the R script for its
cache/download settings. Reproducing the analysis also requires the authorized
study inputs, prior-stage outputs and, for the stability report, compatible
reference and panel tables.

## Methods at a glance

| Core step | File(s) | What it does |
| --- | --- | --- |
| Fit the environmental–behavioural sCCA | `01_scca_env-beha.py` | Fit and evaluate the fixed-split model; 5,000 model-refit permutations by default. |
| Validate across assessment centres (LOCO) | `01_scca_env-beha_loco.py`, `centre_clean_helpers.py` | Reproduce the fixed-sparsity fit for Supplementary Table 7; fit age/sex adjustment in the training centres only. |
| Test held-out LOCO score associations | `01_scca_loco_permutation.py` | Shuffle score correspondence within each held-out centre, keeping fitted models fixed; 10,000 permutations by default. |
| Check stability across LOCO folds | `analyze_loco_stability.py` | Align component order and loading signs before comparing folds. |
| Identify individual protein mediators | `02_prot-med_env-beha.py`, `utils.py` | Estimate indirect effects using SEM with 5,000 bootstrap resamples. |
| Build and annotate STRING–MCL modules | `03_mediation_STRING_MCL_from_indirect.R` | Build weighted STRING networks, cluster proteins with MCL, and run enrichment. |
| Test STRING–MCL network and module structure | `03_network_significance/network_mcl_significance_1000.py`, `03_network_significance/network_mcl_significance.py` (shared functions) | Use 1,000 random networks per component for global modularity and size-conditioned module tests. Use the first file as the entry point. |
| Test brain mediation using module scores | `04_b_mcl_cluster_cca_brain_mediation.py` | Fixed-behavior-view CCA with precomputed module PC1 and brain scores; 10,000 BCa bootstrap resamples. |

## Scripts and settings

- `01_scca_env-beha.py`: fixed-split sCCA, default 5,000 model-refit permutations.
- `01_scca_env-beha_loco.py`: fixed LOCO fitting for Supplementary Table 7, with behavioral and environmental sparsity set to 1.0 and 0.3. No CLI options or tuning.
- `01_scca_loco_permutation.py`: held-out-centre conditional inference, default
  `--permutations 10000`. Use held-out scores and fold metrics from the same run.
- `analyze_loco_stability.py`: loading sign/order alignment, stability and reporting;
  uses compatible fold, reference and panel directories.
- `02_prot-med_env-beha.py`: protein SEM with 5,000 bootstrap resamples.
- `03_mediation_STRING_MCL_from_indirect.R`: builds networks and modules and runs
  enrichment; supply the matching filtered mediation table, protein background
  and best-parameter table. 
- `03_network_significance/network_mcl_significance_1000.py`: the integrated entry
  point. It refits MCL on 1,000 random weighted networks per component by default,
  tests modules against size-conditioned null distributions, and reports global
  modularity results. Its `--result-root` must contain the
  matching `intersection_sets/` and `umap/cluster_names.csv`.
- `03_network_significance/network_mcl_significance.py`: provides shared graph,
  randomization and MCL functions used by the integrated entry point. If run
  directly, it runs the standalone global modularity test only (10,000 null
  graphs by default). Use the integrated entry point for module-level tests.
  The third-party random-network code and license are included.
- `04_b_mcl_cluster_cca_brain_mediation.py`: uses only the fixed-behavior-view
  analysis. Use `python 04_b_mcl_cluster_cca_brain_mediation.py --optimal`
  (also the default with no options), or use `--sparsity 0.3` to read the
  fixed-view score file produced at that sparsity. These are alternative
  inputs; this script does not select sparsity or refit CCA. All three
  components, five imaging modalities and 10,000 BCa bootstrap draws remain
  fixed. Shared relative input paths are grouped in `Inputs`; the output
  directory is specific to the selected sparsity, and `NUM_WORKERS` controls
  parallelism. Reproducing a historical table requires the corresponding
  archived input snapshots, not simply the same filenames.
- `utils.py`: shared analysis functions and their required helpers.

## License

Copyright © 2026 crystal-catherine.

The original analysis code in this revision is licensed under the GNU General
Public License, version 3 only (SPDX: `GPL-3.0-only`). See [LICENSE](LICENSE).

The vendored Milisav null-model implementation remains under its own
[BSD 3-Clause license](03_network_significance/third_party/milisav_strength_nulls/LICENSE).
No research data or rights to access them are provided by this license.
