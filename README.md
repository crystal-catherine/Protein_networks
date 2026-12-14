# Analysis code

These are core Methods scripts, not a standalone end-to-end pipeline. No research
data, fitted models, generated tables, or participant identifiers are included.

## Dependencies

Python dependencies include NumPy, pandas, SciPy, scikit-learn, statsmodels,
matplotlib, seaborn, joblib, semopy, pyprocessmacro, tqdm, and Excel backends
(openpyxl and xlsxwriter). The sCCA scripts use the project's sparsemodels
wrapper with its compiled extension and R/RGCCA integration (RGCCA v3.0.3 as
specified by the manuscript). Use the project's compatible build of that wrapper;
it is an external dependency and is not included here. The integrated network
script requires Python 3.10+, bctpy (imported as bct) and a POSIX environment. The R script additionally
uses readxl, readr, dplyr, stringr, tibble, purrr, igraph, STRINGdb, clusterProfiler,
org.Hs.eg.db, AnnotationDbi and ReactomePA. See the R script for optional enrichment
dependencies and STRING cache/download settings.

## Methods at a glance

| Core step | File(s) | What it does |
| --- | --- | --- |
| Fit the environmental–behavioural sCCA | `01_scca_env-beha.py` | Fit and evaluate the fixed-split model; 5,000 model-refit permutations by default. |
| Validate across assessment centres (LOCO) | `01_scca_env-beha_centre_cv.py`, `01_scca_env-beha_loro.py`, `centre_clean_helpers.py` | Leave one centre out per fold; includes input loading and preprocessing helpers. |
| Test held-out LOCO score associations | `01_scca_loco_permutation.py` | Shuffle score correspondence within each held-out centre, keeping fitted models fixed; 10,000 permutations by default. |
| Check stability across LOCO folds | `analyze_loco_stability.py` | Align component order and loading signs before comparing folds. |
| Identify individual protein mediators | `02_prot-med_env-beha.py`, `utils.py` | Estimate indirect effects using SEM with 5,000 bootstrap resamples. |
| Build and annotate STRING–MCL modules | `mediation_STRING_MCL_from_indirect.R` | Build weighted STRING networks, cluster proteins with MCL, and run enrichment. |
| Test STRING–MCL network and module structure | `network_significance/network_mcl_significance_1000.py`, `network_significance/network_mcl_significance.py` (shared functions) | Use 1,000 random networks per component for global modularity and size-conditioned module tests. Use the first file as the entry point. |
| Test brain mediation using module scores | `04_b_mcl_cluster_cca_brain_mediation.py` | Use precomputed module and brain scores and estimate indirect effects with 10,000 BCa bootstrap resamples. |

## Scripts and settings

- `01_scca_env-beha.py`: fixed-split sCCA, default 5,000 model-refit permutations.
- `01_scca_env-beha_centre_cv.py`: centre-wise cross-validation. Its helper
  `01_scca_env-beha_loro.py` provides dataset loading; preprocessing is in
  `centre_clean_helpers.py`. Sparsity-grid tuning uses its own distinct
  `--tuning-permutations` setting (200 by default).
- `01_scca_loco_permutation.py`: held-out-centre conditional inference, default
  `--permutations 10000`. Use held-out scores and fold metrics from the same run.
- `analyze_loco_stability.py`: loading sign/order alignment, stability and reporting;
  uses compatible fold, reference and panel directories.
- `02_prot-med_env-beha.py`: protein SEM with 5,000 bootstrap resamples.
- `mediation_STRING_MCL_from_indirect.R`: builds networks and modules and runs
  enrichment; supply the matching filtered mediation table, protein background
  and best-parameter table. 
- `network_significance/network_mcl_significance_1000.py`: the integrated entry
  point. It refits MCL on 1,000 random weighted networks per component by default,
  tests modules against size-conditioned null distributions, and reports global
  modularity results. Its `--result-root` must contain the
  matching `intersection_sets/` and `umap/cluster_names.csv`.
- `network_significance/network_mcl_significance.py`: provides shared graph,
  randomization and MCL functions used by the integrated entry point. If run
  directly, it instead runs the legacy analysis (10,000 null graphs by default),
  keeping the observed protein memberships fixed for module-level tests. These
  module p-values are not interchangeable with the integrated results.
  The third-party random-network code and license are included.
- `04_b_mcl_cluster_cca_brain_mediation.py`: brain mediation using precomputed
  cluster and brain scores; default 10,000 bootstrap resamples with BCa.
- `utils.py`: shared analysis functions and their required helpers.

Verify that
inputs and outputs come from the intended analysis version before running.

## License

Copyright © 2026 crystal-catherine.

The original analysis code in this revision is licensed under the GNU General
Public License, version 3 only (SPDX: `GPL-3.0-only`). See [LICENSE](LICENSE).
The [previously released revision](https://github.com/crystal-catherine/Protein_networks/tree/5f100741902b5ca883d42fe4f573a429c76b86b1)
remains available under the MIT license that accompanied it.

The vendored Milisav null-model implementation remains under its own
[BSD 3-Clause license](network_significance/third_party/milisav_strength_nulls/LICENSE).
No research data or rights to access them are provided by this license.
