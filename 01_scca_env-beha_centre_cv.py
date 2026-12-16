#!/usr/bin/env python3
"""Fixed-sparsity leave-one-centre-out sCCA for Supplementary Table 7."""

import json
import matplotlib
matplotlib.use("Agg")
from pathlib import Path

import numpy as np
import pandas as pd
import sparsemodels.functions as library
from sparsemodels.functions import parallel_sgcca
from scipy.stats import pearsonr
from centre_clean_helpers import PreprocessedSGCCA, preprocess

library.sgcca_rwrapper = PreprocessedSGCCA


# Edit these relative paths to locate authorized inputs and local outputs.
DATA_DIR = Path("../0_dataset_All")
COHORT_DIR = Path("../01_scca_env-beha/n_comp3_new_SES")
OUTPUT_DIR = Path("../01_scca_env-beha/n_comp3_new_SES_centre_cv/leave-one-centre-out")

MODE = "leave-one-centre-out"
BEHAVIOR_SPARSITY = 1.0
ENVIRONMENT_SPARSITY = 0.3
N_COMPONENTS = 3
SEED = 42
N_JOBS = 4
MIN_TRAIN = 100
MIN_TEST = 10


ORDINAL_FOUR = ("Depressed mood", "Unenthusiasm", "Tenseness", "Tiredness")
ORDINAL_THREE = ("Smoke", "Alcohol status")


def read_indexed(path):
    data = pd.read_csv(path) if path.suffix == ".csv" else pd.read_excel(path)
    if "eid" not in data:
        raise ValueError(f"Missing eid in {path}")
    if data["eid"].duplicated().any():
        raise ValueError(f"Duplicate eid in {path}")
    return data.set_index("eid")


def load_data(data_dir):
    env = read_indexed(data_dir / "env_data_0_new.csv")
    env = env.drop(columns=["BuildingFraction"])
    stddev_names = ("_stddev", "StndDev", "range", "Range", "std_dev")
    env = env.drop(columns=[c for c in env if any(part in c for part in stddev_names)])
    ses = read_indexed(data_dir / "SES_deprivation_7indices.csv")
    if env.columns.intersection(ses.columns).size:
        raise ValueError("Environmental and SES columns overlap")
    env = env.join(ses, how="left")
    beh = read_indexed(data_dir / "mental_health_0.csv")
    beh = beh.drop(columns=["Seen a doctor (GP)", "Seen a psychiatrist"])
    cov = read_indexed(data_dir / "covariants.xlsx").drop(columns=["BMI"])
    if not {"Sex", "Age", "Assessment_centre"}.issubset(cov):
        raise ValueError("Covariates must contain Sex, Age, Assessment_centre")
    ids = env.index.intersection(beh.index).intersection(cov.index).sort_values()
    env, beh, cov = env.loc[ids], beh.loc[ids], cov.loc[ids]
    beh = beh.copy()
    beh[list(ORDINAL_FOUR)] = beh[list(ORDINAL_FOUR)].astype(float) / 3.0
    beh[list(ORDINAL_THREE)] = beh[list(ORDINAL_THREE)].astype(float) / 2.0
    valid = np.isfinite(beh.to_numpy(dtype=float)).all(axis=1)
    valid &= cov[["Age", "Sex", "Assessment_centre"]].notna().all(axis=1).to_numpy()
    return env.loc[valid], beh.loc[valid], cov.loc[valid]


def correlation(x, y):
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan
    result = pearsonr(x, y)
    return float(result.statistic), float(result.pvalue)


def make_splits(covariates):
    centres = covariates["Assessment_centre"]
    for centre in sorted(centres.unique()):
        test_mask = centres.eq(centre).to_numpy()
        yield str(centre), covariates.index[~test_mask], covariates.index[test_mask], {centre}


def fisher_weighted(values, sample_sizes):
    values = np.clip(np.asarray(values, dtype=float), -0.999999, 0.999999)
    return float(np.tanh(np.average(np.arctanh(values), weights=np.asarray(sample_sizes) - 3)))


def run():
    data_dir, cohort_dir, output_dir = DATA_DIR, COHORT_DIR, OUTPUT_DIR
    env, behavior, covariates = load_data(data_dir)
    selected = pd.read_csv(cohort_dir / "Environmental_loadings1.csv")[
        "Environmental_variable"
    ].tolist()
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(env):
        raise ValueError("Invalid frozen environmental variable list")
    env = env[selected].replace([np.inf, -np.inf], np.nan)
    cohort_ids = pd.Index(np.concatenate([
        np.atleast_1d(np.loadtxt(cohort_dir / "training_ids.txt", dtype=np.int64)),
        np.atleast_1d(np.loadtxt(cohort_dir / "test_ids.txt", dtype=np.int64)),
    ])).sort_values()
    if not cohort_ids.is_unique or cohort_ids.difference(env.index).size:
        raise ValueError("Original cohort IDs missing or duplicated")
    env, behavior, covariates = env.loc[cohort_ids], behavior.loc[cohort_ids], covariates.loc[cohort_ids]
    if not np.isfinite(env.to_numpy(dtype=float)).all():
        raise ValueError("Original cohort must be complete for the frozen QC variables")
    if not 1 / np.sqrt(len(selected)) <= ENVIRONMENT_SPARSITY <= 1:
        raise ValueError("Fixed environmental sparsity outside feasible bounds")
    all_centres = set(covariates["Assessment_centre"].unique())
    if len(all_centres) < 2:
        raise ValueError("At least two assessment centres are required")
    output_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame({"variable": selected}).to_csv(output_dir / "environment_columns.csv", index=False)
    config = {
        "mode": MODE, "sparsity_mode": "fixed",
        "behavior_sparsity": BEHAVIOR_SPARSITY, "environment_sparsity": ENVIRONMENT_SPARSITY,
        "data_dir": str(data_dir), "cohort_dir": str(cohort_dir), "output_dir": str(output_dir),
        "n_jobs": N_JOBS, "seed": SEED, "n_components": N_COMPONENTS,
        "min_train": MIN_TRAIN, "min_test": MIN_TEST,
        "qc_provenance": "Frozen historical full-cohort environment QC and cohort definition.",
        "tuning": "Fixed prespecified sparsity; no per-fold parameter selection.",
    }
    (output_dir / "analysis_config.json").write_text(json.dumps(config, indent=2))
    metrics, scores, coverage, features = [], [], [], []

    for fold, train_ids, test_ids, expected_test_centres in make_splits(covariates):
        train_env = env.loc[train_ids, selected]
        test_env = env.loc[test_ids, selected]
        train_missing = int(train_env.isna().sum().sum())
        test_missing = int(test_env.isna().sum().sum())
        n_dropped_all_missing = 0
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir()
        train_centres = set(covariates.loc[train_ids, "Assessment_centre"].unique())
        test_centres = set(covariates.loc[test_ids, "Assessment_centre"].unique())
        if train_centres != all_centres - expected_test_centres or test_centres != expected_test_centres:
            raise ValueError(f"Fold {fold} does not match leave-one-centre-out design")
        if len(train_ids) < MIN_TRAIN or len(test_ids) < MIN_TEST:
            raise ValueError(f"Fold {fold} has only {len(train_ids)} train / {len(test_ids)} test")

        train_views, test_views, parameters = preprocess(
            train_env.to_numpy(dtype=float),
            test_env.to_numpy(dtype=float),
            behavior.loc[train_ids].to_numpy(dtype=float),
            behavior.loc[test_ids].to_numpy(dtype=float),
            covariates.loc[train_ids], covariates.loc[test_ids],
        )
        np.savez_compressed(fold_dir / "preprocessing.npz", **parameters)
        np.random.seed(SEED + int(float(fold)))
        model = parallel_sgcca(n_jobs=N_JOBS, scheme="horst", scale_views=False)
        model.train_index_ = np.arange(len(train_ids))
        model.test_index_ = np.arange(len(train_ids), len(train_ids)+len(test_ids))
        model.fold_indices_ = [model.train_index_]
        best = np.array([BEHAVIOR_SPARSITY, ENVIRONMENT_SPARSITY])
        pd.DataFrame({
            "behavior_sparsity": [best[0]], "environment_sparsity": [best[1]],
            "selection_mode": ["fixed"],
        }).to_csv(fold_dir / "parameter_selection.csv", index=False)
        all_views = [np.concatenate([a, b]) for a, b in zip(train_views, test_views)]
        model.fit_model(all_views, n_components=N_COMPONENTS, l1_sparsity=best.copy())
        train_scores, test_scores = model.train_scores_, model.test_scores_
        weights = model.model_obj_.weights_
        for view in range(2):
            np.testing.assert_allclose(test_scores[view], test_views[view]@weights[view],
                                       rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(train_scores[view], train_views[view]@weights[view],
                                       rtol=1e-10, atol=1e-10)
            names = list(behavior.columns) if view == 0 else selected
            pd.DataFrame(weights[view], index=names).to_csv(fold_dir / f"view_{view}_weights.csv")
            pd.DataFrame(model.train_loadings_[view], index=names).to_csv(fold_dir / f"view_{view}_train_loadings.csv")
            pd.DataFrame(model.test_loadings_[view], index=names).to_csv(fold_dir / f"view_{view}_test_loadings.csv")
        np.savez_compressed(fold_dir / "model_weights.npz", behavior=weights[0], environment=weights[1])
        np.savetxt(fold_dir / "train_ids.txt", train_ids, fmt="%d")
        np.savetxt(fold_dir / "test_ids.txt", test_ids, fmt="%d")
        print(f"fold={fold} best sparsity={best.tolist()}", flush=True)
        for component in range(N_COMPONENTS):
            train_r, train_p = correlation(
                train_scores[0][:, component], train_scores[1][:, component]
            )
            test_r, test_p = correlation(
                test_scores[0][:, component], test_scores[1][:, component]
            )
            metrics.append({
                "mode": MODE, "fold": fold, "component": component + 1,
                "n_train": len(train_ids), "n_test": len(test_ids),
                "n_train_centres": len(train_centres), "n_test_centres": len(test_centres),
                "n_environment_features": len(selected), "behavior_sparsity": float(best[0]),
                "environment_sparsity": float(best[1]),
                "n_train_imputed_cells": train_missing, "n_test_imputed_cells": test_missing,
                "n_dropped_all_missing_features": n_dropped_all_missing, "train_r": train_r,
                "train_p_nominal": train_p, "test_r": test_r, "test_p_nominal": test_p,
                "test_minus_train": test_r - train_r,
            })
            scores.append(pd.DataFrame({
                "eid": test_ids, "fold": fold, "component": component + 1,
                "assessment_centre": covariates.loc[test_ids, "Assessment_centre"].to_numpy(),
                "behavior_score": test_scores[0][:, component],
                "environment_score": test_scores[1][:, component],
            }))
        coverage.append({
            "fold": fold, "n_train": len(train_ids), "n_test": len(test_ids),
            "n_train_imputed_cells": train_missing, "n_test_imputed_cells": test_missing,
            "n_dropped_all_missing_features": n_dropped_all_missing,
            "train_centres": ";".join(map(str, sorted(train_centres))),
            "test_centres": ";".join(map(str, sorted(test_centres))),
        })
        features.extend({"fold": fold, "variable": variable} for variable in selected)
        pd.DataFrame(metrics).to_csv(output_dir / "fold_metrics.csv", index=False)
        print(
            f"{MODE} fold={fold}: train={len(train_ids)}, test={len(test_ids)}, "
            f"centres={len(train_centres)}/{len(test_centres)}, features={len(selected)}",
            flush=True,
        )

    fold_table = pd.DataFrame(metrics)
    score_table = pd.concat(scores, ignore_index=True)
    summaries = []
    for component, rows in fold_table.groupby("component"):
        component_scores = score_table[score_table["component"].eq(component)].copy()
        for column in ("behavior_score", "environment_score"):
            component_scores[column] -= component_scores.groupby("fold")[column].transform("mean")
        pooled_r, pooled_p = correlation(
            component_scores["behavior_score"], component_scores["environment_score"]
        )
        summaries.append({
            "mode": MODE, "component": component, "n_folds": len(rows),
            "n_validation_total": len(component_scores), "mean_train_r": rows["train_r"].mean(),
            "mean_test_r": rows["test_r"].mean(), "sd_test_r": rows["test_r"].std(),
            "min_test_r": rows["test_r"].min(), "max_test_r": rows["test_r"].max(),
            "fisher_weighted_test_r": fisher_weighted(rows["test_r"], rows["n_test"]),
            "fold_centered_pooled_test_r": pooled_r, "fold_centered_pooled_test_p": pooled_p,
            "n_test_gt_train": int((rows["test_minus_train"] > 0).sum()),
            "n_positive_test_folds": int((rows["test_r"] > 0).sum()),
        })
    summary = pd.DataFrame(summaries)
    score_table.to_csv(output_dir / "validation_scores.csv", index=False)
    pd.DataFrame(coverage).to_csv(output_dir / "centre_coverage.csv", index=False)
    pd.DataFrame(features).to_csv(output_dir / "fold_environment_features.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run()
