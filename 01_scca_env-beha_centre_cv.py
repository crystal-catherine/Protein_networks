#!/usr/bin/env python3
"""Assessment-centre cross-validation for the UKB environment-behavior SGCCA."""

import argparse
import json
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import sparsemodels.functions as library
from sparsemodels.functions import parallel_sgcca, plot_parameter_selection
from centre_clean_helpers import PreprocessedSGCCA, preprocess

library.sgcca_rwrapper = PreprocessedSGCCA


def make_splits(mode, covariates, n_splits, seed):
    centres = covariates["Assessment_centre"]
    all_centres = set(centres.unique())
    if mode == "stratified":
        counts = centres.value_counts()
        if counts.min() < n_splits:
            raise ValueError(
                f"Smallest centre has {counts.min()} participants, fewer than {n_splits} folds"
            )
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (train_position, test_position) in enumerate(
            splitter.split(np.zeros(len(centres)), centres), start=1
        ):
            yield str(fold), covariates.index[train_position], covariates.index[test_position], all_centres
    else:
        for centre in sorted(all_centres):
            test_mask = centres.eq(centre).to_numpy()
            yield str(centre), covariates.index[~test_mask], covariates.index[test_mask], {centre}


def fisher_weighted(values, sample_sizes):
    values = np.clip(np.asarray(values, dtype=float), -0.999999, 0.999999)
    return float(np.tanh(np.average(np.arctanh(values), weights=np.asarray(sample_sizes) - 3)))


def run(args):
    helpers = run_path(str(Path(__file__).with_name("01_scca_env-beha_loro.py")))
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_root) / args.mode
    output_dir.mkdir(parents=True, exist_ok=False)

    env, behavior, covariates = helpers["load_data"](data_dir)
    cohort_dir = Path(args.cohort_dir)
    selected = pd.read_csv(cohort_dir / "Environmental_loadings1.csv")[
        "Environmental_variable"
    ].tolist()
    if args.environment_columns:
        selected = pd.read_csv(args.environment_columns)["variable"].tolist()
        if not selected or len(selected) != len(set(selected)) or set(selected)-set(env):
            raise ValueError("Invalid prespecified variable list")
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
    pd.DataFrame({"variable": selected}).to_csv(output_dir / "environment_columns.csv", index=False)
    config = dict(vars(args))
    config["qc_provenance"] = "Frozen original full-cohort unsupervised environment QC; outer-validation data contributed to this historical QC and cohort definition."
    config["tuning"] = (
        "Fixed prespecified sparsity; no per-fold parameter selection."
        if args.sparsity_mode == "fixed" else
        "Training-only permutation-standardized Comp1 mean correlation; not inner cross-validation."
    )
    if args.sparsity_mode == "fixed" and not (
        np.isfinite(args.environment_sparsity)
        and 1 / np.sqrt(len(selected)) <= args.environment_sparsity <= 1
    ):
        raise ValueError("Fixed environmental sparsity outside feasible bounds")
    (output_dir / "analysis_config.json").write_text(json.dumps(config, default=str, indent=2))
    all_centres = set(covariates["Assessment_centre"].unique())
    metrics, scores, coverage, features = [], [], [], []

    for fold, train_ids, test_ids, expected_test_centres in make_splits(
        args.mode, covariates, args.n_splits, args.seed
    ):
        train_env = env.loc[train_ids, selected]
        test_env = env.loc[test_ids, selected]
        train_missing = int(train_env.isna().sum().sum())
        test_missing = int(test_env.isna().sum().sum())
        n_dropped_all_missing = 0
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir()
        train_centres = set(covariates.loc[train_ids, "Assessment_centre"].unique())
        test_centres = set(covariates.loc[test_ids, "Assessment_centre"].unique())
        if args.mode == "stratified":
            if train_centres != all_centres or test_centres != all_centres:
                raise ValueError(f"Fold {fold} lost centre coverage after complete-case filtering")
        elif train_centres != all_centres - expected_test_centres or test_centres != expected_test_centres:
            raise ValueError(f"Fold {fold} does not match leave-one-centre-out design")
        if len(train_ids) < args.min_train or len(test_ids) < args.min_test:
            raise ValueError(f"Fold {fold} has only {len(train_ids)} train / {len(test_ids)} test")

        train_views, test_views, parameters = preprocess(
            train_env.to_numpy(dtype=float),
            test_env.to_numpy(dtype=float),
            behavior.loc[train_ids].to_numpy(dtype=float),
            behavior.loc[test_ids].to_numpy(dtype=float),
            covariates.loc[train_ids], covariates.loc[test_ids],
        )
        np.savez_compressed(fold_dir / "preprocessing.npz", **parameters)
        np.random.seed(args.seed + int(float(fold)))
        model = parallel_sgcca(n_jobs=args.n_jobs, scheme="horst", scale_views=False)
        model.train_index_ = np.arange(len(train_ids))
        model.test_index_ = np.arange(len(train_ids), len(train_ids)+len(test_ids))
        model.fold_indices_ = [model.train_index_]
        if args.sparsity_mode == "fixed":
            best = np.array([1.0, args.environment_sparsity])
            pd.DataFrame({
                "behavior_sparsity": [best[0]], "environment_sparsity": [best[1]],
                "selection_mode": ["fixed"],
            }).to_csv(fold_dir / "parameter_selection.csv", index=False)
        else:
            grid = np.asarray(args.sparsity_grid, dtype=float)
            if np.any(grid < 1/np.sqrt(len(selected))) or np.any(grid > 1):
                raise ValueError("Environmental sparsity grid outside feasible bounds")
            model.run_parallel_parameterselection(
                train_views, l1_range=grid, n_perm_per_block=args.tuning_permutations,
                metric="mean_correlation")
            penalties = np.asarray(model.parameterselection_l1penalties_).reshape(len(grid), -1)
            best = np.asarray(model.parameterselection_bestpenalties_).reshape(-1)
            if not np.allclose(penalties[:, 0], 1) or best.shape != (2,) or best[0] != 1:
                raise ValueError("Library failed to fix behavioral sparsity to 1.0")
            if not np.isfinite(model.parameterselection_zstat_).all():
                raise ValueError("Nonfinite tuning z-statistics; inspect null distributions")
            pd.DataFrame(dict(environment_sparsity=penalties[:, 1],
                              behavior_sparsity=penalties[:, 0],
                              observed=model.parameterselection_tmetric_,
                              null_mean=model.parameterselection_tstar_.mean(1),
                              null_sd=model.parameterselection_tstar_.std(1),
                              z=model.parameterselection_zstat_)).to_csv(
                                  fold_dir / "parameter_selection.csv", index=False)
            plot_parameter_selection(model, L1_penalty_range=grid,
                                     xlabel="Environmental sparsity (behavior fixed at 1.0)",
                                     png_basename=str(fold_dir / "sparsity"))
        all_views = [np.concatenate([a, b]) for a, b in zip(train_views, test_views)]
        model.fit_model(all_views, n_components=args.n_components, l1_sparsity=best.copy())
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
        for component in range(args.n_components):
            train_r, train_p = helpers["correlation"](
                train_scores[0][:, component], train_scores[1][:, component]
            )
            test_r, test_p = helpers["correlation"](
                test_scores[0][:, component], test_scores[1][:, component]
            )
            metrics.append({
                "mode": args.mode, "fold": fold, "component": component + 1,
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
            f"{args.mode} fold={fold}: train={len(train_ids)}, test={len(test_ids)}, "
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
        pooled_r, pooled_p = helpers["correlation"](
            component_scores["behavior_score"], component_scores["environment_score"]
        )
        summaries.append({
            "mode": args.mode, "component": component, "n_folds": len(rows),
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("stratified", "leave-one-centre-out"))
    parser.add_argument("--data-dir", default="../0_dataset_All")
    parser.add_argument("--output-root", default="../01_scca_env-beha/n_comp3_new_SES_centre_cv")
    parser.add_argument("--environment-columns", type=Path,
                        help="Optional a priori CSV with variable column")
    parser.add_argument("--cohort-dir", default="../01_scca_env-beha/n_comp3_new_SES")
    parser.add_argument("--sparsity-grid", type=float, nargs="+", default=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
    parser.add_argument("--sparsity-mode", choices=("tuned", "fixed"), default="tuned",
                        help="Reselect in each training fold, or use fixed sparsity")
    parser.add_argument("--environment-sparsity", type=float, default=0.3,
                        help="Environmental sparsity in fixed mode; behavior stays 1.0")
    parser.add_argument("--tuning-permutations", type=int, default=200)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-components", type=int, default=3)
    parser.add_argument("--min-test", type=int, default=10)
    parser.add_argument("--min-train", type=int, default=100)
    args = parser.parse_args()
    if args.sparsity_mode == "tuned" and args.tuning_permutations < 2:
        parser.error("--tuning-permutations must be at least 2")
    run(args)



