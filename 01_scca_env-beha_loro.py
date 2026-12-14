#!/usr/bin/env python3
"""Leave-one-assessment-centre-out validation of 01_scca_env-beha.py.

Run from the directory containing 0_dataset_All and sparsemodels, for example::

    python 01_scca_env-beha_loro.py

Assessment centre is used as the available regional block. This estimates
transportability to unseen centres; it does not remove spatial confounding.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sparsemodels.functions import sgcca_rwrapper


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
    beh.loc[:, list(ORDINAL_FOUR)] = beh.loc[:, list(ORDINAL_FOUR)] / 3.0
    beh.loc[:, list(ORDINAL_THREE)] = beh.loc[:, list(ORDINAL_THREE)] / 2.0
    valid = np.isfinite(beh.to_numpy(dtype=float)).all(axis=1)
    valid &= cov[["Age", "Sex", "Assessment_centre"]].notna().all(axis=1).to_numpy()
    return env.loc[valid], beh.loc[valid], cov.loc[valid]


def select_environment(env, train_ids, original_columns):
    """Relearn the original r>0.9 filter from the training participants only."""
    corr = env.loc[train_ids, original_columns].corr().abs()
    missing = env.loc[train_ids, original_columns].isna().sum()
    dropped = set()
    columns = list(original_columns)
    for i, first in enumerate(columns):
        for second in columns[i + 1:]:
            if first in dropped or second in dropped or not corr.at[first, second] > 0.9:
                continue
            dropped.add(second if missing[first] <= missing[second] else first)
    return [c for c in columns if c not in dropped] + [c for c in env if c not in original_columns]


def standardize_train_test(train, test):
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    if (std <= 0).any() or not np.isfinite(std).all():
        raise ValueError("A training variable has zero or invalid variance")
    return (train - mean) / std, (test - mean) / std


def residualize_train_test(train, test, train_cov, test_cov):
    sex_levels = sorted(train_cov["Sex"].unique())
    if not set(test_cov["Sex"].unique()).issubset(sex_levels):
        raise ValueError("Held-out centre contains a Sex category absent from training")

    def design(cov):
        sex = pd.Categorical(cov["Sex"], categories=sex_levels)
        dummies = pd.get_dummies(sex, drop_first=True, dtype=float).to_numpy()
        age = cov["Age"].to_numpy(dtype=float)
        return np.column_stack((np.ones(len(cov)), age, dummies))

    x_train, x_test = design(train_cov), design(test_cov)
    coefficient = np.linalg.lstsq(x_train, train, rcond=None)[0]
    return train - x_train @ coefficient, test - x_test @ coefficient


def preprocess(train_env, test_env, train_beh, test_beh, train_cov, test_cov):
    e_train, e_test = standardize_train_test(train_env, test_env)
    e_train, e_test = residualize_train_test(e_train, e_test, train_cov, test_cov)
    e_train, e_test = standardize_train_test(e_train, e_test)
    b_train, b_test = residualize_train_test(train_beh, test_beh, train_cov, test_cov)
    b_train, b_test = standardize_train_test(b_train, b_test)
    return [b_train, e_train], [b_test, e_test]


def correlation(x, y):
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan
    result = pearsonr(x, y)
    return float(result.statistic), float(result.pvalue)


def run(args):
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env, beh, cov = load_data(data_dir)
    original_columns = read_indexed(data_dir / "env_data_0_new.csv").columns
    original_columns = [c for c in original_columns if c in env]
    sites = sorted(cov["Assessment_centre"].unique())
    if args.sites:
        requested = set(args.sites)
        sites = [site for site in sites if str(site) in requested]
        if len(sites) != len(requested):
            raise ValueError("Some requested sites are absent from the cohort")
    if len(sites) < 2 and not args.sites:
        raise ValueError("At least two assessment centres are required")

    metrics, scores = [], []
    for site in sites:
        test_mask = cov["Assessment_centre"].eq(site)
        train_ids = cov.index[~test_mask]
        test_ids = cov.index[test_mask]
        selected = select_environment(env, train_ids, original_columns)
        valid_env = np.isfinite(env[selected].to_numpy(dtype=float)).all(axis=1)
        train_ids = train_ids[valid_env[~test_mask.to_numpy()]]
        test_ids = test_ids[valid_env[test_mask.to_numpy()]]
        if len(test_ids) < args.min_test or len(train_ids) < args.min_train:
            raise ValueError(f"Centre {site}: only {len(train_ids)} train / {len(test_ids)} test complete cases")
        train_views, test_views = preprocess(
            env.loc[train_ids, selected].to_numpy(dtype=float),
            env.loc[test_ids, selected].to_numpy(dtype=float),
            beh.loc[train_ids].to_numpy(dtype=float),
            beh.loc[test_ids].to_numpy(dtype=float),
            cov.loc[train_ids], cov.loc[test_ids],
        )
        model = sgcca_rwrapper(
            l1_sparsity=np.array([1.0, 0.3]), n_comp=args.n_components,
            scheme="horst", scale=False,
        ).fit(train_views, verbose=False)
        train_scores = [view @ weights for view, weights in zip(train_views, model.weights_)]
        test_scores = [view @ weights for view, weights in zip(test_views, model.weights_)]
        for component in range(args.n_components):
            train_r, train_p = correlation(train_scores[0][:, component], train_scores[1][:, component])
            test_r, test_p = correlation(test_scores[0][:, component], test_scores[1][:, component])
            metrics.append({
                "held_out_centre": site, "component": component + 1,
                "n_train": len(train_ids), "n_test": len(test_ids),
                "n_environment_features": len(selected),
                "train_r": train_r, "train_p": train_p,
                "test_r": test_r, "test_p_nominal": test_p,
            })
            scores.append(pd.DataFrame({
                "eid": test_ids, "held_out_centre": site, "component": component + 1,
                "behavior_score": test_scores[0][:, component],
                "environment_score": test_scores[1][:, component],
            }))
        print(f"Centre {site}: train={len(train_ids)}, test={len(test_ids)}, features={len(selected)}", flush=True)
        pd.DataFrame(metrics).to_csv(output_dir / "fold_metrics.csv", index=False)

    fold = pd.DataFrame(metrics)
    score = pd.concat(scores, ignore_index=True)
    score.to_csv(output_dir / "held_out_scores.csv", index=False)
    summary = []
    for component, rows in fold.groupby("component"):
        eligible = rows[rows["test_r"].notna()]
        weights = eligible["n_test"].to_numpy() - 3
        fisher_r = np.tanh(np.average(np.arctanh(np.clip(eligible["test_r"], -0.999999, 0.999999)), weights=weights))
        data = score[score["component"].eq(component)].copy()
        for col in ("behavior_score", "environment_score"):
            data[col] -= data.groupby("held_out_centre")[col].transform("mean")
        pooled_r, _ = correlation(data["behavior_score"], data["environment_score"])
        summary.append({
            "component": component, "n_centres": len(eligible), "n_test_total": len(data),
            "median_test_r": eligible["test_r"].median(),
            "min_test_r": eligible["test_r"].min(), "max_test_r": eligible["test_r"].max(),
            "n_positive_centres": int((eligible["test_r"] > 0).sum()),
            "fisher_weighted_test_r": fisher_r,
            "site_centered_pooled_r": pooled_r,
        })
    pd.DataFrame(summary).to_csv(output_dir / "summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print("Nominal fold p values assume independent participants; interpret spatial clustering cautiously.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="../0_dataset_All")
    parser.add_argument("--output-dir", default="../01_scca_env-beha/n_comp3_new_SES_loro")
    parser.add_argument("--n-components", type=int, default=3)
    parser.add_argument("--min-test", type=int, default=10)
    parser.add_argument("--min-train", type=int, default=100)
    parser.add_argument("--sites", nargs="+", help="Optional centre codes for a diagnostic run")
    run(parser.parse_args())
