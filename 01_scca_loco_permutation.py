#!/usr/bin/env python3
"""Permutation inference for saved LOCO held-out sCCA scores.

The fitted fold models remain fixed. Within each held-out assessment centre,
participant correspondence between the psychiatric and environmental scores is
permuted. This tests out-of-sample score association conditional on the fitted
model; it is not a training-pipeline or hyperparameter-selection permutation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "eid",
    "fold",
    "component",
    "behavior_score",
    "environment_score",
}


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm-adjust finite p values while preserving input order."""
    result = np.full(len(p_values), np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(p_values))
    if not len(finite):
        return result
    order = finite[np.argsort(p_values[finite])]
    ranked = p_values[order]
    adjusted = np.maximum.accumulate((len(ranked) - np.arange(len(ranked))) * ranked)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def centred_columns(values: np.ndarray) -> np.ndarray:
    centred = values - values.mean(axis=0, keepdims=True)
    if not np.isfinite(centred).all():
        raise ValueError("Scores contain non-finite values")
    if np.any(np.linalg.norm(centred, axis=0) == 0):
        raise ValueError("A score column has zero variance")
    return centred


def read_scores(path: Path) -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    scores = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(scores.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if scores[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Required score fields contain missing values")
    components = sorted(scores["component"].unique().tolist())
    if components != [1, 2, 3]:
        raise ValueError(f"Expected components [1, 2, 3], found {components}")

    folds, behavior, environment = [], [], []
    for fold, rows in scores.groupby("fold", sort=True):
        if rows.duplicated(["eid", "component"]).any():
            raise ValueError(f"Fold {fold} has duplicate eid-component rows")
        b = rows.pivot(index="eid", columns="component", values="behavior_score")
        e = rows.pivot(index="eid", columns="component", values="environment_score")
        if not b.index.equals(e.index) or list(b.columns) != components or list(e.columns) != components:
            raise ValueError(f"Fold {fold} has incomplete or misaligned scores")
        folds.append(str(fold))
        behavior.append(centred_columns(b.to_numpy(dtype=float)))
        environment.append(centred_columns(e.to_numpy(dtype=float)))
    if len(folds) != 21:
        raise ValueError(f"Expected 21 folds, found {len(folds)}")
    return folds, behavior, environment


def correlations(behavior: list[np.ndarray], environment: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    fold_observed = []
    pooled_numerator = np.zeros(3, dtype=float)
    behavior_ss = np.zeros(3, dtype=float)
    environment_ss = np.zeros(3, dtype=float)
    for b, e in zip(behavior, environment):
        denominator = np.sqrt(np.sum(b * b, axis=0) * np.sum(e * e, axis=0))
        fold_observed.append(np.sum(b * e, axis=0) / denominator)
        pooled_numerator += np.sum(b * e, axis=0)
        behavior_ss += np.sum(b * b, axis=0)
        environment_ss += np.sum(e * e, axis=0)
    pooled_observed = pooled_numerator / np.sqrt(behavior_ss * environment_ss)
    return np.asarray(fold_observed), pooled_observed


def run_permutations(
    behavior: list[np.ndarray],
    environment: list[np.ndarray],
    permutations: int,
    seed: int,
    log_every: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    fold_null = np.empty((permutations, len(behavior), 3), dtype=np.float32)
    pooled_null = np.empty((permutations, 3), dtype=np.float32)
    fold_denominators = [
        np.sqrt(np.sum(b * b, axis=0) * np.sum(e * e, axis=0))
        for b, e in zip(behavior, environment)
    ]
    pooled_denominator = np.sqrt(
        sum(np.sum(b * b, axis=0) for b in behavior)
        * sum(np.sum(e * e, axis=0) for e in environment)
    )
    started = time.perf_counter()
    for permutation in range(permutations):
        pooled_numerator = np.zeros(3, dtype=float)
        for index, (b, e, denominator) in enumerate(zip(behavior, environment, fold_denominators)):
            order = rng.permutation(len(e))
            numerator = np.sum(b * e[order], axis=0)
            fold_null[permutation, index] = numerator / denominator
            pooled_numerator += numerator
        pooled_null[permutation] = pooled_numerator / pooled_denominator
        completed = permutation + 1
        if log_every and (completed % log_every == 0 or completed == permutations):
            elapsed = time.perf_counter() - started
            eta = elapsed / completed * (permutations - completed)
            print(
                f"permutations={completed}/{permutations} elapsed_s={elapsed:.1f} eta_s={eta:.1f}",
                flush=True,
            )
    return fold_null, pooled_null, time.perf_counter() - started


def empirical_p(null: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(null)
    two_sided = (1 + np.sum(np.abs(null) >= np.abs(observed), axis=0)) / (count + 1)
    greater = (1 + np.sum(null >= observed, axis=0)) / (count + 1)
    max_abs = np.max(np.abs(null), axis=-1)
    max_t = (1 + np.sum(max_abs[..., None] >= np.abs(observed), axis=0)) / (count + 1)
    return two_sided, greater, max_t


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--fold-metrics", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--permutations", type=int, default=10_000,
        help="Number of within-centre permutations (default: %(default)s).",
    )
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()
    if args.permutations < 99:
        parser.error("--permutations must be at least 99")
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds, behavior, environment = read_scores(args.scores)
    fold_observed, pooled_observed = correlations(behavior, environment)

    if args.fold_metrics:
        metrics = pd.read_csv(args.fold_metrics)
        expected = (
            metrics.assign(fold=metrics["fold"].astype(str))
            .pivot(index="fold", columns="component", values="test_r")
            .reindex(folds)
            .to_numpy(dtype=float)
        )
        if not np.allclose(fold_observed, expected, atol=1e-10, rtol=0):
            difference = float(np.max(np.abs(fold_observed - expected)))
            raise ValueError(f"Saved scores do not reproduce fold_metrics.csv; max difference={difference}")

    fold_null, pooled_null, elapsed = run_permutations(
        behavior, environment, args.permutations, args.seed, args.log_every
    )
    fold_two, fold_greater, fold_max_t = empirical_p(fold_null, fold_observed)
    pooled_two, pooled_greater, pooled_max_t = empirical_p(pooled_null, pooled_observed)

    rows = []
    for fold_index, fold in enumerate(folds):
        for component_index in range(3):
            rows.append(
                {
                    "fold": fold,
                    "component": component_index + 1,
                    "n_test": len(behavior[fold_index]),
                    "test_r": fold_observed[fold_index, component_index],
                    "p_permutation_two_sided": fold_two[fold_index, component_index],
                    "p_permutation_greater": fold_greater[fold_index, component_index],
                    "p_permutation_maxT_components": fold_max_t[fold_index, component_index],
                }
            )
    fold_results = pd.DataFrame(rows)
    fold_results["p_permutation_holm_all_63"] = holm_adjust(
        fold_results["p_permutation_two_sided"].to_numpy()
    )
    fold_results.to_csv(args.output_dir / "fold_permutation_results.csv", index=False)

    pooled_results = pd.DataFrame(
        {
            "component": [1, 2, 3],
            "fold_centered_pooled_r": pooled_observed,
            "p_permutation_two_sided": pooled_two,
            "p_permutation_greater": pooled_greater,
            "p_permutation_maxT_components": pooled_max_t,
        }
    )
    pooled_results["p_permutation_holm_components"] = holm_adjust(
        pooled_results["p_permutation_two_sided"].to_numpy()
    )
    pooled_results.to_csv(args.output_dir / "pooled_permutation_results.csv", index=False)

    summary = []
    for component, part in fold_results.groupby("component"):
        positive = part["test_r"] > 0
        summary.append(
            {
                "component": component,
                "n_folds": len(part),
                "n_positive_test_r": int(positive.sum()),
                "n_positive_p_permutation_two_sided_lt_0_05": int(
                    (positive & (part["p_permutation_two_sided"] < 0.05)).sum()
                ),
                "n_positive_p_permutation_maxT_lt_0_05": int(
                    (positive & (part["p_permutation_maxT_components"] < 0.05)).sum()
                ),
                "n_positive_p_permutation_holm_all_lt_0_05": int(
                    (positive & (part["p_permutation_holm_all_63"] < 0.05)).sum()
                ),
            }
        )
    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(args.output_dir / "permutation_summary.csv", index=False)
    np.savez_compressed(
        args.output_dir / "permutation_null.npz",
        fold_null=fold_null,
        pooled_null=pooled_null,
        folds=np.asarray(folds),
        components=np.asarray([1, 2, 3]),
    )
    metadata = {
        "scores": str(args.scores),
        "fold_metrics": str(args.fold_metrics) if args.fold_metrics else None,
        "permutations": args.permutations,
        "seed": args.seed,
        "elapsed_seconds": elapsed,
        "method": "Permute psychiatric-environmental participant correspondence within each held-out centre; fitted fold models fixed.",
        "two_sided_p": "(1 + count(abs(null_r) >= abs(observed_r))) / (B + 1)",
        "maxT_scope": "Three components within each fold, or three pooled components for pooled results.",
    }
    (args.output_dir / "permutation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print("\nFold summary")
    print(summary_frame.to_string(index=False))
    print("\nPooled results")
    print(pooled_results.to_string(index=False))


if __name__ == "__main__":
    main()
