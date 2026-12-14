#!/usr/bin/env python3
"""Quantify LOSO loading and variable-selection stability for the three sCCA components."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd


COMPONENTS = (1, 2, 3)
VIEWS = ("behavior", "environment")
DISPLAY_THRESHOLDS = {
    "behavior": {1: 0.5, 2: 0.5, 3: 0.5},
    "environment": {1: 0.3, 2: 0.6, 3: 0.6},
}
WEIGHT_TOLERANCE = 1e-12
HIGH_FREQUENCY = 0.8
LOW_FREQUENCY = 0.5


def read_reference(reference_dir: Path, view: str, measure: str) -> pd.DataFrame:
    prefix = "Clincal" if view == "behavior" else "Environmental"
    frames = []
    for component in COMPONENTS:
        path = reference_dir / f"{prefix}_{measure}{component}.csv"
        frame = pd.read_csv(path, index_col=0)
        frames.append(frame.iloc[:, 0].rename(component))
    result = pd.concat(frames, axis=1)
    if result.isna().any().any() or not result.index.is_unique:
        raise ValueError(f"Invalid reference {measure} table for {view}")
    return result


def pearson_matrix(reference: pd.DataFrame, fold: pd.DataFrame) -> np.ndarray:
    fold = fold.reindex(reference.index)
    if fold.isna().any().any():
        missing = reference.index[fold.isna().any(axis=1)].tolist()
        raise ValueError(f"Fold table is missing reference variables: {missing}")
    return np.array(
        [
            [np.corrcoef(reference[component], fold[str(column)])[0, 1] for column in range(3)]
            for component in COMPONENTS
        ]
    )


def match_current_panel(panel_dir: Path, references: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    patterns = {"behavior": "Beha_{component}.xlsx", "environment": "env_{component}.xlsx"}
    for view in VIEWS:
        for component in COMPONENTS:
            panel = pd.read_excel(panel_dir / patterns[view].format(component=component))
            for _, item in panel.iterrows():
                display_name = str(item.iloc[0])
                display_loading = float(item.iloc[1])
                distances = (references[view][component].abs() - abs(display_loading)).abs()
                variable = str(distances.idxmin())
                difference = float(distances.loc[variable])
                if difference > 1e-6:
                    raise ValueError(
                        f"Could not map {view} C{component} panel item {display_name!r}; "
                        f"closest loading differs by {difference:.3g}"
                    )
                rows.append(
                    {
                        "view": view,
                        "component": component,
                        "variable": variable,
                        "display_name": display_name,
                        "current_panel": True,
                    }
                )
    result = pd.DataFrame(rows)
    if result.duplicated(["view", "component", "variable"]).any():
        raise ValueError("A current-panel variable was mapped more than once")
    return result


def classify(row: pd.Series) -> str:
    model_frequency = float(row["model_selection_frequency"])
    display_frequency = float(row["display_frequency"])
    sign_consistency = float(row["sign_consistency"])
    model_ok = row["view"] == "behavior" or model_frequency >= HIGH_FREQUENCY

    if bool(row["current_panel"]):
        if display_frequency >= HIGH_FREQUENCY and sign_consistency >= HIGH_FREQUENCY:
            return "keep"
        if display_frequency < LOW_FREQUENCY or sign_consistency < HIGH_FREQUENCY:
            return "remove"
        return "review"
    if display_frequency >= HIGH_FREQUENCY and sign_consistency >= HIGH_FREQUENCY and model_ok:
        return "add"
    return "not_selected"


def build_summary(recommendations: pd.DataFrame, similarities: pd.DataFrame) -> str:
    lines = [
        "# LOSO variable-stability summary",
        "",
        "Components were jointly permuted and sign-aligned to the full-sample behavior and environment loadings.",
        "The alignment reproduces the previously reported fold-level loading-correlation medians.",
        "",
        "Classification rule: high frequency = at least 80% of 21 folds; low frequency = below 50%.",
        "Environment model selection means a non-zero sparse weight. Behavior weights are non-sparse, so its",
        "selection frequency is not used to discriminate variables. Display frequency uses |loading| >= 0.5",
        "for behavior and thresholds 0.3, 0.6 and 0.6 for environment components 1, 2 and 3, respectively.",
        "",
        "## Component-level loading similarity",
        "",
    ]
    medians = similarities.groupby("component")[["behavior_loading_r", "environment_loading_r"]].median()
    for component, values in medians.iterrows():
        joint_count = int(
            (
                similarities.loc[similarities["component"] == component, [
                    "behavior_loading_r",
                    "environment_loading_r",
                ]].min(axis=1)
                >= HIGH_FREQUENCY
            ).sum()
        )
        lines.append(
            f"- Component {component}: behavior median r = {values['behavior_loading_r']:.6f}; "
            f"environment median r = {values['environment_loading_r']:.6f}; "
            f"both r >= 0.8 in {joint_count}/21 folds."
        )

    for view in VIEWS:
        lines.extend(["", f"## {view.capitalize()} panel recommendations", ""])
        subset = recommendations.loc[
            (recommendations["view"] == view)
            & recommendations["recommendation"].isin(["keep", "review", "remove", "add"])
        ].sort_values(["component", "recommendation", "median_abs_loading"], ascending=[True, True, False])
        for component in COMPONENTS:
            component_rows = subset.loc[subset["component"] == component]
            lines.append(f"### Component {component}")
            lines.append("")
            if component_rows.empty:
                lines.append("- No changes or retained variables met the reporting criteria.")
                continue
            for recommendation in ("keep", "review", "remove", "add"):
                selected = component_rows.loc[component_rows["recommendation"] == recommendation]
                if selected.empty:
                    continue
                entries = []
                for _, row in selected.iterrows():
                    label = row["display_name"] if pd.notna(row["display_name"]) else row["variable"]
                    entries.append(
                        f"{label} (display {row['display_frequency']:.0%}, "
                        f"model {row['model_selection_frequency']:.0%}, sign {row['sign_consistency']:.0%})"
                    )
                lines.append(f"- {recommendation}: " + "; ".join(entries))
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--panel-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    reference_loadings = {view: read_reference(args.reference_dir, view, "loadings") for view in VIEWS}
    current_panel = match_current_panel(args.panel_dir, reference_loadings)
    fold_dirs = [path for path in sorted(args.fold_dir.glob("fold_*")) if path.is_dir()]
    if len(fold_dirs) != 21:
        raise ValueError(f"Expected 21 fold directories, found {len(fold_dirs)}")

    similarity_rows = []
    variable_rows = []
    for fold_dir in fold_dirs:
        fold = fold_dir.name.removeprefix("fold_")
        loadings = {
            "behavior": pd.read_csv(fold_dir / "view_0_train_loadings.csv", index_col=0),
            "environment": pd.read_csv(fold_dir / "view_1_train_loadings.csv", index_col=0),
        }
        weights = {
            "behavior": pd.read_csv(fold_dir / "view_0_weights.csv", index_col=0),
            "environment": pd.read_csv(fold_dir / "view_1_weights.csv", index_col=0),
        }
        correlations = {
            view: pearson_matrix(reference_loadings[view], loadings[view]) for view in VIEWS
        }
        joint = (correlations["behavior"] + correlations["environment"]) / 2
        permutation = max(
            itertools.permutations(range(3)),
            key=lambda candidate: sum(abs(joint[index, candidate[index]]) for index in range(3)),
        )

        for index, fold_component in enumerate(permutation):
            component = index + 1
            sign = 1 if joint[index, fold_component] >= 0 else -1
            similarity_rows.append(
                {
                    "fold": fold,
                    "component": component,
                    "fold_component": fold_component + 1,
                    "sign": sign,
                    "behavior_loading_r": sign * correlations["behavior"][index, fold_component],
                    "environment_loading_r": sign * correlations["environment"][index, fold_component],
                }
            )
            for view in VIEWS:
                aligned_loadings = sign * loadings[view][str(fold_component)].reindex(reference_loadings[view].index)
                aligned_weights = sign * weights[view][str(fold_component)].reindex(reference_loadings[view].index)
                if aligned_loadings.isna().any() or aligned_weights.isna().any():
                    raise ValueError(f"Variable-name mismatch in {fold_dir.name}, {view}")
                reference = reference_loadings[view][component]
                threshold = DISPLAY_THRESHOLDS[view][component]
                for variable in reference.index:
                    loading = float(aligned_loadings.loc[variable])
                    weight = float(aligned_weights.loc[variable])
                    reference_loading = float(reference.loc[variable])
                    variable_rows.append(
                        {
                            "fold": fold,
                            "view": view,
                            "component": component,
                            "variable": variable,
                            "reference_loading": reference_loading,
                            "aligned_loading": loading,
                            "aligned_weight": weight,
                            "model_selected": abs(weight) > WEIGHT_TOLERANCE,
                            "display_selected": abs(loading) >= threshold,
                            "sign_consistent": np.sign(loading) == np.sign(reference_loading),
                        }
                    )

    similarities = pd.DataFrame(similarity_rows)
    expected_medians = {
        1: (0.999952, 0.999145),
        2: (0.999150, 0.998262),
        3: (0.977852, 0.986588),
    }
    actual_medians = similarities.groupby("component")[["behavior_loading_r", "environment_loading_r"]].median()
    for component, expected in expected_medians.items():
        if not np.allclose(actual_medians.loc[component], expected, atol=5e-6):
            raise ValueError(f"Alignment validation failed for component {component}")

    variables = pd.DataFrame(variable_rows)
    stability = (
        variables.groupby(["view", "component", "variable"], as_index=False)
        .agg(
            reference_loading=("reference_loading", "first"),
            median_loading=("aligned_loading", "median"),
            mean_loading=("aligned_loading", "mean"),
            loading_sd=("aligned_loading", "std"),
            loading_q25=("aligned_loading", lambda values: values.quantile(0.25)),
            loading_q75=("aligned_loading", lambda values: values.quantile(0.75)),
            loading_min=("aligned_loading", "min"),
            loading_max=("aligned_loading", "max"),
            model_selection_frequency=("model_selected", "mean"),
            display_frequency=("display_selected", "mean"),
            sign_consistency=("sign_consistent", "mean"),
        )
    )
    stability["median_abs_loading"] = stability["median_loading"].abs()
    stability = stability.merge(
        current_panel,
        how="left",
        on=["view", "component", "variable"],
        validate="one_to_one",
    )
    stability["current_panel"] = stability["current_panel"].eq(True)
    stability["low_model_selection_flag"] = (
        stability["view"].eq("environment")
        & stability["model_selection_frequency"].lt(LOW_FREQUENCY)
    )
    stability["recommendation"] = stability.apply(classify, axis=1)
    stability = stability.sort_values(
        ["view", "component", "current_panel", "median_abs_loading"],
        ascending=[True, True, False, False],
    )

    similarities.to_csv(args.output_dir / "fold_loading_similarity.csv", index=False)
    variables.to_csv(args.output_dir / "aligned_fold_variable_values.csv", index=False)
    stability.to_csv(args.output_dir / "variable_stability_and_recommendations.csv", index=False)
    (args.output_dir / "stability_summary.md").write_text(
        build_summary(stability, similarities), encoding="utf-8"
    )

    print(actual_medians.to_string())
    print("\nRecommendations:")
    print(
        stability.loc[stability["recommendation"].ne("not_selected")]
        .groupby(["view", "component", "recommendation"])
        .size()
        .to_string()
    )


if __name__ == "__main__":
    main()
