#!/usr/bin/env python3
"""Fixed-behavior-view CCA brain mediation of module PC1 scores."""

import argparse
import json
import os
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import scale
from statsmodels.stats.multitest import multipletests

from utils import add_dummy_columns, single_mediator


MODALITIES = ("T1_Area", "T1_Thickness", "T1_Vol", "dMRI_weighted_FA", "dMRI_weighted_MD")
N_COMPONENTS = 3
N_BOOTSTRAP = 10_000
ICV_COLUMN = "Volume of EstimatedTotalIntraCranial (whole brain)"
ICV_MODALITIES = {"T1_Area", "T1_Vol"}
BRAIN_SCORE_DIR_PREFIX = "../02D_09_FactorTransformedBrain_Mediation_SingleMediator"
OUTPUT_DIR_PREFIX = "../04_b_FixedBrainMediation"


@dataclass(frozen=True)
class Inputs:
    brain_scores: Path
    behavior: Path = Path("../01_scca_env-beha/n_comp3_new_SES/NI_Comps.csv")
    mcl_scores: Path = Path("../0_dataset_All/mcl_cluster_pca1_scores.csv")
    participant_covariates: Path = Path("../0_dataset_All/covariants_NNI_NI.xlsx")
    scanner_site: Path = Path("../0_dataset_All/covariants_brain_site.xlsx")
    brain_idps: Path = Path("../0_dataset_All/idp_index2.csv")


def sparsity_value(text):
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("sparsity must be a number in (0, 1]") from None
    if not value.is_finite() or not Decimal(0) < value <= Decimal(1):
        raise argparse.ArgumentTypeError("sparsity must be a number in (0, 1]")
    return format(value, "f").rstrip("0").rstrip(".") if value < 1 else "1"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--sparsity", type=sparsity_value, metavar="VALUE",
                        help="Use the precomputed fixed-view scores at a chosen sparsity, e.g. 0.3.")
    choice.add_argument("--optimal", action="store_true",
                        help="Use the precomputed optimal-sparsity fixed-view scores (default).")
    return parser.parse_args()


def fixed_paths(sparsity):
    suffix = "" if sparsity is None else f"_s{sparsity}"
    brain_scores = Path(f"{BRAIN_SCORE_DIR_PREFIX}{suffix}_FixBehaviorView") / "transformed_brain_scores.csv"
    output_dir = Path(f"{OUTPUT_DIR_PREFIX}_{'optimal' if sparsity is None else 's' + sparsity}")
    return brain_scores, output_dir


def load_behavior_components(inputs):
    columns = [f"Behavioral [Comp {idx}]" for idx in range(1, N_COMPONENTS + 1)]
    return pd.read_csv(inputs.behavior, usecols=["eid", *columns]).dropna(), columns


def load_covariates(inputs):
    age_sex = pd.read_excel(inputs.participant_covariates, usecols=["eid", "Sex", "Age_NI"]).dropna()
    # Keep the original eligibility merge. Module PC1 scores are pre-residualized; do not repeat BMI/Plate adjustment.
    bmi_plate = pd.read_excel(inputs.participant_covariates, usecols=["eid", "BMI_NI", "Plate"]).dropna()
    brain_cov = pd.read_excel(inputs.scanner_site).dropna()
    if ICV_COLUMN in pd.read_csv(inputs.brain_idps, nrows=0).columns:
        icv = pd.read_csv(inputs.brain_idps, usecols=["eid", ICV_COLUMN]).dropna()
        brain_cov = brain_cov.merge(icv, on="eid")
    return age_sex, bmi_plate, brain_cov


def brain_covariate_columns_for_mediation(modality, brain_cov):
    columns = ["Assessment_centre_brain"]
    if modality in ICV_MODALITIES and ICV_COLUMN in brain_cov.columns:
        columns.append(ICV_COLUMN)
    return columns


def load_brain_score_sets(inputs):
    score_sets, missing = {}, []
    score_file = inputs.brain_scores
    if score_file.exists():
        score_df = pd.read_csv(score_file)
        if "eid" not in score_df.columns:
            raise ValueError(f"{score_file} must contain an eid column.")
    else:
        score_df = None
    for modality in MODALITIES:
        for comp_idx in range(1, N_COMPONENTS + 1):
            score_col = f"{modality} Transformed Brain Score [Comp {comp_idx}]"
            if score_df is None or score_col not in score_df:
                missing.append({
                    "modality": modality, "component": comp_idx, "score_column": score_col,
                    "reason": "missing_score_file" if score_df is None else "missing_score_column",
                    "path": str(score_file),
                })
            else:
                score_sets[(modality, comp_idx)] = score_df[["eid", score_col]].copy()
    return score_sets, pd.DataFrame(missing)


def load_mcl_scores(inputs):
    scores = pd.read_csv(inputs.mcl_scores).dropna(axis=1, how="all")
    if "eid" not in scores.columns:
        raise ValueError(f"{inputs.mcl_scores} must contain an eid column.")
    columns = {
        idx: [col for col in scores.columns if col.startswith(f"Comp-{idx}_")]
        for idx in range(1, N_COMPONENTS + 1)
    }
    return scores, columns


def prepare_mediation_frame(
    mcl_df,
    score_df,
    beha_df,
    score_col,
    mcl_columns,
    age_sex_cov,
    brain_cov,
    brain_covariate_cols,
    bmi_plate_cov,
    behavior_col,
):
    df = (
        mcl_df[["eid", *mcl_columns]]
        .merge(score_df[["eid", score_col]], on="eid")
        .merge(bmi_plate_cov, on="eid")
        .merge(age_sex_cov, on="eid")
        .merge(brain_cov[["eid", *brain_covariate_cols]], on="eid")
        .merge(beha_df[["eid", behavior_col]], on="eid")
    )
    print(f"Number of samples (MCLCluster-CCABrain-Beha): {len(df)}")

    mcl_block = df[mcl_columns].apply(pd.to_numeric, errors="coerce")
    mcl_block = mcl_block.fillna(mcl_block.median(numeric_only=True))
    still_missing = mcl_block.columns[mcl_block.isna().any(axis=0)].tolist()
    if still_missing:
        raise ValueError(f"MCL columns still contain NaN after median imputation: {still_missing[:5]}")
    df[mcl_columns] = scale(mcl_block.to_numpy())
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
    if df[score_col].isna().any():
        raise ValueError(f"CCA brain score contains NaN after numeric conversion: {score_col}")
    if df[score_col].std(ddof=0) == 0:
        raise ValueError(f"CCA brain score is constant and cannot be z-scored: {score_col}")

    df, mediator_covars = add_dummy_columns(df, df.Sex, "Sex", False, [])
    df, mediator_covars = add_dummy_columns(df, df.Age_NI, "Age", True, mediator_covars)
    df, mediator_covars = add_dummy_columns(
        df,
        df.Assessment_centre_brain,
        "Assessment_centre_brain",
        False,
        mediator_covars,
    )
    if ICV_COLUMN in brain_covariate_cols:
        df, mediator_covars = add_dummy_columns(
            df,
            df[ICV_COLUMN],
            "EstimatedTotalIntraCranialVolume",
            True,
            mediator_covars,
        )
    outcome_covars = mediator_covars.copy()
    df[[score_col]] = scale(df[[score_col]].to_numpy())
    df[[behavior_col]] = scale(df[[behavior_col]].to_numpy())
    return df, mediator_covars, outcome_covars


def add_corrections(df, p_col="p"):
    if df.empty or p_col not in df.columns:
        return df
    df = df.copy()
    valid = df[p_col].notna()
    df["p_bonferroni"] = np.nan
    df["p_holm"] = np.nan
    df["p_fdr_bh"] = np.nan
    if valid.any():
        df.loc[valid, "p_bonferroni"] = multipletests(df.loc[valid, p_col], method="bonferroni")[1]
        df.loc[valid, "p_holm"] = multipletests(df.loc[valid, p_col], method="holm")[1]
        df.loc[valid, "p_fdr_bh"] = multipletests(df.loc[valid, p_col], method="fdr_bh")[1]
    return df


def add_bootstrap_corrections(df):
    if df.empty or "p" not in df.columns:
        return df
    df = df.copy()
    df["boot_p"] = df["p"]
    valid = df["boot_p"].notna()
    df["boot_p_bonferroni"] = np.nan
    df["boot_p_holm"] = np.nan
    df["boot_p_fdr_bh"] = np.nan
    if valid.any():
        df.loc[valid, "boot_p_bonferroni"] = multipletests(df.loc[valid, "boot_p"], method="bonferroni")[1]
        df.loc[valid, "boot_p_holm"] = multipletests(df.loc[valid, "boot_p"], method="holm")[1]
        df.loc[valid, "boot_p_fdr_bh"] = multipletests(df.loc[valid, "boot_p"], method="fdr_bh")[1]
    return df


def save_mediation_results(path, direct_rows, mcl_brain_rows, brain_behavior_rows, indirect_rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    sheets = {
        "Effect_direct": add_corrections(pd.concat(direct_rows, ignore_index=True)) if direct_rows else pd.DataFrame(),
        "MCL_Brain": add_corrections(pd.concat(mcl_brain_rows, ignore_index=True)) if mcl_brain_rows else pd.DataFrame(),
        "Brain_Behavior": add_corrections(pd.concat(brain_behavior_rows, ignore_index=True)) if brain_behavior_rows else pd.DataFrame(),
        "Effect_indirect": add_bootstrap_corrections(pd.concat(indirect_rows, ignore_index=True)) if indirect_rows else pd.DataFrame(),
    }
    with pd.ExcelWriter(path) as writer:
        for sheet, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet, index=False)


def run_mediation_set(data, mcl_columns, score_col, mediator_covars, outcome_covars, behavior_col, modality, comp_idx, n_jobs):
    all_direct, all_mcl_brain, all_brain_behavior, all_indirect = [], [], [], []
    for mcl_col in mcl_columns:
        _, inspect_rep, direct_rep, mcl_brain_rep, brain_behavior_rep, indirect_rep = single_mediator(
            data=data,
            x=mcl_col,
            m=score_col,
            y=behavior_col,
            m_covariates=mediator_covars,
            y_covariates=outcome_covars,
            n_boot=N_BOOTSTRAP,
            n_jobs=n_jobs,
            use_bca=True,
        )
        print(f"All Report for {mcl_col} -> {score_col}:\n")
        print(inspect_rep)
        for df_tmp in [direct_rep, mcl_brain_rep, brain_behavior_rep, indirect_rep]:
            df_tmp["BrainRegion"] = score_col
            df_tmp["MCLCluster"] = mcl_col
            df_tmp["Modality"] = modality
            df_tmp["component"] = comp_idx
        all_direct.append(direct_rep)
        all_mcl_brain.append(mcl_brain_rep)
        all_brain_behavior.append(brain_behavior_rep)
        all_indirect.append(indirect_rep)
    return all_direct, all_mcl_brain, all_brain_behavior, all_indirect


def run(inputs, output_dir, n_jobs, sparsity=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mcl_df, mcl_columns_by_comp = load_mcl_scores(inputs)
    beha_df, behavior_cols = load_behavior_components(inputs)
    age_sex_cov, bmi_plate_cov, brain_cov = load_covariates(inputs)
    score_sets, missing_scores = load_brain_score_sets(inputs)
    if not missing_scores.empty:
        missing_scores.to_csv(output_dir / "missing_brain_scores.csv", index=False)
        raise ValueError(f"Fixed brain scores missing; see {output_dir / 'missing_brain_scores.csv'}")

    qa = {
        "brain_score_type": "cca",
        "brain_score_file": str(inputs.brain_scores),
        "fix_behavior_view": True,
        "mcl_score_type": "pca1",
        "sparsity_selection": "optimal" if sparsity is None else "manual",
        "manual_sparsity": sparsity,
        "mcl_file": str(inputs.mcl_scores),
        "behavior_file": str(inputs.behavior),
        "participant_covariates_file": str(inputs.participant_covariates),
        "scanner_site_file": str(inputs.scanner_site),
        "brain_idps_file": str(inputs.brain_idps),
        "modalities": list(MODALITIES),
        "n_components": N_COMPONENTS,
        "n_brain_score_sets": len(score_sets),
        "n_bootstrap": N_BOOTSTRAP,
        "n_jobs": n_jobs,
        "bootstrap_ci_method": "BCa",
        "multiple_testing_corrections": ["bonferroni", "holm", "fdr_bh"],
        "mcl_column_mode": "all",
        "mcl_columns_by_comp": {
            f"Comp-{idx}": columns for idx, columns in mcl_columns_by_comp.items()
        },
        "brain_covariates_by_modality": {
            modality: ["Sex", "Age_NI", *brain_covariate_columns_for_mediation(modality, brain_cov)]
            for modality in MODALITIES
        },
        "mcl_preprocessing": "Median-impute and z-score pre-residualized module scores; BMI/Plate complete-case join retained.",
        "brain_score_preprocessing": "Numeric, nonconstant transformed score z-scored after the analysis merge.",
    }
    (output_dir / "qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")

    for (modality, comp_idx), score_df in sorted(score_sets.items()):
        mcl_columns = mcl_columns_by_comp[comp_idx]
        if not mcl_columns:
            print(f"Skipping {modality}/Comp-{comp_idx}: no MCL module scores.")
            continue
        score_col = next(col for col in score_df if col != "eid")
        behavior_col = behavior_cols[comp_idx - 1]
        mediation_df, mediator_covars, outcome_covars = prepare_mediation_frame(
            mcl_df=mcl_df, score_df=score_df, beha_df=beha_df, score_col=score_col,
            mcl_columns=mcl_columns, age_sex_cov=age_sex_cov, brain_cov=brain_cov,
            brain_covariate_cols=brain_covariate_columns_for_mediation(modality, brain_cov),
            bmi_plate_cov=bmi_plate_cov, behavior_col=behavior_col,
        )
        sheets = run_mediation_set(
            mediation_df, mcl_columns, score_col, mediator_covars, outcome_covars,
            behavior_col, modality, comp_idx, n_jobs,
        )
        save_mediation_results(output_dir / modality / f"Comp-{comp_idx}" / "mediation_results.xlsx", *sheets)
    print(f"All outputs saved to {output_dir}")


def main():
    args = parse_args()
    n_jobs = int(os.getenv("NUM_WORKERS", "54"))
    brain_scores, output_dir = fixed_paths(args.sparsity)
    if not brain_scores.is_file():
        raise FileNotFoundError(f"Generate the selected fixed-view brain scores first: {brain_scores}")
    run(Inputs(brain_scores), output_dir, n_jobs, args.sparsity)


if __name__ == "__main__":
    main()
