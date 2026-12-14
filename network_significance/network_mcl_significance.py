#!/usr/bin/env python3
"""Network-null significance tests for weighted STRING-PPI MCL modules.

The global test reruns MCL on degree-preserving, weight-distribution-preserving
random networks whose node strengths are optimized by simulated annealing.
Cluster-level tests keep the observed protein sets fixed and compare their
internal density, internal weight, and weighted conductance with the same null
ensemble.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score
from statsmodels.stats.multitest import multipletests
from third_party.milisav_strength_nulls.strength_preserving_rand_sa import (
    strength_preserving_rand_sa,
)


COMPONENTS = ("Comp-1", "Comp-2", "Comp-3")
NPG_COLORS = ("#3C5488", "#E64B35", "#00A087")
MILISAV_COMMIT = "83aae05e3119f1ed86b63c9753f4f1c2bf01d89f"


@dataclass(frozen=True)
class ComponentData:
    component: str
    nodes: tuple[str, ...]
    edges: np.ndarray
    weights: np.ndarray
    observed_labels: np.ndarray
    original_mcl_labels: np.ndarray
    protein_symbols: tuple[str, ...]
    inflation: float
    edge_path: Path
    cluster_path: Path


def parse_args(*, integrated: bool = False) -> argparse.Namespace:
    result_root = Path("../AAA_results/03_STRING_MCL_clustering/STRING_MCL_case2_from_significant_indirect_now")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=result_root)
    parser.add_argument("--output-dir", type=Path, default=Path("../network_significance_results") / ("integrated_1000" if integrated else "standalone"))
    parser.add_argument("--nulls", type=int, default=1_000 if integrated else 10_000)
    parser.add_argument("--seed", type=int, default=20261212 if integrated else 20261209)
    parser.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--rewiring-iter", type=int, default=10)
    parser.add_argument("--anneal-stages", type=int, default=100)
    parser.add_argument("--anneal-iterations", type=int, default=10_000)
    parser.add_argument("--anneal-temperature", type=float, default=1000.0)
    parser.add_argument("--anneal-cooling-fraction", type=float, default=0.5)
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument("--mcl-expansion", type=int, default=2)
    parser.add_argument("--mcl-max-iterations", type=int, default=100)
    parser.add_argument("--mcl-convergence-tol", type=float, default=1e-6)
    parser.add_argument("--mcl-prune-threshold", type=float, default=1e-7)
    parser.add_argument("--mcl-assignment-threshold", type=float, default=1e-4)
    return parser.parse_args()


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bh(values: pd.Series) -> np.ndarray:
    return multipletests(values.to_numpy(float), method="fdr_bh")[1]


def load_component(result_root: Path, component: str) -> ComponentData:
    source_dir = result_root / "intersection_sets" / component / "all"
    edge_paths = sorted(source_dir.glob("string_edges_weighted_score_cutoff_*.csv"))
    if len(edge_paths) != 1:
        raise ValueError(f"Expected one weighted edge table for {component}; found {edge_paths}")
    edge_path = edge_paths[0]
    cluster_path = source_dir / "string_mcl_clusters.csv"
    edges = pd.read_csv(edge_path)
    clusters = pd.read_csv(cluster_path)
    required_edges = {"from", "to", "combined_score"}
    required_clusters = {"STRING_id.x", "protein_symbol", "cluster"}
    if not required_edges.issubset(edges) or not required_clusters.issubset(clusters):
        raise ValueError(f"Unexpected input schema for {component}")
    if clusters["STRING_id.x"].duplicated().any():
        raise ValueError(f"Duplicate STRING IDs in {cluster_path}")

    nodes = tuple(clusters["STRING_id.x"].astype(str))
    node_index = {node: index for index, node in enumerate(nodes)}
    endpoints = []
    weights = []
    seen: set[tuple[int, int]] = set()
    for row in edges.itertuples(index=False):
        left, right = node_index[str(row[0])], node_index[str(row[1])]
        pair = tuple(sorted((left, right)))
        if pair[0] == pair[1] or pair in seen:
            continue
        seen.add(pair)
        endpoints.append(pair)
        weights.append(float(row[2]) / 1000.0)

    parameters = pd.read_csv(result_root / "intersection_sets" / "STRING_MCL_parameters_used.csv")
    match = parameters.loc[parameters["Comp"].astype(str) == component]
    if len(match) != 1:
        raise ValueError(f"Missing or duplicate MCL parameters for {component}")
    return ComponentData(
        component=component,
        nodes=nodes,
        edges=np.asarray(endpoints, dtype=np.int64),
        weights=np.asarray(weights, dtype=float),
        observed_labels=clusters["cluster"].to_numpy(),
        original_mcl_labels=clusters[
            "original_cluster" if "original_cluster" in clusters else "cluster"
        ].to_numpy(),
        protein_symbols=tuple(clusters["protein_symbol"].astype(str)),
        inflation=float(match["mcl_inflation"].iloc[0]),
        edge_path=edge_path,
        cluster_path=cluster_path,
    )


def adjacency(n_nodes: int, edges: np.ndarray, weights: np.ndarray) -> np.ndarray:
    matrix = np.zeros((n_nodes, n_nodes), dtype=float)
    matrix[edges[:, 0], edges[:, 1]] = weights
    matrix[edges[:, 1], edges[:, 0]] = weights
    return matrix


def mcl_partition(
    matrix: np.ndarray,
    inflation: float,
    expansion: int = 2,
    max_iterations: int = 100,
    convergence_tol: float = 1e-6,
    prune_threshold: float = 1e-7,
    assignment_threshold: float = 1e-4,
) -> np.ndarray:
    flow = matrix.astype(float, copy=True)
    maximum = float(flow.max(initial=0.0))
    if maximum > 1:
        flow /= maximum
    np.fill_diagonal(flow, 1.0)
    flow /= flow.sum(axis=0, keepdims=True)
    for _ in range(max_iterations):
        previous = flow
        expanded = np.linalg.matrix_power(flow, expansion)
        flow = np.power(expanded, inflation)
        flow[flow < prune_threshold] = 0.0
        diagonal = np.maximum(np.diag(flow), prune_threshold)
        np.fill_diagonal(flow, diagonal)
        flow /= flow.sum(axis=0, keepdims=True)
        if np.max(np.abs(flow - previous)) < convergence_tol:
            break
    linked = (flow > assignment_threshold) | (flow.T > assignment_threshold)
    np.fill_diagonal(linked, False)
    _, labels = connected_components(csr_matrix(linked), directed=False, return_labels=True)
    return labels


def weighted_modularity(
    n_nodes: int, edges: np.ndarray, weights: np.ndarray, labels: np.ndarray
) -> float:
    total_weight = float(weights.sum())
    if total_weight <= 0:
        return math.nan
    strengths = np.bincount(edges.ravel(), weights=np.repeat(weights, 2), minlength=n_nodes)
    result = 0.0
    for label in np.unique(labels):
        members = labels == label
        internal = weights[members[edges[:, 0]] & members[edges[:, 1]]].sum()
        strength_sum = strengths[members].sum()
        result += internal / total_weight - (strength_sum / (2 * total_weight)) ** 2
    return float(result)


def node_strengths(n_nodes: int, edges: np.ndarray, weights: np.ndarray) -> np.ndarray:
    strengths = np.zeros(n_nodes, dtype=float)
    np.add.at(strengths, edges[:, 0], weights)
    np.add.at(strengths, edges[:, 1], weights)
    return strengths


def milisav_null(
    matrix: np.ndarray, args: argparse.Namespace, seed: int
) -> tuple[np.ndarray, dict[str, float]]:
    official_seed = int(seed % (2**32 - 1))
    with contextlib.redirect_stderr(io.StringIO()):
        randomized, energy = strength_preserving_rand_sa(
            matrix,
            rewiring_iter=args.rewiring_iter,
            nstage=args.anneal_stages,
            niter=args.anneal_iterations,
            temp=args.anneal_temperature,
            frac=args.anneal_cooling_fraction,
            verbose=False,
            seed=official_seed,
        )
    target = matrix.sum(axis=1)
    strengths = randomized.sum(axis=1)
    nonzero = target > 0
    correlation = float(np.corrcoef(target[nonzero], strengths[nonzero])[0, 1])
    nrmse = float(
        np.sqrt(np.mean((strengths[nonzero] - target[nonzero]) ** 2))
        / np.mean(target[nonzero])
    )
    return randomized, {
        "strength_correlation": correlation,
        "strength_nrmse": nrmse,
        "annealing_energy": float(energy),
    }


def cluster_metrics(
    n_nodes: int,
    edges: np.ndarray,
    weights: np.ndarray,
    members: np.ndarray,
) -> dict[str, float]:
    inside = members[edges[:, 0]] & members[edges[:, 1]]
    crossing = members[edges[:, 0]] ^ members[edges[:, 1]]
    size = int(members.sum())
    possible = size * (size - 1) / 2
    internal_weight = float(weights[inside].sum())
    cut_weight = float(weights[crossing].sum())
    strengths = node_strengths(n_nodes, edges, weights)
    volume = float(strengths[members].sum())
    other_volume = float(strengths[~members].sum())
    denominator = min(volume, other_volume)
    return {
        "internal_density": float(inside.sum() / possible) if possible else math.nan,
        "internal_weight": internal_weight,
        "weighted_conductance": float(cut_weight / denominator) if denominator > 0 else math.nan,
    }


def null_iteration(data: ComponentData, args: argparse.Namespace, seed: int) -> dict[str, object]:
    null_matrix, preservation = milisav_null(
        adjacency(len(data.nodes), data.edges, data.weights), args, seed
    )
    null_edges = np.transpose(np.triu(null_matrix, k=1).nonzero()).astype(np.int64)
    null_weights = null_matrix[null_edges[:, 0], null_edges[:, 1]]
    labels = mcl_partition(
        adjacency(len(data.nodes), null_edges, null_weights),
        data.inflation,
        args.mcl_expansion,
        args.mcl_max_iterations,
        args.mcl_convergence_tol,
        args.mcl_prune_threshold,
        args.mcl_assignment_threshold,
    )
    result: dict[str, object] = {
        "modularity": weighted_modularity(len(data.nodes), null_edges, null_weights, labels),
        "n_clusters": int(len(np.unique(labels))),
        **preservation,
        "clusters": {},
    }
    for label in np.unique(data.observed_labels):
        members = data.observed_labels == label
        if members.sum() >= args.min_cluster_size:
            result["clusters"][str(label)] = cluster_metrics(
                len(data.nodes), null_edges, null_weights, members
            )
    return result


def empirical_p(observed: float, null: np.ndarray, tail: str) -> float:
    if tail == "greater":
        extreme = np.sum(null >= observed)
    elif tail == "less":
        extreme = np.sum(null <= observed)
    else:
        raise ValueError(tail)
    return float((extreme + 1) / (len(null) + 1))


def analyze_component(data: ComponentData, args: argparse.Namespace, seed: int):
    matrix = adjacency(len(data.nodes), data.edges, data.weights)
    rerun_labels = mcl_partition(
        matrix,
        data.inflation,
        args.mcl_expansion,
        args.mcl_max_iterations,
        args.mcl_convergence_tol,
        args.mcl_prune_threshold,
        args.mcl_assignment_threshold,
    )
    ari = float(adjusted_rand_score(data.original_mcl_labels, rerun_labels))
    if ari < 0.99:
        raise RuntimeError(
            f"{data.component}: Python MCL does not reproduce stored labels (ARI={ari:.4f})"
        )
    observed_q = weighted_modularity(
        len(data.nodes), data.edges, data.weights, data.original_mcl_labels
    )
    seeds = np.random.SeedSequence(seed).generate_state(args.nulls, dtype=np.uint64)
    null_results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(null_iteration)(data, args, int(item)) for item in seeds
    )
    null_table = pd.DataFrame(
        {
            "component": data.component,
            "iteration": np.arange(args.nulls),
            "modularity": [row["modularity"] for row in null_results],
            "n_clusters": [row["n_clusters"] for row in null_results],
            "strength_correlation": [row["strength_correlation"] for row in null_results],
            "strength_nrmse": [row["strength_nrmse"] for row in null_results],
            "annealing_energy": [row["annealing_energy"] for row in null_results],
        }
    )
    global_row = {
        "component": data.component,
        "n_nodes": len(data.nodes),
        "n_edges": len(data.edges),
        "mcl_inflation": data.inflation,
        "observed_n_clusters": int(len(np.unique(data.original_mcl_labels))),
        "post_mcl_reassignments": int(
            np.sum(data.observed_labels != data.original_mcl_labels)
        ),
        "observed_modularity": observed_q,
        "null_modularity_mean": float(null_table["modularity"].mean()),
        "null_modularity_sd": float(null_table["modularity"].std(ddof=1)),
        "modularity_z": float((observed_q - null_table["modularity"].mean()) / null_table["modularity"].std(ddof=1)),
        "p_empirical": empirical_p(observed_q, null_table["modularity"].to_numpy(), "greater"),
        "mcl_rerun_ari": ari,
        "median_strength_correlation": float(null_table["strength_correlation"].median()),
        "median_strength_nrmse": float(null_table["strength_nrmse"].median()),
    }

    cluster_rows = []
    for label in np.unique(data.observed_labels):
        members = data.observed_labels == label
        if members.sum() < args.min_cluster_size:
            continue
        observed = cluster_metrics(len(data.nodes), data.edges, data.weights, members)
        null_by_metric = {
            metric: np.asarray([row["clusters"][str(label)][metric] for row in null_results])
            for metric in observed
        }
        member_symbols = ";".join(np.asarray(data.protein_symbols)[members])
        row = {
            "component": data.component,
            "cluster": int(label),
            "cluster_size": int(members.sum()),
            "proteins": member_symbols,
        }
        for metric, value in observed.items():
            tail = "less" if metric == "weighted_conductance" else "greater"
            row[f"observed_{metric}"] = value
            row[f"null_{metric}_mean"] = float(np.nanmean(null_by_metric[metric]))
            row[f"p_{metric}"] = empirical_p(value, null_by_metric[metric], tail)
        cluster_rows.append(row)
    return global_row, pd.DataFrame(cluster_rows), null_table


def plot_global_nulls(global_table: pd.DataFrame, null_table: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True)
    for axis, component, color in zip(axes, COMPONENTS, NPG_COLORS, strict=True):
        null = null_table.loc[null_table["component"] == component, "modularity"]
        observed = global_table.loc[global_table["component"] == component].iloc[0]
        axis.hist(null, bins=35, color="#D4D4D4", edgecolor="white", linewidth=0.35)
        axis.axvline(observed["observed_modularity"], color=color, linewidth=1.3)
        axis.set_title(
            f"{component}\nQ={observed['observed_modularity']:.3f}; "
            f"P={observed['p_empirical']:.4g}"
        )
        axis.set_xlabel("Null weighted modularity")
        axis.set_ylabel("Random networks")
    fig.suptitle("PPI-MCL global modularity versus strength-preserving network nulls", fontsize=8)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output.with_suffix(f".{suffix}"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.nulls < 1 or args.jobs < 1:
        raise ValueError("--nulls and --jobs must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "figures").mkdir(exist_ok=True)
    seed_children = np.random.SeedSequence(args.seed).spawn(len(COMPONENTS))
    global_rows = []
    cluster_tables = []
    null_tables = []
    input_files = {}
    for component, seed_sequence in zip(COMPONENTS, seed_children, strict=True):
        data = load_component(args.result_root, component)
        global_row, cluster_table, null_table = analyze_component(
            data, args, int(seed_sequence.generate_state(1, dtype=np.uint64)[0])
        )
        global_rows.append(global_row)
        cluster_tables.append(cluster_table)
        null_tables.append(null_table)
        input_files[component] = {
            "edge_file": str(data.edge_path),
            "edge_md5": md5(data.edge_path),
            "cluster_file": str(data.cluster_path),
            "cluster_md5": md5(data.cluster_path),
        }

    global_table = pd.DataFrame(global_rows)
    global_table["p_fdr_bh_3_components"] = bh(global_table["p_empirical"])
    cluster_table = pd.concat(cluster_tables, ignore_index=True)
    for metric in ("internal_density", "internal_weight", "weighted_conductance"):
        cluster_table[f"p_{metric}_fdr_bh_all_clusters"] = bh(cluster_table[f"p_{metric}"])
    null_table = pd.concat(null_tables, ignore_index=True)

    global_table.to_csv(args.output_dir / "global_modularity_significance.csv", index=False)
    cluster_table.to_csv(args.output_dir / "cluster_structural_significance.csv", index=False)
    null_table.to_csv(args.output_dir / "null_network_summary.csv.gz", index=False, compression="gzip")
    plot_global_nulls(global_table, null_table, args.output_dir / "figures" / "global_modularity_nulls")

    qa = {
        "analysis": "Network statistical significance of weighted STRING-PPI MCL modules",
        "global_test": "Rerun MCL on each randomized network; compare weighted Newman-Girvan modularity",
        "null_model": (
            "Official Milisav et al. strength_preserving_rand_sa implementation: Maslov-Sneppen "
            "degree-preserving rewiring followed by simulated-annealing weight permutations to "
            "approximate the observed node-strength sequence"
        ),
        "null_implementation": {
            "repository": "https://github.com/netneurolab/milisav_strength_nulls",
            "commit": MILISAV_COMMIT,
            "function": "code/analysis/strength_preserving_rand_sa.py::strength_preserving_rand_sa",
            "license": "BSD-3-Clause",
        },
        "cluster_test": (
            "Observed size>=5 protein sets fixed; one-sided tests for higher internal density, "
            "higher internal weight, and lower weighted conductance"
        ),
        "partition_policy": (
            "Global tests use original_cluster when present so the observed partition is the "
            "direct MCL output. Cluster-level tests use the current cluster column because it "
            "defines the reported downstream modules."
        ),
        "selection_scope": (
            "P values are conditional on the preselected STRING cutoff and MCL inflation; "
            "parameter robustness is assessed separately"
        ),
        "multiple_testing": (
            "BH-FDR across 3 global component tests and, separately for each metric, across all "
            "reported size>=5 clusters"
        ),
        "parameters": {
            "n_nulls": args.nulls,
            "seed": args.seed,
            "jobs": args.jobs,
            "rewiring_iter": args.rewiring_iter,
            "anneal_stages": args.anneal_stages,
            "anneal_iterations": args.anneal_iterations,
            "anneal_temperature": args.anneal_temperature,
            "anneal_cooling_fraction": args.anneal_cooling_fraction,
            "min_cluster_size": args.min_cluster_size,
            "mcl_expansion": args.mcl_expansion,
            "mcl_max_iterations": args.mcl_max_iterations,
            "mcl_convergence_tol": args.mcl_convergence_tol,
            "mcl_prune_threshold": args.mcl_prune_threshold,
            "mcl_assignment_threshold": args.mcl_assignment_threshold,
        },
        "input_files": input_files,
    }
    (args.output_dir / "qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(f"Saved network significance outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
