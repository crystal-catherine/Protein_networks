"""Shared weighted nulls for MCL modularity and size-conditioned module tests."""
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from scipy.special import log_ndtr, logsumexp
from sklearn.metrics import adjusted_rand_score
from statsmodels.stats.multitest import multipletests

import network_mcl_significance as m

BATCH = 50
METRICS = ("module_modularity", "internal_density", "internal_weight", "weighted_conductance")


def refine(matrix, labels):
    """One synchronous pass on non-singleton modules. Leave exact ties unchanged."""
    result = labels.copy()
    sizes = np.bincount(labels)
    for i, label in enumerate(labels):
        if sizes[label] < 2:
            continue
        neighbors = np.flatnonzero(matrix[i] > 0)
        if not len(neighbors) or label in labels[neighbors]:
            continue
        strength = np.bincount(labels[neighbors], weights=matrix[i, neighbors], minlength=len(sizes))
        scores = strength / np.maximum(sizes, 1)
        best = np.flatnonzero(scores == scores.max())
        if len(best) == 1:
            result[i] = best[0]
    return result


def partition(matrix, data, args):
    return m.mcl_partition(matrix, data.inflation, args.mcl_expansion,
                           args.mcl_max_iterations, args.mcl_convergence_tol,
                           args.mcl_prune_threshold, args.mcl_assignment_threshold)


def modules(matrix, labels, edges, weights, min_size):
    strength = matrix.sum(axis=1)
    total = float(weights.sum())
    rows = []
    for label in np.unique(labels):
        members = labels == label
        size = int(members.sum())
        if size < min_size:
            continue
        stats = m.cluster_metrics(len(labels), edges, weights, members)
        share = float(strength[members].sum()) / (2 * total)
        score = stats["internal_weight"] / total - share**2
        rows.append(dict(cluster=int(label), size=size, module_modularity=score, **stats))
    return rows


def draw(matrix, data, args, seed):
    randomized, preservation = m.milisav_null(matrix, args, seed)
    if not np.array_equal((matrix > 0).sum(axis=1), (randomized > 0).sum(axis=1)):
        raise ValueError("Randomization changed node degree")
    i, j = np.triu_indices_from(matrix, 1)
    values = randomized[i, j]
    present = values > 0
    weights = values[present]
    if not np.array_equal(np.sort(weights), np.sort(data.weights)):
        raise ValueError("Randomization changed the edge-weight multiset")
    edges = np.column_stack((i[present], j[present]))
    labels = partition(randomized, data, args)
    if data.component == "Comp-1":
        labels = refine(randomized, labels)
    return dict(seed=seed, topology=hashlib.sha256(np.packbits(present).tobytes()).hexdigest(),
                modularity=m.weighted_modularity(len(labels), edges, weights, labels),
                n_clusters=len(np.unique(labels)), **preservation,
                modules=modules(randomized, labels, edges, weights, args.min_cluster_size))


def conditional_tail(quality, sizes, observed, size):
    """Kojaku–Masuda bivariate normal KDE, integrated at observed size."""
    valid = np.isfinite(quality) & np.isfinite(sizes)
    q, s = quality[valid], sizes[valid]
    if len(q) < 3:
        return dict(p=np.nan, log_p=np.nan, effective_modules=0, within_size_range=False)
    h = len(q)**(-1 / 6)
    sq, ss = np.std(q, ddof=1), np.std(s, ddof=1)
    if sq == 0 or ss == 0:
        return dict(p=np.nan, log_p=np.nan, effective_modules=0, within_size_range=False)
    rho = np.corrcoef(q, s)[0, 1]
    variance = 1 - rho**2
    if variance <= 1e-12:
        return dict(p=np.nan, log_p=np.nan, effective_modules=0, within_size_range=False)
    z = (size - s) / (ss * h)
    lw = -0.5 * z**2
    lw -= logsumexp(lw)
    tail = log_ndtr((q + rho * sq * h * z - observed) / (sq * h * np.sqrt(variance)))
    log_p = min(0.0, float(logsumexp(lw + tail)))
    return dict(p=float(np.exp(log_p)), log_p=log_p,
                effective_modules=float(np.exp(-logsumexp(2 * lw))),
                within_size_range=bool(s.min() <= size <= s.max()))


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with (gzip.open(tmp, "wt") if path.suffix == ".gz" else tmp.open("w")) as f:
        json.dump(value, f)
    tmp.replace(path)


def save_csv(frame, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False, compression="gzip" if path.suffix == ".gz" else None)
    tmp.replace(path)


def analyze(data, args, seeds, sub):
    matrix = m.adjacency(len(data.nodes), data.edges, data.weights)
    labels = partition(matrix, data, args)
    ari = adjusted_rand_score(data.original_mcl_labels, labels)
    if ari < 0.99:
        raise ValueError(f"Observed MCL labels did not reproduce: ARI={ari}")
    original_ids, refit_ids = np.unique(data.original_mcl_labels), np.unique(labels)
    overlap = np.array([[np.count_nonzero((labels == a) & (data.original_mcl_labels == b))
                         for b in original_ids] for a in refit_ids])
    rr, cc = linear_sum_assignment(overlap, maximize=True)
    names = {int(refit_ids[r]): int(original_ids[c]) for r, c in zip(rr, cc) if overlap[r, c]}
    if data.component == "Comp-1":
        labels = refine(matrix, labels)
        if [names[x] for x in labels] != data.observed_labels.tolist():
            raise ValueError("Refinement differs from figure membership")
    observed = modules(matrix, labels, data.edges, data.weights, args.min_cluster_size)
    if any(row["cluster"] not in names for row in observed):
        raise ValueError("Cannot align a reported refit cluster to its stored ID")
    observed_q = m.weighted_modularity(len(labels), data.edges, data.weights, labels)
    records = []
    with Parallel(n_jobs=args.jobs) as parallel:
        for start in range(0, len(seeds), BATCH):
            expected = seeds[start:start + BATCH]
            check = sub / f"checkpoint_{start:04d}.json.gz"
            if check.exists():
                with gzip.open(check, "rt") as f:
                    batch = json.load(f)
                if [drawn["seed"] for drawn in batch] != expected:
                    raise ValueError(f"Checkpoint seed mismatch: {check}")
            else:
                batch = parallel(delayed(draw)(matrix, data, args, seed) for seed in expected)
                save_json(check, batch)
            records.extend(batch)
            print(f"{data.component}: {len(records)}/{len(seeds)} checkpointed", flush=True)

    graphs = pd.DataFrame([{k: v for k, v in r.items() if k != "modules"}
                           for r in records]).assign(iteration=np.arange(len(records)))
    null_modules = pd.DataFrame([dict(iteration=i, **row)
                                 for i, r in enumerate(records) for row in r["modules"]])
    if null_modules.empty:
        raise ValueError(f"No eligible null modules for {data.component}")
    global_row = dict(component=data.component, n_nulls=len(records), observed_modularity=observed_q,
                      null_modularity_mean=graphs.modularity.mean(), null_modularity_sd=graphs.modularity.std(),
                      n_extreme=int((graphs.modularity >= observed_q).sum()),
                      p_empirical=m.empirical_p(observed_q, graphs.modularity.to_numpy(), "greater"),
                      mcl_rerun_ari=ari, n_unique_topologies=graphs.topology.nunique())
    tests = []
    for row in observed:
        for metric in METRICS:
            sign = -1 if metric == "weighted_conductance" else 1
            result = conditional_tail(sign * null_modules[metric].to_numpy(),
                                      null_modules["size"].to_numpy(), sign * row[metric], row["size"])
            tests.append(dict(component=data.component, cluster=names[row["cluster"]],
                              size=row["size"], metric=metric, observed=row[metric],
                              n_null_modules=len(null_modules),
                              n_exact_size_graphs=null_modules.loc[null_modules["size"] == row["size"], "iteration"].nunique(),
                              **result))
    tests = pd.DataFrame(tests)
    key = pd.read_csv(args.result_root / "umap/cluster_names.csv")
    display = key.loc[key.component == data.component].set_index("id").cluster
    tests["cluster"] = tests.cluster.map(display)
    if tests.cluster.isna().any():
        raise ValueError("Missing module abbreviation")
    tests["p_sidak"] = np.nan
    for _, group in tests.groupby("metric"):
        valid = group.p.notna()
        # Keep unestimable modules in the declared multiplicity family.
        with np.errstate(divide="ignore"):
            adjusted = -np.expm1(len(group) * np.log1p(-group.loc[valid, "p"]))
        tests.loc[adjusted.index, "p_sidak"] = adjusted

    save_csv(pd.DataFrame([global_row]), sub / "global_modularity.csv")
    save_csv(tests, sub / "module_qs_test.csv")
    save_csv(graphs, sub / "null_network_summary.csv.gz")
    save_csv(null_modules, sub / "null_mcl_modules.csv.gz")
    save_json(sub / "DONE.json", {"seed_count": len(records), "component": data.component})
    return global_row, tests


def main():
    args = m.parse_args(integrated=True)
    if args.nulls < 4:
        raise ValueError("At least four null graphs are required")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, out)


def run(args, out):
    datasets = [m.load_component(args.result_root, name) for name in m.COMPONENTS]
    streams = np.random.SeedSequence(args.seed).spawn(len(datasets))
    seeds = [[int(s) for s in np.random.default_rng(stream).integers(
        0, 2**32 - 1, size=args.nulls, dtype=np.uint32)] for stream in streams]
    if len({s for stream in seeds for s in stream}) != len(datasets) * args.nulls:
        raise ValueError("Duplicate effective uint32 seeds; choose a different master seed")
    model = Path(m.__file__)
    vendor = model.parent / "third_party/milisav_strength_nulls/strength_preserving_rand_sa.py"
    config = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                           if k not in ("jobs", "output_dir")},
              "code_md5": [m.md5(path) for path in (Path(__file__), model, vendor)],
              "inputs": {d.component: [m.md5(d.edge_path), m.md5(d.cluster_path), d.inflation] for d in datasets},
              "null_implementation": m.MILISAV_COMMIT, "batch_size": BATCH, "seeds": seeds}
    config["Comp-1_refinement"] = "Observed and null: synchronous non-singleton isolates to maximum weight per target node; unchanged on ties"
    manifest = out / "qa.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError("Checkpoint configuration differs from current inputs, code or seed")
    else:
        save_json(manifest, config)

    global_rows, module_tables = [], []
    for data, seed_list in zip(datasets, seeds, strict=True):
        sub = out / data.component
        sub.mkdir(exist_ok=True)
        if (sub / "DONE.json").exists():
            print(f"{data.component}: using completed checkpoint", flush=True)
            global_row = pd.read_csv(sub / "global_modularity.csv").iloc[0].to_dict()
            tests = pd.read_csv(sub / "module_qs_test.csv")
        else:
            global_row, tests = analyze(data, args, seed_list, sub)
        global_rows.append(global_row)
        module_tables.append(tests)

    global_table = pd.DataFrame(global_rows)
    global_table["p_fdr_bh"] = multipletests(global_table.p_empirical, method="fdr_bh")[1]
    save_csv(global_table, out / "global_modularity_all.csv")
    save_csv(pd.concat(module_tables), out / "module_qs_test_all.csv")
    save_json(out / "DONE.json", {"n_nulls_per_component": args.nulls,
                                 "components": list(m.COMPONENTS)})
    if os.getenv("MCL_PUBLISH_RESULTS") == "1":
        publish(out, args.nulls)
    print("Integrated analysis complete", flush=True)


def publish(out, n_nulls):
    if out.name != "preliminary_1000_next" or n_nulls != 1000:
        raise ValueError("Unexpected staging directory or draw count for publication")
    target = out.with_name("preliminary_1000")
    backup = out.with_name("preliminary_1000_previous")
    if backup.exists():
        raise FileExistsError(backup)
    target.rename(backup)
    try:
        out.rename(target)
    except OSError:
        backup.rename(target)
        raise


if __name__ == "__main__":
    main()
