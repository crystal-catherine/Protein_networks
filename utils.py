"""Shared helpers used by the manuscript analysis scripts."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sparsemodels.cynumstats import cy_lin_lstsqr_mat
from semopy import Model
from joblib import Parallel
from joblib import delayed
from scipy.stats import norm
import multiprocessing

multiprocessing.set_start_method("fork", force=True)


def bca_ci(boot_vals, jack_vals, theta_hat, ci=95):
    """
    Compute the BCa confidence interval for theta_hat.
    boot_vals: estimates from bootstrap samples (1D array-like)
    jack_vals: estimates from jackknife samples (1D array-like)
    theta_hat: estimate from the original sample (scalar)
    ci: confidence level, e.g., 95
    """
    boot_vals = np.asarray(boot_vals, dtype=float)
    jack_vals = np.asarray(jack_vals, dtype=float)
    boot_vals = boot_vals[np.isfinite(boot_vals)]
    jack_vals = jack_vals[np.isfinite(jack_vals)]
    theta_hat = float(theta_hat)

    if boot_vals.size == 0:
        raise ValueError("BCa CI requires at least one finite bootstrap estimate.")
    if jack_vals.size < 2:
        raise ValueError("BCa CI requires at least two finite jackknife estimates.")
    if not np.isfinite(theta_hat):
        raise ValueError("BCa CI requires a finite original-sample estimate.")

    alpha = (100 - ci) / 100.0
    alpha_low = alpha / 2.0
    alpha_high = 1.0 - alpha / 2.0

    # ---- 1. Compute z0 (bias correction) ----
    prop_less = np.mean(boot_vals < theta_hat)
    eps = 1.0 / (2.0 * len(boot_vals))
    prop_less = np.clip(prop_less, eps, 1 - eps)
    z0 = norm.ppf(prop_less)

    # ---- 2. Compute the acceleration parameter a ----
    jack_mean = jack_vals.mean()
    centered = jack_mean - jack_vals
    den = 6.0 * (np.sum(centered ** 2) ** 1.5)
    if den == 0:
        acceleration = 0.0
    else:
        acceleration = np.sum(centered ** 3) / den

    def adj_alpha(raw_alpha):
        z_alpha = norm.ppf(raw_alpha)
        numerator = z0 + z_alpha
        denominator = 1.0 - acceleration * numerator
        if denominator == 0:
            return raw_alpha
        return norm.cdf(z0 + numerator / denominator)

    alpha1 = np.clip(adj_alpha(alpha_low), 0.0, 1.0)
    alpha2 = np.clip(adj_alpha(alpha_high), 0.0, 1.0)

    lower = np.quantile(boot_vals, min(alpha1, alpha2))
    upper = np.quantile(boot_vals, max(alpha1, alpha2))
    return lower, upper


def dummy_code(variable, iscontinous = False, demean = True):
	"""
	Dummy codes a variable
	
	Parameters
	----------
	variable : array
		1D array variable of any type 
	Returns
	---------
	dummy_vars : array
		dummy coded array of shape [(# subjects), (unique variables - 1)]
	
	"""
	if iscontinous:
		dummy_vars = variable - np.mean(variable,0)
	else:
		unique_vars = np.unique(variable)
		dummy_vars = []
		for var in unique_vars:
			temp_var = np.zeros((len(variable)))
			temp_var[variable == var] = 1
			dummy_vars.append(temp_var)
		dummy_vars = np.array(dummy_vars)[1:] # remove the first column as reference variable
		dummy_vars = np.squeeze(dummy_vars).astype(int).T
		if demean:
			dummy_vars = dummy_vars - np.mean(dummy_vars,0)
	return(dummy_vars)


def add_dummy_columns(df, variable, name, iscontinous, covariate_cols, demean=True):
    covars = list(covariate_cols) if covariate_cols is not None else []
    coded = dummy_code(np.array(variable), iscontinous=iscontinous, demean=demean)
    if coded.ndim == 1:
        col_name = f"{name}_encoded"
        df[col_name] = coded
        covars.append(col_name)
    else:
        for i in range(coded.shape[1]):
            col_name = f"{name}_encoded_{i}"
            df[col_name] = coded[:, i]
            covars.append(col_name)
    return df, covars


def stack_ones(arr):
	"""
	Add a column of ones to an array
	
	Parameters
	----------
	arr : array

	Returns
	---------
	arr : array
		array with a column of ones
	
	"""
	return(np.column_stack([np.ones(len(arr)),arr]))


def regression_reduce_data(endog, exog):
	X_ = stack_ones(exog)
	a = cy_lin_lstsqr_mat(X_, endog)
	return(endog - np.dot(X_,a))


def bootstrap_ci(vals, ci=95):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    lower = np.percentile(vals, (100 - ci) / 2)
    upper = np.percentile(vals, 100 - (100 - ci) / 2)
    return lower, upper


def _fit_mediation_params(sample, model_desc, missing_flag=False, min_std=1e-8):
    for col in ["X", "M", "Y"]:
        if sample[col].notna().sum() == 0:
            return None
        if sample[col].std(skipna=True) < min_std:
            return None

    model = Model(model_desc)
    if missing_flag:
        model.fit(sample, obj="FIML")
    else:
        model.fit(sample)

    if hasattr(model, 'optimizer_result') and not model.optimizer_result.success:
        return None

    est = model.inspect(std_est=True)
    a = est.loc[(est["lval"] == "M") & (est["rval"] == "X") & (est["op"] == "~"), "Estimate"].iloc[0]
    b = est.loc[(est["lval"] == "Y") & (est["rval"] == "M") & (est["op"] == "~"), "Estimate"].iloc[0]
    cprime = est.loc[(est["lval"] == "Y") & (est["rval"] == "X") & (est["op"] == "~"), "Estimate"].iloc[0]

    return a, b, cprime


def fit_bootstrap_index(seed, data, model_desc, missing_flag=False, verbose=False, min_std=1e-8):
    try:
        rng = np.random.default_rng(seed)
        sample = data.sample(n=len(data), replace=True, random_state=int(rng.integers(1e9)))
        return _fit_mediation_params(sample, model_desc, missing_flag=missing_flag, min_std=min_std)
    except Exception as exc:
        if verbose:
            print(f"[WARNING] Bootstrap {seed} failed in PID {os.getpid()}: {exc}")
        return None


def fit_jackknife_index(drop_index, data, model_desc, missing_flag=False, verbose=False, min_std=1e-8):
    try:
        sample = data.drop(index=drop_index)
        return _fit_mediation_params(sample, model_desc, missing_flag=missing_flag, min_std=min_std)
    except Exception as exc:
        if verbose:
            print(f"[WARNING] Jackknife drop {drop_index} failed in PID {os.getpid()}: {exc}")
        return None


def jackknife_mediation_parallel(data, model_desc, n_jobs=-1, missing_flag=False, verbose=False):
    """
    Run a leave-one-out jackknife in parallel to estimate the mediation BCa acceleration.
    """
    indices = list(data.index)
    if n_jobs == -1:
        n_jobs_ = multiprocessing.cpu_count()
    else:
        n_jobs_ = n_jobs

    results = Parallel(n_jobs=n_jobs_, backend="loky")(
        delayed(fit_jackknife_index)(
            idx,
            data,
            model_desc,
            missing_flag,
            verbose,
            1e-8
        )
        for idx in indices
    )

    failed = sum(res is None for res in results)
    if failed:
        raise RuntimeError(f"{failed}/{len(indices)} jackknife fits failed; cannot compute BCa intervals.")

    return results


def bootstrap_mediation_parallel(
    data,
    model_desc,
    n_boot=1000,
    n_jobs=-1,
    missing_flag=False,
    verbose=False,
    max_attempts=10_000,
    min_success_fraction=1.0,
):
    """
    Run the bootstrap in parallel, skipping singular resamples.

    Stop once ``n_boot`` successful fits are collected. If fewer than ``n_boot``
    have succeeded when ``max_attempts`` is reached, return all successful fits and
    their attempt metadata if the count is at least ``ceil(n_boot * min_success_fraction)``; otherwise raise an error.
    """
    boot_samples = []
    attempts = 0

    if n_jobs == -1:
        n_jobs_ = multiprocessing.cpu_count()
    else:
        n_jobs_ = n_jobs

    while len(boot_samples) < n_boot and attempts < max_attempts:
        # Generate new seeds
        remain = n_boot - len(boot_samples)
        batch_size = min(remain * 2, max(n_jobs_ * 8, 100))
        batch_size = min(batch_size, max_attempts - attempts)
        
        seeds = np.random.SeedSequence().spawn(batch_size)

        results = Parallel(n_jobs=n_jobs_, backend="loky")(
            delayed(fit_bootstrap_index)(
                int(s.generate_state(1)[0]),
                data,
                model_desc,
                missing_flag,
                verbose,
                1e-8
            )
            for s in seeds
        )

        # Keep only successful fits
        results = [res for res in results if res is not None]
        boot_samples.extend(results)
        attempts += batch_size

        if verbose:
            print(f"Collected {len(boot_samples)}/{n_boot} successful bootstraps after {attempts} attempts.")

    min_successes = int(np.ceil(n_boot * min_success_fraction))
    if len(boot_samples) < min_successes:
        raise RuntimeError(
            f"Only collected {len(boot_samples)} successful bootstraps after {attempts} attempts. "
            f"Required at least {min_successes}/{n_boot} successful bootstraps. "
            "Run bootstrap_mediation_parallel(..., verbose=True) to inspect fit failures."
        )

    successful = boot_samples[:n_boot]
    details = {
        "bootstrap_successes": len(successful),
        "bootstrap_attempts": attempts,
        "bootstrap_target": n_boot,
        "bootstrap_success_fraction": len(successful) / n_boot,
    }
    return successful, details


def single_mediator(
    data,
    x,
    m,
    y,
    m_covariates=None,
    y_covariates=None,
    n_boot=1000,
    ci=95,
    n_jobs=-1,
    missing_flag=False,
    use_bca=False,
    bootstrap_min_success_fraction=1.0,
):
    """
    single-mediation analysis and return the complete statistical results including confidence intervals.

    use_bca: If True, use a bias-corrected and accelerated bootstrap CI; otherwise use a percentile bootstrap CI.
    """
    # Combine all required variables
    all_vars = [x, m, y]
    
    # Add covariates dynamically
    if m_covariates:
        all_vars.extend(m_covariates)
    if y_covariates:
        all_vars.extend(y_covariates)
    
    # Use dict.fromkeys to preserve order, unlike a set
    all_vars = list(dict.fromkeys(all_vars))
    df = data[all_vars].copy().rename(columns={x: "X", m: "M", y: "Y"})

    if m_covariates is None and y_covariates is None:
        model_desc = """
            M ~ X
            Y ~ M + X
        """
    else:
        # Build model specifications dynamically
        m_cov_str = " + ".join(m_covariates) if m_covariates else ""
        y_cov_str = " + ".join(y_covariates) if y_covariates else ""

        if m_cov_str and y_cov_str:
            model_desc = f"""
            M ~ X + {m_cov_str}   
            Y ~ M + X + {y_cov_str}  
        """
        elif m_cov_str and not y_cov_str:
            model_desc = f"""
            M ~ X + {m_cov_str}   
            Y ~ M + X  
        """
        elif y_cov_str and not m_cov_str:
            model_desc = f"""
            M ~ X   
            Y ~ M + X + {y_cov_str}  
        """
    
    model = Model(model_desc)
    if missing_flag:
        print(model.fit(df, obj="FIML"))
    else:
        print(model.fit(df))

    results = model.inspect(std_est=True) # whether to standardize for one std

    # Extract a / b / c' from the main model
    a_row = results[(results["lval"] == "M") & (results["rval"] == "X") & (results["op"] == "~")].iloc[0]
    b_row = results[(results["lval"] == "Y") & (results["rval"] == "M") & (results["op"] == "~")].iloc[0]
    c_row = results[(results["lval"] == "Y") & (results["rval"] == "X") & (results["op"] == "~")].iloc[0]

    # Bootstrap: collect only a, b, and c'
    boot_params, bootstrap_details = bootstrap_mediation_parallel(
        df, model_desc, n_boot=n_boot, n_jobs=n_jobs,
        missing_flag=missing_flag, verbose=False,
        min_success_fraction=bootstrap_min_success_fraction,
    )

    a_boot = np.array([v[0] for v in boot_params], dtype=float)
    b_boot = np.array([v[1] for v in boot_params], dtype=float)
    c_boot = np.array([v[2] for v in boot_params], dtype=float)
    ab_boot = a_boot * b_boot

    if use_bca:
        jack_params = jackknife_mediation_parallel(
            df, model_desc, n_jobs=n_jobs,
            missing_flag=missing_flag, verbose=False
        )
        a_jack = np.array([v[0] for v in jack_params], dtype=float)
        b_jack = np.array([v[1] for v in jack_params], dtype=float)
        c_jack = np.array([v[2] for v in jack_params], dtype=float)
        ab_jack = a_jack * b_jack

        a_ll, a_ul = bca_ci(a_boot, a_jack, a_row["Estimate"], ci=ci)
        b_ll, b_ul = bca_ci(b_boot, b_jack, b_row["Estimate"], ci=ci)
        c_ll, c_ul = bca_ci(c_boot, c_jack, c_row["Estimate"], ci=ci)
        ab_ll, ab_ul = bca_ci(ab_boot, ab_jack, a_row["Estimate"] * b_row["Estimate"], ci=ci)
    else:
        a_ll, a_ul = bootstrap_ci(a_boot, ci=ci)
        b_ll, b_ul = bootstrap_ci(b_boot, ci=ci)
        c_ll, c_ul = bootstrap_ci(c_boot, ci=ci)
        ab_ll, ab_ul = bootstrap_ci(ab_boot, ci=ci)

    indirect_p = 2 * min(np.mean(ab_boot >= 0), np.mean(ab_boot <= 0))

    direct_df = pd.DataFrame([{
        "X": x, "M": m, "Y": y,
        "Effect": c_row["Estimate"],
        "SE": c_row["Std. Err"],
        "t": c_row["z-value"],
        "p": c_row["p-value"],
        "LLCI": c_ll,
        "ULCI": c_ul
    }])

    x_m_df = pd.DataFrame([{
        "X": x, "M": m, "Y": y,
        "Effect": a_row["Estimate"],
        "SE": a_row["Std. Err"],
        "t": a_row["z-value"],
        "p": a_row["p-value"],
        "LLCI": a_ll,
        "ULCI": a_ul
    }])

    m_y_df = pd.DataFrame([{
        "X": x, "M": m, "Y": y,
        "Effect": b_row["Estimate"],
        "SE": b_row["Std. Err"],
        "t": b_row["z-value"],
        "p": b_row["p-value"],
        "LLCI": b_ll,
        "ULCI": b_ul
    }])

    indirect_df = pd.DataFrame([{
        "X": x, "M": m, "Y": y,
        "Effect": a_row["Estimate"] * b_row["Estimate"],
        "SE": np.std(ab_boot, ddof=1),
        "p": indirect_p,
        "LLCI": ab_ll,
        "ULCI": ab_ul
    }])

    for report in (direct_df, x_m_df, m_y_df, indirect_df):
        for key, value in bootstrap_details.items():
            report[key] = value

    return model, results, direct_df, x_m_df, m_y_df, indirect_df


def _plot_continuous_percentage(series, bins_edges, title, xlabel, outpath, y_max=100):
    """
    Percentage histogram for a continuous variable:
    - bins_edges: precomputed bin edges (array)
    - The y-axis displays percentages (0–100)
    """
    vals = series.dropna().values
    if len(vals) == 0:
        print(f"[Warning] No valid values for {xlabel}, skip plotting.")
        return

    counts, bin_edges = np.histogram(vals, bins=bins_edges)
    total = counts.sum()
    if total == 0:
        print(f"[Warning] All values filtered for {xlabel}, skip plotting.")
        return

    percents = counts / total * 100.0
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    widths = np.diff(bin_edges)

    plt.figure(figsize=(6, 4))
    plt.bar(centers, percents, width=widths, color='skyblue', edgecolor='black', align='center')
    plt.xlabel(xlabel)
    plt.ylabel('Percentage (%)')
    # Set the visible y-axis range
    plt.ylim(0, y_max)
    plt.title(title)

    plt.savefig(outpath, bbox_inches='tight')
    plt.close()


def _plot_discrete_percentage(series, title, xlabel, outpath,
                              xlabels=None):
    """
    Percentage bar chart for a discrete variable:
    - Use np.unique to find all observed values, before or after normalization (e.g., [0,1,2] or [0,0.5,1])
    - Use observed values as x-positions; optional xlabels can display category indices (e.g., 0,1,2,...)
    """
    vals = series.dropna().values
    if len(vals) == 0:
        print(f"[Warning] No valid values for {xlabel}, skip plotting.")
        return

    # Sorted unique values
    uniq_vals = np.sort(np.unique(vals))
    # Count occurrences of each unique value
    counts = np.array([(vals == v).sum() for v in uniq_vals])
    total = counts.sum()
    if total == 0:
        print(f"[Warning] All values filtered for {xlabel}, skip plotting.")
        return

    percents = counts / total * 100.0

    # If xlabels is not supplied, use the observed values as strings
    if xlabels is None:
        xlabels = [str(v) for v in uniq_vals]

    plt.figure(figsize=(6, 4))
    widths = np.diff(uniq_vals).min() * 1.0
    plt.bar(uniq_vals, percents, width=widths,
            color='skyblue', edgecolor='black', align='center')
    plt.xlabel(xlabel)
    plt.ylabel('Percentage (%)')
    # plt.title(title)
    plt.xticks(uniq_vals, xlabels)

    plt.savefig(outpath, bbox_inches='tight')
    plt.close()


def plot_covariates_behaviors(pdcovariates, pdbehav, outdir):
    os.makedirs(outdir, exist_ok=True)

    # ====== Basic covariate information (still print the original summary statistics) ======
    print("Age range:", pdcovariates['Age'].min(), "-", pdcovariates['Age'].max())
    print("Age statistics:", pdcovariates['Age'].mean(), "+/-", pdcovariates['Age'].std())
    print("Sex(M/F):", len(pdcovariates[pdcovariates['Sex'] == 1]),
          "/", len(pdcovariates[pdcovariates['Sex'] == 0]))

    # ====== Age: percentage distribution for a continuous variable ======
    age_vals = pdcovariates['Age'].dropna().values
    if len(age_vals) > 0:
        age_bins = 30   # Adjustable
        age_min = age_vals.min()
        age_max = age_vals.max()
        age_bins_edges = np.linspace(age_min, age_max, age_bins + 1)

        _plot_continuous_percentage(
            series=pdcovariates['Age'],
            bins_edges=age_bins_edges,
            title='Age Distribution',
            xlabel='Age',
            outpath=os.path.join(outdir, 'Age_distribution.png'),
            y_max=9
        )

    # ====== Sex: percentage distribution for a binary variable ======
    # This assumes 0/1 correspond to Female/Male; swap the labels here if the coding is reversed
    _plot_discrete_percentage(
        series=pdcovariates['Sex'],
        title='Sex Distribution',
        xlabel='Sex',
        outpath=os.path.join(outdir, 'Sex_distribution.png'),
        xlabels=['Female', 'Male']  # Display labels are independent of normalization
    )

    # ====== Behavioral variables: percentage distribution for each column ======
    for col in pdbehav.columns:
        if col == 'eid':
            continue

        col_name_safe = (col.replace(' ', '_')
                            .replace('/', '_')
                            .replace('(', '')
                            .replace(')', ''))

        series = pdbehav[col]
        vals = series.dropna().values
        if len(vals) == 0:
            print(f"[Info] Column {col} has no valid data, skip.")
            continue

        # Choose the label format from the column name, but use np.unique to determine the actual positions
        uniq_vals = np.sort(np.unique(vals))
        n_levels = len(uniq_vals)

        # By default, label levels 0,1,...,n-1, whether or not the values are normalized
        default_level_labels = list(range(n_levels))

        if col in ['Depressed mood', 'Unenthusiasm', 'Tenseness', 'Tiredness']:
            # These variables have four ordinal levels: 0, 1, 2, and 3
            xlabels = default_level_labels

        elif col == 'Alcohol status' or col == 'Smoke':
            # This variable has three ordinal levels: 0, 1, and 2
            xlabels = default_level_labels

        elif col == 'Grief and stress':
            # Label the levels 0–6 whether values are [0,1,2,3,4,5,6] or normalized to [0,1/6,...,1]
            # Adapt to the observed unique values when there are not exactly seven levels
            xlabels = default_level_labels

        else:
            # Treat other variables as discrete categories by default (usually 0/1)
            xlabels = default_level_labels

        _plot_discrete_percentage(
            series=series,
            title=f'Behavior Variable: {col} Distribution',
            xlabel=col,
            outpath=os.path.join(outdir, f'Beha_{col_name_safe}_distribution.png'),
            xlabels=xlabels
        )
