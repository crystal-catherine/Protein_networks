"""Train-only preprocessing and scoped sparsemodels projection adapter."""
import numpy as np
import pandas as pd
import sparsemodels.functions as library


class PreprocessedSGCCA(library.sgcca_rwrapper):
    def scaleviews(self, views, **kwargs):
        if kwargs.get("scale_single_view", False):
            return np.asarray(views)
        return [np.asarray(view) for view in views]


def preprocess(train_env, test_env, train_beh, test_beh, train_cov, test_cov):
    levels = sorted(train_cov.Sex.unique())
    if not set(test_cov.Sex.unique()).issubset(levels):
        raise ValueError("Unseen validation Sex category")
    def design(cov):
        sex = pd.Categorical(cov.Sex, categories=levels)
        return np.column_stack([np.ones(len(cov)), cov.Age,
                                pd.get_dummies(sex, drop_first=True, dtype=float)])
    a, b = design(train_cov), design(test_cov)
    trains, tests, parameters = [], [], {"sex_levels": np.array(levels)}
    for name, train, test in [("behavior", train_beh, test_beh), ("environment", train_env, test_env)]:
        median = np.nanmedian(train, axis=0)
        if not np.isfinite(median).all():
            raise ValueError(f"All-missing training column in {name}")
        train = np.where(np.isfinite(train), train, median)
        test = np.where(np.isfinite(test), test, median)
        mean = train.mean(0) if name == "environment" else np.zeros(train.shape[1])
        sd = train.std(0) if name == "environment" else np.ones(train.shape[1])
        if (sd <= 0).any():
            raise ValueError(f"Constant training column in {name}")
        train, test = (train-mean)/sd, (test-mean)/sd
        beta = np.linalg.lstsq(a, train, rcond=None)[0]
        train, test = train-a@beta, test-b@beta
        residual_mean, residual_sd = train.mean(0), train.std(0)
        if (residual_sd <= 1e-12).any():
            raise ValueError(f"Constant residual column in {name}")
        trains.append((train-residual_mean)/residual_sd)
        tests.append((test-residual_mean)/residual_sd)
        for key, value in dict(median=median, mean=mean, sd=sd, beta=beta,
                               residual_mean=residual_mean, residual_sd=residual_sd).items():
            parameters[f"{name}_{key}"] = value
    return trains, tests, parameters
