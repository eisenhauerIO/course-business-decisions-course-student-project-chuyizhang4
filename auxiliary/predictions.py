"""Prepare Ames features and estimate price differences across homes."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def smd(x, d, w=None):
    w = np.ones(len(d)) if w is None else w
    a, b = x[d == 1], x[d == 0]
    scale = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    delta = np.average(a, axis=0, weights=w[d == 1]) - np.average(
        b, axis=0, weights=w[d == 0]
    )
    return pd.Series(delta, index=x.columns) / scale.replace(0, np.nan)


def housing_inputs(rows):
    features = rows.drop(columns=["Id", "SalePrice"], errors="ignore").copy()
    features["MSSubClass"] = features["MSSubClass"].astype(str)
    return features


def preprocessing(missing_level=False):
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    fill = (
        SimpleImputer(strategy="constant", fill_value="Missing")
        if missing_level
        else SimpleImputer(strategy="most_frequent")
    )
    categories = make_pipeline(fill, OneHotEncoder(handle_unknown="ignore"))
    return ColumnTransformer(
        [
            ("number", numeric, make_column_selector(dtype_include=np.number)),
            ("category", categories, make_column_selector(dtype_exclude=np.number)),
        ]
    )


def ols(y, d, x=None):
    z = np.column_stack([np.ones(len(y)), d] + ([] if x is None else [x]))
    inv = np.linalg.pinv(z)
    coef = inv @ y
    residual = y - z @ coef
    se = np.linalg.norm(inv[1] * residual) * np.sqrt(
        len(y) / (len(y) - np.linalg.matrix_rank(z))
    )
    return coef[1], se


def within_strata(df, keys, outcome="SalePrice"):
    cells = (
        df.groupby(keys + ["D"])[outcome].agg(["size", "mean"]).unstack("D").dropna()
    )
    gap = np.average(cells["mean"][1] - cells["mean"][0], weights=cells["size"][1])
    return gap, df.merge(cells.index.to_frame(index=False), on=keys, how="inner")


def raw_gap(df):
    return df.loc[df.D == 1, "SalePrice"].mean() - df.loc[df.D == 0, "SalePrice"].mean()


def neighbor(x, d, y, metric):
    z = StandardScaler().fit_transform(x)
    options = {}
    if metric == "mahalanobis":
        options["VI"] = np.linalg.pinv(np.cov(z, rowvar=False), hermitian=True)
    distance = cdist(z[d == 1], z[d == 0], metric=metric, **options)
    picked = distance.argmin(axis=1)
    w = np.ones(len(d))
    counts = np.bincount(picked, minlength=(d == 0).sum())
    w[d == 0] = counts
    return (y[d == 1] - y[d == 0][picked]).mean(), counts, smd(x, d, w).abs()


def logit(x, d):
    return LogisticRegression(C=1, max_iter=1500, tol=1e-7).fit(x, d)


def ipw(y, d, e):
    odds = e / (1 - e)
    ate = np.mean(d * y / e - (1 - d) * y / (1 - e))
    att = y[d == 1].mean() - np.average(y[d == 0], weights=odds[d == 0])
    return ate, att


def ess(w):
    return w.sum() ** 2 / (w @ w)


def bootstrap_ipw(z, d, y, seed, B=399):
    rng = np.random.default_rng(seed)
    out = []
    for b in range(B):
        idx = rng.integers(0, len(d), size=len(d))
        x = StandardScaler().fit_transform(z[idx])
        score = logit(x, d[idx]).predict_proba(x)[:, 1]
        out.append(ipw(y[idx], d[idx], score))
    return np.array(out)


def score_summary(score):
    return np.mean(score), np.std(score, ddof=1) / np.sqrt(len(score))


def augment(x, d, y):
    e, m0, m1 = np.zeros((3, len(y)))
    splits = StratifiedKFold(5, shuffle=True, random_state=481)
    for fit, check in splits.split(x, d):
        scale = StandardScaler().fit(x.iloc[fit])
        a, b = scale.transform(x.iloc[fit]), scale.transform(x.iloc[check])
        e[check] = logit(a, d[fit]).predict_proba(b)[:, 1]
        for group, pred in enumerate([m0, m1]):
            use = d[fit] == group
            model = Ridge(alpha=30).fit(a[use], y[fit][use])
            pred[check] = model.predict(b)
    p = e.clip(0.025, 0.975)
    score = m1 - m0 + d * (y - m1) / p - (1 - d) * (y - m0) / (1 - p)
    numer = (1 - d) * (m1 - y) + d * (1 - p) / p * (y - m1)
    atu = numer.sum() / (1 - d).sum()
    influence = (numer - (1 - d) * atu) / (1 - d).mean()
    return (
        score_summary(score),
        (atu, score_summary(influence)[1]),
        int((p != e).sum()),
        (m1 - m0).mean(),
    )


def partial(x, d, y, learner):
    py, pd_hat = np.zeros((2, len(y)))
    for fit, check in StratifiedKFold(5, shuffle=True, random_state=481).split(x, d):
        for target, dest in [(y, py), (d, pd_hat)]:
            model = make_pipeline(StandardScaler(), clone(learner))
            dest[check] = model.fit(x.iloc[fit], target[fit]).predict(x.iloc[check])
    v, r = d - pd_hat, y - py
    theta = v @ r / (v @ v)
    infl = v * (r - theta * v) / np.mean(v * v)
    return (
        theta,
        score_summary(infl)[1],
        np.sqrt(np.mean(r * r)),
        np.sqrt(np.mean(v * v)),
    )


def adjusted_difference(df, include_quality):
    covariates = ["D", "YearBuilt", "Neighborhood"]
    if include_quality:
        covariates.append("OverallQual")
    design = pd.get_dummies(
        df[covariates], columns=["Neighborhood"], drop_first=True, dtype=float
    )
    fit = LinearRegression().fit(design, df["SalePrice"])
    return fit.coef_[design.columns.get_loc("D")]
