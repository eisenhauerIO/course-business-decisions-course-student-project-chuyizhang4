"""Summarize sales, prediction errors and estimated price gaps."""

import numpy as np
import pandas as pd


def overview(df):
    a, b = (df.loc[df.D == d] for d in [1, 0])
    return [
        len(a),
        len(b),
        a.YearBuilt.median(),
        b.YearBuilt.median(),
        a.SalePrice.mean(),
        b.SalePrice.mean(),
        a.SalePrice.mean() - b.SalePrice.mean(),
    ]


def group_errors(evaluation, key):
    groups = pd.qcut(evaluation[key], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    return evaluation.groupby(groups, observed=True).agg(
        Homes=("Actual", "size"),
        Mean_actual=("Actual", "mean"),
        Bias_USD=("Error", "mean"),
        MAE_USD=("Absolute error", "mean"),
        MAPE_pct=("APE (%)", "mean"),
        Log_RMSE=("Log error", lambda errors: np.sqrt(np.mean(errors**2))),
    )


def report(results, k):
    return (
        results[results.Feature == k]
        .drop(columns="Feature")
        .set_index("Method")
        .round({"Log gap": 4, "SE": 4, "Low": 4, "High": 4, "USD at reference": 0})
        .astype(object)
        .fillna("–")
    )


def compare_shares(train, test, column):
    shares = pd.DataFrame(
        {
            name: data[column].value_counts(normalize=True) * 100
            for name, data in [("Train (%)", train), ("Test (%)", test)]
        }
    ).fillna(0)
    shares["Test minus train (pp)"] = shares["Test (%)"] - shares["Train (%)"]
    return shares.sort_index()


def error_by_group(evaluation, group):
    return (
        evaluation.groupby(group, observed=True)
        .agg(
            **{
                "Homes": ("Error", "size"),
                "Mean signed error (USD)": ("Error", "mean"),
                "Mean absolute error (USD)": ("Absolute error", "mean"),
                "Mean absolute error (%)": ("APE (%)", "mean"),
                "Log-RMSE": ("Log error", lambda e: np.sqrt(np.mean(e**2))),
            }
        )
        .round(
            {
                "Mean signed error (USD)": 0,
                "Mean absolute error (USD)": 0,
                "Mean absolute error (%)": 1,
                "Log-RMSE": 4,
            }
        )
    )
