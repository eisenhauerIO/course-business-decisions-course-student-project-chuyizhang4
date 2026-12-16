"""Figures for the Ames home improvement study."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

blue, teal, orange, grey = "#285078", "#078478", "#C4572E", "#66768B"


def plot_causal_graph():
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    nodes = {
        "X": (0.18, 0.83, "X   Site and vintage"),
        "U": (0.82, 0.83, "U   Prior care and wealth"),
        "D": (0.18, 0.17, "D   Deck present"),
        "Y": (0.82, 0.17, "Y   Log sale price"),
        "M": (0.50, 0.17, "M   Outdoor use"),
    }
    for key, (x, y, label) in nodes.items():
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            weight="bold",
            color="white",
            fontsize=10,
            bbox=dict(
                boxstyle="round,pad=0.7",
                facecolor=orange if key == "U" else blue if key != "M" else teal,
                edgecolor="none",
            ),
        )
    for a, b in [
        ("X", "D"),
        ("X", "Y"),
        ("U", "D"),
        ("U", "Y"),
        ("D", "M"),
        ("M", "Y"),
        ("D", "Y"),
    ]:
        x, y, _ = nodes[a]
        v, w, _ = nodes[b]
        if (y == w and b != "Y") or a == "M":
            start, end = (x + 0.09, y), (v - 0.112 if b == "M" else v - 0.095, w)
            if a == "M":
                start = (x + 0.112, y)
        else:
            start, end = (x + (v - x) * 0.13, y - 0.09), (v - (v - x) * 0.13, w + 0.10)
        if (a, b) == ("D", "Y"):
            start, end = (x + 0.04, y + 0.09), (v - 0.04, w + 0.09)
        ax.annotate(
            "",
            end,
            start,
            arrowprops=dict(
                arrowstyle="-|>",
                mutation_scale=14,
                lw=1.5,
                color=orange if a == "U" else grey,
                connectionstyle="arc3,rad=-0.12" if (a, b) == ("D", "Y") else "arc3",
            ),
        )
    ax.axis("off")
    fig.tight_layout()
    plt.show()


def plot_price_distributions(train, samples):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, y, label in zip(
        axes,
        [train.SalePrice, np.log(train.SalePrice)],
        ["Sale price (USD)", "Log sale price"],
    ):
        ax.hist(y, bins=30, color=blue if ax is axes[0] else teal, edgecolor="white")
        ax.set(xlabel=label, ylabel="Sales")
    axes[0].xaxis.set_major_locator(MaxNLocator(5))
    axes[0].xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    fig.tight_layout()
    plt.show()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for j, (name, df) in enumerate(samples.items()):
        for d, color in [(0, blue), (1, orange)]:
            q = df.loc[df.D == d, "SalePrice"].quantile([0.25, 0.5, 0.75]).values / 1000
            y = 4 - j + (d - 0.5) * 0.32
            ax.plot(q[[0, 2]], [y, y], color=color, lw=4, alpha=0.6)
            ax.scatter(
                q[1],
                y,
                color=color,
                s=45,
                label=("With" if d else "Without") if j == 0 else None,
            )
    ax.set(
        yticks=range(5),
        yticklabels=list(samples)[::-1],
        xlabel="Sale price (thousands of USD)",
        title="Median sale price and middle 50% of each group",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()


def plot_feature_shares(housing, samples):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for ax, col in zip(axes, ["Neighborhood", "Decade"]):
        levels = housing[col].value_counts().nlargest(8).index
        if col == "Decade":
            levels = levels.sort_values()
        values = pd.DataFrame(
            {k: v.groupby(col).D.mean() for k, v in samples.items()}
        ).reindex(levels)
        counts = pd.DataFrame(
            {k: v.groupby(col).size() for k, v in samples.items()}
        ).reindex(levels)
        values = values.where(counts >= 10)
        ax.imshow(values, aspect="auto", vmin=0, vmax=1, cmap="Blues")
        for (i, j), val in np.ndenumerate(values.to_numpy()):
            ax.text(
                j,
                i,
                f"{val:.0%}" if np.isfinite(val) else "–",
                ha="center",
                va="center",
                color="white" if val > 0.58 else blue,
            )
        ax.set(
            xticks=range(5),
            xticklabels=values.columns,
            yticks=range(len(levels)),
            yticklabels=levels,
            title="Share by "
            + ("neighborhood" if col == "Neighborhood" else "construction decade"),
        )
        ax.tick_params(axis="x", labelrotation=25)
        print(
            col,
            values.Deck.idxmin(),
            values.Deck.min().round(3),
            values.Deck.idxmax(),
            values.Deck.max().round(3),
        )
    plt.show()


def plot_validation_errors(family, fold_labels):
    fig, ax = plt.subplots(figsize=(8, 4))
    family.plot(ax=ax, marker="o")
    ax.set(
        xlabel="Development fold",
        ylabel="Log-RMSE",
        xticks=fold_labels,
        title="The same validation homes, four model families",
    )
    ax.legend(ncol=2)
    fig.tight_layout()
    plt.show()


def plot_actual_vs_predicted(evaluation):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(
        evaluation["Actual"], evaluation["Predicted"], s=20, alpha=0.58, color="#447a91"
    )
    limit = max(evaluation["Actual"].max(), evaluation["Predicted"].max()) * 1.03
    ax.plot([0, limit], [0, limit], "--", color="gray")
    ax.set(
        xlabel="Actual price (USD)",
        ylabel="Predicted price (USD)",
        title="Held-out sales and the selected model",
    )
    ax.xaxis.set_major_locator(MaxNLocator(5))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    fig.tight_layout()
    plt.show()


def plot_weight_diagnostics(prop, D, weights, before, after):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for j, k in enumerate(["Deck", "Air"]):
        for group, color in enumerate([blue, orange]):
            axes[0, j].hist(
                prop[k][D[k] == group],
                bins=np.linspace(0, 1, 26),
                alpha=0.60,
                density=True,
                label=["Without", "With"][group],
                color=color,
            )
        axes[0, j].set(
            title=k + "  |  Estimated probabilities",
            xlabel="Propensity score",
            ylabel="Density",
        )
        axes[0, j].legend(frameon=False)
        axes[1, j].hist(weights[k][D[k] == 0], bins=25, color=teal, edgecolor="white")
        axes[1, j].set(
            xlabel="Control weight, e / (1 − e)",
            ylabel="Homes",
            title=k + "  |  Control weights",
        )
    plt.show()
    k = "Deck"
    balance = pd.concat(
        [before[k], after[k]], axis=1, keys=["Before", "After"]
    ).dropna()
    largest_smd = balance.loc[balance.max(axis=1).nlargest(10).index].sort_values(
        "Before"
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hlines(
        largest_smd.index,
        largest_smd.min(axis=1),
        largest_smd.max(axis=1),
        color="#CAD4DD",
    )
    for col, color in zip(largest_smd, [blue, orange]):
        ax.scatter(largest_smd[col], largest_smd.index, label=col, color=color, s=45)
    ax.axvline(0.1, color=grey, ls="--")
    ax.set(
        title="Deck homes and their comparison group",
        xlabel="Absolute standardized mean difference",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()


def plot_intervals(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, method, title in zip(
        axes,
        ["AIPW untreated", "DML Ridge"],
        ["Homes without the feature", "Partially linear slope"],
    ):
        r = results[results.Method == method]
        ax.axvline(0, ls="--", color=grey)
        ax.errorbar(
            r["Log gap"], r.Feature, xerr=1.96 * r.SE, fmt="o", color=blue, capsize=4
        )
        ax.set(xlabel="Log price gap with approximate 95% interval", title=title)
        ax.margins(y=0.15)
    plt.show()


def plot_bias_sensitivity(delta, gamma, net, example_quote):
    fig, ax = plt.subplots(figsize=(7, 4))
    img = ax.contourf(
        delta, gamma, net, levels=18, cmap="RdBu", vmin=-35000, vmax=35000
    )
    lines = ax.contour(
        delta,
        gamma,
        net,
        levels=[-example_quote, 0],
        colors=["#202E42", "#007267"],
        linewidths=2,
    )
    ax.clabel(lines, fmt={-example_quote: "No premium", 0: "Break even"}, fontsize=9)
    ax.set(
        xlabel="Remaining difference in prior care (SD)",
        ylabel="Log price per SD of care",
        title="What could erase the apparent deck payoff?",
    )
    fig.colorbar(img, ax=ax, label="Scenario net value (USD)")
    fig.tight_layout()
    plt.show()


def plot_living_area(train):
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        train["GrLivArea"],
        train["SalePrice"],
        s=22,
        alpha=0.45,
        color="#4C78A8",
        edgecolors="none",
    )

    ax.set_title("Living Area and Sale Price")
    ax.set_xlabel("Above-ground living area (sq. ft.)")
    ax.set_ylabel("Sale price (USD)")

    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))

    fig.tight_layout()
    plt.show()


def plot_quality(train):
    quality_groups = list(train.groupby("OverallQual")["SalePrice"])

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.boxplot(
        [prices for rating, prices in quality_groups],
        patch_artist=True,
        boxprops={"facecolor": "#72B7B2", "edgecolor": "#367C77"},
        medianprops={"color": "#173F3C", "linewidth": 2},
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.4},
    )

    ax.set_xticks(range(1, len(quality_groups) + 1))
    ax.set_xticklabels(
        [f"{rating}\n(n={len(prices)})" for rating, prices in quality_groups]
    )
    ax.set_title("Sale Prices by Overall Quality")
    ax.set_xlabel("Overall quality rating")
    ax.set_ylabel("Sale price (USD)")
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))

    fig.tight_layout()
    plt.show()


def plot_neighborhood(train):
    neighborhoods = (
        train.groupby("Neighborhood")
        .SalePrice.agg(["median", "size"])
        .sort_values("median")
    )
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(
        [f"{n} (n={count})" for n, count in neighborhoods["size"].items()],
        neighborhoods["median"],
        color="#4C78A8",
    )
    ax.set(title="Median sale price by neighborhood", xlabel="Median sale price (USD)")
    ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    fig.tight_layout()
    plt.show()


def plot_decade(train):
    decades = train.groupby((train.YearBuilt // 10) * 10).SalePrice.agg(
        ["median", "size"]
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(decades.index, decades["median"], marker="o")
    for decade, row in decades.iterrows():
        ax.annotate(
            str(int(row["size"])),
            (decade, row["median"]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    ax.set(
        xlabel="Construction decade",
        ylabel="Median sale price (USD)",
        title="Median sale prices by construction decade",
        ylim=(0, decades["median"].max() * 1.18),
    )
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    fig.tight_layout()
    plt.show()


def plot_signed_errors(evaluation):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(evaluation["Predicted"], evaluation["Error"], alpha=0.55, s=20)
    ax.axhline(0, color="gray", linestyle="--")
    ax.set(
        xlabel="Predicted sale price (USD)",
        ylabel="Predicted minus actual (USD)",
        title="Dollar errors across 292 holdout sales",
    )
    ax.xaxis.set_major_locator(MaxNLocator(5))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    fig.tight_layout()
    plt.show()


def plot_remodel_scores(sample, remodel_scores):
    treated_homes = sample["D"].eq(1).to_numpy()
    scores = remodel_scores["Ridge"]
    bins = np.linspace(scores.min(), scores.max(), 16)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(
        scores[~treated_homes],
        bins=bins,
        density=True,
        alpha=0.5,
        label="No later remodel recorded",
    )
    ax.hist(
        scores[treated_homes],
        bins=bins,
        density=True,
        alpha=0.5,
        label="Recent remodel",
    )
    ax.set(
        xlabel="Predicted remodel score from the controls (held-out folds)",
        ylabel="Density",
        title="Do the controls separate the two groups?",
    )
    ax.legend()
    fig.tight_layout()
    plt.show()
