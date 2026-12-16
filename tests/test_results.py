from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_structure():
    notebook = nbformat.read(ROOT / "project.ipynb", as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
            assert all(o.output_type != "error" for o in cell.outputs)


def test_submission():
    bid = pd.read_csv(ROOT / "files" / "submission.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    assert list(bid) == ["Id", "SalePrice"]
    assert len(bid) == 1459 and bid.Id.equals(test.Id) and bid.Id.is_unique
    assert np.isfinite(bid.SalePrice).all() and (bid.SalePrice > 0).all()


def test_remodel_design():
    d = pd.read_csv(ROOT / "data/train.csv")
    d = d.loc[
        (d.YearBuilt >= 1950)
        & (d.YrSold - d.YearBuilt >= 10)
        & d.YearRemodAdd.between(d.YearBuilt, d.YrSold)
    ]
    change = d.YearRemodAdd > d.YearBuilt
    d = d.loc[~change | (d.YrSold - d.YearRemodAdd).between(1, 5)].copy()
    d["D"] = d.YearRemodAdd > d.YearBuilt
    assert len(d) == 553 and d.D.sum() == 57
    cells = (
        d.groupby(["Neighborhood", d.YearBuilt // 10, "D"])
        .SalePrice.agg(["mean", "size"])
        .unstack()
        .dropna()
    )
    counts = cells["size"][True]
    assert counts.sum() == 55 and cells["size"][False].sum() == 363
    assert (
        round(np.average(cells["mean"][True] - cells["mean"][False], weights=counts))
        == 19954
    )


def test_estimates():
    results = pd.read_csv(ROOT / "files" / "estimates.csv")
    assert not results.duplicated(["Feature", "Method"]).any()
    assert results.groupby("Method").size().eq(5).all()
    assert np.isfinite(results["Log gap"]).all()
    r = results.query("Feature == 'Deck' and Target == 'ATU'").iloc[0]
    assert 0.07 < r["Log gap"] < 0.1 and r.Low < r["Log gap"] < r.High
    d = pd.read_csv(ROOT / "data/train.csv")
    price = d.loc[d.WoodDeckSF == 0, "SalePrice"].mean()
    assert np.isclose(price * np.expm1(r["Log gap"]), r["USD at reference"])


def test_decisions():
    decisions = pd.read_csv(ROOT / "files" / "decisions.csv", index_col=0)
    assert decisions.loc["Base", "Bayes"] == decisions.loc["Base", "Minimax"] == "Wait"
    assert decisions.loc["Lower trust", "Bayes"] == "Wait"
    assert decisions["Max regret USD"].ge(0).all()


def test_deck_scoring_sensitivity():
    decisions = pd.read_csv(ROOT / "files" / "decisions.csv", index_col=0)
    base = decisions.loc["Base"]
    bonus = decisions.loc["With ATU bonus"]
    assert base["Feasible"] == bonus["Feasible"] == 2
    assert base["Bayes"] == base["Minimax"] == "Wait"
    assert bonus["Bayes"] == bonus["Minimax"] == "Deck"
    assert base["Expected USD"] == 0

    # Reconstruct the deck scenarios independently of the portfolio code.
    estimates = pd.read_csv(ROOT / "files" / "estimates.csv")
    deck = estimates.query("Feature == 'Deck' and Target == 'ATU'").iloc[0]
    homes = pd.read_csv(ROOT / "data/train.csv")
    price = homes.loc[homes.WoodDeckSF == 0, "SalePrice"].mean()
    gross = price * np.expm1([min(0, deck.Low), deck["Log gap"], deck.High])
    net = gross - 6000
    for row, score, expected in [(base, 0.50, -116), (bonus, 0.60, 1060)]:
        returns = score * net + (1 - score) * net.min()
        mean = returns @ [0.25, 0.50, 0.25]
        assert round(mean) == expected
        assert row["Expected USD"] == round(max(mean, 0))
        regret_wait = max(0, returns.max())
        regret_deck = max(0, -returns.min())
        assert round(min(regret_wait, regret_deck)) == row["Max regret USD"]
        assert row["Minimax"] == ("Wait" if regret_wait < regret_deck else "Deck")
