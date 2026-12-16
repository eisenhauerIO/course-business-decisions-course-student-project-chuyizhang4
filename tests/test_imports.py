"""Check the Ames helper modules independently of notebook state."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from auxiliary import plots, predictions, tables


def test_predictions():
    homes = pd.DataFrame(
        {"Id": [1, 2], "SalePrice": [200, 100], "MSSubClass": [20, 60], "D": [1, 0]}
    )
    features = predictions.housing_inputs(homes)
    assert list(features) == ["MSSubClass", "D"]
    assert features.MSSubClass.tolist() == ["20", "60"]
    assert predictions.raw_gap(homes) == 100
    np.testing.assert_allclose(
        predictions.ipw(
            np.array([200.0, 100.0]), np.array([1, 0]), np.array([0.5, 0.5])
        ),
        [100, 100],
    )


def test_plots(monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    plots.plot_living_area(
        pd.DataFrame({"GrLivArea": [1200, 1650], "SalePrice": [140000, 180000]})
    )
    assert len(shown) == 1
    assert len(shown[0].axes[0].collections[0].get_offsets()) == 2
    plt.close(shown[0])


def test_tables():
    rows = pd.DataFrame(
        {"D": [1, 1, 0], "YearBuilt": [1980, 2000, 1970], "SalePrice": [100, 200, 120]}
    )
    assert tables.overview(rows) == [2, 1, 1990, 1970, 150, 120, 30]
