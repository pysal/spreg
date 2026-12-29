"""Regression tests for weights that are not row-standardized.

With binary contiguity weights for the Columbus data, the average total
impact was computed as 1 / (1 - rho) (only valid when every row of W
sums to one), the ML search interval (-1, 1) extended well outside the
admissible interval given by the eigenvalues of W, and method="ord"
used eigenvalues of row-standardized weights while leaving
``w.transform`` set to "R".
"""

import libpysal
import numpy as np
import pytest

from spreg import ML_Error, ML_Lag
from spreg.w_utils import spatial_parameter_bounds, symmetrize


def _columbus():
    db = libpysal.io.open(libpysal.examples.get_path("columbus.dbf"))
    y = np.array(db.by_col("CRIME")).reshape(-1, 1)
    x = np.array([db.by_col("INC"), db.by_col("HOVAL")]).T
    return y, x


def _binary_w():
    # Binary contiguity weights: transform "O", row sums are neighbour counts.
    return libpysal.io.open(libpysal.examples.get_path("columbus.gal")).read()


def test_spatial_parameter_bounds():
    w = _binary_w()
    lower, upper = spatial_parameter_bounds(w)
    evals = np.linalg.eigvals(w.full()[0]).real
    assert lower == pytest.approx(1 / evals.min(), rel=1e-9)
    assert upper == pytest.approx(1 / evals.max(), rel=1e-9)

    w.transform = "R"
    assert spatial_parameter_bounds(w) == (-1.0, 1.0)


def test_symmetrize_respects_transform():
    w = _binary_w()
    ww = symmetrize(w)
    assert w.transform == "O"
    np.testing.assert_allclose(ww.toarray(), w.full()[0])

    w.transform = "R"
    ww = symmetrize(w)
    assert w.transform == "R"
    np.testing.assert_allclose(
        np.sort(np.linalg.eigvalsh(ww.toarray())),
        np.sort(np.linalg.eigvals(w.full()[0]).real),
        atol=1e-10,
    )


@pytest.mark.parametrize("method", ["full", "LU", "ord"])
def test_ml_error_binary_weights(method):
    y, x = _columbus()
    w = _binary_w()
    reg = ML_Error(y, x, w, method=method)
    # Matches R spatialreg::errorsarlm for these weights.
    assert reg.lam == pytest.approx(0.12116818, abs=1e-6)
    assert reg.logll == pytest.approx(-182.55536257, abs=1e-6)
    assert w.transform == "O"


@pytest.mark.parametrize("impacts", ["simple", "full", "power"])
def test_ml_lag_impacts_binary_weights(impacts):
    y, x = _columbus()
    w = _binary_w()
    reg = ML_Lag(y, x, w, spat_impacts=impacts)
    adi, aii, ati = reg.sp_multipliers[impacts]
    # Average total/direct impacts from the multiplier matrix itself.
    s = np.linalg.inv(np.eye(w.n) - reg.rho * w.full()[0])
    assert ati == pytest.approx(s.sum() / w.n, abs=1e-6)
    if impacts in ("full", "power"):
        assert adi == pytest.approx(np.trace(s) / w.n, abs=1e-6)
    assert aii == pytest.approx(ati - adi, abs=1e-9)
