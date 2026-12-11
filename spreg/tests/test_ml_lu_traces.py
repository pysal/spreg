import numpy as np
import pytest
from libpysal.weights import W
from scipy import sparse

from spreg import ML_Error, ML_Lag, sputils


def directed_ring(n):
    # The reverse of each edge has a different weight or is absent.
    return W(
        {i: [(i + 1) % n, (i + 3) % n] for i in range(n)},
        {i: [0.75, 0.25] for i in range(n)},
    )


@pytest.mark.parametrize("coefficient", [-0.6, 0.0, 0.45])
def test_sparse_trace_blocks(coefficient):
    w = directed_ring(7).sparse
    m = w.toarray() @ np.linalg.inv(np.eye(7) - coefficient * w.toarray())
    expected = [np.trace(m), np.trace(m @ m), np.trace(m.T @ m)]
    # Include two complete blocks and a one-column remainder.
    actual = sputils._spatial_filter_traces(w, coefficient, block_size=3)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("estimator", [ML_Error, ML_Lag])
def test_lu_covariance_without_sparse_inverse(estimator, monkeypatch):
    w = directed_ring(73)
    rng = np.random.default_rng(82)
    x = rng.normal(size=(w.n, 2))
    y = x[:, [0]] - 2 * x[:, [1]] + rng.normal(size=(w.n, 1))
    full = estimator(y, x, w=w, method="full")

    def no_inverse(*_args, **_kwargs):
        pytest.fail("the LU estimator must not construct a full sparse inverse")

    original_toarray = sparse.csr_matrix.toarray

    def check_block(matrix, *args, **kwargs):
        assert matrix.shape != (w.n, w.n), "LU densified the entire weights matrix"
        return original_toarray(matrix, *args, **kwargs)

    monkeypatch.setattr(sparse.csr_matrix, "toarray", check_block)
    monkeypatch.setattr(sparse.linalg, "inv", no_inverse)
    lu = estimator(y, x, w=w, method="lu")
    np.testing.assert_allclose(lu.betas, full.betas, atol=1e-7)
    np.testing.assert_allclose(lu.vm, full.vm, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(lu.vm1, full.vm1, rtol=1e-6, atol=1e-8)
