import numpy as np
import scipy.sparse as SPARSE


def symmetrize(w):
    """Generate symmetric matrix that has same eigenvalues as an asymmetric row
    standardized matrix w

    Parameters
    ----------
    w: weights object

    Returns
    -------
    a sparse symmetric matrix with same eigenvalues as w

    Notes
    -----
    The similarity transform below is only valid for row-standardized
    weights. For other transforms (e.g. binary weights) the weights
    themselves are returned, so that the eigenvalues are those of the
    weights actually used in the model. The transform of ``w`` is left
    unchanged.
    """
    current = w.transform
    if current != "R":
        return w.sparse
    try:
        w.transform = "B"
        d = w.sparse.sum(axis=1)  # row sum
        d.shape = (w.n,)
        d = np.sqrt(d)
        Di12 = SPARSE.dia_matrix((1.0 / d, [0]), shape=(w.n, w.n))
        D12 = SPARSE.dia_matrix((d, [0]), shape=(w.n, w.n))
        w.transform = "r"
        return D12 @ w.sparse @ Di12
    finally:
        w.transform = current


def spatial_parameter_bounds(w, evals=None):
    """Admissible interval for a spatial autoregressive parameter.

    For row-standardized weights this is the usual (-1, 1). For other
    weights the interval containing zero ends at the reciprocals of the
    smallest and largest eigenvalues of the weights matrix, which can
    be well inside (-1, 1) (e.g. for binary weights).

    Parameters
    ----------
    w: weights object
    evals: eigenvalues of the weights matrix, if already computed

    Returns
    -------
    tuple of float
        (lower, upper) bounds for use in a bounded scalar minimization
    """
    if getattr(w, "transform", None) == "R":
        return (-1.0, 1.0)
    if evals is None:
        evals = np.linalg.eigvals(w.full()[0])
    real_evals = np.real(np.asarray(evals, dtype=complex))
    ev_min = real_evals.min()
    ev_max = real_evals.max()
    lower = 1.0 / ev_min if ev_min < 0 else -1.0
    upper = 1.0 / ev_max if ev_max > 0 else 1.0
    # The interval is open: I - rho * W is singular at the endpoints.
    return (lower * (1.0 - 1e-12), upper * (1.0 - 1e-12))
