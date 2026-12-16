import unittest
import warnings
from types import SimpleNamespace
import libpysal
import numpy as np
from scipy import stats
import geopandas as gpd
from spreg.panel import ML_ErrorFE, ML_ErrorRE
from spreg.diagnostics_panel import panel_LMlag, panel_LMerror, panel_rLMlag
from spreg.diagnostics_panel import panel_rLMerror, panel_Hausman
from spreg.panel_fe import Panel_FE_Lag
from spreg.panel_re import Panel_RE_Lag
from spreg.panel import ML_LagFE, ML_LagRE
from libpysal.common import RTOL


def _lag_models(var_fe, var_re):
    """FE and RE lag fits with chosen covariances of (beta, rho).

    FE betas are (beta, rho) = (1, 0.5) and RE betas (const, beta, rho, phi)
    are zero, so d = (1, 0.5). RE vm also holds const and phi.
    """
    fe = SimpleNamespace(rho=0.5, betas=np.array([[1.0], [0.5]]), vm=np.asarray(var_fe))
    re_vm = np.diag([9.0, 0.0, 0.0, 9.0])
    re_vm[1:-1, 1:-1] = var_re
    re = SimpleNamespace(rho=0.0, betas=np.zeros((4, 1)), vm=re_vm)
    return fe, re


class Test_Panel_Hausman_Checks(unittest.TestCase):
    def test_positive_definite(self):
        fe, re = _lag_models(np.diag([1.0, 1.0]), np.diag([0.5, 0.5]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            h, p = panel_Hausman(fe, re)
        # d' diag(0.5, 0.5)^-1 d = 2 * (1 + 0.25)
        np.testing.assert_allclose([h, p], [2.5, stats.chi2.sf(2.5, 2)])

    def test_beta_only(self):
        fe, re = _lag_models(np.diag([1.0, 1.0]), np.diag([0.5, 0.5]))
        h, p = panel_Hausman(fe, re, sp_lag=False)
        # only beta: d = 1, variance 0.5, one degree of freedom
        np.testing.assert_allclose([h, p], [2.0, stats.chi2.sf(2.0, 1)])

    def test_not_positive_definite(self):
        # the difference diag(0.5, -0.5) is indefinite, but h = 2 - 0.5 > 0
        fe, re = _lag_models(np.diag([1.0, 0.5]), np.diag([0.5, 1.0]))
        with self.assertWarnsRegex(UserWarning, "not positive definite"):
            h, p = panel_Hausman(fe, re)
        np.testing.assert_allclose([h, p], [1.5, stats.chi2.sf(1.5, 2)])

    def test_singular(self):
        fe, re = _lag_models(np.diag([1.0, 1.0]), np.diag([1.0, 1.0]))
        with self.assertWarnsRegex(UserWarning, "singular"):
            h, p = panel_Hausman(fe, re)
        self.assertTrue(np.isnan(h) and np.isnan(p))

    def test_near_singular(self):
        # the difference has rank one up to round-off, so la.solve does not
        # fail, but it gave a huge h with p = 0
        fe, re = _lag_models(np.outer([0.1, 0.3], [0.1, 0.3]), np.zeros((2, 2)))
        with self.assertWarnsRegex(UserWarning, "singular"):
            h, p = panel_Hausman(fe, re)
        self.assertTrue(np.isnan(h) and np.isnan(p))


class Test_Panel_Diagnostics(unittest.TestCase):
    def setUp(self):
        self.ds_name = "NCOVR"
        libpysal.examples.load_example(self.ds_name)

        db = gpd.read_file(libpysal.examples.get_path("NAT.shp"))
        filter_states = ["Kansas", "Missouri", "Oklahoma", "Arkansas"]
        db = db[db["STATE_NAME"].isin(filter_states)].copy()

        self.y = db[["HR70", "HR80", "HR90"]]
        self.x = db[["RD70", "RD80", "RD90", "PS70", "PS80", "PS90"]]

        self.w = libpysal.weights.Queen.from_dataframe(db, use_index=True)
        self.w.transform = "r"

    def test_LM(self):
        lmlag = panel_LMlag(self.y, self.x, self.w)
        exp = np.array([52.06732964449592, 5.36298288480122e-13])
        np.testing.assert_allclose(lmlag, exp, RTOL)
        lmerror = panel_LMerror(self.y, self.x, self.w)
        exp = np.array([81.69630396101608, 1.5868998506678388e-19])
        np.testing.assert_allclose(lmerror, exp, RTOL)
        rlmlag = panel_rLMlag(self.y, self.x, self.w)
        exp = np.array([2.5125780962741793, 0.11294102977710921])
        np.testing.assert_allclose(rlmlag, exp, RTOL)
        rlmerror = panel_rLMerror(self.y, self.x, self.w)
        exp = np.array([32.14155241279442, 1.4333858484607395e-08])
        np.testing.assert_allclose(rlmerror, exp, RTOL)

    def test_Hausman(self):
        fe_lag = Panel_FE_Lag(self.y, self.x, self.w)
        re_lag = Panel_RE_Lag(self.y, self.x, self.w)
        Hlag = panel_Hausman(fe_lag, re_lag)
        exp = np.array([67.41108183738245, 1.5292559082982917e-14])
        np.testing.assert_allclose(Hlag, exp, RTOL)

    def test_Hausman_ML_lag(self):
        fe_lag = ML_LagFE(self.y, self.x, self.w)
        re_lag = ML_LagRE(self.y, self.x, self.w)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Hlag = panel_Hausman(fe_lag, re_lag)
        exp = np.array([40.996658375451645, 6.549882805296068e-09])
        np.testing.assert_allclose(Hlag, exp, RTOL)

    def test_Hausman_ML_error(self):
        fe_error = ML_ErrorFE(self.y, self.x, self.w)
        re_error = ML_ErrorRE(self.y, self.x, self.w)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Herror = panel_Hausman(fe_error, re_error)
        exp = np.array([51.77944603603044, 5.704743934535773e-12])
        np.testing.assert_allclose(Herror, exp, RTOL)


if __name__ == "__main__":
    unittest.main()
