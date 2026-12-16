import unittest
import numpy as np
import libpysal
import geopandas as gpd
from scipy.linalg import block_diag, null_space
from scipy.optimize import minimize_scalar
from spreg import panel as PANEL

class TestPanel(unittest.TestCase):
    def setUp(self):
        libpysal.examples.load_example("NCOVR")
        db = gpd.read_file(libpysal.examples.get_path("NAT.shp"))

        east_fips = [9, 10, 11, 12, 13, 23, 24, 25, 33, 34, 36, 37, 42, 44, 45, 50, 51, 54]
        db = db[db['STFIPS'].isin(east_fips)]     

        self.y = db[['HR70','HR80','HR90']]
        self.x = db[['RD70','RD80','RD90','PS70','PS80','PS90']]
        
        self.w = libpysal.weights.Queen.from_dataframe(db, use_index=True)
        self.w.transform = "r"

    def test_PooledOLS(self):    
        model = PANEL.PooledOLS(
            self.y, 
            self.x, 
            w=self.w,
            nonspat_diag=False,
            spat_diag=True,
            BSK_list='all',
        )

        expected_betas = np.array([[7.418732, 4.771703, 1.308517]])
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        
        expected_vm = np.array([0.023108, 0.018013, 0.023022])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)
    
        expected_bsk = [13.526807,  19.99089, 582.610184,  11.835536,   7.77859 ]
        np.testing.assert_allclose([i for i in model.bsk['Statistic']], expected_bsk, rtol=1e-4)


    def test_PanelFE(self):
        model = PANEL.PanelFE(
            self.y, 
            self.x, 
            w=self.w, 
        )

        expected_betas = np.array([[ 0.505371, -8.026947]]) 
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        
        expected_vm = np.array([0.180595, 1.541625])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)

        expected_mean_mu_i = 12.938448
        np.testing.assert_allclose(model.mean_mu_i, expected_mean_mu_i, rtol=1e-4)

    def test_PanelRE(self):
        model = PANEL.PanelRE(
            self.y, 
            self.x, 
            w=self.w, 
        )

        expected_betas = np.array([[7.57431 , 4.466996, 1.100586]])
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        
        expected_vm = np.array([0.037028, 0.026548, 0.036555])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)

        other = [model.sigma2_mu, model.sigma2_epsilon, model.theta, model.hausman_stat]
        expected_other = [ 10.318144,  23.780203,   0.340862, 107.761451]
        np.testing.assert_allclose(other, expected_other, rtol=1e-4)
        self.assertNotIn("not positive definite", model.warning)

    def test_GM_ErrorPooled(self):
        model = PANEL.GM_ErrorPooled(
            self.y, 
            self.x, 
            w=self.w, 
        )

        expected_betas = np.array([[7.540989, 4.522633, 1.063156, 0.503455]])
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        
        expected_vm = np.array([0.07707 , 0.047983, 0.053057, 0.000786])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)

    def test_ML_ErrorPooled(self):
        model = PANEL.ML_ErrorPooled(
            self.y, 
            self.x, 
            w=self.w, 
        )

        expected_betas = np.array([[7.543292, 4.516729, 1.056943, 0.453841]])
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        
        expected_vm = np.array([0.051193, 0.024207, 0.027356, 0.000611])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)

        other = [model.aic, model.schwarz, model.logll]
        expected_other = [14839.95254 , 14857.260675, -7416.97627 ]
        np.testing.assert_allclose(other, expected_other, rtol=1e-4)

    def test_GM_ErrorRE(self):
        model = PANEL.GM_ErrorRE(
            self.y, 
            self.x, 
            w=self.w, 
        )

        expected_betas = np.array([[ 7.617791,  4.332477,  0.979866,  0.436856, 23.903141, 41.393574]])
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        
        expected_vm = np.array([0.067978, 0.031119, 0.037599]) 
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)

    def test_GM_ErrorRE_FW(self):
        model = PANEL.GM_ErrorRE(
            self.y, 
            self.x, 
            w=self.w, 
            full_weights=True
        )

        expected_betas = np.array([[ 7.652912,  4.247395,  0.938772,  0.441378, 22.563049, 46.80849 ]])
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        
        expected_vm = np.array([0.077874, 0.034282, 0.04252 ]) 
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)

    def test_ML_ErrorFE(self):
        model = PANEL.ML_ErrorFE(
            self.y, 
            self.x, 
            w=self.w, 
        )

        expected_betas = np.array([[ 0.608666, -7.681225,  0.195777]])
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        
        expected_vm = np.array([1.989277e-01, 1.777812e+00, 1.326134e-03])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)

        other = [model.aic, model.schwarz, model.logll, model.mean_mu_i]
        expected_other = [9454.602426, 9466.141184, -4725.301213, 12.742549]
        np.testing.assert_allclose(other, expected_other, rtol=1e-4)

    def test_ML_ErrorRE(self):
        model = PANEL.ML_ErrorRE(
            self.y, 
            self.x, 
            w=self.w, 
        )

        expected_betas = np.array([[7.579505, 4.408276, 1.054316, 0.47401, 4.103961]])
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-3)
        
        expected_vm = np.array([5.544454e-02, 2.825699e-02, 3.366076e-02, 6.821100e-04,
       4.396125e-01])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-3)

        other = [model.logll, model.phi]
        expected_other = [-7391.019693, 0.163581]
        np.testing.assert_allclose(other, expected_other, rtol=1e-3)

    def test_ML_ErrorRE_likelihood(self):
        # The concentrated likelihood must match the one computed with the
        # full covariance Omega = sigma2 [I_T kron (B'B)^-1 + ratio J_T kron I_N],
        # for a symmetric and for a nonsymmetric W.
        rng = np.random.default_rng(722)
        n, t = 16, 4
        w = libpysal.weights.lat2W(4, 4)
        w.transform = "r"
        x = np.column_stack([np.ones(n * t), rng.normal(size=(n * t, 2))])
        y = x @ np.array([[1.0], [0.8], [-0.4]]) + rng.normal(size=(n * t, 1))
        W_dir = np.random.default_rng(8).uniform(size=(n, n))
        np.fill_diagonal(W_dir, 0)
        W_dir /= W_dir.sum(axis=1, keepdims=True)
        model = PANEL.BaseML_ErrorRE.__new__(PANEL.BaseML_ErrorRE)
        model.y, model.x, model.t = y, x, t
        for W in (w.full()[0], W_dir):
            for lam, ratio in [(0.2, 0.4), (-0.3, 1.1), (0.0, 0.0)]:
                B = np.eye(n) - lam * W
                omega = np.kron(np.eye(t), np.linalg.inv(B.T @ B))
                omega += ratio * np.kron(np.ones((t, t)), np.eye(n))
                prec = np.linalg.inv(omega)
                beta = np.linalg.solve(x.T @ prec @ x, x.T @ prec @ y)
                e = y - x @ beta
                sig2 = (e.T @ prec @ e).item() / (n * t)
                expected = (n * t) / 2 * np.log(sig2) + np.linalg.slogdet(omega)[1] / 2
                actual = model.err_c_loglik_ord((lam, ratio), W)
                np.testing.assert_allclose(actual, expected, rtol=1e-10)

    def test_ML_LagFE(self):
        model = PANEL.ML_LagFE(
            self.y, 
            self.x, 
            w=self.w, 
        )

        expected_betas = np.array([[ 0.523981, -7.080709,  0.193008]])
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        
        expected_vm = np.array([1.762069e-01, 1.528457e+00, 1.287438e-03])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)

        other = [model.aic, model.schwarz, model.logll, model.mean_mu_i]
        expected_other = [9456.464831, 9473.772967, -4725.232415, 10.742778]
        np.testing.assert_allclose(other, expected_other, rtol=1e-4)

        multipliers = [1.     , 0.23917, 1.23917]
        np.testing.assert_allclose(model.sp_multipliers['simple'], multipliers, atol=1e-4)

        impact_out = model.summary[-135:-85] #Check actual impact output lines
        expected_impact_out = "PS        -7.0807         -1.6935         -8.7742"
        self.assertIn(expected_impact_out, impact_out)

    def test_ML_FE_transformation_approach(self):
        # sig2, logll and the information matrix must be those of the
        # n(t-1) observations (F' kron I_n) y, where F is orthonormal and
        # orthogonal to a vector of ones (Lee and Yu 2010). beta and the
        # spatial parameter must still maximize the direct likelihood (nt
        # observations, used up to 1.9.2), so they don't change.
        rng = np.random.default_rng(218)
        n, t = 12, 4
        w = libpysal.weights.lat2W(3, 4)
        w.transform = "r"
        W, In = w.full()[0], np.eye(n)
        x = rng.normal(size=(n * t, 2))
        e = np.tile(rng.normal(size=n), t) + rng.normal(size=n * t)
        y = np.linalg.solve(np.kron(np.eye(t), In - 0.3 * W), x @ [0.8, -0.4] + e)
        y = y[:, None]
        Q = np.kron(null_space(np.ones((1, t))).T, In)
        D = np.kron(np.eye(t) - 1 / t, In)

        def fit(par, yy, xx, periods, error):
            a = np.kron(np.eye(periods), In - par * W)
            yy, xx = a @ yy, (a @ xx if error else xx)
            b = np.linalg.lstsq(xx, yy, rcond=None)[0]
            r = yy - xx @ b
            s2 = (r.T @ r).item() / len(r)
            lndet = periods * np.linalg.slogdet(In - par * W)[1]
            return -len(r) / 2 * (np.log(2 * np.pi * s2) + 1) + lndet, b, s2

        def moments(par, error):
            # mean and covariance of Q y
            ainv = np.linalg.inv(np.kron(np.eye(t - 1), In - par[2] * W))
            mean = Q @ x @ par[:2]
            return (mean if error else ainv @ mean), par[3] * ainv @ ainv.T

        def fisher(theta, error):
            # I_ij = mu_i' C^-1 mu_j + tr(C^-1 C_i C^-1 C_j) / 2
            prec = np.linalg.inv(moments(theta, error)[1])
            der = []
            for i in range(theta.size):
                h = np.zeros(theta.size)
                h[i] = 1e-5 * max(1.0, abs(theta[i]))
                m1, c1 = moments(theta + h, error)
                m0, c0 = moments(theta - h, error)
                der.append(((m1 - m0) / (2 * h[i]), (c1 - c0) / (2 * h[i])))
            return np.array([[a @ prec @ b + np.trace(prec @ ca @ prec @ cb) / 2
                              for b, cb in der] for a, ca in der])

        for error, model in [
            (False, PANEL.BaseML_LagFE(y, x, w)),
            (True, PANEL.BaseML_ErrorFE(y, x, w)),
        ]:
            par = minimize_scalar(
                lambda r, err=error: -fit(r, D @ y, D @ x, t, err)[0],
                bounds=(-0.9, 0.9), method="bounded", options={"xatol": 1e-10},
            ).x
            beta = fit(par, D @ y, D @ x, t, error)[1]
            np.testing.assert_allclose(model.betas, np.vstack((beta, par)), atol=1e-6)

            ll, beta, s2 = fit(model.betas[-1, 0], Q @ y, Q @ x, t - 1, error)
            np.testing.assert_allclose(
                [model.sig2.item(), model.logll], [s2, ll], rtol=1e-10
            )

            theta = np.r_[model.betas.ravel(), model.sig2.item()]
            vm1 = block_diag(model.varb, model.vm1) if error else model.vm1
            np.testing.assert_allclose(
                np.linalg.inv(vm1), fisher(theta, error), rtol=1e-6, atol=1e-6
            )

    def test_ML_LagRE(self):
        model = PANEL.ML_LagRE(
            self.y, 
            self.x, 
            w=self.w, 
        )

        expected_betas = np.array([[4.508465, 3.580695, 1.19552 , 0.358007, 0.742009]])
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-3)
        
        expected_vm = np.array([0.06799, 0.026324, 0.028039, 0.000575, 0.000523])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-3)
        np.testing.assert_allclose(model.vm[-1, -1], 0.00052336, rtol=1e-3)

        other = [model.aic, model.schwarz, model.logll]
        expected_other = [14774.555911, 14797.633426, -7383.277956]
        np.testing.assert_allclose(other, expected_other, rtol=1e-3)

        multipliers = [1.      , 0.557649, 1.557649]
        np.testing.assert_allclose(model.sp_multipliers['simple'], multipliers, atol=1e-3)

        impact_out = model.summary[-135:-85] #Check actual impact output lines
        expected_impact_out = "PS         1.1955          0.6667          1.8622"
        self.assertIn(expected_impact_out, impact_out)

    def test_ML_LagRE_information(self):
        # The information matrix must equal the Gaussian Fisher information of
        # the reduced form y ~ N(A^-1 X beta, A^-1 Omega A^-1').
        rng = np.random.default_rng(11)
        n, t = 12, 4
        w = libpysal.weights.lat2W(3, 4)
        w.transform = "r"
        W = w.full()[0]
        x = np.column_stack([np.ones(n * t), rng.normal(size=(n * t, 2))])
        errors = rng.normal(size=(t, n)) + rng.normal(scale=1.5, size=n)
        y = np.linalg.solve(
            np.kron(np.eye(t), np.eye(n) - 0.3 * W),
            x @ np.array([[1.0], [0.8], [-0.4]]) + errors.reshape(-1, 1),
        )
        model = PANEL.BaseML_LagRE(y, x, w)
        k = x.shape[1]
        theta = np.r_[model.betas.ravel(), model.sig2.item()]

        def moments(par):
            beta, (rho, phi, sig2) = par[:k], par[k:]
            ainv = np.linalg.inv(np.kron(np.eye(t), np.eye(n) - rho * W))
            between = np.kron(np.ones((t, t)) / t, np.eye(n))
            omega = sig2 * (np.eye(n * t) + (phi**-2 - 1) * between)
            return ainv @ x @ beta, ainv @ omega @ ainv.T

        prec = np.linalg.inv(moments(theta)[1])
        deriv = []
        for i in range(theta.size):
            h = np.zeros(theta.size)
            h[i] = 1e-5 * max(1.0, abs(theta[i]))
            (mu_p, c_p), (mu_m, c_m) = moments(theta + h), moments(theta - h)
            deriv.append(((mu_p - mu_m) / (2 * h[i]), (c_p - c_m) / (2 * h[i])))
        # I_ij = mu_i' C^-1 mu_j + tr(C^-1 C_i C^-1 C_j) / 2
        fisher = np.array(
            [
                [a @ prec @ b + np.trace(prec @ ca @ prec @ cb) / 2 for b, cb in deriv]
                for a, ca in deriv
            ]
        )
        np.testing.assert_allclose(
            np.linalg.inv(model.vm1), fisher, rtol=2e-7, atol=1e-6
        )

    def test_PooledOLS_twoway(self):
        model = PANEL.PooledOLS(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
            nonspat_diag=False,
            spat_diag=True,
            BSK_list='all',
        )
        expected_betas = np.array([[7.800349, 4.781756, 1.314681, -0.885384, -0.273779]])
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array([0.053031, 0.018057, 0.022965, 0.088968, 0.089289])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)
        expected_bsk = [13.665972, 19.766431, 577.470591, 11.391972, 7.786688]
        np.testing.assert_allclose(
            [i for i in model.bsk['Statistic']], expected_bsk, rtol=1e-4
        )

    def test_PanelFE_twoway(self):
        model = PANEL.PanelFE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
        )
        expected_betas = np.array([[0.459332, -7.763154, -0.720306, -0.61024]])
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array([0.190276, 1.541609, 0.060306, 0.063254])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)
        expected_mean_mu_i = 13.251921
        np.testing.assert_allclose(model.mean_mu_i, expected_mean_mu_i, rtol=1e-4)

    def test_PanelRE_twoway(self):
        model = PANEL.PanelRE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
        )
        expected_betas = np.array([[7.963289, 4.482333, 1.111048, -0.87882, -0.311604]])
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array([0.058266, 0.02678, 0.036517, 0.062459, 0.062936])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)
        other = [model.sigma2_mu, model.sigma2_epsilon, model.theta, model.hausman_stat]
        expected_other = [10.357834, 23.661136, 0.342514, 104.883775]
        np.testing.assert_allclose(other, expected_other, rtol=1e-4)

    def test_GM_ErrorPooled_twoway(self):
        model = PANEL.GM_ErrorPooled(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
        )
        expected_betas = np.array(
            [[7.925487, 4.528931, 1.066654, -0.882939, -0.277609, 0.499603]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array([0.271308, 0.048313, 0.052779, 0.325504, 0.337523, 0.000795])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)

    def test_ML_ErrorPooled_twoway(self):
        model = PANEL.ML_ErrorPooled(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
        )
        expected_betas = np.array(
            [[7.927721, 4.52292, 1.060391, -0.88297, -0.277157, 0.450746]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array([0.133564, 0.024178, 0.027279, 0.247709, 0.248142, 0.000615])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)
        other = [model.aic, model.schwarz, model.logll]
        expected_other = [14840.680075, 14869.526968, -7415.340037]
        np.testing.assert_allclose(other, expected_other, rtol=1e-4)

    def test_GM_ErrorRE_twoway(self):
        model = PANEL.GM_ErrorRE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
        )
        expected_betas = np.array(
            [[8.009469, 4.338729, 0.982888, -0.879355, -0.302579, 0.434806, 23.83305, 41.442461]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array([0.131209, 0.031242, 0.037627, 0.189276, 0.189836])
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)

    def test_ML_ErrorFE_twoway(self):
        model = PANEL.ML_ErrorFE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
        )
        expected_betas = np.array(
            [[0.575023, -7.500393, -0.731785, -0.59552, 0.184641]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array(
            [2.053450e-01, 1.761887e+00, 8.844037e-02, 9.159914e-02, 1.341103e-03]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)
        other = [model.aic, model.schwarz, model.logll, model.mean_mu_i]
        expected_other = [9451.877542, 9474.955056, -4721.938771, 13.096164]
        np.testing.assert_allclose(other, expected_other, rtol=1e-4)

    def test_ML_ErrorRE_twoway(self):
        model = PANEL.ML_ErrorRE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
        )
        expected_betas = np.array(
            [[7.967076, 4.416442, 1.058529, -0.881745, -0.289958, 0.469578, 4.130502]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-3)
        expected_vm = np.array(
            [1.304097e-01, 2.822704e-02, 3.357389e-02, 2.257601e-01, 2.262508e-01, 6.891300e-04, 4.413573e-01]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-3)
        other = [model.logll, model.phi]
        expected_other = [-7389.246958, 0.164849]
        np.testing.assert_allclose(other, expected_other, rtol=1e-3)

    def test_ML_LagFE_twoway(self):
        model = PANEL.ML_LagFE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
        )
        expected_betas = np.array(
            [[0.507792, -6.926939, -0.586646, -0.447572, 0.180828]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array(
            [1.859521e-01, 1.529627e+00, 5.972521e-02, 6.265178e-02, 1.307344e-03]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)
        other = [model.aic, model.schwarz, model.logll, model.mean_mu_i]
        expected_other = [9454.223553, 9483.070446, -4722.111776, 11.117378]
        np.testing.assert_allclose(other, expected_other, rtol=1e-4)
        multipliers = [1.0, 0.220745, 1.220745]
        np.testing.assert_allclose(
            model.sp_multipliers['simple'], multipliers, atol=1e-4
        )

    def test_ML_LagRE_twoway(self):
        model = PANEL.ML_LagRE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
        )
        expected_betas = np.array(
            [[4.756492, 3.607342, 1.203576, -0.585533, -0.085171, 0.354285, 0.740364]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-3)
        expected_vm = np.array(
            [0.09327, 0.02648, 0.028083, 0.060859, 0.060958, 0.000578, 0.000453]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-3)
        other = [model.aic, model.schwarz, model.logll]
        expected_other = [14773.984357, 14814.370007, -7379.992179]
        np.testing.assert_allclose(other, expected_other, rtol=1e-3)
        multipliers = [1.0, 0.54867, 1.54867]
        np.testing.assert_allclose(
            model.sp_multipliers['simple'], multipliers, atol=1e-3
        )

    def test_PooledOLS_twoway_slx(self):
        model = PANEL.PooledOLS(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
            slx_lags=1,
            slx_vars=[True,True],
            nonspat_diag=False,
            spat_diag=False,
        )
        expected_betas = np.array(
            [[7.459689, 4.376823, 1.127946, -0.899773, -0.216858, 0.868972, 0.705451]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array(
            [0.063186, 0.039154, 0.040512, 0.088524, 0.089082, 0.062592, 0.081522]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)

    def test_PanelFE_twoway_slx(self):
        model = PANEL.PanelFE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
            slx_lags=1,
        )
        expected_betas = np.array(
            [[0.674627, -7.162413, -0.697255, -0.652331, -0.725542, -1.57907]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array(
            [0.241828, 2.492844, 0.060997, 0.068755, 0.589885, 4.761883]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)
        expected_mean_mu_i = 13.835659
        np.testing.assert_allclose(model.mean_mu_i, expected_mean_mu_i, rtol=1e-4)

    def test_PanelRE_twoway_slx(self):
        model = PANEL.PanelRE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
            slx_lags=1,
        )
        expected_betas = np.array(
            [[7.648183, 4.02731, 1.023444, -0.892364, -0.24771, 0.942022, 0.5487]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array(
            [0.074142, 0.053762, 0.064443, 0.062394, 0.06324 , 0.089499, 0.129028]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)
        other = [model.sigma2_mu, model.sigma2_epsilon, model.theta, model.hausman_stat]
        expected_other = [ 10.206199,  23.676399,   0.339644, 103.637194]
        np.testing.assert_allclose(other, expected_other, rtol=1e-4)

    def test_GM_ErrorPooled_twoway_slx(self):
        model = PANEL.GM_ErrorPooled(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
            slx_lags=1,
        )
        expected_betas = np.array(
            [[7.444685, 4.520406, 1.002456, -0.903187, -0.224908, 0.534491, 0.825905, 0.492934]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array(
            [0.290198, 0.065433, 0.048363, 0.316966, 0.325087, 0.075384, 0.106246, 0.00081]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)

    def test_ML_ErrorPooled_twoway_slx(self):
        model = PANEL.ML_ErrorPooled(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
            slx_lags=1,
        )
        expected_betas = np.array(
            [[7.44439, 4.521167, 1.000437, -0.903285, -0.225176, 0.526606, 0.827264, 0.44654]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array(
            [0.16113, 0.028954, 0.031241, 0.243432, 0.244714, 0.072921, 0.098265, 0.000619]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)
        other = [model.aic, model.schwarz, model.logll]
        expected_other = [14836.904221, 14877.289871, -7411.45211]
        np.testing.assert_allclose(other, expected_other, rtol=1e-4)

    def test_GM_ErrorRE_twoway_slx(self):
        model = PANEL.GM_ErrorRE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
            slx_lags=1,
        )
        expected_betas = np.array(
            [[7.546107, 4.293166, 0.946042, -0.899351, -0.240526, 0.613014, 0.753564, 0.430928, 23.683704, 41.485409]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array(
            [0.168958, 0.037395, 0.043779, 0.18615, 0.187817, 0.095167, 0.134424]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)

    def test_ML_ErrorFE_twoway_slx(self):
        model = PANEL.ML_ErrorFE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
            slx_lags=1,
        )
        expected_betas = np.array(
            [[0.674047, -7.136074, -0.708363, -0.628613, -0.568084, -1.391175, 0.183251]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array(
            [2.252950e-01, 2.279698e+00, 8.913816e-02, 9.966189e-02, 6.583099e-01, 5.081879e+00, 1.342953e-03]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)
        other = [model.aic, model.schwarz, model.logll, model.mean_mu_i]
        expected_other = [9455.287614, 9489.903885, -4721.643807, 13.698298]
        np.testing.assert_allclose(other, expected_other, rtol=1e-4)

    def test_ML_ErrorRE_twoway_slx(self):
        model = PANEL.ML_ErrorRE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
            slx_lags=1,
        )
        expected_betas = np.array(
            [[7.492923, 4.317585, 0.996715, -0.902959, -0.220738, 0.710184, 0.785575, 0.463142, 4.195373]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-3)
        expected_vm = np.array(
            [1.581116e-01, 3.606320e-02, 4.119090e-02, 2.195702e-01, 2.209273e-01, 8.506672e-02, 1.188495e-01, 6.997900e-04, 4.443928e-01]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-3)
        other = [model.logll, model.phi]
        expected_other = [-7385.322259, 0.168101]
        np.testing.assert_allclose(other, expected_other, rtol=1e-3)

    def test_ML_LagFE_twoway_slx(self):
        model = PANEL.ML_LagFE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
            slx_lags=1,
        )
        expected_betas = np.array(
            [[0.713026, -7.036564, -0.575711, -0.519863, -0.698457, -0.055027, 0.183518]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-4)
        expected_vm = np.array(
            [2.359493e-01, 2.432172e+00, 6.018423e-02, 6.760009e-02, 5.756048e-01, 4.731365e+00, 1.342346e-03]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-4)
        other = [model.aic, model.schwarz, model.logll, model.mean_mu_i]
        expected_other = [9457.151492, 9497.537142, -4721.575746, 11.262956]
        np.testing.assert_allclose(other, expected_other, rtol=1e-4)
        multipliers = [1.0, 0.224767, 1.224767]
        np.testing.assert_allclose(
            model.sp_multipliers['simple'], multipliers, atol=1e-4
        )
        impact_out = model.summary[-270:-220]
        expected_impact_out = "PS        -7.0366         -1.6490         -8.6855\n"
        self.assertIn(expected_impact_out, impact_out)

    def test_ML_LagRE_twoway_slx(self):
        model = PANEL.ML_LagRE(
            self.y,
            self.x,
            w=self.w,
            time_effects=True,
            slx_lags=1,
        )
        expected_betas = np.array(
            [[4.467153, 4.170904, 0.934329, -0.540667, -0.126389, -1.098932, 0.156781, 0.400599, 0.760345]]
        )
        np.testing.assert_allclose(model.betas.T, expected_betas, atol=1e-3)
        expected_vm = np.array(
            [0.098409, 0.042185, 0.047579, 0.061178, 0.061308, 0.084525, 0.096859, 0.000672, 0.000469]
        )
        np.testing.assert_allclose(model.vm.diagonal(), expected_vm, atol=1e-3)
        other = [model.aic, model.schwarz, model.logll]
        expected_other = [14761.496453, 14813.420861, -7371.748227]
        np.testing.assert_allclose(other, expected_other, rtol=1e-3)
        multipliers = [1.0, 0.668331, 1.668331]
        np.testing.assert_allclose(
            model.sp_multipliers['simple'], multipliers, atol=1e-3
        )
        impact_out = model.summary[-270:-220]
        expected_impact_out = "PS         0.9343          0.8860          1.8203\n"
        self.assertIn(expected_impact_out, impact_out)
        
if __name__ == "__main__":
    unittest.main()