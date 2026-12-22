from math import factorial

import numpy as np
from scipy.optimize import brentq


class spa:
    """
    Saddlepoint approximation of the FB8 normalization constant, Kume & Wood (2005)
    https://doi.org/10.1093/biomet/92.2.465

    >>> from sphere.distribution import fb8
    >>> print(round(float(spa(fb8(0, 0, 0, 50, 10, 0.5, 0.5, 0.3)).log_c3()), 3))
    50.695
    """

    def __init__(self, fb8):
        k = fb8.kappa
        b = fb8.beta
        m = fb8.eta

        self.p = len(fb8.nu)

        _ = np.asarray([0, -b, b * m])
        self._order = np.argsort(_)
        self._ls = _[self._order]
        self._gs = (k * fb8.nu)[self._order]
        # solve for the distance to the lowest pole, as differences with t_hat cancel for large kappa, beta
        d_hat = self.solve_d()
        self._t_hat = self._ls[0] - d_hat
        self._ds = self._ls - self._ls[0] + d_hat

    def K0(self, t):
        assert t < self._ls[0]
        return np.sum(-1 / 2. * np.log(1 - t / self._ls) + 1 / 4. * self._gs**2 / (self._ls - t) - self._gs**2 / (4 * self._ls))

    def K1(self, t):
        return self.Kj(t, 1)

    def Kj(self, t, j):
        return np.sum(self._Kj_terms(self._ls - t, j))

    def _Kj_terms(self, d, j):
        return (factorial(j - 1) / 2. * 1 / d**j +
                factorial(j) / 4. * self._gs**2 / d**(j + 1))

    def Kj_hat(self, j):
        return np.sum(self._Kj_terms(self._ds, j))

    def rhoj_hat(self, j):
        return self.Kj_hat(j) / (self.Kj_hat(2)**(j / 2.))

    def T(self):
        return 1 / 8. * self.rhoj_hat(4) - 5 / 24. * self.rhoj_hat(3)**2

    def solve_d(self):
        p = self.p
        # the root can sit exactly on a bound, widen to protect the sign change from rounding
        lb = 0.999 * (1 / 4. + 1 / 2. * np.sqrt(1 / 4. + self._gs[0]**2))
        ub = 1.001 * (p / 4. + 1 / 2. * np.sqrt(p**2 / 4. + p * np.max(self._gs**2)))
        gaps = self._ls - self._ls[0]
        return brentq(lambda d: np.sum(self._Kj_terms(gaps + d, 1)) - 1, lb, ub, xtol=1e-14, rtol=1e-15)

    def log_c1(self):
        p = self.p
        return (np.log(np.sqrt(2) * np.pi**((p - 1) / 2.)) - 1 / 2. * np.log(self.Kj_hat(2)) -
                1 / 2. * np.sum(np.log(self._ds)) - self._t_hat +
                1 / 4. * np.sum(self._gs**2 / self._ds))

    def log_c2(self):
        return self.log_c1() + np.log(1 + self.T())

    def log_c3(self):
        return self.log_c1() + self.T()

    def grad_log_c3(self):
        """
        Returns the gradients of log_c3 wrt lambda = (0, -beta, beta * eta) and gamma = kappa * nu
        """
        d = self._ds
        g = self._gs
        K2, K3, K4, K5 = (self.Kj_hat(j) for j in range(2, 6))
        # d(log_c3)/dKj
        w = {2: -1 / (2 * K2) - K4 / (4 * K2**3) + 5 * K3**2 / (8 * K2**4),
             3: -5 * K3 / (12 * K2**3),
             4: 1 / (8 * K2**2)}
        # the exponent of c1 is stationary in t, so t_hat only enters through the Kj
        dt = w[2] * K3 + w[3] * K4 + w[4] * K5
        dl = -self._Kj_terms(d, 1) + dt * self._Kj_terms(d, 2) / K2
        dg = g / (2 * d) - dt * g / (2 * d**2) / K2
        for j, wj in w.items():
            dl -= wj * self._Kj_terms(d, j + 1)
            dg += wj * factorial(j) / 2. * g / d**(j + 1)
        inverse = np.argsort(self._order)
        return dl[inverse], dg[inverse]

    def integrate(self, step=0.025, nsteps=240):
        """
        Returns the log of the normalization constant and the means of x and x**2 by integrating
        numerically over the contour that log_c1-3 approximate. Precise for any concentration, at a
        fixed cost.

        Chen & Tanaka (2021), https://doi.org/10.1007/s11222-021-10015-9, give the integral over a
        line in the complex plane, following Kume & Wood (2005),
        https://doi.org/10.1093/biomet/92.2.465, and evaluate it numerically with a different method.
        For hyperbolic contours see Weideman & Trefethen (2007),
        https://doi.org/10.1090/S0025-5718-07-01945-X.

        >>> from sphere.distribution import fb8
        >>> log_c, x, x2 = spa(fb8(0, 0, 0, 0, 8e4, 1)).integrate()
        >>> print(round(float(log_c), 6), [round(float(_), 6) for _ in x2])
        79990.201526 [6e-06, 0.999991, 3e-06]
        """
        d = self._ds[:, None]
        q = self._gs[:, None]**2 / 4.
        K2, K3 = self.Kj_hat(2), self.Kj_hat(3)
        # hyperbola that follows the steepest descent from t_hat, then encloses the poles at 45 degrees.
        # Nodes at t_hat + z are spaced by the width of the saddle, and further apart in the tails.
        u = step * np.arange(nsteps + 1)
        y = np.sinh(u) / np.sqrt(K2)
        vertex = 3 * K2 / K3
        r = np.hypot(y, vertex)
        z = y**2 / (r + vertex) + 1j * y
        dz = (y / r + 1j) * np.cosh(u) / np.sqrt(K2) * step
        # exponent relative to t_hat, where K1 = 1 is used to cancel the terms linear in z
        w = np.exp(z * (z * np.sum(q / d**2 / (d - z), axis=0) - np.sum(0.5 / d)) -
                   0.5 * np.sum(np.log1p(-z / d), axis=0)) * dz / 1j
        # the other half of the contour is the complex conjugate
        w[0] /= 2
        total = w.sum().real
        x = np.sum(w * self._gs[:, None] / (2 * (d - z)), axis=1).real / total
        x2 = np.sum(w * (0.5 / (d - z) + q / (d - z)**2), axis=1).real / total
        log_c = (np.log(2 * np.sqrt(np.pi) * total) - np.sum(np.log(d)) / 2. - self._t_hat + np.sum(q / d))
        inverse = np.argsort(self._order)
        return log_c, x[inverse], x2[inverse]
