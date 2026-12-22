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
        self._t_hat = self.solve_t()

    def K0(self, t):
        assert t < self._ls[0]
        return np.sum(-1 / 2. * np.log(1 - t / self._ls) + 1 / 4. * self._gs**2 / (self._ls - t) - self._gs**2 / (4 * self._ls))

    def K1(self, t):
        return self.Kj(t, 1)

    def Kj(self, t, j):
        return np.sum(self._Kj_terms(t, j))

    def _Kj_terms(self, t, j):
        return (factorial(j - 1) / 2. * 1 / (self._ls - t)**j +
                factorial(j) / 4. * self._gs**2 / (self._ls - t)**(j + 1))

    def Kj_hat(self, j):
        return self.Kj(self._t_hat, j)

    def rhoj_hat(self, j):
        return self.Kj_hat(j) / (self.Kj_hat(2)**(j / 2.))

    def T(self):
        return 1 / 8. * self.rhoj_hat(4) - 5 / 24. * self.rhoj_hat(3)**2

    def solve_t(self):
        p = self.p
        # the root can sit exactly on a bound, widen to protect the sign change from rounding
        lb = self._ls[0] - 1.001 * (p / 4. + 1 / 2. * np.sqrt(p**2 / 4. + p * np.max(self._gs**2)))
        ub = self._ls[0] - 0.999 * (1 / 4. + 1 / 2. * np.sqrt(1 / 4. + self._gs[0]**2))
        return brentq(lambda t: self.K1(t) - 1, lb, ub)

    def log_c1(self):
        p = self.p
        return (np.log(np.sqrt(2) * np.pi**((p - 1) / 2.)) - 1 / 2. * np.log(self.Kj_hat(2)) -
                1 / 2. * np.sum(np.log(self._ls - self._t_hat)) - self._t_hat +
                1 / 4. * np.sum(self._gs**2 / (self._ls - self._t_hat)))

    def log_c2(self):
        return self.log_c1() + np.log(1 + self.T())

    def log_c3(self):
        return self.log_c1() + self.T()

    def grad_log_c3(self):
        """
        Returns the gradients of log_c3 wrt lambda = (0, -beta, beta * eta) and gamma = kappa * nu
        """
        d = self._ls - self._t_hat
        g = self._gs
        K2, K3, K4, K5 = (self.Kj_hat(j) for j in range(2, 6))
        # d(log_c3)/dKj
        w = {2: -1 / (2 * K2) - K4 / (4 * K2**3) + 5 * K3**2 / (8 * K2**4),
             3: -5 * K3 / (12 * K2**3),
             4: 1 / (8 * K2**2)}
        # the exponent of c1 is stationary in t, so t_hat only enters through the Kj
        dt = w[2] * K3 + w[3] * K4 + w[4] * K5
        dl = -self._Kj_terms(self._t_hat, 1) + dt * self._Kj_terms(self._t_hat, 2) / K2
        dg = g / (2 * d) - dt * g / (2 * d**2) / K2
        for j, wj in w.items():
            dl -= wj * self._Kj_terms(self._t_hat, j + 1)
            dg += wj * factorial(j) / 2. * g / d**(j + 1)
        inverse = np.argsort(self._order)
        return dl[inverse], dg[inverse]
