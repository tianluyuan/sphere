#!/usr/bin/env python
"""
The algorithms here are partially based on methods described in:
[The Fisher-Bingham Distribution on the Sphere, John T. Kent
Journal of the Royal Statistical Society. Series B (Methodological)
Vol. 44, No. 1 (1982), pp. 71-80 Published by: Wiley
Article Stable URL: http://www.jstor.org/stable/2984712]

The example code in example.py serves not only as an example
but also as a test. It performs some higher level tests but it also
generates example plots if called directly from the shell.
"""

import heapq
import logging
import sys
import warnings

import numpy as np
from scipy.integrate import dblquad
from scipy.optimize import brentq, minimize
from scipy.special import gammaln as LG
from scipy.special import hyp0f1 as H0F1
from scipy.special import hyp1f1 as H1F1
from scipy.special import hyp2f1 as H2F1

from sphere.distribution.saddle import spa

logger = logging.getLogger(__name__)


# helper function
def MMul(A, B):
    return np.matmul(A, B)


def norm(x, axis=None):
    """
    helper function to compute the L2 norm. scipy.linalg.norm is not used because this function does not allow to choose an axis
    """
    if isinstance(x, (list, tuple)):
        x = np.array(x)
    return np.sqrt(np.sum(x * x, axis=axis))


def fb8(theta, phi, psi, kappa, beta, eta=1., alpha=0., rho=0.):
    """
    Generates the FB8 distribution based on the spherical coordinates theta, phi, psi
    with the concentration parameter kappa and the ovalness beta.
    eta, alpha, and rho set the additional three parameters that allow for asymmetric
    distributions.
    """
    gamma1, gamma2, gamma3 = FB8Distribution.spherical_coordinates_to_gammas(
        theta, phi, psi)
    nu = FB8Distribution.spherical_coordinates_to_nu(alpha, rho)
    fdist = FB8Distribution(gamma1, gamma2, gamma3, kappa, beta, eta, nu)
    if fdist.theta == 0.:
        # if theta == 0, phi and psi are degenerate (rotation in phi == rotation in psi)
        # constructor infers phi as 0 and psi to sum of phi and psi
        fdist.phi = phi
        fdist.psi = psi
    if fdist.alpha == 0.:
        # constructor infers rho as 0 if alpha == 0
        fdist.rho = rho
    return fdist


def fb82(gamma1, gamma2, gamma3, kappa, beta, eta=1., nu=None):
    """
    Generates the FB8 distribution using the orthonormal vectors gamma1,
    gamma2 and gamma3, with the concentration parameter kappa and the ovalness beta.
    eta and nu set the additional three parameters that allow for asymmetric
    distributions.
    """
    assert np.abs(np.inner(gamma1, gamma2)) < 1E-10
    assert np.abs(np.inner(gamma2, gamma3)) < 1E-10
    assert np.abs(np.inner(gamma3, gamma1)) < 1E-10
    return FB8Distribution(gamma1, gamma2, gamma3, kappa, beta, eta, nu)


def fb83(A, B, eta=1., nu=None):
    """
    Generates the FB8 distribution using the orthogonal vectors A and B
    where A = gamma1*kappa and B = gamma2*beta (gamma3 is inferred)
    A may have not have length zero but may be arbitrarily close to zero
    B may have length zero however. If so, then an arbitrary value for gamma2
    (orthogonal to gamma1) is chosen

    If B is a symmetric 3x3 matrix instead, A may be any vector and the density is
    proportional to exp(A.x + x.B.x). Then eta and nu are inferred, with eta >= 0 if possible.

    >>> k = fb8(1, 2, 0.5, 20, 30, 0.4, 0.5, 0.3)
    >>> g = k.kappa * k.Gamma.dot(k.nu)
    >>> M = k.beta * (np.outer(k.gamma2, k.gamma2) - k.eta * np.outer(k.gamma3, k.gamma3))
    >>> fb83(g, M)
    fb8(1.00, 2.00, 0.50, 20.00, 30.00, 0.40, 0.50, 0.30)
    >>> # a column vector is not a matrix
    >>> fb83(k.kappa * k.gamma1, k.beta * k.gamma2[:, None])
    fb8(1.00, 2.00, 0.50, 20.00, 30.00, 1.00, 0.00, 0.00)
    """
    if np.shape(B) == (3, 3):
        assert eta == 1. and nu is None, 'eta and nu are inferred from A and B'
        ls, Gamma = np.linalg.eigh(B)
        # such that eta >= 0 if possible
        order = [1, 2, 0] if ls[2] - ls[1] >= ls[1] - ls[0] else [0, 2, 1]
        ls, Gamma = ls[order], Gamma[:, order]
        Gamma[:, :2] *= np.where(np.dot(A, Gamma[:, :2]) < 0, -1, 1)
        Gamma[:, 2] = np.cross(Gamma[:, 0], Gamma[:, 1])
        # not 0 since it is divided by
        kappa, beta = max(norm(A), 1e-300), max(ls[1] - ls[0], 1e-300)
        return FB8Distribution(*Gamma.T, kappa, beta, (ls[0] - ls[2]) / beta, np.dot(A, Gamma) / kappa)
    kappa = norm(A)
    beta = norm(B)
    gamma1 = A / kappa
    if beta == 0.0:
        gamma2 = __generate_arbitrary_orthogonal_unit_vector(gamma1)
    else:
        gamma2 = B / beta
    theta, phi, psi = FB8Distribution.gammas_to_spherical_coordinates(
        gamma1, gamma2)
    gamma1, gamma2, gamma3 = FB8Distribution.spherical_coordinates_to_gammas(
        theta, phi, psi)
    return FB8Distribution(gamma1, gamma2, gamma3, kappa, beta, eta, nu)


def fb84(Gamma, kappa, beta, eta=1., nu=None):
    """
    Generates the fb8 distribution
    """
    gamma1 = Gamma[:, 0]
    gamma2 = Gamma[:, 1]
    gamma3 = Gamma[:, 2]
    return fb82(gamma1, gamma2, gamma3, kappa, beta, eta, nu)


def __generate_arbitrary_orthogonal_unit_vector(x):
    v1 = np.cross(x, np.array([1.0, 0.0, 0.0]))
    v2 = np.cross(x, np.array([0.0, 1.0, 0.0]))
    v3 = np.cross(x, np.array([0.0, 0.0, 1.0]))
    v1n = norm(v1)
    v2n = norm(v2)
    v3n = norm(v3)
    v = [v1, v2, v3][np.argmax([v1n, v2n, v3n])]
    return v / norm(v)


class FB8Distribution:
    minimum_value_for_kappa = 1E-6
    max_cache_size = 10000

    @staticmethod
    def create_matrix_H(theta, phi):
        theta = np.asarray(theta)
        phi = np.asarray(phi)
        _H = np.array([
            [np.cos(theta), -np.sin(theta), np.zeros(theta.shape)],
            [np.sin(theta) * np.cos(phi), np.cos(theta) * np.cos(phi), -np.sin(phi)],
            [np.sin(theta) * np.sin(phi), np.cos(theta) * np.sin(phi), np.cos(phi)]
        ])
        if len(_H.shape) > 2:
            return np.moveaxis(_H, 2, 0)
        else:
            return _H

    @staticmethod
    def create_matrix_Ht(theta, phi):
        return np.swapaxes(FB8Distribution.create_matrix_H(theta, phi), -2, -1)

    @staticmethod
    def create_matrix_K(psi):
        psi = np.asarray(psi)
        zs = np.zeros(psi.shape)
        os = np.ones(psi.shape)
        _K = np.array([
            [os, zs, zs],
            [zs, np.cos(psi), -np.sin(psi)],
            [zs, np.sin(psi), np.cos(psi)]
        ])
        if len(_K.shape) > 2:
            return np.moveaxis(_K, 2, 0)
        else:
            return _K

    @staticmethod
    def create_matrix_Kt(psi):
        return np.swapaxes(FB8Distribution.create_matrix_K(psi), -2, -1)

    @staticmethod
    def create_matrix_Gamma(theta, phi, psi):
        H = FB8Distribution.create_matrix_H(theta, phi)
        K = FB8Distribution.create_matrix_K(psi)
        return MMul(H, K)

    @staticmethod
    def create_matrix_Gammat(theta, phi, psi):
        return np.swapaxes(FB8Distribution.create_matrix_Gamma(theta, phi, psi), -2, -1)

    @staticmethod
    def create_matrix_DH_theta(theta, phi):
        theta = np.asarray(theta)
        phi = np.asarray(phi)
        zs = np.zeros(theta.shape)
        _DH = np.array([
            [-np.sin(theta), -np.cos(theta), zs],
            [np.cos(theta) * np.cos(phi), -np.sin(theta) * np.cos(phi), zs],
            [np.cos(theta) * np.sin(phi), -np.sin(theta) * np.sin(phi), zs]
        ])
        if len(_DH.shape) > 2:
            return np.moveaxis(_DH, 2, 0)
        else:
            return _DH

    @staticmethod
    def create_matrix_DH_phi(theta, phi):
        theta = np.asarray(theta)
        phi = np.asarray(phi)
        zs = np.zeros(theta.shape)
        _DH = np.array([
            [zs, zs, zs],
            [-np.sin(theta) * np.sin(phi), -np.cos(theta) * np.sin(phi), -np.cos(phi)],
            [np.cos(phi) * np.sin(theta), np.cos(theta) * np.cos(phi), -np.sin(phi)]
        ])
        if len(_DH.shape) > 2:
            return np.moveaxis(_DH, 2, 0)
        else:
            return _DH

    @staticmethod
    def create_matrix_DK_psi(psi):
        psi = np.asarray(psi)
        zs = np.zeros(psi.shape)
        _DK = np.array([
            [zs, zs, zs],
            [zs, -np.sin(psi), -np.cos(psi)],
            [zs, np.cos(psi), -np.sin(psi)],
        ])
        if len(_DK.shape) > 2:
            return np.moveaxis(_DK, 2, 0)
        else:
            return _DK

    @staticmethod
    def create_matrix_DGamma_theta(theta, phi, psi):
        return MMul(FB8Distribution.create_matrix_DH_theta(theta, phi), FB8Distribution.create_matrix_K(psi))

    @staticmethod
    def create_matrix_DGamma_phi(theta, phi, psi):
        return MMul(FB8Distribution.create_matrix_DH_phi(theta, phi), FB8Distribution.create_matrix_K(psi))

    @staticmethod
    def create_matrix_DGamma_psi(theta, phi, psi):
        return MMul(FB8Distribution.create_matrix_H(theta, phi), FB8Distribution.create_matrix_DK_psi(psi))

    @staticmethod
    def spherical_coordinates_to_gammas(theta, phi, psi):
        Gamma = FB8Distribution.create_matrix_Gamma(theta, phi, psi)
        gamma1 = Gamma[..., 0]
        gamma2 = Gamma[..., 1]
        gamma3 = Gamma[..., 2]
        return gamma1, gamma2, gamma3

    @staticmethod
    def spherical_coordinates_to_nu(alpha, rho):
        return FB8Distribution.create_matrix_Gamma(
            alpha, rho, np.zeros(np.asarray(alpha).shape))[..., 0]

    @staticmethod
    def gamma1_to_spherical_coordinates(gamma1):
        """
        >>> print(np.isclose(fb8(0, 0, 0, 1, 1, 1, 1e-9, 0.5).alpha, 1e-9, atol=0))
        True
        """
        theta = np.arctan2(np.hypot(gamma1[..., 1], gamma1[..., 2]), gamma1[..., 0])
        phi = np.arctan2(gamma1[..., 2], gamma1[..., 1])
        return theta, phi

    @staticmethod
    def gammas_to_spherical_coordinates(gamma1, gamma2):
        theta, phi = FB8Distribution.gamma1_to_spherical_coordinates(gamma1)
        Ht = FB8Distribution.create_matrix_Ht(theta, phi)
        u = MMul(Ht, gamma2.T.reshape(3, np.asarray(theta).size))
        psi = np.arctan2(u[..., 2, :][0], u[..., 1, :][0])
        return theta, phi, psi

    @staticmethod
    def a_c6_star(j, b, k, m):
        assert b > 0
        v = j + 0.5
        return np.exp(
            np.log(b) * j +
            + LG(j + 0.5) - LG(j + 1) - LG(v + 1))

    @staticmethod
    def a_c8_star(jj, kk, ll, b, k, m, n1, n2, n3, ln_scale=0.):
        assert k > 0
        v = jj + ll + kk + 0.5
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ln_n2 = np.log(n2**2) * ll
            ln_n3 = np.log(n3**2) * kk
            ln_b = np.log(b) * jj

        # prevent issues with log for edge cases
        if n2 == 0.:
            ln_n2[ll == 0] = 0
        if n3 == 0.:
            ln_n3[kk == 0] = 0
        if b == 0.:
            ln_b[jj == 0] = 0
        return np.exp(ln_n2 + ln_n3 + ln_b +
                      np.log(k) * 2 * (ll + kk) -
                      LG(2 * ll + 1) - LG(2 * kk + 1) - LG(jj + 1) +
                      LG(jj + ll + 0.5) + LG(kk + 0.5) - LG(v + 1) -
                      0.5 * np.log(np.pi) + ln_scale)

    def __init__(self, gamma1, gamma2, gamma3, kappa, beta, eta=1., nu=None):
        assert not kappa < 0.
        assert not beta < 0.
        assert not abs(eta) > 1.001
        for gamma in gamma1, gamma2, gamma3:
            assert len(gamma) == 3

        self._gamma1 = np.array(gamma1, dtype=np.float64)
        self._gamma2 = np.array(gamma2, dtype=np.float64)
        self._gamma3 = np.array(gamma3, dtype=np.float64)
        self._kappa = float(kappa)
        self._beta = float(beta)
        # Bingham-Mardia, 4-param, small-circle distribution has eta=-1
        self._eta = float(eta)
        # FB8 param nu
        if nu is None:
            nu = FB8Distribution.spherical_coordinates_to_nu(0, 0)
        self._nu = nu

        self._theta, self._phi, self._psi = FB8Distribution.gammas_to_spherical_coordinates(
            self._gamma1, self._gamma2)
        self._alpha, self._rho = FB8Distribution.gamma1_to_spherical_coordinates(self._nu)

        self._cached_rvs = np.empty((0, 3))
        self._rng = np.random.default_rng()

        # save rvs used to calculated level contours to keep levels self-consistent
        self._level_log_pdf = np.empty((0,))

    @property
    def gamma1(self):
        return self._gamma1

    @property
    def gamma2(self):
        return self._gamma2

    @property
    def gamma3(self):
        return self._gamma3

    @property
    def nu(self):
        return self._nu

    @property
    def kappa(self):
        return self._kappa

    @kappa.setter
    def kappa(self, val):
        self._kappa = val
        self._level_log_pdf = np.empty((0,))
        self._cached_rvs = np.empty((0, 3))

    @property
    def beta(self):
        return self._beta

    @beta.setter
    def beta(self, val):
        self._beta = val
        self._level_log_pdf = np.empty((0,))
        self._cached_rvs = np.empty((0, 3))

    @property
    def eta(self):
        return self._eta

    @eta.setter
    def eta(self, val):
        self._eta = val
        self._level_log_pdf = np.empty((0,))
        self._cached_rvs = np.empty((0, 3))

    @property
    def theta(self):
        return self._theta

    @theta.setter
    def theta(self, val):
        self._theta = np.arccos(np.cos(val))
        self._gamma1, self._gamma2, self._gamma3 = self.Gamma.T
        self._level_log_pdf = np.empty((0,))
        self._cached_rvs = np.empty((0, 3))

    @property
    def phi(self):
        return self._phi

    @phi.setter
    def phi(self, val):
        self._phi = np.arctan2(np.sin(val), np.cos(val))
        self._gamma1, self._gamma2, self._gamma3 = self.Gamma.T
        self._level_log_pdf = np.empty((0,))
        self._cached_rvs = np.empty((0, 3))

    @property
    def psi(self):
        return self._psi

    @psi.setter
    def psi(self, val):
        self._psi = np.arctan2(np.sin(val), np.cos(val))
        self._gamma1, self._gamma2, self._gamma3 = self.Gamma.T
        self._level_log_pdf = np.empty((0,))
        self._cached_rvs = np.empty((0, 3))

    @property
    def alpha(self):
        return self._alpha

    @alpha.setter
    def alpha(self, val):
        self._alpha = np.arccos(np.cos(val))
        self._nu = FB8Distribution.spherical_coordinates_to_nu(
            self._alpha, self._rho)
        self._level_log_pdf = np.empty((0,))
        self._cached_rvs = np.empty((0, 3))

    @property
    def rho(self):
        return self._rho

    @rho.setter
    def rho(self, val):
        self._rho = np.arctan2(np.sin(val), np.cos(val))
        self._nu = FB8Distribution.spherical_coordinates_to_nu(
            self._alpha, self._rho)
        self._level_log_pdf = np.empty((0,))
        self._cached_rvs = np.empty((0, 3))

    @property
    def Gamma(self):
        return self.create_matrix_Gamma(self.theta, self.phi, self.psi)

    @property
    def DGamma_theta(self):
        return self.create_matrix_DGamma_theta(self.theta, self.phi, self.psi)

    @property
    def DGamma_phi(self):
        return self.create_matrix_DGamma_phi(self.theta, self.phi, self.psi)

    @property
    def DGamma_psi(self):
        return self.create_matrix_DGamma_psi(self.theta, self.phi, self.psi)

    @property
    def Dnu_alpha(self):
        return self.create_matrix_DH_theta(self.alpha, self.rho)[..., 0]

    @property
    def Dnu_rho(self):
        return self.create_matrix_DH_phi(self.alpha, self.rho)[..., 0]

    def _nnormalize(self, epsabs=1e-3, epsrel=1e-3):
        """
        Perform numerical integration with dblquad. This function can be used for testing.
        """
        # numerical integration
        k, b, m = self.kappa, self.beta, self.eta
        n1, n2, n3 = self.nu
        return dblquad(
            lambda th, ph: np.sin(th) *
            np.exp(k * (n1 * np.cos(th) + n2 * np.sin(th) * np.cos(ph) + n3 * np.sin(th) * np.sin(ph)) +
                   b * np.sin(th)**2 * (np.cos(ph)**2 - m * np.sin(ph)**2)),
            0., 2. * np.pi, lambda x: 0., lambda x: np.pi,
            epsabs=epsabs, epsrel=epsrel)[0]

    def _normalize(self, cache={}, return_num_iterations=False):  # noqa: B006
        """
        Returns the normalization constant/(2pi) of the FB8 distribution, from the original series.
        Not used by normalize or log_normalize. It overflows for peaked distributions.

        >>> for x in [
        ...     (10, 5, -0.5, 0, 0),
        ...     (0, 20, -1, 0, 0),
        ...     (50, 10, -0.5, 0.5, 0.3),
        ...     (5, 30, 0, 1.2, 2),
        ...     (200, 200, 1, np.pi/2, np.pi/3),
        ... ]:
        ...     f = fb8(0, 0, 0, *x)
        ...     assert np.isclose(2 * np.pi * f._normalize(), f.normalize(), rtol=1e-10, atol=0)
        """
        k, b, m = self.kappa, self.beta, self.eta
        n1, n2, n3 = self.nu
        j = 0

        def a_c6(j, b, k, m):
            v = j + 0.5
            return self.a_c6_star(j, b, k, m) * H0F1(v + 1, k**2 / 4) * H2F1(-j, 0.5, 0.5 - j, -m)

        def a_c8(jj, kk, ll, b, k, m, n1, n2, n3, ln_scale):
            v = jj + ll + kk + 0.5
            z = k * n1
            return (self.a_c8_star(jj, kk, ll, b, k, m, n1, n2, n3, ln_scale) *
                    H0F1(v + 1, z**2 / 4) * H2F1(-jj, kk + 0.5, 0.5 - jj - ll, -m))

        def push_coord(val, coord):
            if coord not in inheap:
                heapq.heappush(hq, (val, coord))
                inheap.add(coord)

        if (k, b, m, n1, n2) not in cache:
            result = 0.
            if b == 0. and k == 0.:
                result = 2
            # FB6 or BM4-with-eta
            # This is faster than the full FB8 sum
            elif n1 == 1. or k == 0.:
                # exact solution (vmF)
                if b == 0.0:
                    result = 2 / k * np.sinh(k)
                else:
                    prev_abs_a = 0
                    while True:
                        js = np.arange(j * 100, (j + 1) * 100)
                        a = a_c6(js, b, k, m)
                        evens = js % 2 == 0
                        if np.any(a[evens] < 0):
                            logger.info('a < 0 for even j, masking. This is due to an inaccuracy in H2F1')
                            # hack around H2F1 inaccuracy
                            a[(evens) & (a < 0)] = 0
                        sa = a.sum()
                        abs_sa = np.abs(a).sum()
                        result += sa
                        if np.isnan(result):
                            logger.warning('Series result is nan')
                            raise RuntimeWarning
                        if np.isinf(result):
                            logger.warning('Series result is infinity')
                            raise RuntimeWarning
                        j += 1
                        if abs_sa < np.abs(result) * 1E-12 and abs_sa <= prev_abs_a:
                            break
                        prev_abs_a = abs_sa
            # FB8
            else:
                args = (b, k, m, n1, n2, n3, 0.)
                if m > 0.:
                    # x3^2 = 1 - x1^2 - x2^2 and swapping x1, x3 avoids terms of alternating sign
                    args = (b * (1 + m), k, -m / (1 + m), n3, n2, n1, -b * m)
                try:
                    approx_argmax = (0, 0, 0)
                    edge = 0
                    step = 2
                    while edge in approx_argmax and step < 16:
                        step *= 2
                        edge = step**2
                        tjs, tks, tls = np.mgrid[0:edge + 1:step,
                                                 0:edge + 1:step,
                                                 0:edge + 1:step]

                        a = a_c8(tjs, tks, tls, *args)
                        approx_argmax = np.asarray(
                            np.unravel_index(np.nanargmax(np.abs(a)),
                                             a.shape)) * step
                    amj, amk, aml = approx_argmax
                    result = 0
                    inheap = {(amj, amk, aml)}
                    hq = []
                    while True:
                        jjs, kks, lls = np.mgrid[
                            max(0, amj - step):amj + step,
                            max(0, amk - step):amk + step,
                            max(0, aml - step):aml + step]
                        a = a_c8(jjs, kks, lls, *args)
                        evens = jjs % 2 == 0
                        if np.any(a[evens] < 0):
                            logger.info('a < 0 for even j, masking. This is due to an inaccuracy in H2F1.')
                        # hack around H2F1 inaccuracy
                        a[(evens) & (a < 0)] = 0
                        sa = a.sum()
                        abs_a = np.abs(a)
                        abs_sa = abs_a.sum()
                        result += sa
                        j += 1
                        if abs_sa < np.abs(result) * 1E-12:
                            break
                        _ = step
                        push_coord(-abs_a[:, :, -2:].sum(), (amj, amk, aml + 2 * step))
                        push_coord(-abs_a[:, -2:, :].sum(), (amj, amk + 2 * step, aml))
                        push_coord(-abs_a[-2:, :, :].sum(), (amj + 2 * step, amk, aml))
                        if 0 < aml - step:
                            push_coord(-abs_a[:, :, :2].sum(), (amj, amk, aml - 2 * step))
                        if 0 < amk - step:
                            push_coord(-abs_a[:, :2, :].sum(), (amj, amk - 2 * step, aml))
                        if 0 < amj - step:
                            push_coord(-abs_a[:2, :, :].sum(), (amj - 2 * step, amk, aml))
                        amj, amk, aml = heapq.heappop(hq)[1]

                    if not result > 0:
                        logger.warning('Series result not positive')
                        raise RuntimeWarning

                except (RuntimeWarning, OverflowError):
                    logger.warning('Series calculation of normalization failed. Attempting numerical integration... ' + self.__repr__())
                    try:
                        # numerical integration
                        result = self._nnormalize() / (2 * np.pi)
                    except RuntimeWarning:
                        result = np.inf
                    j = -1

            cache[k, b, m, n1, n2] = result

        if return_num_iterations:
            return cache[k, b, m, n1, n2], j
        else:
            return cache[k, b, m, n1, n2]

    def _integrate(self, cache={}):  # noqa: B006
        """
        Returns ln(c8), and the means of x and x**2 along (gamma1, gamma2, gamma3)
        """
        key = (self.kappa, self.beta, self.eta, *self.nu)
        if key not in cache:
            while len(cache) >= self.max_cache_size:
                cache.pop(next(iter(cache)))
            cache[key] = spa(self).integrate()
        return cache[key]

    def normalize(self):
        """
        Returns the normalization constant of the FB8 distribution.
        The proportional error may be expected not to be greater than
        1E-10. Overflows for ln(c8) > 709, where log_normalize should be used.


        >>> gamma1 = np.array([1.0, 0.0, 0.0])
        >>> gamma2 = np.array([0.0, 1.0, 0.0])
        >>> gamma3 = np.array([0.0, 0.0, 1.0])
        >>> tiny = FB8Distribution.minimum_value_for_kappa
        >>> bool(np.abs(fb82(gamma1, gamma2, gamma3, tiny, 0.0).normalize() - 4*np.pi) < 4*np.pi*1E-12)
        True
        >>> for kappa in [0.01, 0.1, 0.2, 0.5, 2, 4, 8, 16]:
        ...     print(np.abs(fb82(gamma1, gamma2, gamma3, kappa, 0.0).normalize() - 4*np.pi*np.sinh(kappa)/kappa) < 1E-13*4*np.pi*np.sinh(kappa)/kappa, end=' ')
        ...
        True True True True True True True True 
        """
        return np.exp(self.log_normalize())

    def _approx_log_normalize(self):
        """
        Closed-form approximation for FB6, diverges near kappa = 2 * beta. Not used by log_normalize.

        >>> from itertools import product
        >>> for x in product([0], [0], [0], range(10, 200, 10),
        ...                 range(10, 200, 10),
        ...                 np.linspace(-1, 1, 5), [0], [0]):
        ...    lnorm = np.log(fb8(*x).normalize())
        ...    lnormapprox = fb8(*x)._approx_log_normalize()
        ...    if np.abs(lnorm-lnormapprox)/lnorm > 0.1:
        ...        print(fb8(*x), lnorm, lnormapprox)
        """
        # only valid for FB6 or BM4-with-eta
        assert self.nu[0] == 1 or self.kappa == 0
        k = self.kappa
        b = self.beta
        m = self.eta
        if k > 2 * b:
            lnormalize = np.log(2 * np.pi) + k - np.log(
                (k - 2 * b) * (k + 2 * b * m)) / 2.
        else:
            # normal approximation in z = cos(theta) with correction factor for floating eta
            # correction factor by fixing sin(theta)**2 = (1-k**2/(4*b**2)), corresponding to theta_max
            # Written in terms of 1F1 using A&S (13.1.27) in which
            # I(0, z) = M(1/2, 1, -2z) exp(z)
            _ = k**2 / (4 * b**2)
            z = (1 + m) * b * (1 - _) / 2
            lnormalize = ((np.log(np.pi) - np.log(b)) / 2 + b * (1 + _) +
                          np.log(2 * np.pi) + np.log(H1F1(1 / 2., 1., -2 * z)))

        return lnormalize

    def log_normalize(self):
        """
        Returns the logarithm of the normalization constant.


        >>> print('Overflow edgecase:', fb8(0.67, 1.02, 0.39, 115.42, 615.17, -0.92, 1.15, 0.49).log_normalize().round(9))
        Overflow edgecase: 710.959276424
        >>> from itertools import product
        >>> for x in product([0], [0], [0], [0, 2, 32, 128, 256],
        ...                  [0, 2, 32, 128, 256], np.linspace(-1, 1, 5),
        ...                  np.linspace(0.0, np.pi, 3),
        ...                  np.linspace(0, np.pi/3, 3)):
        ...    lnorm = fb8(*x).log_normalize()
        ...    lnnorm = np.log(fb8(*x)._nnormalize())
        ...    if not np.isclose(lnorm, lnnorm, rtol=0, atol=1e-4):
        ...        print(fb8(*x), round(lnorm, 5), round(lnnorm, 5))
        >>> print('Peaked FB8:', round(float(fb8(0, 0, 0, 1000, 100, 0.5, 0.5, 0.3).log_normalize()), 6))
        Peaked FB8: 1018.768817
        """
        return self._integrate()[0]

    def _grad_log_normalize(self):
        """ Derivative of the log-normalization constant wrt k, b, m, alpha, rho


        >>> def func(x):
        ...     return fb8(0,0,0,*x).log_normalize()
        >>> def grad(x):
        ...     return fb8(0,0,0,*x)._grad_log_normalize()
        >>> from scipy.optimize import check_grad
        >>> from itertools import product
        >>> for x in product([0.0, 16, 32],
        ...                  [0.0, 16, 32], np.linspace(-0.99, 0.99, 3)+1e-5,
        ...                  np.linspace(0, np.pi-1e-3, 3),
        ...                  np.linspace(0, np.pi/3-1e-3, 3)):
        ...     if check_grad(func, grad, x) > 1e-4:
        ...         print(fb8(0,0,0,*x), check_grad(func, grad, x))
        >>> # the rho derivative is odd in rho
        >>> assert np.allclose(grad((20, 5, 0.5, 0.5, 0.3)), grad((20, 5, 0.5, 0.5, -0.3)) * [1, 1, 1, 1, -1])
        """
        # ln(c8) is the cumulant generating function of x and x**2
        _, x, x2 = self._integrate()
        return np.array([self.nu.dot(x),
                         x2[1] - self.eta * x2[2],
                         -self.beta * x2[2],
                         self.kappa * self.Dnu_alpha.dot(x),
                         self.kappa * self.Dnu_rho.dot(x)])

    def max(self):
        """
        Returns the (spherical) coordinates of the maximum of the pdf

        >>> for x in [(4304.8, 4304.8, -0.39, 0.74, -0.79), (5, 80, -1, 1.4, -2), (10, 20, 0.5, np.pi / 2, np.pi / 2),
        ...           (10, 20), (10, 2), (0, 20), (0, 0)]:
        ...     f = fb8(0.15, 1.89, -1.78, *x)
        ...     around = f.spherical_coordinates_to_nu(*f.max()) + np.random.default_rng(1).normal(0, 1e-3, (1000, 3))
        ...     around = np.concatenate([around, np.random.default_rng(1).normal(size=(1000, 3))])
        ...     around /= np.linalg.norm(around, axis=1)[:, None]
        ...     assert np.all(f.log_pdf(around) <= f.log_pdf_max() + 1e-9)
        """
        # the maximum of g * x - l * x**2 with |x| = 1 is at x = g / (2 * (l - t)) for some t <= min(l)
        g = self.kappa * np.asarray(self.nu)
        ls = np.array([0., -self.beta, self.beta * self.eta])
        lowest = np.argmin(ls)
        gaps = ls - ls[lowest]
        used = g != 0

        def excess(d):
            return 1 - 1 / norm(g[used] / (2 * (gaps[used] + d)))

        x = np.zeros(3)
        # d = min(l) - t is bracketed by the terms with zero gap, and by all terms with their gaps set to zero
        lb, ub = norm(g[gaps == 0]) / 2, norm(g) / 2
        if lb == 0 and (not np.any(used) or excess(0) <= 0):
            # nothing pulls x along the lowest axis, so its sign is arbitrary
            x[used] = g[used] / (2 * gaps[used])
            x[lowest] = np.sqrt(max(0, 1 - np.sum(x**2)))
        else:
            d = lb if excess(lb) <= 0 else brentq(excess, lb, 1.001 * ub, xtol=1e-300, rtol=1e-15, maxiter=1000)
            x[used] = g[used] / (2 * (gaps[used] + d))
        x = np.dot(self.Gamma, x / norm(x))
        return FB8Distribution.gamma1_to_spherical_coordinates(x)

    def pdf_max(self, normalize=True):
        return np.exp(self.log_pdf_max(normalize))

    def log_pdf_max(self, normalize=True):
        """
        Returns the maximum value of the log(pdf)
        """
        return self.log_pdf(FB8Distribution.spherical_coordinates_to_nu(
            *self.max()), normalize)

    def pdf(self, xs, normalize=True):
        """
        Returns the pdf of the fb8 distribution for 3D vectors that
        are stored in xs which must be an array of N x 3 or N x M x 3
        N x M x P x 3 etc.

        The code below shows how points in the pdf can be evaluated. An integral is
        calculated using random points on the sphere to determine wether the pdf is
        properly normalized.

        >>> from numpy.random import default_rng
        >>> rng = default_rng(666)
        >>> num_samples = 400000
        >>> xs = rng.normal(0, 1, (num_samples,3))
        >>> xs = np.divide(xs, np.reshape(norm(xs, 1), (num_samples, 1)))
        >>> assert np.abs(4*np.pi*np.average(fb8(1.0, 1.0, 1.0, 4.0,  2.0).pdf(xs)) - 1.0) < 0.01
        >>> assert np.abs(4*np.pi*np.average(fb8(1.0, 2.0, 3.0, 4.0,  2.0).pdf(xs)) - 1.0) < 0.01
        >>> assert np.abs(4*np.pi*np.average(fb8(1.0, 2.0, 3.0, 4.0,  8.0).pdf(xs)) - 1.0) < 0.01
        >>> assert np.abs(4*np.pi*np.average(fb8(1.0, 2.0, 3.0, 16.0, 8.0).pdf(xs)) - 1.0) < 0.01
        """
        return np.exp(self.log_pdf(xs, normalize))

    def log_pdf(self, xs, normalize=True):
        """
        Returns the log(pdf) of the fb8 distribution.
        """
        g1x, g2x, g3x = MMul(self.Gamma.T, np.asarray(xs).T)
        k, b, m = self.kappa, self.beta, self.eta
        ngx = self.nu.dot(np.asarray([g1x, g2x, g3x]))

        f = k * ngx + b * (g2x**2 - m * g3x**2)
        if normalize:
            return f - self.log_normalize()
        else:
            return f

    def _grad_log_pdf(self, xs):
        """
        Returns the gradient of the log(pdf(xs)) over the parameters.
        """
        gx = MMul(self.Gamma.T, np.asarray(xs).T)
        dgx_theta = MMul(self.DGamma_theta.T, np.asarray(xs).T)
        dgx_phi = MMul(self.DGamma_phi.T, np.asarray(xs).T)
        dgx_psi = MMul(self.DGamma_psi.T, np.asarray(xs).T)
        k, b, m = self.kappa, self.beta, self.eta
        ngx = self.nu.dot(gx)

        # f = k * ngx + b * (g2x**2 - m * g3x**2)
        Df_k = ngx
        Df_b = gx[1]**2 - m * gx[2]**2
        Df_m = -b * gx[2]**2
        Df_theta = k * self.nu.dot(dgx_theta) + 2 * b * (gx[1] * dgx_theta[1] - m * gx[2] * dgx_theta[2])
        Df_phi = k * self.nu.dot(dgx_phi) + 2 * b * (gx[1] * dgx_phi[1] - m * gx[2] * dgx_phi[2])
        Df_psi = k * self.nu.dot(dgx_psi) + 2 * b * (gx[1] * dgx_psi[1] - m * gx[2] * dgx_psi[2])
        Df_alpha = k * self.Dnu_alpha.dot(gx)
        Df_rho = k * self.Dnu_rho.dot(gx)
        _ = self._grad_log_normalize()
        return Df_theta, Df_phi, Df_psi, Df_k - _[0], Df_b - _[1], Df_m - _[2], Df_alpha - _[3], Df_rho - _[4]

    def log_likelihood(self, xs):
        """
        Returns the log likelihood for xs.

        >>> f = fb8(1, 2, 0.5, 50, 10)
        >>> xs = f.rvs(10, 1)
        >>> print(np.isclose(f.log_likelihood(xs), np.sum([f.log_likelihood(x) for x in xs])),
        ...       np.allclose(f.grad_log_likelihood(xs), np.sum([f.grad_log_likelihood(x) for x in xs], axis=0)))
        True True
        """
        retval = self.log_pdf(xs)
        return np.sum(retval, axis=-1)

    def grad_log_likelihood(self, xs):
        """
        Returns the gradient of the log likelihood given xs over all 8 parameters.

        >>> def func_llh(x, xs):
        ...     return fb8(*x).log_likelihood(xs)
        >>> def grad_llh(x, xs):
        ...     return fb8(*x).grad_log_likelihood(xs)
        >>> from scipy.optimize import check_grad
        >>> from itertools import product
        >>> xs = np.array([[ 0.72692034, -0.58196172,  0.36456465],
        ...                [ 0.58726806,  0.25163898, -0.76928152],
        ...                [ 0.35595372,  0.77330355,  0.52468902]])
        >>> for x in product([0,1], [-1,0,1], [-1, 0,1], [0.0, 2, 32],
        ...                  [0.0, 2, 32], np.linspace(-0.99, 0.99, 3),
        ...                  np.linspace(0, np.pi-1e-3, 2),
        ...                  np.linspace(0, np.pi/3-1e-3, 2)):
        ...     if check_grad(func_llh, grad_llh, x, xs) > 1:
        ...         print(x, check_grad(func_llh, grad_llh, x, xs))
        """
        gradval = self._grad_log_pdf(xs)
        return [np.sum(_, axis=-1) for _ in gradval]

    def _rvs_helper(self):
        num_samples = 10000
        xs = self._rng.normal(0, 1, (num_samples, 3))
        xs = np.divide(xs, np.reshape(norm(xs, 1), (num_samples, 1)))
        lpvalues = self.log_pdf(xs, normalize=False)
        lfmax = self.log_pdf_max(normalize=False)
        shifted = lpvalues - lfmax
        return xs[self._rng.uniform(0, 1, num_samples) < np.exp(shifted)]

    def rvs(self, n_samples=None, seed=False):
        """
        Returns random samples from the FB8 distribution by rejection sampling.
        May become inefficient for large kappas.

        The returned random samples are 3D unit vectors.
        If n_samples is None then a single sample x is returned with shape (3,)
        If n_samples is an integer value N then N samples are returned in an array with shape (N, 3)

        If seed is None, int, array_like[ints], SeedSequence, BitGenerator, or Generator, the cache
        is reset and fresh random variates will be drawn using numpy.random.default_rng(seed).

        If seed is False, the cache will be used, in conjunction with the last rng state if needed.
        >>> k = fb8(1.0, 2.0, 3.0, 16.0, 8.0)
        >>> assert np.sum(k.rvs(100, 1)-k.rvs(100, 1)) == 0.
        >>> assert np.sum(k.rvs(100, 1)-k.rvs(200, 1)[:100]) == 0.
        >>> assert np.all(k.rvs(100)-k.rvs(100, None))
        >>> assert len(np.unique(k.rvs(10000, 1)[:,0])) == 10000
        """
        num_samples = 1 if n_samples is None else n_samples
        if seed is not False:
            self._rng = np.random.default_rng(seed)
            self._cached_rvs = np.empty((0, 3))
        rvs = self._cached_rvs
        while len(rvs) < num_samples:
            new_rvs = self._rvs_helper()
            rvs = np.concatenate([rvs, new_rvs])
        if n_samples is None:
            self._cached_rvs = rvs[1:]
            return rvs[0]
        else:
            self._cached_rvs = rvs[num_samples:]
            retval = rvs[:num_samples]
            return retval

    def level(self, percentile=50, n_samples=10000, seed=None):
        """
        Returns the -log_pdf level at percentile by generating a set of rvs and their log_pdfs
        """
        if 0 <= percentile < 100:
            curr_len = self._level_log_pdf.size
            if curr_len < n_samples:
                new_rvs = self.rvs(n_samples, seed)
                self._level_log_pdf = -self.log_pdf(new_rvs)
                self._level_log_pdf.sort()
            log_pdf = self._level_log_pdf
            loc = (log_pdf.size - 1) * percentile / 100.
            idx, frac = int(loc), loc - int(loc)
            return log_pdf[idx] + frac * (log_pdf[idx + 1] - log_pdf[idx])
        else:
            print(f'{percentile} percentile out of bounds')
            return np.nan

    def contour(self, percentile=50):
        """
        Returns the (spherical) coordinates that correspond to a contour percentile

        Solution is based on Eq 1.4 (Kent 1982)
        """
        k = self.kappa
        b = self.beta
        m = self.eta
        ln = self.log_normalize()
        lev = self.level(percentile)

        # FB6, exact
        if self.nu[0] == 1.:
            # work in coordinate system x' = Gamma'*x
            # range over which x1 remains real is [-x2_max, x2_max]
            # assume -1 < m < 1
            x2_max = min(
                np.abs(
                    np.sqrt(k**2 + 4 * b * m * (b * m - lev + ln)) / (
                        2 * np.sqrt(m * (1 + m)) * b)),
                1)
            if np.isnan(x2_max):
                x2_max = 1
            x2 = np.linspace(-x2_max, x2_max, 10000)
            if m == 0. or b == 0.:
                x1_0 = -(lev - ln + b * x2**2) / k
                x1_1 = x1_0
            else:
                x1_0 = (-k + np.sqrt(k**2 + 4 * m * b * (m * b - lev +
                                                         ln - (1 + m) * b * x2**2))) / (2 * b * m)
                x1_1 = (-k - np.sqrt(k**2 + 4 * m * b * (m * b - lev +
                                                         ln - (1 + m) * b * x2**2))) / (2 * b * m)
            x3_0 = np.sqrt(1 - x1_0**2 - x2**2)
            x3_1 = np.sqrt(1 - x1_1**2 - x2**2)
            x2 = np.concatenate([x2, -x2, x2, -x2])
            x1 = np.concatenate([x1_0, x1_0, x1_1, x1_1])
            x3 = np.concatenate([x3_0, -x3_0, x3_1, -x3_1])

            # Since Kent distribution is well-defined for points not on a sphere,
            # possible solutions for L=-log_pdf(kent) extend beyond surface of
            # sphere. For the contour evaluation, only use points that lie on sphere.
            ok = x1**2 + x2**2 <= 1
            x123 = np.asarray((x1[ok], x2[ok], x3[ok]))

            # rotate back into x coordinates
            x = np.dot(self.Gamma, x123).T
        # FB8 approximate
        else:
            npts = 10000
            rvs = self.rvs(npts)
            x = rvs[np.argsort(np.abs(lev + self.log_pdf(rvs)))[:200]]
        return FB8Distribution.gamma1_to_spherical_coordinates(x)

    def __repr__(self):
        return f'fb8({self.theta:.2f}, {self.phi:.2f}, {self.psi:.2f}, {self.kappa:.2f}, {self.beta:.2f}, {self.eta:.2f}, {self.alpha:.2f}, {self.rho:.2f})'


def kent_me(xs):
    """
    Generates and returns a FB8Distribution based on a FB5 (Kent) moment estimation.

    >>> # equal spread in all directions
    >>> phis = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    >>> k = kent_me(FB8Distribution.spherical_coordinates_to_nu(np.full(40, 0.5), phis))
    >>> assert np.allclose(k.gamma1, [1, 0, 0]) and np.isclose(k.beta, 0)
    """
    lenxs = len(xs)
    xbar = np.average(xs, 0)  # average direction of samples from origin
    # dispersion (or covariance) matrix around origin
    S = np.average(xs.reshape((lenxs, 3, 1)) * xs.reshape((lenxs, 1, 3)), 0)
    # has unit length and is in the same direction and parallel to xbar
    # or any direction if the samples cancel out
    gamma1 = xbar / norm(xbar) if np.any(xbar) else np.array([1., 0., 0.])
    theta, phi = FB8Distribution.gamma1_to_spherical_coordinates(gamma1)

    H = FB8Distribution.create_matrix_H(theta, phi)
    Ht = FB8Distribution.create_matrix_Ht(theta, phi)
    B = MMul(Ht, MMul(S, H))

    # eigh keeps the axes perpendicular if the eigenvalues, in ascending order, are equal
    _, eigvects = np.linalg.eigh(B[1:, 1:])
    K = np.diag([1.0, 1.0, 1.0])
    # the sign is arbitrary, and chosen to keep psi the same as with scipy.linalg.eig
    K[1:, 1:] = -eigvects[:, ::-1]

    G = MMul(H, K)
    Gt = np.swapaxes(G, -2, -1)
    T = MMul(Gt, MMul(S, G))

    r1 = norm(xbar)
    t22, t33 = T[1, 1], T[2, 2]
    r2 = t22 - t33

    # kappa and beta can be estimated but may not lie outside their permitted ranges
    min_kappa = FB8Distribution.minimum_value_for_kappa
    kappa = max(min_kappa, 1.0 / (2.0 - 2.0 * r1 - r2) +
                1.0 / (2.0 - 2.0 * r1 + r2))
    beta = 0.5 * (1.0 / (2.0 - 2.0 * r1 - r2) - 1.0 / (2.0 - 2.0 * r1 + r2))

    return fb84(G, kappa, beta)


def __fb8_mle_output1(k_me, callback):
    print()
    print("******** Maximum Likelihood Estimation ********")
    print("Initial estimates are:")
    print("theta =", k_me.theta)
    print("phi   =", k_me.phi)
    print("psi   =", k_me.psi)
    print("kappa =", k_me.kappa)
    print("beta  =", k_me.beta)
    print("eta   =", k_me.eta)
    print("alpha =", k_me.alpha)
    print("rho   =", k_me.rho)
    print("******** Starting the Gradient Descent ********")
    print("[iteration]   fb8(theta, phi, psi, kappa, beta, eta, alpha, rho)   -L")


def fb8_mle(xs, verbose=False, return_intermediate_values=False, warning='warn', fb5_only=False):
    """
    Generates a FB8Distribution fitted to xs using maximum likelihood estimation
    For a first approximation kent_me() is used. The function
    -k.log_likelihood(xs)/len(xs) (where k is an instance of FB8Distribution) is
    minimized. If fb5_only=True, only a Kent distribution is fitted.

    Input:
      - xs: values on the sphere to be fitted by MLE, ordering is (z, x, y)
      - verbose: if True, output is given for every step
      - return_intermediate_values: if true the values of all intermediate steps
        are returned as well
      - warning: choices are
        - "warn": issues any warning via warning.warn
        - a file object: which results in any warning message being written to a file
          (e.g. stdout)
        - "none": or any other value for this argument results in no warnings to be issued
      - fb5_only: perform fit to Kent distribution only
    Output:
      - an instance of the fitted FB8Distribution
    Extra output:
      - if return_intermediate_values is specified then
      a tuple is returned with the FB8Distribution argument as the first element
      and containing the extra requested values in the rest of the elements.

    >>> # an arc, a narrow crescent and an ellipse
    >>> for x in [(1.3, 1, -1, 5, 80, -0.9, 1.4, -2), (0.9, -0.4, -0.5, 50, 1000, -0.7, 0.1, -1.4), (1, 2, 0.5, 50, 15)]:
    ...     truth = fb8(*x)
    ...     xs = truth.rvs(1000, 2)
    ...     fit5, fit8 = fb8_mle(xs, fb5_only=True), fb8_mle(xs)
    ...     assert fit8.log_likelihood(xs) >= max(truth.log_likelihood(xs), fit5.log_likelihood(xs))
    >>> # the gradient vanishes at the maximum of a peaked FB5
    >>> xs = fb8(1, 2, 0.5, 1e3, 400).rvs(1000, 4)
    >>> k = fb8_mle(xs, fb5_only=True)
    >>> print(np.allclose(k.kappa * np.array(k.grad_log_likelihood(xs)[3:5]), 0, atol=0.5))
    True
    >>> # a ring that needs the FB8, peaked data, and data for which the FB5 is a vMF
    >>> for x in [(1, 2, 0.5, 20, 100, -0.8, 1.2, 1), (1, 2, 0.5, 1e3, 400), (1, 2, 0.5, 50, 0)]:
    ...     xs = fb8(*x).rvs(300, 2)
    ...     k = fb8_mle(xs, warning=sys.stdout)
    ...     params = np.array([k.theta, k.phi, k.psi, k.kappa, k.beta, k.eta, k.alpha, k.rho])
    ...     # at the maximum small changes of any parameter do not help
    ...     change = 1e-2 / np.sqrt(k.kappa + k.beta) * np.concatenate([np.eye(8), -np.eye(8)])
    ...     print(bool(np.all(np.isfinite(params))),
    ...           max(fb8(*_).log_likelihood(xs) for _ in params + change if abs(_[5]) <= 1) < k.log_likelihood(xs) + 1e-6)
    True True
    True True
    True True
    >>> # squares around an axis, for which kent_me gives beta = 0
    >>> xs = np.array([(x, *_) for x in (0.8, 0.6, 0, -0.6) for _ in np.sqrt(1 - x**2) * np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])])
    >>> print(np.isclose(kent_me(xs).beta, 0),
    ...       fb8_mle(xs, warning=sys.stdout).log_likelihood(xs) > fb8_mle(xs, fb5_only=True).log_likelihood(xs))
    True True
    >>> # the corners of a cube cancel out, and the best fit is uniform
    >>> xs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, 8).T / np.sqrt(3)
    >>> print(np.allclose(np.average(xs, 0), 0), np.allclose(fb8_mle(xs, warning=sys.stdout).pdf(xs), 1 / (4 * np.pi)))
    True True
    """
    lenxs = len(xs)

    # callback for keeping track of the values
    keep_values = verbose or return_intermediate_values
    intermediate_values = []
    def callback(x):
        kx = fb8(*x)
        minusL = -kx.log_likelihood(xs)
        imv = intermediate_values
        imv.append((x, minusL))
        if verbose:
            print(len(imv), kx, minusL)

    # first get estimated moments
    k_me = kent_me(xs)
    theta, phi, psi, kappa, beta = k_me.theta, k_me.phi, k_me.psi, k_me.kappa, k_me.beta

    # here the mle is done
    x_start = np.array([theta, phi, psi, kappa, beta])

    if verbose:
        __fb8_mle_output1(fb8(*x_start), callback)
    if fb5_only:
        # constrain kappa, beta >= 0 and 2*beta <= kappa for FB5 (Kent 1982)
        # kappa, beta >= 0 are bounds since SLSQP can slightly violate constraints
        cons = ({"type": "ineq",
                 "fun": lambda x: x[3] - 2 * x[4]},)
        # units in which the parameters vary about equally, 1 / sqrt(kappa) is the width of the data
        unit = max(kappa, 1.)
        scale = np.array([1 / np.sqrt(unit), 1 / np.sqrt(unit), 1., unit, unit])

        # method that generates the minus L to be minimized, and its gradient
        # x * scale = theta phi psi kappa beta
        def minus_log_likelihood(x):
            if np.any(np.isnan(x)) or x[3] < 0 or x[4] < 0:
                return np.inf, np.zeros(len(x))

            k = fb8(*x * scale)
            return -k.log_likelihood(xs) / lenxs, -np.asarray(k.grad_log_likelihood(xs)[:len(x)]) * scale / lenxs

        all_values = minimize(minus_log_likelihood,
                              x_start / scale,
                              jac=True,
                              method="SLSQP",
                              # jac has the wrong sign for d/dtheta outside [0, pi]
                              bounds=[(0, np.pi / scale[0]), (None, None), (None, None), (0, None), (0, None)],
                              constraints=cons,
                              callback=(lambda x: callback(x * scale)) if keep_values else None,
                              options={"disp": False, "ftol": 1e-09,
                                       "maxiter": 100})
        all_values.x = all_values.x * scale
    else:
        # -ln(L) is convex in the coefficients of these features of x, so that there is a single minimum
        x = np.transpose(xs)
        features = np.array([*x, x[1]**2 - x[0]**2, x[2]**2 - x[0]**2, x[0] * x[1], x[0] * x[2], x[1] * x[2]])
        average = np.average(features, 1)
        # scale the features to have unit covariance, smaller eigenvalues amplify rounding errors
        ls, axes = np.linalg.eigh(np.cov(features))
        scale = (axes / np.sqrt(np.maximum(ls, 1e-9 * ls[-1]))).T

        def to_fb8(p):
            """ FB8 with a density proportional to exp(p.features) """
            _ = p.dot(scale)
            M = np.diag([-_[3] - _[4], _[3], _[4]])
            M[[0, 0, 1], [1, 2, 2]] = M[[1, 2, 2], [0, 0, 1]] = _[5:] / 2
            return fb83(_[:3], M)

        def to_params(p):
            k = to_fb8(p)
            return np.array([k.theta, k.phi, k.psi, k.kappa, k.beta, k.eta, k.alpha, k.rho])

        def value_and_grad(p):
            k = to_fb8(p)
            _, E_x, E_x2 = k._integrate()
            # off-diagonal terms from the invariance of the integral under rotations of x
            g, ls = k.kappa * k.nu, k.beta * np.array([0, 1, -k.eta])
            E_xx = np.diag(E_x2) + (np.outer(g, E_x) - np.outer(E_x, g)) / (2 * (ls - ls[:, None]) + np.eye(3))
            E_x, E_xx = k.Gamma.dot(E_x), MMul(k.Gamma, MMul(E_xx, k.Gamma.T))
            expectation = np.array([*E_x, E_xx[1, 1] - E_xx[0, 0], E_xx[2, 2] - E_xx[0, 0],
                                    E_xx[0, 1], E_xx[0, 2], E_xx[1, 2]])
            return -k.log_likelihood(xs) / lenxs, scale.dot(expectation - average)

        # traceless, since adding a constant to the diagonal does not change the density
        # beta > 0, since the off-diagonal terms are 0 / 0 if ls are equal
        M = max(beta, 1e-6 * kappa) * (np.outer(k_me.gamma2, k_me.gamma2) - np.outer(k_me.gamma3, k_me.gamma3))
        p_start = np.array([*k_me.kappa * k_me.gamma1, M[1, 1], M[2, 2], 2 * M[0, 1], 2 * M[0, 2], 2 * M[1, 2]])
        p_start = np.linalg.solve(scale.T, p_start)
        all_values = minimize(value_and_grad,
                              p_start,
                              jac=True,
                              method="SLSQP",
                              callback=(lambda p: callback(to_params(p))) if keep_values else None,
                              options={"ftol": 1e-12, "maxiter": 3000})
        all_values.x = to_params(all_values.x)
    if not all_values.success:
        warning_message = all_values.message
        if warning == "warn":
            warnings.warn(warning_message, RuntimeWarning)
        if hasattr(warning, "write"):
            warning.write("Warning: " + warning_message + "\n")

    k = (fb8(*all_values.x),)
    if return_intermediate_values:
        k += (intermediate_values,)
    if len(k) == 1:
        k = k[0]
    return k


if __name__ == "__main__":
    __doc__ += """
>>> import numpy as np
>>> from sphere.example import test_example_normalization, test_example_mle, test_example_mle2
>>> test_example_normalization(gridsize=10)
Calculating the matrix M_ij of values that can be calculated: kappa=100.0*i+1, beta=100.0*j+1
with eta=1.0, alpha=0.0, rho=0.0
Calculating normalization factor for combinations of kappa and beta:
log_normalize(kappa, beta):
   2.8   97.9  197.2  296.8  396.5  496.3  596.1  695.9  795.8  895.7
  98.2  123.3  209.9  305.3  402.9  501.4  600.3  699.6  799.0  898.5
 197.5  198.7  247.6  330.4  421.7  516.5  612.9  710.4  808.4  906.9
 297.1  297.4  310.3  372.2  453.1  541.5  633.8  728.3  824.1  920.8
 396.8  397.0  398.2  430.6  496.9  576.6  663.0  753.3  846.0  940.3
 496.6  496.7  497.1  505.9  553.2  621.7  700.6  785.5  874.2  965.4
 596.4  596.5  596.7  597.9  622.1  676.7  746.5  824.9  908.6  996.0
 696.3  696.3  696.5  696.9  703.6  741.8  800.7  871.3  949.3 1032.1
 796.2  796.2  796.3  796.6  797.7  817.0  863.3  925.0  996.2 1073.8
 896.0  896.1  896.1  896.3  896.8  902.2  934.2  985.7 1049.4 1121.1

>>> test_example_normalization(gridsize=10,alpha=0.5)
Calculating the matrix M_ij of values that can be calculated: kappa=100.0*i+1, beta=100.0*j+1
with eta=1.0, alpha=0.5, rho=0.0
Calculating normalization factor for combinations of kappa and beta:
log_normalize(kappa, beta):
   2.8   98.0  197.3  296.9  396.6  496.4  596.2  696.1  795.9  895.8
  98.4  161.1  253.6  350.5  448.8  547.7  646.9  746.4  845.9  945.5
 197.8  243.9  323.8  414.6  509.4  606.0  703.7  801.9  900.6  999.5
 297.4  335.6  403.4  486.7  576.8  670.2  765.5  862.0  959.3 1057.2
 397.1  431.1  489.6  565.2  649.8  739.4  831.9  926.2 1021.8 1118.2
 496.9  528.4  580.0  648.5  727.6  813.0  902.2  994.0 1087.6 1182.4
 596.7  626.6  673.1  735.5  809.3  890.3  976.2 1065.2 1156.5 1249.4
 696.5  725.3  768.2  825.4  894.1  970.9 1053.2 1139.4 1228.3 1319.2
 796.4  824.4  864.4  917.4  981.6 1054.3 1133.1 1216.3 1302.6 1391.4
 896.3  923.7  961.5 1011.0 1071.2 1140.0 1215.4 1295.5 1379.3 1465.9

A test to ensure that the vectors gamma1 ... gamma3 are orthonormal
>>> ks = [
...   fb8(0.0,      0.0,      0.0,    20.0, 0.0),
...   fb8(-0.25*np.pi, -0.25*np.pi, 0.0,    20.0, 0.0),
...   fb8(-0.25*np.pi, -0.25*np.pi, 0.0,    20.0, 5.0),
...   fb8(0.0,      0.0,      0.5*np.pi, 10.0, 7.0),
...   fb8(0.0,      0.0,      0.5*np.pi, 0.1,  0.0),
...   fb8(0.0,      0.0,      0.5*np.pi, 0.1,  0.1),
...   fb8(0.0,      0.0,      0.5*np.pi, 0.1,  8.0),
...   fb8(0.0,      0.0,      0.5*np.pi, 0.1,  0.1, 1.0, 0.25*np.pi,        0.0),
...   fb8(0.0,      0.0,      0.5*np.pi, 0.1,  1.0, 0.7, 0.25*np.pi, 0.25*np.pi),
... ]
>>> pdf_values = [
...   3.18309886184,
...   0.00909519370,
...   0.09865564569,
...   0.59668931662,
...   0.08780030026,
...   0.08768344462,
...   0.00063128997,
...   0.08514958622,
...   0.06990920060
... ]
>>> for k in ks:
...   assert(np.abs(np.sum(k.gamma1 * k.gamma2)) < 1E-14)
...   assert(np.abs(np.sum(k.gamma1 * k.gamma3)) < 1E-14)
...   assert(np.abs(np.sum(k.gamma3 * k.gamma2)) < 1E-14)
...   assert(np.abs(np.sum(k.gamma1 * k.gamma1) - 1.0) < 1E-14)
...   assert(np.abs(np.sum(k.gamma2 * k.gamma2) - 1.0) < 1E-14)
...   assert(np.abs(np.sum(k.gamma3 * k.gamma3) - 1.0) < 1E-14)

A test to ensure that the pdf() and the pdf_max() are calculated
correctly.
>>> from numpy.random import default_rng
>>> rng = default_rng(808)
>>> for k, pdf_value in zip(ks, pdf_values):
...   assert np.abs(k.pdf(np.array([1.0, 0.0, 0.0])) - pdf_value) < 1E-8
...   assert np.abs(k.log_pdf(np.array([1.0, 0.0, 0.0])) - np.log(pdf_value)) < 1E-8
...   num_samples = 100000
...   xs = rng.normal(0, 1,(num_samples, 3))
...   xs = np.divide(xs, np.reshape(norm(xs, 1), (num_samples, 1)))
...   values = k.pdf(xs, normalize=False)
...   fmax = k.pdf_max(normalize=False)
...   assert np.all(values <= fmax)
...   assert np.any(values > fmax*0.999)
...   values = k.pdf(xs)
...   fmax = k.pdf_max()
...   assert np.all(values <= fmax)
...   assert np.any(values > fmax*0.999)

These are tests to ensure that the coordinate transformations are done correctly
that the functions that generate instances of FB8Distribution are consistent and
that the derivatives are calculated correctly. In addition some more orthogonality
testing is done.

>>> from distribution import *
>>> def test_orth(k):
...   # a bit more orthonormality testing for good measure
...   assert(np.abs(np.sum(k.gamma1 * k.gamma2)) < 1E-14)
...   assert(np.abs(np.sum(k.gamma1 * k.gamma3)) < 1E-14)
...   assert(np.abs(np.sum(k.gamma3 * k.gamma2)) < 1E-14)
...   assert(np.abs(np.sum(k.gamma1 * k.gamma1) - 1.0) < 1E-14)
...   assert(np.abs(np.sum(k.gamma2 * k.gamma2) - 1.0) < 1E-14)
...   assert(np.abs(np.sum(k.gamma3 * k.gamma3) - 1.0) < 1E-14)
...
>>> # generating some specific boundary values and some random values
>>> from functools import partial
>>> upi, u2pi = partial(rng.uniform, 0, np.pi), partial(rng.uniform, -np.pi, 2*np.pi)
>>> thetas, phis, psis = list(upi(925)), list(u2pi(925)), list(u2pi(925))
>>> for a in (0.0, 0.5*np.pi, np.pi):
...   for b in (-np.pi, -0.5*np.pi, 0, 0.5*np.pi, np.pi):
...     for c in (-np.pi, -0.5*np.pi, 0, 0.5*np.pi, np.pi):
...       thetas.append(a)
...       phis.append(b)
...       psis.append(c)
...
>>> # testing consintency of angles (specifically kent())
>>> for theta, phi, psi in zip(thetas, phis, psis):
...   k = fb8(theta, phi, psi, 1.0, 1.0)
...   assert np.abs(theta - k.theta) < 1E-12
...   a = np.abs(phi - k.phi)
...   b = np.abs(psi - k.psi)
...   if theta != 0 and theta != np.pi:
...     assert a < 1E-12 or np.abs(a-2*np.pi) < 1E-12
...     assert b < 1E-12 or np.abs(b-2*np.pi) < 1E-12
...   test_orth(k)
...
>>> # testing consistency of gammas and consistency of back and forth
>>> # calculations between gammas and angles (specifically fb82(), fb83() and fb84())
>>> kappas = rng.normal(0, 2, 1000)**2
>>> betas = rng.normal(0, 2, 1000)**2
>>> for theta, phi, psi, kappa, beta in zip(thetas, phis, psis, kappas, betas):
...   gamma1, gamma2, gamma3 = FB8Distribution.spherical_coordinates_to_gammas(theta, phi, psi)
...   theta, phi, psi = FB8Distribution.gammas_to_spherical_coordinates(gamma1, gamma2)
...   gamma1a, gamma2a, gamma3a = FB8Distribution.spherical_coordinates_to_gammas(theta, phi, psi)
...   assert np.all(np.abs(gamma1a-gamma1) < 1E-12)
...   assert np.all(np.abs(gamma2a-gamma2) < 1E-12)
...   assert np.all(np.abs(gamma3a-gamma3) < 1E-12)
...   k2 = fb82(gamma1, gamma2, gamma3, kappa, beta)
...   assert np.all(np.abs(gamma1 - k2.gamma1) < 1E-12)
...   assert np.all(np.abs(gamma2 - k2.gamma2) < 1E-12)
...   assert np.all(np.abs(gamma3 - k2.gamma3) < 1E-12)
...   A = gamma1*kappa
...   B = gamma2*beta
...   k3 = fb83(A, B)
...   assert np.all(np.abs(gamma1 - k3.gamma1) < 1E-12)
...   assert np.all(np.abs(gamma2 - k3.gamma2) < 1E-12)
...   assert np.all(np.abs(gamma3 - k3.gamma3) < 1E-12)
...   test_orth(k)
...   gamma = np.array([
...     [gamma1[0], gamma2[0], gamma3[0]],
...     [gamma1[1], gamma2[1], gamma3[1]],
...     [gamma1[2], gamma2[2], gamma3[2]],
...   ])
...   k4 = fb84(gamma, kappa, beta)
...   assert np.all(k2.gamma1 == k4.gamma1)
...   assert np.all(k2.gamma2 == k4.gamma2)
...   assert np.all(k2.gamma3 == k4.gamma3)
...
>>> # testing special case for B with zero length (fb83())
>>> for theta, phi, psi, kappa, beta in zip(thetas, phis, psis, kappas, betas):
...   gamma1, gamma2, gamma3 = FB8Distribution.spherical_coordinates_to_gammas(theta, phi, psi)
...   A = gamma1*kappa
...   B = gamma2*0.0
...   k = fb83(A, B)
...   assert np.all(np.abs(gamma1 - k.gamma1) < 1E-12)
...   test_orth(k)

>>> # testing property handlers and cache
>>> for k in ks:
...    G = k.Gamma
...    for attr in 'theta phi psi kappa beta eta alpha rho'.split():
...      curr = k.__getattribute__(attr)
...      k.__setattr__(attr, curr*rng.uniform(0,1))
...      test_orth(k)
...      _ = k.rvs()
...      assert len(k._cached_rvs) > 0
...      k.__setattr__(attr, curr)
...      test_orth(k)

>>> for _ in range(10):
...    test_example_mle(seed=_)
>>> assert test_example_mle2(300)
Testing various combinations of kappa and beta for 300 samples.
MSE of ME is higher than 0.65 times the MLE for beta/kappa < 0.3
MSE of ME is higher than MLE for beta/kappa >= 0.3
MSE of ME is five times higher than MLE for beta/kappa > 0.5
"""

    import doctest
    sys.exit(doctest.testmod(optionflags=doctest.ELLIPSIS, raise_on_error=False)[0])
