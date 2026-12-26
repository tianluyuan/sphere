26 Dec 2026 v1.4.0
-----------------
`fb8_mle` now fits in terms of `g` and `M`, where the density is proportional to `exp(g.x + x.M.x)`. This ensures the negative log likelihood is convex, so there are no local optima. A single fit that starts from `kent_me` replaces the previous sequence of FB5, FB6 and FB8 fits. For simulated datasets of 1000 points it takes a few ms instead of about half a second; previously 20% of the fits ended up with log-likelihood 0.1 or more below the optimum. For extremely peaked data, `kappa` of about 1e5 and above, rounding errors can still stop the fit slightly early.

`fb83` now also accepts `g` and `M`, with a symmetric 3x3 matrix as its second argument.

Fix the calculation of theta and alpha from vectors, which rounded angles below about 1e-8 to 0 or 1.5e-8. This only matters for extremely peaked distributions.

The FB5 fit, `fb8_mle(xs, fb5_only=True)`, scales its parameters by their expected size, which helps the minimization for peaked data.

Fix an `AssertionError` in `kent_me` and `fb8_mle` for data with a mean of exactly zero, e.g. the corners of a cube.

23 Dec 2026 v1.3.1
-----------------
Fix a loss of precision of the original series, `FB8Distribution._normalize`, for certain parameter regions with `eta > 0`. The alternating series can be avoided by substituting `x3**2 = 1 - x1**2 - x2**2` and swapping `x1` and `x3`. This does not affect `normalize` or `log_normalize`, which now use the contour integral.

22 Dec 2026 v1.3.0
-----------------
Calculate the normalization with a contour integral, `spa.integrate`, for all FB8 parameters. The previous series lost precision for `eta > 0`, e.g. by 48 in `log_normalize` for `fb8(0, 0, 0, 256, 128, 1, np.pi/2, np.pi/3)`, and overflowed for peaked distributions. It remains available as `FB8Distribution._normalize`, with `a_c6_star` and `a_c8_star`, but is no longer used. Neither are the numerical integration, closed-form FB6 approximation and finite differences that it fell back to.

Gradients are calculated along with the normalization, and are now also used in the FB5 fit. The derivative wrt `rho` no longer has the wrong sign if the gradient at `-rho` was cached.

The FB8 fit in `fb8_mle` tries two more starting points, for ring-like data, and has a tighter tolerance. It less often ends in a poor local optimum, but takes about three times as long as without these changes.

The FB6 and FB8 fits scale `kappa` and `beta` by their starting values. Previously they often did not move from these for peaked distributions.

Fix an `AssertionError` in `kent_me` and `fb8_mle` for data that are spread equally in all directions around the mean, e.g. evenly spaced points on a circle.

Calculate `FB8Distribution.max` with a root search instead of a grid scan and minimization. It is more precise, faster, and no longer gives warnings for peaked distributions. This also speeds up `rvs`, `level` and `contour`.

Fix `spa` for FB8, which had a wrong term unless `alpha = 0`, and its use of the removed `np.math`.

Changes in behavior:
- `normalize` returns `inf` with a `RuntimeWarning` if the result exceeds the largest float, i.e. `log_normalize` above 709. Use `log_normalize` instead.
- `normalize` no longer takes `return_num_iterations`. Use `_normalize(return_num_iterations=True)` for the original series.
- `test_example_normalization` prints `log_normalize` instead of the number of iterations.

28 Jul 2026 v1.2.9
-----------------
Code cleanups for ruff 0.16. Log messages now go to the `sphere.distribution.distribution` logger instead of the root logger. Test the example on all platforms, with a slightly looser tolerance, and on Python 3.13.

22 Sep 2025 v1.2.8
-----------------
Fix `FB8Distribution.max` for `alpha != 0`, which raised a `TypeError` since v1.2.7, and add tests for it. This also affected `rvs`, `level` and `contour`. Switch to trusted publishing on PyPI.

1 Apr 2025 v1.2.7
-----------------
Code cleanups, removing unused imports and switching out pylab import. Specify bare-minimum version requirements for dependencies. Drop Python 3.8.

11 Nov 2024 v1.2.6
-----------------
Switch build to use `pyproject.toml`, include only package directory. Updates to tests for numpy 2.0. Some housekeeping (since v1.2.2).

6 Feb 2022 v1.2.2
-----------------
Decrease `ftol` used by the FB5 minimizer. Previously, for some test cases when the initial seed (moment estimate) is close to optimal the SLSQP minimizer did not find an improved solution.

5 Feb 2022 v1.2.1
-----------------
Update rng seed handling to allow the `rvs` method to take an optional seed. By default, `seed=False` which preserves the previous caching behavior. Passing a seed will clear the cache and generate new/reproducible rvs.

24 Jan 2022 v1.1.2
-----------------
Fix a bug where `OverflowError` would not be caught properly in `normalize` for normalization edge cases near float max.

13 May 2021 v1.1.1
-----------------
Patch an edge case in `FB8Distribution.contour` calculation when `beta` is 0.

9 May 2021 v1.1.0
-----------------
Faster implementation of the FB8 normalization calculation using `heapq`. The idea is to first run an increasingly coarser grid search over the indices to find the approximate-maximum summand, then start with a 3D cube around that point. Contributions from its six sides and their next-step coordinates are placed in a heap such that the next-largest contribution is summed next.

27 Oct 2020 v1.0.1
------------------
Optimize series summations by reducing repeated special function calls. Fix a bug and catch an edge.

26 Oct 2020 v1.0.0
------------------
Implement gradient calculations for mle fitting. This includes series computation of derivatives of the FB8 normalization wrt its parameters.

24 Oct 2020 v0.3.0
------------------
Minor optimizations by switching to `np.mgrid` and `np.moveaxis`.

10 Oct 2020 v0.2.3
------------------
Run Travis.ci tests for multiple python versions. Updates and additions to example scripts in `paper/fig.py`

29 Nov 2019 v0.2.1
------------------
Python 3 support.

19 Jun 2019 v0.2.0
------------------
Implement series calculation for FB8 normalization and make that the default. Fall back is numerical integration. A closed form approximation for the FB6 normalization constant is also implemented, which allows for computing the log-pdf for large values of kappa and beta.

12 May 2019 v0.1.0
------------------
First working version with FB8 distribution implemented. Its normalization constant is computed using numerical integration.
