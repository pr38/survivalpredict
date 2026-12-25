from itertools import permutations

import numpy as np
import pytest

from ..estimators import CoxProportionalHazard


@pytest.mark.parametrize("solver", ["newton", "adaptive_newton", "BFGS", "L-BFGS-B"])
@pytest.mark.parametrize("times_start", [None, np.zeros(6, dtype=np.int64)])
def test_efron_therneau(solver, times_start):
    # Test data 1 of T. Therneau, "Software validation", vignette of the R package
    # survival, https://cran.r-project.org/web/packages/survival/vignettes/validate.pdf
    X = np.array([[1.0], [1.0], [1.0], [0.0], [0.0], [0.0]])
    times = np.array([1, 1, 6, 6, 8, 9])
    events = np.array([True, False, True, True, False, True])

    est = CoxProportionalHazard(ties="efron", solver=solver)
    est.fit(X, times, events, times_start=times_start)

    # section 3.2; Breslow ties give 1.475285
    np.testing.assert_allclose(est.coef_, 1.676857, atol=1e-4)


def test_efron_does_not_depend_on_row_order():
    X = np.array([[1.0], [1.0], [1.0], [0.0], [1.0], [0.0], [0.0]])
    times = np.array([1, 1, 6, 6, 6, 8, 9])
    events = np.array([True, False, True, True, False, False, True])

    coefs = []
    for tied in permutations([2, 3, 4]):
        order = np.array([0, 1, *tied, 5, 6])
        est = CoxProportionalHazard(ties="efron", solver="BFGS")
        coefs.append(est.fit(X[order], times[order], events[order]).coef_[0])

    np.testing.assert_allclose(coefs, coefs[0], rtol=1e-5)


def test_efron_strata_does_not_depend_on_row_order():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    times = rng.integers(1, 8, 60)
    events = rng.random(60) < 0.7
    strata = rng.integers(0, 2, 60)
    order = np.argsort(times, kind="stable")

    est = CoxProportionalHazard(ties="efron", solver="BFGS")
    est.fit(X, times, events, strata=strata)
    est_sorted = CoxProportionalHazard(ties="efron", solver="BFGS")
    est_sorted.fit(X[order], times[order], events[order], strata=strata[order])

    np.testing.assert_allclose(est.coef_, est_sorted.coef_, rtol=1e-4)
