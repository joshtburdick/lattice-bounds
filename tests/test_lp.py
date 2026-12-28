"""
Basic test of LP solver (and wrapper).

Here, we want to make sure the LP solver can handle large
integer coefficients. (The wrapper will convert fractions
to integers by multiplying by common denominator).

We aren't as worried about getting results at high precision.
"""

import fractions

from lattice_bounds import ppl_helper


def test_lp_with_large_coefficients():
    """Tests that the LP solver can handle large integer coefficients."""
    # this is admittedly a somewhat dippy test...
    lp = ppl_helper.PPLHelper(["x1", "x2"])
    lp.add_constraint([("x1", 2), ("x2", 1)], ">=", 1)
    lp.add_constraint([("x1", 10**10000), ("x2", 1)], ">=", 1)
    lp.add_constraint([("x1", 1), ("x2", fractions.Fraction(-1, 3))], ">=", 1)

    result = lp.solve("x1")

    assert result
    # With x1, x2 >= 0, x1 - x2/3 >= 1 is minimized at x1 = 1, x2 = 0.
    assert result["x1"] == fractions.Fraction(1, 1)


def test_lp_unbounded_variables_and_rational_rhs():
    """Tests non_negative=False and exact rational handling for >= constraints."""
    lp = ppl_helper.PPLHelper(["x1", "x2"], non_negative=False)
    lp.add_constraint([("x1", 2), ("x2", 1)], ">=", 1)
    lp.add_constraint([("x1", 1), ("x2", fractions.Fraction(-1, 3))], ">=", 1)

    result = lp.solve("x1")

    assert result
    # 2*x1 + x2 >= 1 and 3*x1 - x2 >= 3  =>  5*x1 >= 4  =>  x1 = 4/5, x2 = -3/5.
    assert result["x1"] == fractions.Fraction(4, 5)
    assert result["x2"] == fractions.Fraction(-3, 5)
