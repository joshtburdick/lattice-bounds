"""Convenient interface for use with PPL (Parma Polyhedra Library)."""

import fractions
import math
import operator

import functools

from ppl import Constraint_System, Linear_Expression, MIP_Problem, Variable


class PPLHelper:
    """Wrapper class for PPL solver, providing convenient variable names."""

    def __init__(self, var_names, non_negative=True):
        """Constructor.

        var_names: names of the variables
        non_negative: if True (default), constrain all variables to be >= 0
        """
        # mapping from variable name (which needn't be a string)
        # to PPL variable object
        self.vars = {}
        for v in var_names:
            self.vars[v] = Variable(len(self.vars))
        # the problem
        self.cs = Constraint_System()
        if non_negative:
            for var in self.vars.values():
                self.cs.insert(var >= 0)

    def add_constraint(self, a_list, op, b):
        """Adds one row to the problem.

        a_list: a list of (x, a) pairs, where:
            a is the coefficient
            x is the variable, which is a key in self.vars
        op: either '<=', '=', or '>=': the type of constraint
        b: the corresponding bound
        Side effects: adds the constraint
        """
        if op not in ("<=", "=", "==", ">="):
            raise ValueError(f"Unexpected operator: {op}")
        # Get least common multiple of denominators of A and b.
        non_zero = [(x, fractions.Fraction(a)) for (x, a) in a_list if a != 0]
        b_frac = fractions.Fraction(b)
        denominators = [a.denominator for (_, a) in non_zero] + [b_frac.denominator]
        lcm = functools.reduce(math.lcm, denominators, 1)
        # Multiply through by LCM so all coefficients and RHS are exact integers.
        if non_zero:
            lhs = functools.reduce(
                operator.add,
                [int(lcm * a) * self.vars[x] for (x, a) in non_zero],
            )
        else:
            lhs = Linear_Expression(0)
        b_int = int(b_frac * lcm)
        if op == "<=":
            self.cs.insert(lhs <= b_int)
        elif op in ("=", "=="):
            self.cs.insert(lhs == b_int)
        elif op == ">=":
            self.cs.insert(lhs >= b_int)

    def solve(self, var_to_minimize):
        """Solves the linear system.

        var_to_minimize: name of the variable to minimize
        Returns: a dict, indexed by variable name, of
            all the variables, at the lower bound
        """
        objective = Linear_Expression(self.vars[var_to_minimize])

        mip = MIP_Problem(len(self.vars), self.cs, objective, "minimization")
        res = mip.solve()

        if res["status"] != "optimized":
            print(res["status"])
            return None

        # get the optimal solution
        g = mip.optimizing_point()
        d = int(g.divisor())
        coefs = g.coefficients()
        opt_values = [float(fractions.Fraction(int(c), d)) for c in coefs]
        return {
            x: opt_values[v.id()] if v.id() < len(opt_values) else fractions.Fraction(0)
            for x, v in self.vars.items()
        }
