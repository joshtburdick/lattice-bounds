"""Convenient interface for use with PPL (Parma Polyhedra Library)."""

import fractions
import math
import operator

import functools

from ppl import Variable, C_Polyhedron, Constraint_System


class PPLHelper:
    """Wrapper class for PPL solver, providing convenient variable names."""

    def __init__(self, var_names):
        """Constructor.

        var_names: names of the variables
        """
        # mapping from variable name (which needn't be a string)
        # to PPL variable object
        self.vars = {}
        for v in var_names:
            self.vars[v] = Variable(len(self.vars))
        # the problem
        self.cs = Constraint_System()

    def add_constraint(self, a_list, op, b):
        """Adds one row to the problem.

        a_list: a list of (x, a) pairs, where:
            a is the coefficient
            x is the variable, which is a key in self.vars
        op: either '<=', '==', or '>=': the type of constraint
        b: the corresponding bound
        Side effects: adds the constraint
        """
        if op not in ["<=", "=", ">="]:
            raise ValueError(f"unknown operator: {op}")
        # Get least common multiple of denominators of A and b.
        coefs = [fractions.Fraction(a) for (_, a) in a_list]
        denominators = [fractions.Fraction(x).denominator for x in coefs + [b]]
        lcm = functools.reduce(math.lcm, denominators)
        # Convert coefficients to format PPL expects, multiplying
        # by LCM (so that all coefficients are integers).
        lhs = functools.reduce(
            operator.add,
            [(lcm * a) * self.vars[x] for (x, a) in a_list if a != 0],
        )
        # Also multiply b by the LCM
        if op == "<=":
            self.cs.insert(lhs <= lcm * b)
        elif op == "=":
            self.cs.insert(lhs <= lcm * b)
            self.cs.insert(lhs >= lcm * b)
        elif op == ">=":
            self.cs.insert(lhs >= lcm * b)
        else:
            # Should be caught by the ValueError at the top
            raise RuntimeError(f"Unexpected operator: {op}")

    def solve(self, var_to_minimize):
        """Solves the linear system.

        objective: what to minimize (as a Numpy vector)
        var_to_minimize: name of the variable to minimize
        Returns: a dict, indexed by variable name, of
            all the variables, at the lower bound
        """
        objective = self.vars[var_to_minimize]

        p = C_Polyhedron(self.prob)
        pm = p.minimize(objective)

        if not pm["bounded"]:
            print("not bounded")
            return None

        # get the optimal solution
        g = pm["generator"]
        d = g.divisor()
        opt_values = [fractions.Fraction(c, d) for c in g.coefficients()]
        return {x: opt_values[i] for x, i in self.vars.items()}
