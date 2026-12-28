#!/usr/bin/env python3
"""Attempt at a lower bound for CLIQUE-PARITY, based on grouping cliques by how many
'empty' and 'full' vertices they contain."""

import argparse
import fractions
import itertools
import sys

import numpy as np
import pandas
import scipy.special
import scipy.stats

from lattice_bounds import gate_basis
from lattice_bounds import hypergraph_counter
from lattice_bounds import ppl_helper


def comb(n, k):
    """Wrapper for comb(), with exact arithmetic."""
    return scipy.special.comb(n, k, exact=True)


def hyperg_frac(N, K, n, k):
    """Hypergeometric distribution, returning an exact fractions.fraction ."""
    # based on https://en.wikipedia.org/wiki/Hypergeometric_distribution
    # note that we don't try to optimize this
    return fractions.Fraction(comb(K, k) * comb(N - K, n - k), comb(N, n))


def flatten(nested_list):
    """Flattens a nested list into a single list."""
    return list(itertools.chain.from_iterable(nested_list))


# pylint: disable=too-many-instance-attributes
class ParityBound:
    """Attempt at bound for CLIQUE-PARITY."""

    def __init__(self, n: int, k: int, layers: list[int], max_gates: int):
        """Constructor gets graph info, and sets up variable names.

        n: number of vertices in the graph
        k: number of vertices in a clique (>= 3)
        layers: the layers to use
        max_gates: maximum number of gates to consider (if this is too small,
            the LP will be infeasible)

        This will have the following variables:
        - ("G", n_vertices, layer, n_gates): the number of functions with exactly `n_gates` gates,
            detecting sets of cliques with exactly `n_vertices` vertices in layer `layer`
        - ("X", n_vertices, layer): expected number of gates to detect sets of cliques with
            exactly `n_vertices` total vertices, in layer `layer`
        - ("L", layer): expected number of gates in layer `layer`
            (marginal of `X` over `n_vertices`)
        - ("V", n_vertices): expected number of gates in sets of cliques with eactly
            `n_vertices` vertices (marginal of X over layers)
        - ("U", n_vertices): expected number of gates in sets of cliques with up to
            `n_vertices` vertices
        """
        if k < 3:
            raise ValueError("k must be >= 3")
        if n <= k:
            raise ValueError("n must be > k")
        self.n = n
        self.k = k
        self.layers = layers
        self.max_gates = max_gates

        # Number of possible cliques
        self.num_possible_cliques = comb(n, k)

        # Function counts, indexed by number of vertices, and layer.
        # (The first index is "number of vertices", and will be zero for v < k.)
        self.function_counts = self._get_function_counts()

        # The variables for the LP.
        self.variables = ["CLIQUE-PARITY"]
        n_layers = len(self.layers) - 1
        for v in range(self.k, self.n + 1):
            # Averages over number of vertices and cliques.
            self.variables += [("V", v), ("U", v)]
            for layer in range(n_layers):
                self.variables += [("X", v, layer)]
                # Counts for each number of gates.
                for g in range(1, self.max_gates + 1):
                    self.variables += [("G", v, layer, g)]
        self.variables += [("L", layer) for layer in range(n_layers)]
        # wrapper for LP solver
        self.lp = ppl_helper.PPLHelper(self.variables)
        # basis for gates
        self.basis = gate_basis.UnboundedFanInNandBasis()

    def _get_function_counts(self):
        """Gets function counts by layer and number of cliques."""
        hg_counter = hypergraph_counter.HypergraphCounter(
            self.n,
            self.k,
        )
        function_counts_by_v = hg_counter.count_hypergraphs_exact_vertices()
        function_counts = np.zeros((self.n + 1, len(self.layers) - 1), dtype=object)
        for v_prime in range(self.k, self.n + 1):
            for layer in range(len(self.layers) - 1):
                a, b = self.layers[layer : layer + 2]
                function_counts[v_prime, layer] = sum(
                    function_counts_by_v[v_prime][a:b]
                )
        return function_counts

    def add_averaging_constraints(self):
        """Adds constraints on the average number of gates for each group."""
        # Connect function counts, and their expected value
        for v in range(self.k, self.n + 1):
            for layer in range(len(self.layers) - 1):
                n_functions = self.function_counts[v][layer]
                # get expected number of gates, based on counts
                coefs = [(("G", v, layer, g), g) for g in range(1, self.max_gates + 1)]
                self.lp.add_constraint(
                    [(("X", v, layer), -n_functions)] + coefs,
                    "=",
                    0,
                )
                # Constrain the number of functions in this group
                self.lp.add_constraint(
                    [(("G", v, layer, g), 1) for g in range(1, self.max_gates + 1)],
                    "=",
                    n_functions,
                )

    def add_marginal_constraints(self):
        """Add constraints for marginals of `X`, with respect to number of vertices,
        and layers."""
        # Marginals by number of vertices.
        for v in range(self.k, self.n + 1):
            coefs = [
                (("X", v, layer), self.function_counts[v][layer])
                for layer in range(len(self.layers) - 1)
            ]
            total_counts = sum([a1[1] for a1 in coefs])
            self.lp.add_constraint([(("V", v), -total_counts)] + coefs, "=", 0)
        # Marginals by layer.
        for layer in range(len(self.layers) - 1):
            coefs = [
                (("X", v, layer), self.function_counts[v][layer])
                for v in range(self.k, self.n + 1)
            ]
            total_counts = sum([a1[1] for a1 in coefs])
            self.lp.add_constraint([(("L", layer), -total_counts)] + coefs, "=", 0)

    def add_cumulative_constraints(self):
        """Add constraints connecting `V` and `U`.

        These reflect that `V` is "exactly some number of vertices",
        while `U` is "up to this number of vertices" (inclusive).
        """
        for v in range(self.k, self.n + 1):
            coefs = [
                (("V", v1), sum(self.function_counts[v1]))
                for v1 in range(self.k, v + 1)
            ]
            total_counts = sum([a1[1] for a1 in coefs])
            self.lp.add_constraint([(("U", v), -total_counts)] + coefs, "=", 0)
            # also bound these all to be >= 1
            self.lp.add_constraint(
                [(("U", v), 1)],
                ">=",
                1,
            )
            self.lp.add_constraint(
                [(("V", v), 1)],
                ">=",
                1,
            )

    def add_counting_bounds(self):
        """Adds counting bound.

        This is a limit on the total number of functions which use a given number of gates.
        """
        # First, compute number of possible functions
        # for each number of gates.
        num_possible_functions = self.basis.num_functions(
            comb(self.n, 2), self.max_gates
        )
        # Get the variables which are counts of functions in each (n_vertices, layer)
        # group, and group them by number of gates they represent.
        counts_by_num_gates = {g: [] for g in range(1, self.max_gates + 1)}
        for x in self.variables:
            if x[0] == "G":
                counts_by_num_gates[x[3]].append(x)
        # For each number of gates, bound the total number of functions.
        for g in range(1, self.max_gates + 1):
            print(g, num_possible_functions[g], counts_by_num_gates[g])
            self.lp.add_constraint(
                [(x, 1) for x in counts_by_num_gates[g]],
                "<=",
                num_possible_functions[g],
            )

    def add_zeroing_bound(self, upper_bound: bool = True):
        """Adds bound from zeroing out one vertex."""
        # Add bound from zeroing one vertex (a sort of "step case").
        for v in range(self.k + 1, self.n + 1):
            # Lower bound: first, get probability of hitting at least
            # one clique by zeroing a vertex.
            p_at_least_one_hit = 1 - fractions.Fraction(
                1, 2 ** comb(v - 1, self.k - 1)
            )
            # If we "hit" a clique, we "zonk" at least one NAND gate.
            self.lp.add_constraint(
                [(("U", v), 1), (("U", v - 1), -1)],
                ">=",
                p_at_least_one_hit,
            )

            if upper_bound:
                # Upper bound: first, get how many cliques we expect to hit.
                expected_cliques_hit = fractions.Fraction(
                    comb(v, self.k) - comb(v - 1, self.k), 2
                )
                # Expected number of gates we lose is no more than 5 times this,
                # since that's a naive upper bound.
                self.lp.add_constraint(
                    [(("U", v), 1), (("U", v - 1), -1)], "<=", 5 * expected_cliques_hit
                )

    def add_layer_diff_bound(self):
        """Bounds CLIQUE-PARITY, using difference between high and low layers.

        For now, we only use the highest and lowest layers.
        """
        layer_low = 0
        layer_high = len(self.layers) - 2 - layer_low
        # L_high <= L_low + CLIQUE-PARITY + 4  =>  CLIQUE-PARITY - L_high + L_low >= -4
        self.lp.add_constraint(
            [
                ("CLIQUE-PARITY", 1),
                (("L", layer_high), -1),
                (("L", layer_low), 1),
            ],
            ">=",
            -4,  # cost of an XOR
        )
        # Symmetrically: L_low <= L_high + CLIQUE-PARITY + 4
        self.lp.add_constraint(
            [
                ("CLIQUE-PARITY", 1),
                (("L", layer_low), -1),
                (("L", layer_high), 1),
            ],
            ">=",
            -4,  # cost of an XOR
        )

    def get_all_bounds(self):
        """Gets bounds for each possible number of vertices.

        Returns:
            pandas.DataFrame: bounds for each possible number of vertices
        """
        r = self.lp.solve("CLIQUE-PARITY")
        if not r:
            return None
        n_vertices = np.arange(self.k, self.n + 1)
        bounds = np.array([r[("V", v)] for v in n_vertices])
        return pandas.DataFrame(
            {
                "Num. vertices": n_vertices,
                "Min. gates": bounds,
                "CLIQUE-PARITY": r["CLIQUE-PARITY"],
            }
        )


def get_bounds(n, k, layer_size, max_gates, use_zeroing):
    """Gets bounds with some set of constraints.

    Args:
        n, k: problem size
        layer_size: size of large and small layers
        max_gates: maximum number of gates
        use_zeroing: whether to use zeroing bound
    """
    # ??? track resource usage?
    sys.stderr.write(f"[bounding with n={n}, k={k}, max_gates={max_gates}]\n")
    layers = [0, layer_size, comb(n, k) + 1 - layer_size, comb(n, k) + 1]
    bound = ParityBound(n, k, layers, max_gates=max_gates)
    bound.add_averaging_constraints()
    bound.add_marginal_constraints()
    bound.add_cumulative_constraints()
    bound.add_counting_bounds()
    bound.add_layer_diff_bound()
    if use_zeroing:
        bound.add_zeroing_bound()
    b = bound.get_all_bounds()
    b["label"] = f"zeroing={use_zeroing}"
    return b


def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Bounds on PARITY-CLIQUE.")
    parser.add_argument("n", type=int, help="Number of vertices")
    parser.add_argument("k", type=int, help="Size of cliques")
    parser.add_argument("layer_size", type=int, help="Size of layers")
    parser.add_argument(
        "--max-gates", type=int, default=10, help="Maximum number of gates"
    )
    parser.add_argument(
        "--result-file",
        help="Write result to indicated file (by default, writes to stdout)",
    )
    return parser.parse_args()


def main():
    """Main execution entry point."""
    args = parse_args()
    bounds = [
        get_bounds(
            args.n,
            args.k,
            args.layer_size,
            max_gates=args.max_gates,
            use_zeroing=use_zeroing,
        )
        for use_zeroing in [False, True]
    ]

    bounds = pandas.concat(bounds)
    out_file = args.result_file if args.result_file else "/dev/stdout"
    with open(out_file, "wt", encoding="utf-8") as f:
        bounds.to_csv(f, index=False)


if __name__ == "__main__":
    main()
