"""Counts hypercliques in a random hypergraph."""

import fractions
import pdb

import numpy as np
from scipy.special import comb


class HypercliqueCovering:
    """Counts hypercliques in a covering of a random hypergraph."""

    def __init__(self, k: int):
        self.k = k

    def cumulative_cover_prob(self, n: int):
        """Gets the cumulative probability for a hyperedge being covered.

        Returns: a vector whose i'th entry is the probability that a random
        hyperedge is covered by an i-vertex hyperclique. (Entries smaller
        than `k` will be zero.)
        """
        cumulative_p = np.zeros(n + 1, dtype="object")
        for i in range(self.k, n + 1):
            # probability that a given i-vertex hyperclique "hits" this hyperedge
            p_hit = fractions.Fraction(1, 2 ** (comb(i, self.k, exact=True) - 1))
            # probability of at least one i-vertex hyperclique hitting this hyperedge
            cumulative_p[i] = 1 - (1 - p_hit) ** comb(n - 1, self.k - 1, exact=True)

        return cumulative_p

    def max_cover_prob(self, n: int):
        """Probability of a given size of hyperclique being the largest.

        Returns: vector of probabilities, that an i-vertex hyperclique
        covers a hyperedge in a random graph.
        """
        cumulative_p = self.cumulative_cover_prob(n)
        max_cover_p = np.zeros(n + 1, dtype="object")
        max_cover_p[n] = cumulative_p[n]
        for i in range(self.k, n):
            max_cover_p[i] = cumulative_p[i] - cumulative_p[i + 1]
        return max_cover_p
