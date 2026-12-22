"""Counts sets of cliques with different numbers of 'empty' and 'full' vertices."""

from scipy.special import comb


class FullVertexCounts:
    """Computes counts for a given number of 'full' vertices.

    We keep track of tuples of the form
    `(n_vertices, n_full_vertices)` where:
    - `n_vertices` is the number of vertices in a set of cliques, and
    - `n_full_vertices` is the number of cliques in the set which have
    all of their vertices in a fixed set of "full" vertices.

    By convention:
    - `(n, 0)` corresponds to the empty set of cliques.
    - `(n, n-1)` corresponds to the set of all cliques on n vertices.
    """

    def __init__(self, n: int, k: int):
        if n <= k:
            raise ValueError("n must be greater than k")
        self.n = n
        self.k = k
        self.n_possible_cliques = 2 ** comb(n, k, exact=True)
        self._set_counts()

    def _set_counts(self):
        """Sets the counts for each possible number of "full" cliques."""
        self.counts = {}
        for n_vertices in range(self.k, self.n + 1):
            for n_full_vertices in range(n_vertices + 1):
                pass
