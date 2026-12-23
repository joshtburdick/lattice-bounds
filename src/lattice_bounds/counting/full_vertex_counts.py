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
        self._set_expected_set_sizes()

    def _set_counts(self):
        """Sets the counts for each possible number of "full" cliques.

        The counts are dicts, indexed by `(n_vertices, n_full_vertices)`:
        - `counts_in_subsets`: The number of sets of cliques with
        exactly `n_vertices` vertices, of which `n_full_vertices`
        are full.
        - `counts`: The number of sets of cliques with exactly some number
        of vertices, in the entire `n`-vertex set. (This is the number
        which we mostly care about.)
        """
        self.counts_in_subsets = {}
        self.counts = {}
        for n_vertices in range(self.k, self.n + 1):
            self._set_counts_for_n_vertices(n_vertices)

    def _set_counts_for_n_vertices(self, n_vertices: int):
        """Sets the counts for a given number of vertices."""
        if n_vertices == self.k:
            self.counts_in_subsets[(n_vertices, 0)] = 1
            self.counts_in_subsets[(n_vertices, n_vertices)] = 1
        else:
            # FIXME
            pass

    def _set_expected_set_sizes(self):
        """Sets the expected number of cliques in each group of sets."""
        self.expected_sizes = {}
        for n_vertices in range(self.k, self.n + 1):
            for n_full_vertices in range(n_vertices + 1):
                n_non_full_vertices = n_vertices - n_full_vertices
                n_cliques_without_full_vertices = comb(
                    n_non_full_vertices, self.k, exact=True
                )
                n_cliques_including_full_vertices = (
                    self.n_possible_cliques - n_cliques_without_full_vertices
                )
                self.expected_sizes[(n_vertices, n_full_vertices)] = (
                    n_cliques_including_full_vertices
                    + n_cliques_without_full_vertices / 2
                )
