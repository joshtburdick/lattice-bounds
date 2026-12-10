"""
Counts of sets after zeroing out edges or vertices.

We assume that we zero these out in some order, to obtain a series
of sets of cliques, which are decreasing in size. We number these
sets, calling the empty set "rank 0", one clique "rank 1", ...
up to some rank. (The maximum rank will differ when zeroing out
edges vs. vertices.)
"""

import itertools

import numpy as np
from scipy import special


class ZeroingCounts:
    """Gets counts of sets after zeroing.

    This class counts the number of possible input hypergraphs given
    this setup.
    """

    def __init__(self, n, k, zeroing_type="vertex", include_symmetries=False):
        """Constructor."""
        self.n = n
        self.k = k
        self.zeroing_type = zeroing_type
        self.include_symmetries = include_symmetries
        if include_symmetries:
            raise NotImplementedError("Symmetries are not yet implemented.")
        if self.zeroing_type == "vertex":
            self.zeroing_strategy = VertexZeroing(n, k)
        elif self.zeroing_type == "edge":
            self.zeroing_strategy = EdgeZeroing(n, k)
        else:
            raise ValueError("Invalid zeroing type.")

    @property
    def max_cliques(self):
        """Maximum number of cliques across all ranks."""
        return special.comb(self.n, self.k, exact=True)

    def num_ranks(self):
        """The number of ranks."""
        return self.zeroing_strategy.num_ranks

    def num_sets_exact_rank(self):
        """Gets the number of sets of cliques with exact rank `rank`.
        Returns: a 1-D numpy array where the i-th entry is the number
        of sets of cliques with exact rank `i`.
        """
        num_sets_cumulative = np.array(
            [
                2 ** self.zeroing_strategy.num_possible_cliques(rank)
                for rank in range(self.zeroing_strategy.num_ranks)
            ],
            dtype=object,
        )
        num_sets_exact = np.diff(num_sets_cumulative, prepend=0)
        assert sum(num_sets_exact) == 2**self.max_cliques
        return num_sets_exact

    def num_sets_by_size(self):
        """Gets the number of sets of cliques by size, for each rank.

        Returns: a 2-D numpy array of shape (num_ranks, max_cliques + 1),
        where the (i, j)-th entry is the number of sets with rank _up to_ i
        and size j.
        """
        max_cliques = self.max_cliques
        num_ranks = self.zeroing_strategy.num_ranks
        num_sets_by_size = np.zeros((num_ranks, max_cliques + 1), dtype=object)
        for rank in range(num_ranks):
            num_cliques = self.zeroing_strategy.num_possible_cliques(rank)
            for size in range(num_cliques + 1):
                num_sets_by_size[rank, size] = special.comb(
                    num_cliques, size, exact=True
                )
        return num_sets_by_size

    def num_sets_by_size_exact_rank(self):
        """Like num_sets_by_size(), but only counts sets with exactly some rank.

        Returns: a list of 1-D numpy arrays, where the i-th entry is a
            numpy array, whose j-th entry is the number of sets with
            exact rank i and size j.

            (Later entries in the list will be much longer than earlier entries.)
        """
        num_sets_by_size_cumulative = self.num_sets_by_size()
        num_sets_by_size_exact_rank = np.diff(
            num_sets_by_size_cumulative, axis=0, prepend=0
        )
        assert np.all(
            np.sum(num_sets_by_size_exact_rank, axis=1) == self.num_sets_exact_rank()
        )
        return num_sets_by_size_exact_rank

    def get_layer_counts(self, layer_bounds):
        """Gets the number of sets at each layer, given the layer bounds.

        layer_bounds: A sorted list of integers, where the ith layer is given by
            `layer_bounds[i]` <= number of cliques < `layer_bounds[i+1]`.
        Returns: a 2-D NumPy array of shape (num_ranks, num_layers),
            where entry (i, j) is the number of sets of cliques with
            exact rank i, in layer j.
        """
        num_sets_by_size_exact_rank = self.num_sets_by_size_exact_rank()
        num_layers = len(layer_bounds) - 1
        layer_counts = np.zeros(
            (self.zeroing_strategy.num_ranks, num_layers), dtype=object
        )
        for rank in range(self.zeroing_strategy.num_ranks):
            layer_counts[rank] = np.array(
                [
                    sum(
                        num_sets_by_size_exact_rank[rank][
                            layer_bounds[j] : layer_bounds[j + 1]
                        ]
                    )
                    for j in range(num_layers)
                ],
                dtype=object,
            )
        assert np.all(np.sum(layer_counts, axis=1) == self.num_sets_exact_rank())
        return layer_counts

    def all_clique_set_renamings(self, clique_set):
        """Gets all renamings of a given set of cliques.

        clique_set: a set of cliques, as a frozenset of frozenset of integers
        Returns: a set of clique sets, containing
            all possible vertex renamings of `clique_set`
        """

        # Renumbers vertices in a set.
        def renumbered_set(p):
            return frozenset([frozenset([p[i] for i in e]) for e in clique_set])

        return frozenset(
            [renumbered_set(p) for p in itertools.permutations(range(self.n))]
        )


class VertexZeroing:
    """Getting counts of possible vertex sets, when zeroing vertices.

    We assume that we zero out vertices in the order n, n-1, ... k+1.
    """

    def __init__(self, n, k):
        """Constructor."""
        self.n = n
        self.k = k

        # We consider the "size" to be the number of vertices
        # present in the set (counting 0 as the empty set of vertices).
        self.num_vertices = [0] + list(range(k, n + 1))
        self.num_ranks = len(self.num_vertices)

    def num_possible_cliques(self, rank):
        """Number of possible cliques with rank `rank` (unique up to symmetry)."""
        # The 0-th rank corresponds to the empty set of vertices.
        if rank == 0:
            return 0
        return special.comb(self.num_vertices[rank], self.k, exact=True)

    def num_symmetries(self, rank):
        """Number of symmetries for a given rank. Deprecated."""
        # The 0-th rank corresponds to the empty set of vertices.
        if rank == 0:
            return 1
        # Otherwise, this is the number of ways to choose the
        # number of vertices at this rank, from the larger set.
        return special.comb(self.n, self.num_vertices[rank], exact=True)

    def num_occurrences(self, a_rank, b_rank):
        """Number of times a set `A` occurs in an edge set `B`.

        a_rank, b_rank: the ranks of the sets `A` and `B`, respectively.
        Returns: the number of sets of rank A in a set of rank B.
        """
        # If A is larger, it doesn't occur in B at all.
        # (Possibly this should be an error?)
        if a_rank > b_rank:
            return 0
        v1 = self.num_vertices[a_rank]
        v2 = self.num_vertices[b_rank]
        return special.comb(v2, v1, exact=True)

    def canonical_sets(self):
        """Gets a canonical set for each rank.

        This is mostly for debugging, and plotting.
        Returns: a list of frozen sets of frozen sets of vertex indices.
        """
        r = [frozenset()]
        for v in self.num_vertices[1:]:
            edges = frozenset(
                [frozenset(x) for x in itertools.combinations(range(v), self.k)]
            )
            r.append(edges)
        return r


class EdgeZeroing:
    """Getting counts of possible edge sets, when zeroing edges.

    We need to zero out edges in a way that keeps as many cliques
    as possible. To do this, we first zero out edges incident to
    vertex `n`, then `n-1`, ... `k+1`. (For a given vertex, when
    it has fewer than k-1 input edges, we zero out all the other
    input edges, because that vertex can no longer be part of a clique.)

    This means that at any point, the set of input edges is a set
    of fully-connected vertices, plus one vertex which has _some_
    edges zeroed out.
    """

    def __init__(self, n, k):
        """Constructor."""
        self.n = n
        self.k = k

        # Stores the counts for a given number of vertices and extra edges.
        self.vertex_edge_counts = [(0, 0)]
        for num_vertices in range(k, n):
            # We may just have a complete graph of num_vertices vertices.
            self.vertex_edge_counts.append((num_vertices, 0))
            # Or we may have that, plus one vertex connected to some
            # of the `num_vertices` vertices. There need to be at least enough
            # edges for there to be at least one k-clique, though.
            for num_edges in range(k - 1, num_vertices):
                self.vertex_edge_counts.append((num_vertices, num_edges))
        # Finally, the complete graph of n vertices.
        self.vertex_edge_counts.append((n, 0))
        self.num_ranks = len(self.vertex_edge_counts)

    def num_possible_cliques(self, rank):
        """Number of possible k-cliques in a graph of some rank."""
        if rank == 0:
            return 0
        num_vertices, extra_edges = self.vertex_edge_counts[rank]
        num_sets_in_complete_graph = special.comb(num_vertices, self.k, exact=True)
        if extra_edges == 0:
            num_additional_sets = 0
        else:
            num_additional_sets = special.comb(extra_edges, self.k - 1, exact=True)
        return num_sets_in_complete_graph + num_additional_sets

    def num_symmetries(self, rank):
        """Number of symmetries for a given rank. Deprecated."""
        if rank == 0:
            return 0
        num_vertices, extra_edges = self.vertex_edge_counts[rank]
        # First, choose the vertices for the clique.
        num_ways_to_choose_clique = special.comb(self.n, num_vertices, exact=True)
        # If there are no extra edges, then we're done.
        if extra_edges == 0:
            return num_ways_to_choose_clique
        # Otherwise, we also need to choose the `extra_edges` from the remaining
        # `num_vertices` vertices: first picking an additional vertex, then
        # choosing `extra_edges` edges to connect it to.
        num_ways_to_choose_other_edges = (self.n - num_vertices) * special.comb(
            num_vertices - 1, extra_edges, exact=True
        )
        # Special case: if (and only if) extra_edges == num_vertices - 1,
        # we have overcounted by a factor of 2.
        if extra_edges == num_vertices - 1:
            return num_ways_to_choose_clique * num_ways_to_choose_other_edges // 2
        return num_ways_to_choose_clique * num_ways_to_choose_other_edges

    def num_occurrences(self, a_rank, b_rank):
        """Number of times set A of rank `a_rank` occurs in a set B of rank `b_rank`.

        Both A and B are edge sets, consisting of a clique (which we refer to as
        the "main clique") plus some extra edges incident to a single other vertex
        (which we refer to as the "new vertex").

        a_rank, b_rank: the ranks of the sets.

        Returns: the number of times a set of rank `a_rank` occurs in a set of rank `b_rank`.
        """
        # If A is “bigger” than B, it can’t be a subset of B.
        # (Possibly this should be an error?)
        if a_rank > b_rank:
            return 0
        if a_rank == 0:
            return 1
        v_a, e_a = self.vertex_edge_counts[a_rank]
        v_b, e_b = self.vertex_edge_counts[b_rank]
        # A is "symmetric" iff (A's "new vertex" is indistinguishable from
        # one of the vertices in its "main clique" when counting how it occurs in B).
        a_is_symmetric = v_a == e_a + 1

        # Case in which A only uses vertices from B's "main clique"
        # (but not B's "new vertex").
        # Start with the number of ways of picking A's "main clique".
        num_a_contained_in_b_main_clique = special.comb(v_b, v_a, exact=True)
        # If A has a "new vertex", we also need to pick that vertex,
        # and the edges incident to it.
        if e_a > 0:
            num_a_contained_in_b_main_clique *= (v_b - v_a) * special.comb(
                v_a, e_a, exact=True
            )

        # Case in which A and B share the same "new vertex".
        if e_a > 0 and e_b > 0:
            num_a_and_b_share_new_vertex = special.comb(
                e_b, e_a, exact=True
            ) * special.comb(v_b - e_a, v_a - e_a, exact=True)
        else:
            num_a_and_b_share_new_vertex = 0

        # Case in which A's "main clique" uses B's "new vertex".
        if v_a - 1 <= e_b:
            num_a_main_clique_uses_b_new_vertex = special.comb(e_b, v_a - 1, exact=True)
            if e_a > 0:
                remaining_vertices = v_b - (v_a - 1)
                num_a_main_clique_uses_b_new_vertex *= (
                    remaining_vertices * special.comb(v_a - 1, e_a, exact=True)
                )
        else:
            num_a_main_clique_uses_b_new_vertex = 0

        total_occurrences = (
            num_a_contained_in_b_main_clique
            + num_a_and_b_share_new_vertex
            + num_a_main_clique_uses_b_new_vertex
        )

        # If "new vertex" degree is the same as one of the "main clique"'s
        # vertices, we over-counted by a factor of two, so correct for that.
        # for debugging: omitting this...
        if a_is_symmetric:
            # assert total_occurrences % 2 == 0
            # for debugging, allowing floating point for now
            total_occurrences /= 2.0

        print(f"v_a: {v_a}, e_a: {e_a}, v_b: {v_b}, e_b: {e_b}")
        print(f"a_is_symmetric: {a_is_symmetric}")
        print(f"num_a_contained_in_b_main_clique: {num_a_contained_in_b_main_clique}")
        print(f"num_a_and_b_share_new_vertex: {num_a_and_b_share_new_vertex}")
        print(
            f"num_a_main_clique_uses_b_new_vertex: {num_a_main_clique_uses_b_new_vertex}"
        )
        print(f"total_occurrences: {total_occurrences}")
        print()

        return total_occurrences

    def canonical_sets(self):
        """Gets a canonical set for each rank.

        This is mostly for debugging, and plotting.
        Returns: a list of frozen sets of frozen sets of vertex indices.
        """
        r = [frozenset()]
        for num_vertices, num_extra_edges in self.vertex_edge_counts[1:]:
            # Start with the clique.
            main_cliques = [
                frozenset(x)
                for x in itertools.combinations(range(num_vertices), self.k)
            ]
            # Now, add the "new vertex" and its edges.
            extra_cliques = [
                frozenset(v + (num_vertices,))
                for v in itertools.combinations(range(num_extra_edges), self.k - 1)
            ]
            r.append(frozenset(main_cliques + extra_cliques))
        return r
