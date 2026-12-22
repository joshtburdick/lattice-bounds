"""Plots sets by how many 'empty' and 'full' vertices they have.

An "empty" vertex is a vertex which is not contained in any of the
cliques in the set. A "full" vertex is a vertex which is contained
in all of the cliques in the set.
"""

import itertools
import os

import colorsys
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator

import numpy as np

import lattice_bounds.plot.clique_set

rng = np.random.default_rng(42)


class VertexGroupsPlot:
    """Plots sets of cliques with different numbers of 'empty' or 'full' vertices."""

    # pylint: disable=too-many-instance-attributes
    def __init__(self, n: int, k: int):
        self.n = n
        self.k = k
        # Size of each square for the grid plots.
        self.size_per_rank = 1
        size = self.size_per_rank * (self.n - 2 * self.k + 1) + 1
        plt.figure(figsize=(size, size))
        self.axs = plt.gca()
        self.plotter = lattice_bounds.plot.clique_set.CliqueSetPlotter(self.axs, n, k)
        self.alpha = 0.2

    def plot_counts(self, num_vertices: int, num_full_vertices: int):
        """Plots counts for clique sets by how many empty / full vertices they have."""
        cliques = list(itertools.combinations(range(num_vertices), self.k))
        # Color the cliques which contain 0 (the "full" vertex) red,
        # and other cliques random shades of blue.

        clique_colors = {}
        full_vertices = set(range(num_full_vertices))

        for c in cliques:
            if full_vertices.intersection(set(c)):
                clique_colors[c] = colorsys.hsv_to_rgb(0, 0.75, 0.75)
            else:
                clique_colors[c] = colorsys.hsv_to_rgb(
                    2 / 3, 0.75, rng.uniform(0.25, 0.75)
                )

        # Plot the sets of cliques.
        self.plotter.plot_cliques(
            (num_vertices, num_full_vertices),
            cliques,
            clique_colors,
            alpha=self.alpha,
        )

    def plot_all_counts(self):
        """Plots all the sets."""
        # self.plot_counts(self.n - 1, 0)
        for num_vertices in range(self.k, self.n + 1):
            for num_full_vertices in range(num_vertices - self.k + 1):
                self.plot_counts(num_vertices, num_full_vertices)

    def write_plot(self, output_dir: str):
        """Plots sets with different numbers of 'empty' and 'full' vertices."""
        os.makedirs(output_dir, exist_ok=True)
        self.plot_all_counts()

        if False:
            # Adjust axes limits
            self.axs.set_xlim(-1.5, self.k - 1 - 0.5, self.n + 0.5)
            self.axs.set_ylim(-0.5, self.n - self.k + 0.5)
            # Adjust ticks
            self.axs.set_xticks(range(self.k, self.n + 1))
            self.axs.set_yticks(range(self.n - self.k + 2))
        self.axs.xaxis.set_major_locator(MultipleLocator(1))
        self.axs.yaxis.set_major_locator(MultipleLocator(1))

        plt.xlabel("Number of vertices")
        plt.ylabel("Number of full vertices")

        plt.tight_layout()
        filename = f"vertex_groups_{self.n}_{self.k}.png"
        plt.savefig(os.path.join(output_dir, filename))
        plt.close()


if __name__ == "__main__":
    p = VertexGroupsPlot(6, 3)
    p.write_plot("../plots/vertex_groups/")
