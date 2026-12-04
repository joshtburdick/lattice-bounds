"""Plots number of occurrences of sets of different ranks.

FIXME:
- for each entry in the grid, show outer set in blue, inner set in red?
  - and an example overlap (in purple)
- re-enable axis ticks, and label ticks with clique diagrams?
"""

import os

import colorsys
from matplotlib import pyplot as plt

import lattice_bounds.zeroing_counts
import lattice_bounds.plot.clique_set


class NumOccurrencesPlot:
    """Plots number of occurrences of sets of different ranks."""

    def __init__(self, n: int, k: int, zeroing_type: str):
        self.n = n
        self.k = k
        self.zeroing_type = zeroing_type
        # Size of each square for the grid plots.
        self.size_per_rank = 0.5
        self.counts = lattice_bounds.zeroing_counts.ZeroingCounts(
            n=n, k=k, zeroing_type=zeroing_type
        )
        self.canonical_sets = self.counts.zeroing_strategy.canonical_sets()
        size = self.size_per_rank * self.counts.num_ranks() + 1
        plt.figure(figsize=(size, size))
        self.axs = plt.gca()
        self.plotter = lattice_bounds.plot.clique_set.CliqueSetPlotter(self.axs, n, k)

    def plot_edges(self):
        """Plot sets of cliques along the edges."""
        colors = {c: colorsys.hsv_to_rgb(0, 0, 0.25) for c in self.plotter.cliques}
        for i in range(self.counts.num_ranks()):
            self.plotter.plot_cliques((i, -1), self.canonical_sets[i], colors)
            self.plotter.plot_cliques((-1, i), self.canonical_sets[i], colors)

    def plot_counts(self):
        """Plots counts for different nested clique sets."""
        for x in range(self.counts.num_ranks()):
            for y in range(x + 1):
                num_occurrences = self.counts.zeroing_strategy.num_occurrences(y, x)
                self.axs.text(
                    x,
                    y,
                    str(num_occurrences),
                    fontsize=10,
                    ha="center",
                    va="center",
                )

    def write_plot(self, output_dir: str):
        """Plots a grid of how many times sets of different ranks nest.

        The plot will have a (canonical) set of each rank along the
        x and y axis. At (x,y), it will show the number of distinct
        sets of rank `x` occur (allowing different vertex permutations)
        in a canonical set of rank `y`.
        """
        os.makedirs(output_dir, exist_ok=True)

        self.plot_edges()
        self.plot_counts()

        # Adjust axes limits
        plt.xlim(-2, self.counts.num_ranks())
        plt.ylim(-2, self.counts.num_ranks())
        # Omit bounding box.
        plt.axis("off")
        plt.gca().set_aspect("equal", adjustable="box")
        plt.tight_layout()

        filename = f"num_occurrences_{self.zeroing_type}_{self.n}_{self.k}.png"
        plt.savefig(os.path.join(output_dir, filename))
        plt.close()


if __name__ == "__main__":
    output_dir = "../plots/num_occurrences/"
    p = NumOccurrencesPlot(5, 3, "vertex")
    p.write_plot(os.path.join(output_dir))
