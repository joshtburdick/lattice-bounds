"""Plots number of occurrences of sets of different ranks.

FIXME:
- for each entry in the grid, show outer set in blue, inner set in red?
  - and an example overlap (in purple)
- re-enable axis ticks, and label ticks with clique diagrams?
"""

import os

import colorsys
from matplotlib import pyplot as plt
import numpy as np

import lattice_bounds.zeroing_counts
import lattice_bounds.plot.clique_set

rng = np.random.default_rng(42)


class NumOccurrencesPlot:
    """Plots number of occurrences of sets of different ranks."""

    # pylint: disable=too-many-instance-attributes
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
        self.big_set_color = colorsys.hsv_to_rgb(2 / 3, 0.75, 0.25)
        self.little_set_color = colorsys.hsv_to_rgb(0, 0.75, 0.25)

    def plot_cliques_on_edges(self):
        """Plot sets of cliques along the edges."""
        for i in range(self.counts.num_ranks()):
            self.plotter.plot_cliques(
                (i, -1),
                self.canonical_sets[i],
                {c: self.big_set_color for c in self.plotter.cliques},
                alpha=0.1,
            )
            self.plotter.plot_cliques(
                (-1, i),
                self.canonical_sets[i],
                {c: self.little_set_color for c in self.plotter.cliques},
            )

    def plot_counts(self):
        """Plots counts for different nested clique sets."""
        for x in range(self.counts.num_ranks()):
            for y in range(x + 1):
                # Get the sets to plot
                big_set_renamings = list(
                    self.counts.all_clique_set_renamings(self.canonical_sets[x])
                )
                big_set = big_set_renamings[rng.choice(len(big_set_renamings))]
                little_set_renamings = list(
                    self.counts.all_clique_set_renamings(self.canonical_sets[y])
                )
                little_sets = [s for s in little_set_renamings if s <= big_set]
                little_set = little_sets[rng.choice(len(little_sets))]
                # Plot sets of cliques, overlaid.
                self.plotter.plot_cliques(
                    (x, y),
                    big_set,
                    {c: self.big_set_color for c in self.plotter.cliques},
                    alpha=0.05,
                )
                self.plotter.plot_cliques(
                    (x, y),
                    little_set,
                    {c: self.little_set_color for c in self.plotter.cliques},
                    alpha=0.1,
                )
                # Draw count over the sets.
                num_occurrences = self.counts.zeroing_strategy.num_occurrences(y, x)
                self.axs.text(
                    x - 0.3,
                    y + 0.2,
                    str(num_occurrences),
                    fontsize=14,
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

        self.plot_cliques_on_edges()
        self.plot_counts()

        # Adjust axes limits
        self.axs.set_xlim(-1.5, self.counts.num_ranks() - 0.5)
        self.axs.set_ylim(-1.5, self.counts.num_ranks() - 0.5)
        # Adjust ticks
        self.axs.set_xticks(range(self.counts.num_ranks()))
        self.axs.set_yticks(range(self.counts.num_ranks()))

        plt.xlabel("Rank of larger set")
        plt.ylabel("Rank of smaller set")
        plt.axhline(y=-0.5, color="k", alpha=0.4, linestyle="-", linewidth=0.5)
        plt.axvline(x=-0.5, color="k", alpha=0.4, linestyle="-", linewidth=0.5)
        plt.gca().set_aspect("equal", adjustable="box")

        plt.tight_layout()
        filename = f"num_occurrences_{self.zeroing_type}_{self.n}_{self.k}.png"
        plt.savefig(os.path.join(output_dir, filename))
        plt.close()


if __name__ == "__main__":
    print("Note: this draws plots, but counts are currently wrong.")
    p = NumOccurrencesPlot(6, 3, "edge")
    p.write_plot("../plots/num_occurrences/")
