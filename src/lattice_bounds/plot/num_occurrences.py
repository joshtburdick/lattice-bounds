"""Plots number of occurrences of sets of different ranks."""

import os

import colorsys
from matplotlib import pyplot as plt

import lattice_bounds.zeroing_counts
import lattice_bounds.plot.clique_set


class NumOccurrencesPlot:
    """Plots number of occurrences of sets of different ranks."""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        # Size of each square for the grid plots.
        self.size_per_rank = 0.5
        os.makedirs(output_dir, exist_ok=True)

    def make_plot(self, n: int, k: int, zeroing_type: str):
        """Plots a grid of how many times sets of different ranks nest.

        The plot will have a (canonical) set of each rank along the
        x and y axis. At (x,y), it will show the number of distinct
        sets of rank `x` occur (allowing different vertex permutations)
        in a canonical set of rank `y`.
        """
        counts = lattice_bounds.zeroing_counts.ZeroingCounts(
            n=n, k=k, zeroing_type=zeroing_type
        )
        size = self.size_per_rank * counts.num_ranks() + 1
        canonical_sets = counts.zeroing_strategy.canonical_sets()

        plt.figure(figsize=(size, size))
        axs = plt.gca()
        # Plot sets of cliques along the edges.
        plotter = lattice_bounds.plot.clique_set.CliqueSetPlotter(axs, n, k)
        colors = {c: colorsys.hsv_to_rgb(0, 0, 0.25) for c in plotter.cliques}
        for i in range(counts.num_ranks()):
            plotter.plot_cliques((i, -1), canonical_sets[i], colors)
            plotter.plot_cliques((-1, i), canonical_sets[i], colors)

        # Plot counts.
        for x in range(counts.num_ranks()):
            for y in range(x + 1):
                num_occurrences = counts.zeroing_strategy.num_occurrences(y, x)
                axs.text(
                    x,
                    y,
                    str(num_occurrences),
                    fontsize=10,
                    ha="center",
                    va="center",
                )

        # Adjust axes limits
        plt.xlim(-2, counts.num_ranks())
        plt.ylim(-2, counts.num_ranks())
        # Omit bounding box.
        plt.axis("off")
        plt.gca().set_aspect("equal", adjustable="box")
        plt.tight_layout()

        filename = f"num_occurrences_{zeroing_type}_{n}_{k}.png"
        plt.savefig(os.path.join(self.output_dir, filename))
        plt.close()


if __name__ == "__main__":
    p = NumOccurrencesPlot("../plots/")
    p.make_plot(5, 3, "vertex")
