#!/usr/bin/env python3
"""
Plots sets of cliques.
"""

import colorsys
import itertools

import matplotlib
import numpy as np

# set seedf
np.random.seed(12345)


def color_with_hue(h):
    """Makes a color with some hue."""
    return colorsys.hsv_to_rgb(h, 0.5, 0.5)


def scale_lightness(rgb, scale_l):
    """Scales the lightness of a color.

    From
    https://stackoverflow.com/questions/37765197/darken-or-lighten-a-color-in-matplotlib
    """
    # convert RGB to HLS
    h, l, s = colorsys.rgb_to_hls(*rgb)
    # manipulate h, l, s values and return as RGB
    return colorsys.hls_to_rgb(h, min(1, l * scale_l), s=s)


class CliqueSetPlotter:
    """Plots cliques in a figure."""

    def __init__(self, axs, n, k, radius=0.4, vertex_0_theta=0):
        """
        axs: context on which to plot
        n: number of vertices in each set of cliques
        k: clique size
        colors: dict mapping cliques to colors
        r: radius of the circular arrangement of vertices
        vertex_0_theta: angle at which to place vertex 0
        """
        self.axs = axs
        self.n = n
        self.k = k
        self.radius = radius
        self.alpha = 0.4
        # compute the vertices (not taking radius into account)
        theta = np.linspace(0, 2 * np.pi, n, endpoint=False) + vertex_0_theta
        self.vertex = np.stack([np.cos(theta), np.sin(theta)])
        self.cliques = [frozenset(s) for s in itertools.combinations(range(n), k)]
        self.cliques.sort()

    def get_vertices(self, center):
        """Gets all the vertices, centered at some location."""
        return self.radius * self.vertex + np.array([center]).T

    def plot_cliques(self, center, cliques, colors, alpha=None):
        """Plots some cliques.

        center: the center, as a 2-element tuple, or np.array of shape (2,)
        cliques: the cliques, as a list of k-element tuples of ints
        colors: how to color the cliques
        Side effects: plots the cliques
        """
        # if there are no cliques, plot an "empty set" sign
        if not cliques:
            # To force this to be "visible", we draw an invisible
            # patch around the center.
            self.axs.add_patch(
                matplotlib.patches.Circle(
                    center,
                    radius=0.2,
                    edgecolor="black",
                    facecolor="white",
                    alpha=0,
                )
            )
            self.axs.text(
                np.array(center)[0],
                np.array(center)[1],
                "$\\emptyset$",
                fontsize=10,
                ha="center",
                va="center",
            )
            return
        vertices = self.get_vertices(center)
        for s in cliques:
            v = vertices[:, list(s)]
            self.axs.fill(
                v[0, :],
                v[1, :],
                edgecolor=colors[s],
                facecolor=scale_lightness(colors[s], 2),
                lw=1,
                alpha=(alpha if alpha else self.alpha),
                joinstyle="round",
            )
