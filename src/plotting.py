"""Visualization utilities for the FX market-making optimal control project.

All functions use the non-interactive Agg backend, save to disk, and close
the figure immediately to avoid memory leaks in batch simulation runs.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Optional

plt.style.use('seaborn-v0_8-whitegrid')


# ------------------------------------------------------------------ #
# Internal helper                                                      #
# ------------------------------------------------------------------ #

def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)


# ------------------------------------------------------------------ #
# Public API                                                           #
# ------------------------------------------------------------------ #

def plot_single_path(
    t_grid: np.ndarray,
    paths: list,
    labels: list,
    title: str,
    save_path: str,
    figsize: tuple = (12, 8),
) -> None:
    """Plot multiple time series on stacked subplots.

    Parameters
    ----------
    t_grid : 1-D array of time points shared by all series.
    paths  : list of 1-D arrays (one per subplot panel).
    labels : list of str, same length as *paths*.
    title  : overall figure title.
    save_path : file path (directory created if absent).
    figsize : (width, height) in inches.
    """
    if not paths:
        return

    _ensure_dir(save_path)
    n_panels = len(paths)
    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(n_panels, 1, hspace=0.45)

    for i, (path, label) in enumerate(zip(paths, labels)):
        ax = fig.add_subplot(gs[i])
        if len(path) > 0:
            ax.plot(t_grid[: len(path)], path, linewidth=1.0)
        ax.set_ylabel(label, fontsize=9)
        ax.tick_params(labelsize=8)
        if i < n_panels - 1:
            ax.set_xticklabels([])

    fig.axes[-1].set_xlabel('Time $t$', fontsize=9)
    fig.suptitle(title, fontsize=11, y=1.01)
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig)


def plot_histogram_comparison(
    data_list: list,
    labels: list,
    title: str,
    save_path: str,
    bins: int = 50,
    figsize: tuple = (10, 6),
) -> None:
    """Plot overlapping (semi-transparent) histograms for distribution comparison.

    Parameters
    ----------
    data_list : list of 1-D arrays.
    labels    : list of str, same length as *data_list*.
    title     : figure title.
    save_path : output file path.
    bins      : number of histogram bins.
    figsize   : (width, height) in inches.
    """
    if not data_list:
        return

    _ensure_dir(save_path)
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.tab10.colors

    for i, (data, label) in enumerate(zip(data_list, labels)):
        arr = np.asarray(data, dtype=float)
        if arr.size == 0:
            continue
        color = colors[i % len(colors)]
        ax.hist(arr, bins=bins, density=True, alpha=0.55,
                label=label, color=color, edgecolor='none')
        # Overlay KDE-style mean line
        ax.axvline(float(np.mean(arr)), linestyle='--', linewidth=1.2,
                   color=color, alpha=0.9)

    ax.set_xlabel('Value', fontsize=10)
    ax.set_ylabel('Density', fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9)
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig)


def plot_cdf(
    data_list: list,
    labels: list,
    title: str,
    save_path: str,
    figsize: tuple = (8, 5),
) -> None:
    """Plot empirical CDFs for each dataset in *data_list*.

    Parameters
    ----------
    data_list : list of 1-D arrays.
    labels    : list of str, same length as *data_list*.
    title     : figure title.
    save_path : output file path.
    figsize   : (width, height) in inches.
    """
    if not data_list:
        return

    _ensure_dir(save_path)
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.tab10.colors

    for i, (data, label) in enumerate(zip(data_list, labels)):
        arr = np.sort(np.asarray(data, dtype=float))
        if arr.size == 0:
            continue
        cdf = np.arange(1, len(arr) + 1) / len(arr)
        ax.plot(arr, cdf, linewidth=1.6, label=label,
                color=colors[i % len(colors)])

    ax.set_xlabel('Value', fontsize=10)
    ax.set_ylabel('Cumulative probability', fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1)
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig)


def plot_scatter(
    x: np.ndarray,
    y: np.ndarray,
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: str,
    figsize: tuple = (7, 5),
) -> None:
    """Scatter plot with Pearson correlation annotation.

    Parameters
    ----------
    x, y      : 1-D arrays of the same length.
    xlabel    : x-axis label.
    ylabel    : y-axis label.
    title     : figure title.
    save_path : output file path.
    figsize   : (width, height) in inches.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or y.size == 0:
        return

    _ensure_dir(save_path)
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(x, y, s=10, alpha=0.4, color='steelblue', edgecolors='none')

    corr = float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 else float('nan')
    ax.annotate(
        f'$\\rho = {corr:.3f}$',
        xy=(0.05, 0.92), xycoords='axes fraction',
        fontsize=10, color='#333333',
    )

    # Least-squares trend line
    if len(x) > 1:
        m, b_intercept = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 200)
        ax.plot(x_line, m * x_line + b_intercept, 'r--', linewidth=1.2, alpha=0.8)

    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11)
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
