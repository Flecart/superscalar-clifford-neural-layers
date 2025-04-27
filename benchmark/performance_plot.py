import os
import math
import subprocess
from pathlib import Path
from typing import List, Optional

import git
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 12})

from datatypes import Results,Config

def get_git_commit_hash() -> str:
    repo = git.Repo(search_parent_directories=True)
    commit_hash = repo.head.object.hexsha
    return commit_hash

def plot_performances(
    plot_title: str,
    performance_arrays: List[np.ndarray],
    n_values: np.ndarray,
    labels: List[str],
    colors: List[str],
    markers: List[str],
    filepath: Optional[Path] = None
) -> None:
    """
    Plot performance curves against input sizes and save or display the plot.

    Args:
        plot_title (str): Title of the plot.
        performance_arrays (List[np.ndarray]): List of arrays containing performance measurements (e.g., flops per cycle).
        n_values (np.ndarray): Array of n-values for the x-axis.
        labels (List[str]): List of labels corresponding to each performance series.
        colors (List[str]): List of colors for each performance series.
        markers (List[str]): List of marker styles for each performance series.
        save (bool, optional): Whether to save the plot as a file. If False, the plot will be displayed. Defaults to True.
        filepath (Optional[str], optional): File path to save the plot. Required if save is True.

    Returns:
        None
    """
    plt.figure(figsize=(8, 6), dpi=180)
    for i, performance_array in enumerate(performance_arrays):
        plt.plot(n_values, performance_array, marker=markers[i], linestyle='-', color=colors[i])
        plt.text(
            n_values[-1],
            performance_array[-1],
            f" {labels[i]}",
            verticalalignment="bottom",
            color=colors[i],
            fontsize=12
        )

    plt.title(plot_title, fontsize=12, loc='left')
    plt.xlabel(r'$n = \text{input size}$')
    plt.xticks(n_values)
    plt.ylabel('Performance          \n (flops/cycle)          ', rotation=0, labelpad=25, fontsize=12)
    plt.tight_layout()
    plt.grid(True)
    if filepath:
        plt.savefig(filepath)
    else:
        plt.show()

def generate_report(results: Results, save_dir=None):
    save_dir = Path(save_dir) if isinstance(save_dir, str) else save_dir
    for name, list_result in results.results.items():
        plot_performances(
            plot_title=f"{name}",
            performance_arrays=[np.array(list_result)],
            n_values=np.array(results.config.n),
            labels=["baseline"],
            colors=["darkblue"],
            markers=["o"],
            filepath=save_dir / name if save_dir else None
        )
