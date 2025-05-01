from pathlib import Path
from typing import List, Optional
from datatypes import Results, ResultsType

import git
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 12})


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
    filepath: Optional[Path] = None,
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
        plt.plot(n_values, performance_array, marker=markers[i], linestyle="-", color=colors[i])
        plt.text(
            n_values[-1],
            performance_array[-1],
            f" {labels[i]}",
            verticalalignment="bottom",
            color=colors[i],
            fontsize=12,
        )

    plt.title(plot_title, fontsize=12, loc="left")
    plt.xlabel(r"$n = \text{input size}$")
    plt.xticks(n_values)
    plt.ylabel("Performance          \n (flops/cycle)          ", rotation=0, labelpad=25, fontsize=12)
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
            n_values=np.array(results.config.n[name]),
            labels=["baseline"],
            colors=["darkblue"],
            markers=["o"],
            filepath=save_dir / name if save_dir else None,
        )


def generate_full_report(results: Results, output_filepath: Optional[str] = None) -> None:
    """
    Generate a full report with all performance plots in a single PDF or PNG file.
    Each page contains two columns of plots.

    Args:
        results (Results): The results object containing performance data and configuration.
        output_filepath (str): The file path to save the report (PDF or PNG).

    Returns:
        None
    """
    # Extract data from results
    performance_data = results.results

    # Determine the number of plots and layout
    num_plots = len(performance_data)
    plots_per_row = 2
    num_rows = (num_plots + plots_per_row - 1) // plots_per_row  # Ceiling division

    dim_img = 20
    fig, axes = plt.subplots(num_rows, plots_per_row, figsize=(2 * dim_img, dim_img * num_rows), dpi=40)
    axes = axes.flatten()  # Flatten the axes array for easier indexing

    # Plot each performance curve
    for idx, (name, list_result) in enumerate(performance_data.items()):
        ax = axes[idx]
        performance_array = np.array(list_result)
        n_values = np.array(results.config.n[name])
        ax.plot(n_values, performance_array, marker="o", linestyle="-", color="darkblue")
        ax.set_title(name, fontsize=20, loc="left")
        ax.set_xlabel(r"$n = \text{input size}$")
        ax.set_xticks(n_values)
        if results.results_type == ResultsType.PERFORMANCE:
            ax.set_ylabel("Performance\n(flops/cycle)", rotation=0, labelpad=25, fontsize=12)
        else:
            ax.set_ylabel("Rountime\n(cycle)", rotation=0, labelpad=25, fontsize=12)

        if results.results_type == ResultsType.PERFORMANCE:
            ax.set_ylim(0, 5)

        ax.grid(True)

    # Hide any unused subplots
    for idx in range(num_plots, len(axes)):
        fig.delaxes(axes[idx])

    # Adjust layout
    plt.tight_layout()

    # Save or display the report

    if output_filepath:
        plt.savefig(output_filepath)
    else:
        plt.show()

    plt.close(fig)
