from typing import Optional
from datatypes import Results, ResultsType
from pathlib import Path

import git
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 12})


def get_git_commit_hash() -> str:
    repo = git.Repo(search_parent_directories=True)
    commit_hash = repo.head.object.hexsha
    return commit_hash


def generate_single_report(results: Results, output_dir: str, speedup=True) -> None:
    """
    Generate a full report with all performance plots in a single PDF or PNG file.
    Each page contains two columns of plots.

    Args:
        results (Results): The results object containing performance data and configuration.
        output_dir (str): The dir where to save the report.

    Returns:
        None
    """
    # Extract data from results
    performance_data = results.results
    if speedup:
        performance_data = results.to_speedup()

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Plot each performance curve in a separate figure
    for name, sub_dict in performance_data.items():
        plt.figure(figsize=(20, 10))  # Create a new figure for each plot

        # Plot each line for the second-level dictionary
        for sub_name, list_result in sub_dict.items():
            performance_array = np.array(list_result)
            n_values = np.array(results.config.n[name])
            plt.plot(n_values, performance_array, marker="o", linestyle="-", label=sub_name)

        plt.title(name, fontsize=20, loc="left")
        plt.xlabel(r"$n = \text{input size}$")
        plt.xticks(n_values)
        if results.results_type == ResultsType.PERFORMANCE:
            plt.ylabel("Performance\n(flops/cycle)", rotation=0, labelpad=25, fontsize=12)
        else:
            plt.ylabel("Runtime\n(cycle)", rotation=0, labelpad=25, fontsize=12)

        if results.results_type == ResultsType.PERFORMANCE:
            plt.ylim(0, 5)

        plt.grid(True)
        plt.legend(fontsize=10)  # Add a legend to distinguish lines

        plt.savefig(f"{output_dir}/plot_{name}.png")
        plt.close()


def generate_full_report(results: Results, output_filepath: Optional[str] = None, speedup=True) -> None:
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
    if speedup:
        performance_data = results.to_speedup()

    # Determine the number of plots and layout
    num_plots = len(performance_data)
    plots_per_row = 2
    num_rows = (num_plots + plots_per_row - 1) // plots_per_row  # Ceiling division

    dim_img = 20
    fig, axes = plt.subplots(num_rows, plots_per_row, figsize=(2 * dim_img, dim_img * num_rows), dpi=100)
    axes = axes.flatten()  # Flatten the axes array for easier indexing

    # Plot each performance curve
    for idx, (name, sub_dict) in enumerate(performance_data.items()):
        ax = axes[idx]

        # Plot each line for the second-level dictionary
        for sub_name, list_result in sub_dict.items():
            performance_array = np.array(list_result)
            n_values = np.array(results.config.n[name])
            ax.plot(n_values, performance_array, marker="o", linestyle="-", label=sub_name)

        ax.set_title(name, fontsize=20, loc="left")
        ax.set_xlabel(r"$n = \text{input size}$")
        ax.set_xticks(n_values)
        if results.results_type == ResultsType.PERFORMANCE:
            ax.set_ylabel("Performance\n(flops/cycle)", rotation=0, labelpad=25, fontsize=12)
        else:
            ax.set_ylabel("Runtime\n(cycle)", rotation=0, labelpad=25, fontsize=12)

        if results.results_type == ResultsType.PERFORMANCE:
            ax.set_ylim(0, 5)

        ax.grid(True)
        ax.legend(fontsize=10)  # Add a legend to distinguish lines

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
