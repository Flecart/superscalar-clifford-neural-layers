from typing import Optional
from pathlib import Path
from datatypes import Results
from flops_counting import FlopReader

import git
import math
import numpy as np
import matplotlib.pyplot as plt


plt.rcParams.update({"font.size": 12})

markers = ["o", "s", "D", "^", "v", "<", ">", "p", "*", "h", "+", "x"]


def get_git_commit_hash() -> str:
    repo = git.Repo(search_parent_directories=True)
    commit_hash = repo.head.object.hexsha
    return commit_hash


def generate_speedup_report_single(results: Results, output_dir: str, speedup=True) -> None:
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
    performance_data = results.cycles
    if speedup:
        performance_data = results.to_speedup()

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Plot each performance curve in a separate figure
    for name, sub_dict in performance_data.items():
        i = 0
        plt.figure(figsize=(10, 5))  # Create a new figure for each plot
        n_values = np.array(results.config.n[name])

        # Plot each line for the second-level dictionary
        for sub_name, list_result in sub_dict.items():
            performance_array = np.array(list_result)
            plt.plot(n_values, performance_array, marker=markers[i % len(markers)], linestyle="-", label=sub_name)
            i += 1

        plt.title(name, fontsize=16, loc="left")
        plt.xlabel(r"$n = \text{input size}$")
        plt.xticks(n_values)
        if not speedup:
            plt.ylabel("Runtime\n(cycle)", rotation=0, labelpad=25, fontsize=12)
        else:
            plt.ylabel("Speedup", rotation=0, labelpad=25, fontsize=12)

        plt.grid(True)
        plt.xscale("log", base=2)
        # put labels not as 2^x but as x
        plt.xticks(n_values, [f"{int(val)}" for val in n_values])

        plt.legend(fontsize=10)  # Add a legend to distinguish lines

        plt.savefig(f"{output_dir}/plot_{name}.png")
        plt.close()


def roofline_single_plot(results: Results, path: Optional[str] = None) -> None:
    f_reader = FlopReader()
    # Define the x and y axis values for the roofline plot
    # Operational Intensity (FLOP/Byte)
    x = np.array([2**i for i in range(-3, 7)])
    y = np.array([2**i for i in range(-3, 5)])  # Performance (GFLOP/s)
    linea = np.array([2**i for i in range(-6, 4)])  # Line for application data

    # Iterate over each function and its versions in the results
    for func_name, versions in results.cycles.items():
        # Create a new figure for each function
        plt.figure(figsize=(10, 6), dpi=100)

        # Plot the performance ceiling lines (horizontal rooflines)
        plt.plot(
            x,
            np.ones_like(x) * 4,
            label="Peak Performance Roofline (No SIMD)",
            color="hotpink",
            linestyle="--",
            alpha=0.3,
        )
        plt.plot(
            x, np.ones_like(x) * 32, label="Peak Performance Roofline (SIMD)", color="red", linestyle="--", alpha=0.3
        )

        # Plot the application data line
        plt.plot(linea, linea * 8, label="Memory Bandwidth Roofline", color="blue")

        # Set the scales of both axes to logarithmic
        plt.xscale("log")
        plt.yscale("log")
        plt.xticks(x, [f"{int(val)}" if val > 1 else f"1/{int(2**-math.log(val, 2))}" for val in x])
        plt.yticks(y, [f"{int(val)}" if val > 1 else f"1/{int(2**-math.log(val, 2))}" for val in y])

        # Labeling the axes
        plt.xlabel("Operational Intensity (FLOP/Byte)", fontsize=12)
        plt.ylabel("Performance (FLOP/cycle)", fontsize=12)
        params = results.config.n[func_name]

        for j, (version_name, cycle_data) in enumerate(versions.items()):
            # Extract the corresponding flops and bytes data
            bytes_data = results.bytes[func_name][version_name]
            if not f_reader.check_flops(func_name, version_name):
                print("skipping ", func_name, version_name, " for no data")
                continue
            flops_data = [f_reader.get_flops(func_name, version_name, i) for i in params]

            # Ensure all lists have the same length
            assert (
                len(cycle_data) == len(flops_data) == len(bytes_data) == len(params)
            ), f"Data length mismatch for {func_name} {version_name}"
            prev_operational_intensity = None
            prev_performance = None
            # Iterate over the parameters and calculate performance metrics
            for i, (cycles, flops, bytes_, param) in enumerate(zip(cycle_data, flops_data, bytes_data, params)):
                # Calculate operational intensity (FLOP/Byte) and performance (GFLOP/s)
                operational_intensity = flops / bytes_ if bytes_ > 0 else 0
                performance = flops / cycles if cycles > 0 else 0

                # Print the calculated metrics for debugging
                print(
                    f"{func_name}({version_name}, param={param}): "
                    f"Operational Intensity={operational_intensity}, Performance={performance}"
                )

                # Plot the points and connect them with a line
                color = f"C{j}"  # Use a different color for each parameter
                if i > 0:
                    plt.plot(
                        [prev_operational_intensity, operational_intensity],
                        [prev_performance, performance],
                        color=color,
                        linestyle="-",
                        alpha=0.7,
                    )
                plt.scatter(
                    operational_intensity, performance, color=color, label=f"{version_name}" if i == 0 else None
                )

                # Add text only for the first and last points
                if i == 0 or i == len(params) - 1:
                    plt.text(
                        operational_intensity * (0.8 if i == 0 else 1.2),
                        performance,
                        f"{param}",
                        fontsize=8,
                        color=color,
                    )

                # Store the current point as the previous point for the next iteration
                prev_operational_intensity, prev_performance = operational_intensity, performance

        # Adjust the axis limits
        plt.ylim(np.min(y) - 0.01, np.max(y) + 1)
        plt.xlim(np.min(x) - 0.01, np.max(x) + 1)

        # Adding title and legend
        plt.title(f"Roofline Plot for {func_name}, n = {','.join([ str(val) for val in  params])}", fontsize=14)
        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fancybox=True, shadow=True)

        # Show grid on the log scale
        plt.grid(True, which="both", ls="--")

        # Save or display the plot
        if path:
            plt.savefig(f"{path}_{func_name}.png", bbox_inches="tight")
        else:
            plt.show()
        plt.close()


def generate_single_report_with_both_graph(results: Results, output_dir: str) -> None:
    """
    Generate a report with both roofline and speedup plots for each function.
    Each figure contains two subplots: one for the roofline plot and one for the speedup plot.

    Args:
        results (Results): The results object containing performance data and configuration.
        output_dir (str): The directory where to save the report.

    Returns:
        None
    """
    f_reader = FlopReader()
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Extract data from results
    performance_data = results.cycles
    speedup_data = results.to_speedup()

    # Define the x and y axis values for the roofline plot
    x = np.array([2**i for i in range(-3, 7)])
    y = np.array([2**i for i in range(-3, 6)])  # Performance
    linea = np.array([2**i for i in range(-6, 4)])  # Line for application data

    # Iterate over each function and its versions in the results
    for func_name, versions in performance_data.items():
        params = results.config.n[func_name]

        # Create a new figure with two subplots
        fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=100)
        roofline_ax, speedup_ax = axes

        # --- Roofline Plot ---
        roofline_ax.plot(
            x,
            np.ones_like(x) * 4,
            label="Peak Performance Roofline (No SIMD)",
            color="hotpink",
            linestyle="--",
            alpha=0.3,
        )
        roofline_ax.plot(
            x, np.ones_like(x) * 32, label="Peak Performance Roofline (SIMD)", color="red", linestyle="--", alpha=0.3
        )
        roofline_ax.plot(linea, linea * 8, label="Memory Bandwidth Roofline", color="blue")
        roofline_ax.set_xscale("log")
        roofline_ax.set_yscale("log")
        roofline_ax.set_xticks(x)
        roofline_ax.set_xticklabels([f"{int(val)}" if val > 1 else f"1/{int(2**-math.log(val, 2))}" for val in x])
        roofline_ax.set_yticks(y)
        roofline_ax.set_yticklabels([f"{int(val)}" if val > 1 else f"1/{int(2**-math.log(val, 2))}" for val in y])
        roofline_ax.set_xlabel("Operational Intensity (FLOP/Byte)", fontsize=12)
        roofline_ax.set_ylabel("Performance (FLOP/cycle)", fontsize=12)

        for j, (version_name, cycle_data) in enumerate(versions.items()):
            bytes_data = results.bytes[func_name][version_name]
            if not f_reader.check_flops(func_name, version_name):
                print("Skipping ", func_name, version_name, " for no data")
                continue
            flops_data = [f_reader.get_flops(func_name, version_name, i) for i in params]

            assert (
                len(cycle_data) == len(flops_data) == len(bytes_data) == len(params)
            ), f"Data length mismatch for {func_name} {version_name}"

            prev_operational_intensity = None
            prev_performance = None
            for i, (cycles, flops, bytes_, param) in enumerate(zip(cycle_data, flops_data, bytes_data, params)):
                operational_intensity = flops / bytes_ if bytes_ > 0 else 0
                performance = flops / cycles if cycles > 0 else 0

                print(
                    f"{func_name}({version_name}, param={param}): "
                    f"Operational Intensity={operational_intensity}, Performance={performance}"
                )
                color = f"C{j}"
                if i > 0:
                    roofline_ax.plot(
                        [prev_operational_intensity, operational_intensity],
                        [prev_performance, performance],
                        color=color,
                        linestyle="-",
                        alpha=0.7,
                    )
                roofline_ax.scatter(
                    operational_intensity, performance, color=color, label=f"{version_name}" if i == 0 else None
                )

                if i == 0 or i == len(params) - 1:
                    roofline_ax.text(
                        operational_intensity * (0.8 if i == 0 else 1.2),
                        performance,
                        f"{param}",
                        fontsize=8,
                        color=color,
                    )

                prev_operational_intensity, prev_performance = operational_intensity, performance

        roofline_ax.set_ylim(np.min(y) - 0.01, np.max(y) + 1)
        roofline_ax.set_xlim(np.min(x) - 0.01, np.max(x) + 1)
        roofline_ax.set_title(f"Roofline Plot for {func_name}", fontsize=14)
        roofline_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fancybox=True, shadow=True)
        roofline_ax.grid(True, which="both", ls="--")

        # --- Speedup Plot ---
        n_values = np.array(results.config.n[func_name])
        i = 0
        for sub_name, list_result in speedup_data[func_name].items():
            performance_array = np.array(list_result)
            speedup_ax.plot(
                n_values, performance_array, marker=markers[i % len(markers)], linestyle="-", label=sub_name
            )
            i += 1

        speedup_ax.set_title(f"Speedup Plot for {func_name}", fontsize=14)
        speedup_ax.set_xlabel(r"$n = \text{input size}$")
        speedup_ax.set_xticks(n_values)
        speedup_ax.set_xticklabels([f"{int(val)}" for val in n_values])
        speedup_ax.set_ylabel("Speedup", rotation=0, labelpad=25, fontsize=12)
        speedup_ax.grid(True)
        speedup_ax.set_xscale("log", base=2)
        speedup_ax.legend(fontsize=10)

        # Save the combined figure
        plt.tight_layout()
        plt.savefig(f"{output_dir}/combined_plot_{func_name}.png")
        plt.close()


def generate_speedup_report_all(results: Results, output_filepath: Optional[str] = None, speedup=True) -> None:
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
    performance_data = results.cycles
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
        if not speedup:
            ax.set_ylabel("Runtime\n(cycle)", rotation=0, labelpad=25, fontsize=12)
        else:
            ax.set_ylabel("Speedup", rotation=0, labelpad=25, fontsize=12)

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
