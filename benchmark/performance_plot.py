from ast import Param, Sub
from typing import Optional
from pathlib import Path

from torch import func
from datatypes import Results
from flops_counting import FlopReader

import git
import math
import numpy as np
import matplotlib.pyplot as plt


plt.style.use("seaborn-v0_8")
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
        plt.plot(linea, linea * 17, label="Memory Bandwidth Roofline", color="blue")
        plt.plot(linea, linea * (71 / 1.8), label="L3 Bandwidth Roofline", color="blue")
        plt.plot(linea, linea * (176 / 1.8), label="L2 Bandwidth Roofline", color="blue")
        plt.plot(linea, linea * (393 / 1.8), label="L1 Bandwidth Roofline", color="blue")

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
            flops_data = np.array(results.flops[func_name][version_name])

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
        plt.title(f"Roofline Plot for {func_name}, n = {','.join([str(val) for val in params])}", fontsize=14)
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
    # f_reader = FlopReader()
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Extract data from results
    performance_data = results.cycles
    speedup_data = results.to_speedup()

    # Iterate over each function and its versions in the results
    for func_name, versions in performance_data.items():
        params = results.config.n[func_name]

        # Create a new figure with two subplots
        _, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=100)
        roofline_ax, speedup_ax = axes

        # --- Roofline Plot ---

        # Define the x and y lims
        x_min = 2**-2
        x_max = 2**8

        y_min = 2**-2
        y_max = 2**5

        # Plot performance of each version
        for j, (version_name, cycle_data) in enumerate(versions.items()):
            bytes_data = np.array(results.bytes[func_name][version_name])
            flops_data = np.array(results.flops[func_name][version_name])
            cycles_ = np.array(cycle_data)

            assert (
                len(cycle_data) == len(flops_data) == len(bytes_data) == len(params)
            ), f"Data length mismatch for {func_name} {version_name}"

            # Calculate operational intensity and performance
            operational_intensity = flops_data / bytes_data
            operational_intensity = np.where(bytes_data > 0, operational_intensity, 0)
            performance = flops_data / cycles_
            performance = np.where(cycles_ > 0, performance, 0)

            x_min = min(x_min, np.min(operational_intensity))
            x_max = max(x_max, np.max(operational_intensity))
            y_min = min(y_min, np.min(performance))
            y_max = max(y_max, np.max(performance))

            # Plot the points
            roofline_ax.plot(
                operational_intensity,
                performance,
                linestyle="-",
                color=f"C{j}",
                label=f"{version_name}",
                marker=markers[j % len(markers)],
            )

            for p, n in enumerate(params):
                print(
                    f"{func_name}({version_name}, param={n}): "
                    f"Operational Intensity={operational_intensity[p]}, Performance={performance[p]}"
                )
                if p == 0 or p == len(params) - 1:
                    roofline_ax.text(
                        operational_intensity[p] * (0.8 if p == 0 else 1.1),
                        performance[p],
                        f"{n}",
                        fontsize=8,
                        color=f"C{j}",
                    )

        # # Set the x and y limits
        x = np.array([2**i for i in range(int(np.log2(x_min)) - 1, int(np.log2(x_max * 4) + 1.25))])
        y = np.array([2**i for i in range(int(np.log2(y_min)) - 1, int(np.log2(y_max) + 1.25))])

        # Peak performance line for no SIMD
        roofline_ax.plot(x, np.ones_like(x) * 4, color="grey", linewidth=2, zorder=1)
        roofline_ax.annotate(
            "Peak Performance",
            xy=(x[0], 4.2),
            fontsize=10,
            color="grey",
        )
        roofline_ax.annotate(
            "(No SIMD)",
            xy=(x[0], 3.15),
            fontsize=10,
            color="grey",
        )

        # Peak performance line for SIMD
        roofline_ax.plot(x, np.ones_like(x) * 32, color="dimgrey", linewidth=2, zorder=1)
        roofline_ax.annotate(
            "Peak Performance (SIMD)",
            xy=(x[0], 25),
            fontsize=10,
            color="dimgrey",
        )

        # Memory bandwidth line

        # Plot parameters
        roofline_ax.set_xscale("log")
        roofline_ax.set_yscale("log")
        roofline_ax.set_xticks(x)
        roofline_ax.set_xticklabels([f"{int(val)}" if val > 1 else f"1/{int(2**-math.log(val, 2))}" for val in x])
        roofline_ax.set_yticks(y)
        roofline_ax.set_yticklabels([f"{int(val)}" if val > 1 else f"1/{int(2**-math.log(val, 2))}" for val in y])
        roofline_ax.set_xlabel("Operational Intensity (FLOP/Byte)", fontsize=12)
        roofline_ax.set_ylabel("Performance (FLOP/cycle)", fontsize=12)
        roofline_ax.set_ylim(y[0], y_max + 1)
        roofline_ax.set_xlim(x[0], x_max)
        roofline_ax.set_title(f"Roofline plot for {func_name}", fontsize=14)
        roofline_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fancybox=True, shadow=True)
        roofline_ax.grid(True, which="both", ls="--", zorder=0)

        # --- Speedup Plot ---
        n_values = np.array(results.config.n[func_name])
        i = 0
        for sub_name, list_result in speedup_data[func_name].items():
            performance_array = np.array(list_result)
            speedup_ax.plot(
                n_values, performance_array, marker=markers[i % len(markers)], linestyle="-", label=sub_name
            )
            i += 1

        # Plot parameters
        speedup_ax.set_title(f"Speedup plot for {func_name}", fontsize=14)
        speedup_ax.grid(True, which="both", ls="--")
        speedup_ax.set_ylabel("Speedup", fontsize=12)
        speedup_ax.set_xlabel(r"$n = \text{input size}$")
        speedup_ax.set_xscale("log", base=2)
        speedup_ax.set_xticks(n_values)
        speedup_ax.set_xticklabels([f"{int(val)}" for val in n_values])
        speedup_ax.legend(fontsize=10)
        speedup_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fancybox=True, shadow=True)

        plt.tight_layout()

        # Display annotations for all bandwidths
        for i, (bandwidth, label, color) in enumerate(
            [
                (17, "Memory Bandwidth", "#000000"),
                (71 / 1.8, "L3 Bandwidth", "#301934"),
                (176 / 1.8, "L2 Bandwidth", "#1B1212"),
                (393 / 1.8, "L1 Bandwidth", "#353935"),
            ]
        ):
            linea = np.array([2**i for i in range(int(np.log2(x_min)) - 1, 3)])
            roofline_ax.plot(linea, linea * bandwidth, label=None, color=color, alpha=0.7, linewidth=1.5, zorder=1)
            x1_display, y1_display = roofline_ax.transData.transform([(0.5, 0.5 * bandwidth)])[0]
            x2_display, y2_display = roofline_ax.transData.transform([(4, 4 * bandwidth)])[0]
            angle = np.degrees(np.arctan2(y2_display - y1_display, x2_display - x1_display))
            roofline_ax.annotate(
                label,
                xy=(1 / ((i + 2) ** 2), bandwidth / ((i + 2) ** 2) * 0.9),
                rotation=angle,
                fontsize=10,
                color="black",
            )

        # Save the combined figure
        plt.savefig(f"{output_dir}/combined_plot_{func_name}.png")
        plt.close()


def speed_up_graph(styles,data,title,type):
    fig, ax = plt.subplots()
    x_values = set()
    for xt,yt,name,version in data:
        ax.set_ylabel("Speedup", rotation=90, labelpad=25, fontsize=12)
        x = xt[-1] if not styles[name][3] else xt[0]
        y = yt[-1] if not styles[name][3] else yt[0]
        xy=(x,y)
        xytext=(x * styles[name][0], y * styles[name][1])
        ax.annotate(
            f"{name}",
            xy=xy,
            xytext=xytext,
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", edgecolor=styles[name][2], facecolor=styles[name][2], alpha=0.5),
        )
        ax.plot(xt, yt, color=styles[name][2],marker="o", linestyle="-")
        x_values = x_values.union(set(xt))

    ax.set_title(title)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(x_values))
    ax.set_xticklabels([f"{int(val)}" for val in sorted(x_values)])
    ax.set_xlabel("input size")
    ax.grid(True)

    # plt.tight_layout()

    # Save or display the report
    # plt.show()
    plt.savefig(f"/tmp/speedup_{type}.png")

def max_speedup(results: Results, output_filepath: Optional[str] = None, speedup=True) -> None:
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
    def _find_by_type(name_type):
        data = []
        for idx, (name, sub_dict) in enumerate(performance_data.items()):
            max_speedup_sub_name = None
            max_speedup_array = None
            max_speedup_value = -float("inf")

            for sub_name, list_result in sub_dict.items():
                if "unroll" in name_type:
                    if "vector" in sub_name:
                        continue
                elif "first" in name_type :
                    if "vector" in sub_name:
                        continue
                    elif name_type not in sub_name :
                        continue
                elif name_type not in sub_name :
                    continue
                performance_array = np.array(list_result)
                current_max_speedup = np.max(performance_array)
                if current_max_speedup > max_speedup_value:
                    max_speedup_value = current_max_speedup
                    max_speedup_sub_name = sub_name
                    max_speedup_array = performance_array

            if max_speedup_sub_name and max_speedup_array is not None:
                data.append((results.config.n[name],max_speedup_array,name,max_speedup_sub_name))
                print(max_speedup_sub_name)
            else:
                print(f'{name} not plotted!!!')
        return data

    speed_up_graph(
    {
       "clifford_g3_sum_vsilu":(0.2,0.88, 'blue',False),
       "clifford_g3_mean_vsilu":(1,0.85, 'green',True),
       "clifford_g3_linear_vsilu":(1,1.2, 'red',False),
       "clifford_linear_1d_forward":(0.2,0.94, 'purple',False),
       "clifford_linear_2d_forward":(1,1.05, 'orange',True),
       "clifford_linear_3d_forward":(0.5,0.9, 'brown',True),
       "clifford_conv_1d_forward":(0.2,1.05, 'pink',False),
       "clifford_conv_2d_forward":(1,0.95, 'cyan',True),
       "clifford_conv_3d_forward":(0.5,1.05, 'magenta',True),
       "clifford_g3_conv_2d_forward":(1,1.09, 'yellow',True),
       "clifford_g3_conv_2d_trans_forward":(1,1.2, 'grey',True),
   } ,_find_by_type("vect"),"Functions speedup with vectorization","vectorized")
    speed_up_graph(
    {
       "clifford_g3_sum_vsilu":(0.2,0.80, 'blue',False),
       "clifford_g3_mean_vsilu":(0.5,1.15, 'green',True),
       "clifford_g3_linear_vsilu":(1,1.1, 'red',True),
       "clifford_linear_1d_forward":(0.2,0.94, 'purple',False),
       "clifford_linear_2d_forward":(1,1.05, 'orange',True),
       "clifford_linear_3d_forward":(0.5,0.90, 'brown',False),
       "clifford_conv_1d_forward":(0.2,1.05, 'pink',False),
       "clifford_conv_2d_forward":(1,1.1, 'cyan',True),
       "clifford_conv_3d_forward":(1,0.9, 'magenta',True),
       "clifford_g3_conv_2d_forward":(1,1.1, 'yellow',False),
       "clifford_g3_conv_2d_trans_forward":(1,0.94, 'grey',True),
   } ,_find_by_type("unroll"),"Function speed with scalar computations","scalar")


def generate_roofline_for_report(results: Results) -> None:
    """
    Generate a report with both roofline and speedup plots for each function.
    Each figure contains two subplots: one for the roofline plot and one for the speedup plot.

    Args:
        results (Results): The results object containing performance data and configuration.
        output_dir (str): The directory where to save the report.

    Returns:
        None
    """
    performance_data = results.cycles
    speedup_data = results.to_speedup()

    # Iterate over each function and its versions in the results
    _, roofline_ax = plt.subplots( figsize=(8, 7), dpi=100)
    x_min = 2**-2
    x_max = 2**8

    y_min = 2**-2
    y_max = 2**5
    params_all = set()
    c = [ 'blue', 'green', 'red', 'purple', 'orange', 'brown', 'pink', 'cyan', 'magenta', 'teal', 'grey' ]
    styles = {
       "clifford_g3_sum_vsilu":(1.1,1.1, 'blue',False),
       "clifford_g3_mean_vsilu":(1.1,1.1, 'green',True),
       "clifford_g3_linear_vsilu":(1.1,1.1, 'red',False),
       "clifford_linear_1d_forward":(1.1,1.1, 'purple',False),
       "clifford_linear_2d_forward":(1.1,1.15, 'orange',True),
       "clifford_linear_3d_forward":(1,0.95, 'brown',True),
       "clifford_conv_1d_forward":(1.1,1.15, 'pink',False),
       "clifford_conv_2d_forward":(1,1.1, 'cyan',True),
       "clifford_conv_3d_forward":(0.5,1.15, 'magenta',True),
       "clifford_g3_conv_2d_forward":(0.5,0.9, 'yellow',True),
       "clifford_g3_conv_2d_trans_forward":(1.1,1.1, 'grey',True),
   }
    for i,(func_name, versions) in enumerate(performance_data.items()):
        params = results.config.n[func_name]
        params_all = params_all.union(set(params))

        best_cycle = None
        best_version_name = None
        best_j = None

        for j, (version_name, cycle_data) in enumerate(versions.items()):
            cycles_ = np.array(cycle_data)
            if version_name ==  'baseline':
                best_cycle = cycles_
                best_version_name = version_name
                best_j = j
            # if best_cycle is None or np.min(cycles_) < np.min(best_cycle):
            #     best_cycle = cycles_
            #     best_version_name = version_name
            #     best_j = j

        cycle_data = best_cycle
        version_name = best_version_name
        print(func_name,best_version_name)
        j = best_j
        bytes_data = np.array(results.bytes[func_name][version_name])
        flops_data = np.array(results.flops[func_name][version_name])
        cycles_ = np.array(cycle_data)

        assert (
            len(cycle_data) == len(flops_data) == len(bytes_data) == len(params)
        ), f"Data length mismatch for {func_name} {version_name}"

        # Calculate operational intensity and performance
        operational_intensity = flops_data / bytes_data
        operational_intensity = np.where(bytes_data > 0, operational_intensity, 0)
        performance = flops_data / cycles_
        performance = np.where(cycles_ > 0, performance, 0)

        x_min = min(x_min, np.min(operational_intensity))
        x_max = max(x_max, np.max(operational_intensity))
        y_min = min(y_min, np.min(performance))
        y_max = max(y_max, np.max(performance))

        # Plot the points
        roofline_ax.plot(
            operational_intensity,
            performance,
            linestyle="-",
            color=c[i],
            label=f"{func_name}",
            marker=markers[j % len(markers)],
        )
        cstyle= styles[func_name]
        xy =(operational_intensity[-1],performance[-1])
        if cstyle[3]:
           xy=(operational_intensity[0],performance[0])
        xy = (xy[0]*cstyle[0],xy[1]*cstyle[1])
        roofline_ax.annotate(
            f"{func_name}",
            xy=xy,
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", edgecolor=c[i], facecolor=c[i], alpha=0.5),
        ).draggable(True)

        # for p, n in enumerate(params):
        #     print(
        #         f"{func_name}({version_name}, param={n}): "
        #         f"Operational Intensity={operational_intensity[p]}, Performance={performance[p]}"
        #     )
        #     # if and p == 0 or p == len(params) - 1:
        #     #     roofline_ax.text(
        #     #         operational_intensity[p] * (0.7 if p == 0 else 1.3),
        #     #         performance[p],
        #     #         f"{n}",
        #     #         fontsize=8,
        #     #         color=c[i],
        #     #     )

    x = np.array([2**i for i in range(int(np.log2(x_min)) - 1, int(np.log2(x_max) + 2.25))])
    y = np.array([2**i for i in range(int(np.log2(y_min)) - 1, int(np.log2(y_max) + 1.25))])

    # Peak performance line for no SIMD
    roofline_ax.plot(x, np.ones_like(x) * 4, color="grey", linewidth=2, zorder=1)
    roofline_ax.annotate(
        "Peak Performance (No SIMD)",
        xy=(x[8], 3.15),
        fontsize=10,
        color="grey",
    ).draggable(True)
    # roofline_ax.legend()
    # Peak performance line for SIMD
    roofline_ax.plot(x, np.ones_like(x) * 32, color="dimgrey", linewidth=2, zorder=1)
    roofline_ax.annotate(
        "Peak Performance (SIMD)",
        xy=(x[8], 25),
        fontsize=10,
        color="dimgrey",
    ).draggable(True)

    # Memory bandwidth line

    # Plot parameters
    roofline_ax.set_xscale("log")
    roofline_ax.set_yscale("log")
    roofline_ax.set_xticks(x)
    roofline_ax.set_xticklabels([f"{int(val)}" if val > 1 else f"1/{int(2**-math.log(val, 2))}" for val in x])
    roofline_ax.set_yticks(y)
    roofline_ax.set_yticklabels([f"{int(val)}" if val > 1 else f"1/{int(2**-math.log(val, 2))}" for val in y])
    roofline_ax.set_xlabel("Operational Intensity (FLOP/Byte)", fontsize=12)
    roofline_ax.set_ylabel("Performance (FLOP/cycle)", fontsize=12)
    roofline_ax.set_ylim(y[0], y_max+1)
    roofline_ax.set_xlim(x[0], x_max)
    # roofline_ax.set_title(f"Roofline plot for {func_name}", fontsize=14)
    # roofline_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fancybox=True, shadow=True)
    roofline_ax.grid(True, which="both", ls="--", zorder=0)


    # Display annotations for all bandwidths
    for i,(bandwidth, label, color) in enumerate([
        (17, "Memory Bandwidth","#000000"),
        (71 / 1.8,  "L3 Bandwidth","#301934"),
        (176 / 1.8, "L2 Bandwidth","#1B1212"),
        (393 / 1.8, "L1 Bandwidth","#353935"),
    ]):
        linea = np.array([2**i for i in range(int(np.log2(x_min)) - 1, 3)])
        roofline_ax.plot(linea, linea * bandwidth, label=None, color=color, alpha=0.7, linewidth=1.5, zorder=1)
        x1_display, y1_display = roofline_ax.transData.transform((0.5, 0.5 * bandwidth))
        x2_display, y2_display = roofline_ax.transData.transform((4, 4 * bandwidth))
        angle = np.degrees(np.arctan((y2_display - y1_display) / (x2_display - x1_display)))
        roofline_ax.annotate(
            label,
            xy=(linea[0], bandwidth * 0.9),
            rotation=angle,
            fontsize=10,
            color="black",
        ).draggable(True)


    plt.tight_layout()
    plt.savefig(f"/tmp/report_plot_summary.png")
    plt.show()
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
