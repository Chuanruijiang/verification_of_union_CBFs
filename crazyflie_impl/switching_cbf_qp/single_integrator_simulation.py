#!/usr/bin/env python3
"""Run a 50 Hz forward-Euler single-integrator simulation."""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from switching_cbf_qp.cbf_filters import (
    DIAMOND_CENTER,
    DIAMOND_RADIUS,
    linear_barriers,
)
from switching_cbf_qp.nominal_controllers import PGoalController, PIGoalController
from switching_cbf_qp.single_integrator_controller import example_commander

CONTROL_HZ = 50
DT = 1.0 / CONTROL_HZ


@dataclass
class SimulationResult:
    """States/time have N+1 rows; commands/feedback have N pre-step rows."""

    times: np.ndarray
    positions: np.ndarray
    commands: np.ndarray
    feedback_positions: np.ndarray
    active_indices: np.ndarray  # zero-based switching index; -1 for other filters
    goal: tuple
    nominal_name: str
    filter_name: str
    policy: int | None
    position_resolution: float | None

    @property
    def goal_errors(self):
        return np.linalg.norm(self.positions - np.asarray(self.goal), axis=1)


def simulate(commander, start=(0.0, 0.0), duration=20.0):
    """Evaluate at x[k], then integrate x[k+1] = x[k] + .02*u[k].

    Reset PI and switching state to make independent runs reproducible. Run the
    entire horizon, including after first goal arrival, so stalls and subsequent
    goal-holding behavior can be compared for the same amount of simulated time.
    duration must contain an integer number of .02 s intervals. Exceptions from
    a controller end the run; no fallback command or state snapping is applied.
    """
    start = tuple(start)
    if len(start) != 2 or not all(math.isfinite(v) for v in start):
        raise ValueError("Start position must contain two finite coordinates")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and positive")
    steps = round(duration / DT)
    if steps < 1 or not math.isclose(steps * DT, duration, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Duration must be a positive multiple of 0.02 s (50 Hz)")

    times = np.arange(steps + 1, dtype=float) * DT
    positions = np.empty((steps + 1, 2), dtype=float)
    commands = np.empty((steps, 2), dtype=float)
    feedback = np.empty((steps, 2), dtype=float)
    active = np.full(steps, -1, dtype=int)
    positions[0] = start
    commander.reset()
    for k in range(steps):
        command = commander.command(*positions[k], dt=DT, now=float(times[k]))
        if len(command) != 2 or not all(math.isfinite(v) for v in command):
            raise ValueError(
                f"Invalid velocity command at step {k}, t={times[k]:.3f} s"
            )
        commands[k] = command
        feedback[k] = commander.last_position
        index = getattr(commander.cbf_filter, "active_index", None)
        if index is not None:
            active[k] = index
        positions[k + 1] = positions[k] + DT * commands[k]
        if not np.isfinite(positions[k + 1]).all():
            raise ValueError(f"Non-finite plant state after step {k}")

    safety_filter = commander.cbf_filter
    return SimulationResult(
        times,
        positions,
        commands,
        feedback,
        active,
        tuple(commander.goal),
        type(commander.nominal_controller).__name__,
        "Unfiltered" if safety_filter is None else type(safety_filter).__name__,
        getattr(safety_filter, "policy", None),
        commander.position_resolution,
    )


def plot_trajectory(result, save_path=None, show=True):
    """Create exactly one figure containing one run; save before displaying."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon

    fig, ax = plt.subplots(figsize=(8, 6))
    center = np.asarray(DIAMOND_CENTER)
    radius = DIAMOND_RADIUS
    obstacle = center + radius * np.array(((0, 1), (1, 0), (0, -1), (-1, 0)))
    ax.add_patch(
        Polygon(
            obstacle,
            closed=True,
            facecolor="0.82",
            edgecolor="0.55",
            label=f"Obstacle: center {DIAMOND_CENTER}, radius {radius:g} m",
        )
    )
    extent = np.vstack((result.positions, result.goal, obstacle))
    lower, upper = extent.min(axis=0) - 0.6, extent.max(axis=0) + 0.6
    xs, ys = np.linspace(lower[0], upper[0], 401), np.linspace(
        lower[1], upper[1], 401
    )
    xx, yy = np.meshgrid(xs, ys)
    union_value = np.maximum.reduce(
        [
            barrier.normal[0] * xx + barrier.normal[1] * yy + barrier.offset
            for barrier in linear_barriers()
        ]
    )
    ax.contour(
        xx,
        yy,
        union_value,
        levels=[0],
        colors="black",
        linestyles="--",
        linewidths=1,
    )
    ax.plot(
        result.positions[:, 0],
        result.positions[:, 1],
        color="tab:blue",
        linewidth=2,
        label="Simulated trajectory",
    )
    ax.scatter(
        *result.positions[0], color="tab:green", s=65, zorder=4, label="Start"
    )
    ax.scatter(
        *result.goal, color="tab:red", marker="*", s=150, zorder=5, label="Goal"
    )
    ax.scatter(
        *result.positions[-1],
        color="tab:orange",
        marker="x",
        s=55,
        zorder=6,
        label="Final position",
    )
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color="black", linestyle="--"))
    labels.append(r"Union boundary: $\max_i h_i=0$")
    ax.legend(handles, labels, loc="best", fontsize=9)
    mode = result.filter_name + (
        f" / policy {result.policy}" if result.policy is not None else ""
    )
    ax.set_title(
        f"{result.nominal_name} + {mode}\n"
        f"50 Hz forward Euler | {result.times[-1]:g} s | "
        f"final error {result.goal_errors[-1]:.3f} m"
    )
    ax.set(
        xlabel="World X [m]",
        ylabel="World Y [m]",
        xlim=(lower[0], upper[0]),
        ylim=(lower[1], upper[1]),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def main(argv=None):
    """Run the requested simulation and print its results to the terminal."""
    parser = argparse.ArgumentParser(description=__doc__)
    filters = parser.add_mutually_exclusive_group()
    filters.add_argument(
        "--none",
        dest="filter_name",
        action="store_const",
        const=None,
        help="run the nominal controller alone",
    )
    filters.add_argument(
        "--bncbf",
        dest="filter_name",
        action="store_const",
        const="bncbf",
        help="use the BNCBF filter",
    )
    filters.add_argument(
        "--compcbf",
        dest="filter_name",
        action="store_const",
        const="composed",
        help="use the composed CBF filter",
    )
    filters.add_argument(
        "--switchcbf",
        dest="switching_policy",
        type=int,
        choices=(1, 2),
        help="use the switching CBF filter with policy 1 or 2 (default: 1)",
    )
    parser.set_defaults(filter_name="switching")
    parser.add_argument(
        "--nominal-controller",
        type=str.lower,
        choices=("p", "pi"),
        default="p",
        help="nominal goal controller (default: p)",
    )
    parser.add_argument(
        "--start",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        default=(0.0, 0.0),
        help="starting position in meters (default: 0 0)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        metavar="SECONDS",
        default=20.0,
        help="simulation duration in multiples of 0.02 s (default: 20)",
    )
    parser.add_argument(
        "--position-resolution",
        type=float,
        metavar="METERS",
        help="grid spacing for controller feedback (default: full precision)",
    )
    parser.add_argument(
        "--initial-barrier-index",
        type=int,
        metavar="INDEX",
        help="zero-based starting barrier for switching (default: automatic)",
    )
    parser.add_argument(
        "--save-plot", type=Path, metavar="PATH", help="save a trajectory plot"
    )
    parser.add_argument("--show", action="store_true", help="open a plot window")
    args = parser.parse_args(argv)

    nominal = PGoalController if args.nominal_controller == "p" else PIGoalController
    try:
        commander = example_commander(
            args.filter_name,
            policy=args.switching_policy or 1,
            initial_index=args.initial_barrier_index,
            nominal_controller=nominal,
            position_resolution=args.position_resolution,
        )
        result = simulate(commander, args.start, args.duration)
    except ValueError as error:
        parser.error(str(error))

    reached = np.flatnonzero(result.goal_errors <= 0.1)
    mode = result.filter_name + (
        f" / policy {result.policy}" if result.policy is not None else ""
    )
    print(f"Controller: {result.nominal_name}; filter: {mode}")
    print(
        f"50 Hz, dt={DT:.2f} s, {len(result.commands)} Euler steps; "
        f"simulated {result.times[-1]:g} s"
    )
    print(
        f"Start {tuple(map(float, result.positions[0]))}; goal {result.goal}; "
        f"final error {result.goal_errors[-1]:.6f} m"
    )
    print(
        "First entry within 0.1 m: "
        + (f"{result.times[reached[0]]:.2f} s" if reached.size else "not reached")
    )
    print(f"Horizontal speed limit: {commander.max_speed:g} m/s (Euclidean norm)")
    if args.filter_name == "switching":
        print(f"Barrier switches: {commander.cbf_filter.switch_count}")
    if args.save_plot is not None or args.show:
        try:
            plot_trajectory(result, save_path=args.save_plot, show=args.show)
        except ModuleNotFoundError as error:
            if error.name != "matplotlib":
                raise
            parser.exit(
                1,
                f"{parser.prog}: plotting requires Matplotlib. "
                "From the repository root, run "
                "`venv/bin/python -m pip install -e .`.\n",
            )
        except (OSError, ValueError) as error:
            parser.exit(
                1, f"{parser.prog}: could not output trajectory plot: {error}\n"
            )
    return result


def cli():
    """Run the simulator as an installed console command."""
    main()


if __name__ == "__main__":
    main()
