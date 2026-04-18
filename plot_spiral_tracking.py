#!/usr/bin/env python3
# plot_spiral_tracking.py
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt


REQUIRED_COLUMNS = (
    "target_x",
    "target_y",
    "target_z",
    "sim_x",
    "sim_y",
    "sim_z",
)


def load_tracking_report(csv_path):
    if not csv_path:
        raise ValueError("CSV path is empty")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    data = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=float)
    if data.size == 0:
        raise ValueError(f"No data rows found in: {csv_path}")

    if data.ndim == 0:
        data = np.array([data], dtype=data.dtype)

    column_names = set(data.dtype.names or [])
    missing = [name for name in REQUIRED_COLUMNS if name not in column_names]
    if missing:
        raise ValueError(
            "Missing required column(s): " + ", ".join(missing)
        )

    return data


def set_axes_equal_3d(ax, points, margin=0.02):
    mins = np.min(points, axis=0)
    maxs = np.max(points, axis=0)
    centers = 0.5 * (mins + maxs)
    spans = np.maximum(maxs - mins, 1e-9)
    radius = 0.5 * np.max(spans) + margin

    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)


def generate_planar_spiral(start_point, num_points, turns, max_radius, z_span=0.0):
    start = np.asarray(start_point, dtype=float).reshape(-1)
    if start.size != 3:
        raise ValueError(f"start_point must have shape (3,), got {np.asarray(start_point).shape}")
    if num_points < 1:
        raise ValueError("num_points must be >= 1")
    if turns < 0.0:
        raise ValueError("turns must be >= 0")
    if max_radius < 0.0:
        raise ValueError("max_radius must be >= 0")

    if num_points == 1:
        return start.reshape(1, 3)

    theta = np.linspace(0.0, 2.0 * np.pi * turns, num_points)
    radius = np.linspace(0.0, max_radius, num_points)
    z = start[2] + np.linspace(0.0, z_span, num_points)

    x = start[0] + radius * np.cos(theta)
    y = start[1] + radius * np.sin(theta)
    return np.column_stack((x, y, z))


def plot_spiral(data, title="Spiral Tracking", turns=2.5, max_radius=0.02, z_span=0.0):
    target = np.column_stack((data["target_x"], data["target_y"], data["target_z"]))
    sim = np.column_stack((data["sim_x"], data["sim_y"], data["sim_z"]))
    ideal = generate_planar_spiral(
        start_point=target[0],
        num_points=target.shape[0],
        turns=turns,
        max_radius=max_radius,
        z_span=z_span,
    )

    fig = plt.figure(figsize=(13, 7))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.1, 1.0])
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    ax_profile = fig.add_subplot(gs[0, 1])

    ax.plot(
        target[:, 0], target[:, 1], target[:, 2],
        color="crimson", linestyle="--", linewidth=2.0, label="Target spiral"
    )
    ax.plot(
        ideal[:, 0], ideal[:, 1], ideal[:, 2],
        color="darkgreen", linestyle=":", linewidth=2.0,
        label="Ideal generated spiral"
    )
    ax.plot(
        sim[:, 0], sim[:, 1], sim[:, 2],
        color="navy", linewidth=2.2, label="Simulated spiral"
    )

    ax.scatter(target[0, 0], target[0, 1], target[0, 2], color="green", s=55, label="Start")
    ax.scatter(target[-1, 0], target[-1, 1], target[-1, 2], color="black", s=55, label="End")

    if "ik_success" in data.dtype.names:
        fail_mask = data["ik_success"] < 0.5
        if np.any(fail_mask):
            ax.scatter(
                target[fail_mask, 0], target[fail_mask, 1], target[fail_mask, 2],
                color="orange", s=28, alpha=0.8, label="IK failure targets"
            )

    all_points = np.vstack((target, sim, ideal))
    set_axes_equal_3d(ax, all_points)

    ax.set_title(title)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    center_xy = target[0, :2]
    target_r = np.linalg.norm(target[:, :2] - center_xy, axis=1)
    sim_r = np.linalg.norm(sim[:, :2] - center_xy, axis=1)
    ideal_r = np.linalg.norm(ideal[:, :2] - center_xy, axis=1)
    idx = np.arange(target.shape[0])

    ax_profile.plot(idx, ideal_r, color="darkgreen", linestyle=":", linewidth=2.0, label="Ideal radius")
    ax_profile.plot(idx, target_r, color="crimson", linestyle="--", linewidth=2.0, label="Target radius")
    ax_profile.plot(idx, sim_r, color="navy", linewidth=2.0, label="Sim radius")
    ax_profile.set_title("Radial Envelope")
    ax_profile.set_xlabel("Point index")
    ax_profile.set_ylabel("Radius from start XY [m]")
    ax_profile.grid(True, alpha=0.3)
    ax_profile.legend(loc="best")

    plt.tight_layout()
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Load spiral_tracking_report.csv and plot target/simulated spiral paths."
    )
    parser.add_argument(
        "--csv",
        default="spiral_tracking_report.csv",
        help="Path to spiral tracking report CSV",
    )
    parser.add_argument(
        "--title",
        default="Spiral Tracking (Target vs Simulated)",
        help="Plot title",
    )
    parser.add_argument(
        "--spiral-turns",
        type=float,
        default=2.5,
        help="Turns for ideal generated spiral overlay.",
    )
    parser.add_argument(
        "--spiral-max-radius",
        type=float,
        default=0.02,
        help="Maximum radius [m] for ideal generated spiral overlay.",
    )
    parser.add_argument(
        "--spiral-z-span",
        type=float,
        default=0.0,
        help="Total Z change [m] for ideal generated spiral overlay.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data = load_tracking_report(args.csv)
    plot_spiral(
        data,
        title=args.title,
        turns=args.spiral_turns,
        max_radius=args.spiral_max_radius,
        z_span=args.spiral_z_span,
    )


if __name__ == "__main__":
    main()
