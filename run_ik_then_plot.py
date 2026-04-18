#!/usr/bin/env python3
# run_ik_then_plot.py
import argparse
import os
import subprocess
import sys


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inverse_kinematics.py first, then plot_spiral_tracking.py"
    )

    parser.add_argument(
        "--pose-file",
        default=None,
        help="Pose input file path for inverse_kinematics.py",
    )
    parser.add_argument(
        "--show-simulation",
        action="store_true",
        help="Enable 3D simulation inside inverse_kinematics.py",
    )
    parser.add_argument("--pause", type=float, default=0.12, help="Simulation pause for IK script")
    parser.add_argument(
        "--save-video",
        default=None,
        help="Optional path to export simulation video (e.g., simulation.mp4 or simulation.gif)",
    )
    parser.add_argument(
        "--video-size",
        default="640x360",
        help="Video resolution as WIDTHxHEIGHT (passed to inverse_kinematics.py)",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=20,
        help="Video FPS (passed to inverse_kinematics.py)",
    )
    parser.add_argument(
        "--video-duration",
        type=float,
        default=None,
        help="Target video duration in seconds (passed to inverse_kinematics.py)",
    )
    parser.add_argument(
        "--video-dpi",
        type=int,
        default=100,
        help="Video DPI (passed to inverse_kinematics.py)",
    )
    parser.add_argument(
        "--video-bitrate",
        type=int,
        default=4000,
        help="MP4 bitrate in kbps (passed to inverse_kinematics.py)",
    )

    parser.add_argument("--ik-position-weight", type=float, default=1.0)
    parser.add_argument("--ik-orientation-weight", type=float, default=1.0)
    parser.add_argument("--ik-damping", type=float, default=0.01)
    parser.add_argument("--ik-threshold", type=float, default=1e-6)
    parser.add_argument("--ik-max-iterations", type=int, default=1000)

    parser.add_argument("--spiral-turns", type=float, default=2.5)
    parser.add_argument("--spiral-max-radius", type=float, default=0.02)
    parser.add_argument("--spiral-z-span", type=float, default=0.0)

    parser.add_argument(
        "--csv",
        default="spiral_tracking_report.csv",
        help="CSV path for plot_spiral_tracking.py",
    )
    parser.add_argument(
        "--title",
        default="Spiral Tracking (Target vs Simulated)",
        help="Plot title for plot_spiral_tracking.py",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Run IK only and skip plotting step",
    )

    return parser.parse_args()


def run_step(command, step_name):
    print(f"\n[{step_name}] Running: {' '.join(command)}")
    completed = subprocess.run(command)
    if completed.returncode != 0:
        raise RuntimeError(f"{step_name} failed with exit code {completed.returncode}")


def main():
    args = parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    ik_script = os.path.join(script_dir, "inverse_kinematics.py")
    plot_script = os.path.join(script_dir, "plot_spiral_tracking.py")

    ik_cmd = [
        sys.executable,
        ik_script,
        "--pause", str(args.pause),
        "--ik-position-weight", str(args.ik_position_weight),
        "--ik-orientation-weight", str(args.ik_orientation_weight),
        "--ik-damping", str(args.ik_damping),
        "--ik-threshold", str(args.ik_threshold),
        "--ik-max-iterations", str(args.ik_max_iterations),
        "--spiral-turns", str(args.spiral_turns),
        "--spiral-max-radius", str(args.spiral_max_radius),
        "--spiral-z-span", str(args.spiral_z_span),
        "--video-size", str(args.video_size),
        "--video-fps", str(args.video_fps),
        "--video-dpi", str(args.video_dpi),
        "--video-bitrate", str(args.video_bitrate),
    ]
    if args.video_duration is not None:
        ik_cmd.extend(["--video-duration", str(args.video_duration)])
    if args.pose_file:
        ik_cmd.extend(["--pose-file", args.pose_file])
    if args.show_simulation:
        ik_cmd.append("--show-simulation")
    if args.save_video:
        ik_cmd.extend(["--save-video", args.save_video])

    run_step(ik_cmd, "Step 1/2 IK")

    if args.no_plot:
        print("[Step 2/2 Plot] Skipped by --no-plot")
        return

    plot_cmd = [
        sys.executable,
        plot_script,
        "--csv", args.csv,
        "--title", args.title,
        "--spiral-turns", str(args.spiral_turns),
        "--spiral-max-radius", str(args.spiral_max_radius),
        "--spiral-z-span", str(args.spiral_z_span),
    ]
    run_step(plot_cmd, "Step 2/2 Plot")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Pipeline failed: {exc}")
        raise SystemExit(1)
