#!/usr/bin/env python3
# inverse_kinematics.py
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, PillowWriter
np.set_printoptions(precision=4, suppress=True)

# Joint limits in radians
lower_joint_angle_limit = np.deg2rad(np.array([-175, -70, -135, -170, -120, -360])).reshape((6, 1))
upper_joint_angle_limit = np.deg2rad(np.array([175, 90, 70, 170, 115, 360])).reshape((6, 1))

TOLERANCE = 1e-9
ROTATION_MATRIX_ATOL = 1e-4
DEFAULT_SPIRAL_POSE_FILE = "/home/satyajit/Documents/TBM-Darter/darter_application_copy_all_together/spiral_normal_orientation/new_code_SS/spiral_poses_001.txt"


def _as_pose_vector(pose, name="pose"):
    arr = np.asarray(pose, dtype=float).reshape(-1)
    if arr.size != 6:
        raise ValueError(f"{name} must have exactly 6 elements [x, y, z, roll, pitch, yaw], got shape {np.asarray(pose).shape}")
    return arr


def _as_joint_vector(joint_angles, name="joint_angles"):
    arr = np.asarray(joint_angles, dtype=float).reshape(-1)
    if arr.size != 6:
        raise ValueError(f"{name} must have exactly 6 elements, got shape {np.asarray(joint_angles).shape}")
    return arr

#######################
# XYZ Euler Conversions
def is_valid_rotation_matrix(R):
    identity = np.eye(3)
    is_orthogonal = np.allclose(R @ R.T, identity, atol=ROTATION_MATRIX_ATOL)
    has_unit_determinant = np.isclose(np.linalg.det(R), 1.0, atol=ROTATION_MATRIX_ATOL)
    return is_orthogonal and has_unit_determinant

def project_to_rotation_matrix(R):
    """
    Project a near-rotation matrix onto SO(3) using SVD.
    This fixes small numerical drift after chains of matrix multiplications.
    """
    U, _, Vt = np.linalg.svd(R)
    R_proj = U @ Vt

    if np.linalg.det(R_proj) < 0:
        U[:, -1] *= -1
        R_proj = U @ Vt

    return R_proj

def compute_xyz_euler_angles(R):
    """
    Match the C++ `compute_xyz_euler_angles` implementation.
    Returns [roll(X), pitch(Y), yaw(Z)] for the rotation matrix built as Rz * Ry * Rx.
    """
    if not is_valid_rotation_matrix(R):
        R = project_to_rotation_matrix(R)
        if not is_valid_rotation_matrix(R):
            raise ValueError("Input is not a valid 3x3 rotation matrix (must be orthogonal with det=1)")

    sy = -R[2, 0]
    cy = np.hypot(R[0, 0], R[1, 0])
    singular = cy < TOLERANCE

    beta = np.arctan2(sy, cy)

    if not singular:
        alpha = np.arctan2(R[2, 1], R[2, 2])
        gamma = np.arctan2(R[1, 0], R[0, 0])
    else:
        alpha = 0.0
        gamma = np.arctan2(-R[0, 1], R[1, 1])

    return np.array([alpha, beta, gamma])

def xyz_euler_to_rotation_matrix(xyz_euler_angles):
    """
    Match the C++ `XYZEulerToRotationMatrix` implementation.
    Input angles are [roll(X), pitch(Y), yaw(Z)] and the composed rotation is Rz * Ry * Rx.
    """
    alpha, beta, gamma = xyz_euler_angles

    sa, ca = np.sin(alpha), np.cos(alpha)
    sb, cb = np.sin(beta), np.cos(beta)
    sg, cg = np.sin(gamma), np.cos(gamma)

    Rx = np.array([
        [1, 0, 0],
        [0, ca, -sa],
        [0, sa, ca]
    ])
    Ry = np.array([
        [cb, 0, sb],
        [0, 1, 0],
        [-sb, 0, cb]
    ])
    Rz = np.array([
        [cg, -sg, 0],
        [sg, cg, 0],
        [0, 0, 1]
    ])

    return Rz @ Ry @ Rx

def matrix_to_pos_euler(matrix):
    """
    Converts a 4x4 transformation matrix to a [x, y, z, roll, pitch, yaw] pose.
    The Euler angles are in radians and match the C++ XYZ convention.
    """
    position = matrix[:3, 3]
    rotation_matrix = project_to_rotation_matrix(matrix[:3, :3])
    euler_angles = compute_xyz_euler_angles(rotation_matrix)
    return np.concatenate((position, euler_angles))

def pos_euler_to_transformation_matrix(ee_new_pos):
    """
    Converts a [x, y, z, roll, pitch, yaw] pose to a 4x4 transformation matrix.
    The Euler angles are in radians and match the C++ XYZ convention.
    """
    pose = _as_pose_vector(ee_new_pos, name="ee_new_pos")
    position = pose[:3]
    xyz_euler_angles = pose[3:]
    rotation_matrix = xyz_euler_to_rotation_matrix(xyz_euler_angles)
    transformation_matrix = np.eye(4)
    transformation_matrix[:3, :3] = rotation_matrix
    transformation_matrix[:3, 3] = position
    return transformation_matrix

#######################
# DH Parameters
def dh_params(theta1, theta2, theta3, theta4, theta5, theta6):
    DHParams = np.array([
        [0.0, 0.0, 0.09, theta1],
        [0.0, 0.0, 0.045, 0.0],
        [-np.pi / 2, 0.0, 0.0, theta2],
        [np.pi / 2, 0.0, 0.135, 0.0],
        [-np.pi / 2, 0.0, 0.0, -np.pi / 2 + theta3],
        [-np.pi / 2, 0.038, 0.0, 0.0],
        [0.0, 0.0, 0.0615, theta4],
        [0.0, 0.0, 0.0585, 0.0],
        [np.pi / 2, 0.0, 0.0, theta5],
        [-np.pi / 2, 0.0, 0.07, np.pi + theta6]
    ])
    return DHParams

def DHTransform(alpha, a, d, theta):
    dh_matrix = np.array([
        [np.cos(theta), -np.sin(theta), 0, a],
        [np.sin(theta) * np.cos(alpha), np.cos(theta) * np.cos(alpha), -np.sin(alpha), -d * np.sin(alpha)],
        [np.sin(theta) * np.sin(alpha), np.cos(theta) * np.sin(alpha), np.cos(alpha), d * np.cos(alpha)],
        [0, 0, 0, 1]
    ])
    return dh_matrix


def _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6):
    params = dh_params(theta1, theta2, theta3, theta4, theta5, theta6)
    transforms = [np.eye(4)]
    running = np.eye(4)
    for alpha, a, d, theta in params:
        running = running @ DHTransform(alpha, a, d, theta)
        transforms.append(running)
    return transforms

# Transformation up to each joint (original style)
def T01_func(theta1, theta2, theta3, theta4, theta5, theta6):
    return _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6)[1]

def T02p_func(theta1, theta2, theta3, theta4, theta5, theta6):
    return _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6)[2]

def T02_func(theta1, theta2, theta3, theta4, theta5, theta6):
    return _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6)[3]

def T03p_func(theta1, theta2, theta3, theta4, theta5, theta6):
    return _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6)[4]

# NEW: T03 — base to joint 3
def T03_func(theta1, theta2, theta3, theta4, theta5, theta6):
    return _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6)[5]

def T04p_func(theta1, theta2, theta3, theta4, theta5, theta6):
    return _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6)[6]

def T04_func(theta1, theta2, theta3, theta4, theta5, theta6):
    return _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6)[7]

def T05p_func(theta1, theta2, theta3, theta4, theta5, theta6):
    return _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6)[8]

def T05_func(theta1, theta2, theta3, theta4, theta5, theta6):
    return _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6)[9]

def T06_func(theta1, theta2, theta3, theta4, theta5, theta6):
    return _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6)[10]

# End-effector position and orientation
def ee_pos_func(theta1, theta2, theta3, theta4, theta5, theta6):
    return T06_func(theta1, theta2, theta3, theta4, theta5, theta6)[:3, 3]

def ee_orientation_func(theta1, theta2, theta3, theta4, theta5, theta6):
    rot_matrix = T06_func(theta1, theta2, theta3, theta4, theta5, theta6)[:3, :3]
    euler = compute_xyz_euler_angles(rot_matrix)
    return euler, rot_matrix


def _jacobian_from_transforms(transforms):
    T01, T02, T03, T04, T05, T06 = transforms[1], transforms[3], transforms[5], transforms[7], transforms[9], transforms[10]

    # Linear velocity components
    j1_t = np.cross(T01[:3, 2], T06[:3, 3] - T01[:3, 3])
    j2_t = np.cross(T02[:3, 2], T06[:3, 3] - T02[:3, 3])
    j3_t = np.cross(T03[:3, 2], T06[:3, 3] - T03[:3, 3])
    j4_t = np.cross(T04[:3, 2], T06[:3, 3] - T04[:3, 3])
    j5_t = np.cross(T05[:3, 2], T06[:3, 3] - T05[:3, 3])
    j6_t = np.zeros(3)

    # For a revolute joint, the angular velocity contribution is the z-axis of its frame.
    j1 = np.vstack((j1_t, T01[:3, 2])).reshape((6, 1))
    j2 = np.vstack((j2_t, T02[:3, 2])).reshape((6, 1))
    j3 = np.vstack((j3_t, T03[:3, 2])).reshape((6, 1))
    j4 = np.vstack((j4_t, T04[:3, 2])).reshape((6, 1))
    j5 = np.vstack((j5_t, T05[:3, 2])).reshape((6, 1))
    j6 = np.vstack((j6_t, T06[:3, 2])).reshape((6, 1))
    return np.concatenate((j1, j2, j3, j4, j5, j6), axis=1)

# Jacobian (geometric)
def jacobian_func2(theta1, theta2, theta3, theta4, theta5, theta6):
    transforms = _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6)
    return _jacobian_from_transforms(transforms)

# Forward Kinematics
def forward_kinematics(joint_angles):
    """
    Computes the forward kinematics for the given joint angles.
    Returns the end-effector pose as [x, y, z, roll, pitch, yaw] in radians.
    """
    theta1, theta2, theta3, theta4, theta5, theta6 = _as_joint_vector(joint_angles)
    try:
        T06_ee = _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6)[10]
        fk = matrix_to_pos_euler(T06_ee)
        return fk, True, "FK Success", 'green'
    except Exception as e:
        return np.zeros(6), False, f"FK Failed: {e}", 'red'

# Inverse Kinematics (DLS)
def inverse_kinematics_dls(
    target_pose,
    initial_guess,
    max_iterations=1000,
    threshold=1e-6,
    damping_factor=0.01,
    position_weight=1.0,
    orientation_weight=1.0,
):
    """
    Computes inverse kinematics using the Damped Least Squares (DLS) method.
    Target pose is [x, y, z, roll, pitch, yaw] in radians.
    """
    if damping_factor <= 0.0:
        raise ValueError("damping_factor must be > 0")
    if position_weight <= 0.0 or orientation_weight <= 0.0:
        raise ValueError("position_weight and orientation_weight must be > 0")

    target_pose = _as_pose_vector(target_pose, name="target_pose")
    initial_guess = _as_joint_vector(initial_guess, name="initial_guess")
    transformation_matrix = pos_euler_to_transformation_matrix(target_pose)
    target_position = transformation_matrix[:3, 3]
    target_orientation = transformation_matrix[:3, :3]
    joint_angles = np.array(initial_guess, dtype=float).reshape((6, 1))
    
    for iteration in range(max_iterations):
        transforms = _compute_all_transforms(*joint_angles.flatten())
        current_pose = transforms[10]
        current_position = current_pose[:3, 3]
        current_orientation = current_pose[:3, :3]
        
        position_error = target_position - current_position
        
        # Orientation error calculation as a small angle vector
        # This is a common way to calculate orientation error for IK
        orientation_error = 0.5 * (
            np.cross(current_orientation[:, 0], target_orientation[:, 0]) +
            np.cross(current_orientation[:, 1], target_orientation[:, 1]) +
            np.cross(current_orientation[:, 2], target_orientation[:, 2])
        )
        weighted_error = np.concatenate(
            (position_weight * position_error, orientation_weight * orientation_error)
        ).reshape((6, 1))
        
        if np.linalg.norm(weighted_error) < threshold:
            return joint_angles, True, f"IK Success (iter {iteration+1})", "green"
        
        # Check for timeout before the last iteration
        if iteration == max_iterations - 1:
            return joint_angles, False, "IK Timeout", "red"
        
        J = _jacobian_from_transforms(transforms)
        J_weighted = J.copy()
        J_weighted[:3, :] *= position_weight
        J_weighted[3:, :] *= orientation_weight
        JTJ = J_weighted.T @ J_weighted
        
        # Solve-based DLS update (numerically safer than explicit matrix inversion).
        normal_matrix = JTJ + (damping_factor ** 2) * np.eye(6)
        rhs = J_weighted.T @ weighted_error
        try:
            d_theta = np.linalg.solve(normal_matrix, rhs)
        except np.linalg.LinAlgError:
            d_theta = np.linalg.lstsq(normal_matrix, rhs, rcond=None)[0]
        
        joint_angles = joint_angles + d_theta
        # Apply joint limits
        joint_angles = np.clip(joint_angles, lower_joint_angle_limit, upper_joint_angle_limit)
    
    return joint_angles, False, "IK Timeout", "red"

# Load spiral poses (convert deg → rad)
def load_data(filepath):
    """
    Loads pose data from a file. Assumes the Euler angles (columns 3, 4, 5)
    are in degrees and converts them to radians using [roll, pitch, yaw].
    """
    if not filepath:
        raise ValueError("Pose file path is empty")
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Pose file not found: {filepath}")

    pose = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line_number, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 6:
                raise ValueError(
                    f"Invalid pose line {line_number}: expected at least 6 numeric columns [x y z roll pitch yaw], got {len(parts)}"
                )
            try:
                vals = [float(v) for v in parts[:6]]
            except ValueError as exc:
                raise ValueError(f"Invalid numeric value on line {line_number}: {line}") from exc
            vals[3:6] = np.deg2rad(vals[3:6])  # roll, pitch, yaw in degrees -> radians
            pose.append(vals)

    if not pose:
        raise ValueError(f"No valid poses were found in file: {filepath}")

    return np.array(pose, dtype=float)

def compute_transformation_matrices(joint_angles):
    """
    Returns the chain of transforms, including intermediate virtual-link frames.
    """
    theta1, theta2, theta3, theta4, theta5, theta6 = _as_joint_vector(joint_angles)
    return _compute_all_transforms(theta1, theta2, theta3, theta4, theta5, theta6)


def _parse_args():
    parser = argparse.ArgumentParser(
        description="IK test script with weighted DLS and optional simulation"
    )
    parser.add_argument(
        "--pose-file",
        default=os.environ.get("SPIRAL_POSE_FILE", DEFAULT_SPIRAL_POSE_FILE),
        help="Path to spiral pose file. Can also be set with SPIRAL_POSE_FILE.",
    )
    parser.add_argument(
        "--show-simulation",
        action="store_true",
        help="Show 3D robot simulation regardless of SHOW_SIMULATION env var.",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=0.12,
        help="Pause between simulation frames in seconds.",
    )
    parser.add_argument(
        "--save-video",
        default=None,
        help="Optional output video path (e.g., simulation.mp4 or simulation.gif).",
    )
    parser.add_argument(
        "--video-size",
        default="640x360",
        help="Video resolution as WIDTHxHEIGHT (e.g., 640x360).",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=20,
        help="Output video frames per second.",
    )
    parser.add_argument(
        "--video-duration",
        type=float,
        default=None,
        help="Target video duration in seconds. If set, frames are resampled for smoother motion.",
    )
    parser.add_argument(
        "--video-dpi",
        type=int,
        default=100,
        help="Figure DPI used while rendering the video.",
    )
    parser.add_argument(
        "--video-bitrate",
        type=int,
        default=4000,
        help="MP4 bitrate in kbps (higher gives better quality).",
    )
    parser.add_argument(
        "--ik-position-weight",
        type=float,
        default=float(os.environ.get("IK_POSITION_WEIGHT", "1.0")),
        help="Position error weight for IK DLS.",
    )
    parser.add_argument(
        "--ik-orientation-weight",
        type=float,
        default=float(os.environ.get("IK_ORIENTATION_WEIGHT", "1.0")),
        help="Orientation error weight for IK DLS.",
    )
    parser.add_argument(
        "--ik-damping",
        type=float,
        default=float(os.environ.get("IK_DAMPING", "0.01")),
        help="Damping factor for IK DLS.",
    )
    parser.add_argument(
        "--ik-threshold",
        type=float,
        default=float(os.environ.get("IK_THRESHOLD", "1e-6")),
        help="Convergence threshold for weighted IK error norm.",
    )
    parser.add_argument(
        "--ik-max-iterations",
        type=int,
        default=int(os.environ.get("IK_MAX_ITERATIONS", "1000")),
        help="Maximum IK iterations per target.",
    )
    parser.add_argument(
        "--spiral-turns",
        type=float,
        default=float(os.environ.get("SPIRAL_TURNS", "2.5")),
        help="Number of turns for generated cleaning spiral.",
    )
    parser.add_argument(
        "--spiral-max-radius",
        type=float,
        default=float(os.environ.get("SPIRAL_MAX_RADIUS", "0.02")),
        help="Maximum spiral radius in meters from the start point.",
    )
    parser.add_argument(
        "--spiral-z-span",
        type=float,
        default=float(os.environ.get("SPIRAL_Z_SPAN", "0.0")),
        help="Optional total Z change across the generated spiral in meters.",
    )
    return parser.parse_args()

def _build_link_segments(joint_angles):
    transforms = compute_transformation_matrices(joint_angles)
    names = [
        "base", "J1", "J2p", "J2", "J3p", "J3", "J4p", "J4", "J5p", "J5", "EE"
    ]
    segments = []
    for idx in range(len(transforms) - 1):
        p0 = transforms[idx][:3, 3]
        p1 = transforms[idx + 1][:3, 3]
        segments.append({
            "name": f"{names[idx]}->{names[idx + 1]}",
            "start": p0,
            "end": p1,
            "virtual": "p" in names[idx + 1] or "p" in names[idx]
        })
    return segments, transforms

def _orthonormal_basis_from_axis(axis):
    axis = np.asarray(axis, dtype=float)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-12:
        raise ValueError("Cannot build cylinder for a zero-length link")
    axis = axis / axis_norm

    reference = np.array([0.0, 0.0, 1.0])
    if np.abs(np.dot(axis, reference)) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])

    normal_1 = np.cross(axis, reference)
    normal_1 = normal_1 / np.linalg.norm(normal_1)
    normal_2 = np.cross(axis, normal_1)
    return axis, normal_1, normal_2

def _plot_cylinder(ax, start, end, radius, color, alpha=0.85, resolution=20):
    axis = end - start
    length = np.linalg.norm(axis)
    if length < 1e-9:
        return

    axis_hat, normal_1, normal_2 = _orthonormal_basis_from_axis(axis)
    theta = np.linspace(0.0, 2.0 * np.pi, resolution)
    height = np.linspace(0.0, length, 2)
    theta_grid, height_grid = np.meshgrid(theta, height)

    points = (
        start.reshape(3, 1, 1)
        + axis_hat.reshape(3, 1, 1) * height_grid
        + radius * np.cos(theta_grid) * normal_1.reshape(3, 1, 1)
        + radius * np.sin(theta_grid) * normal_2.reshape(3, 1, 1)
    )

    ax.plot_surface(
        points[0], points[1], points[2],
        color=color, alpha=alpha, linewidth=0, shade=True
    )

def _set_axes_equal_3d(ax, all_points, margin=0.05):
    mins = np.min(all_points, axis=0)
    maxs = np.max(all_points, axis=0)
    centers = 0.5 * (mins + maxs)
    spans = np.maximum(maxs - mins, 1e-3)
    radius = 0.5 * np.max(spans) + margin

    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(max(0.0, centers[2] - radius), centers[2] + radius)


def _rotation_angle_error_rad(R_current, R_target):
    R_err = R_target @ R_current.T
    cos_theta = 0.5 * (np.trace(R_err) - 1.0)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.arccos(cos_theta))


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

def _parse_video_size(size_text):
    if not size_text:
        raise ValueError("video size cannot be empty")
    normalized = size_text.lower().replace(" ", "")
    if "x" not in normalized:
        raise ValueError("video size must be in WIDTHxHEIGHT format, e.g., 640x360")
    width_text, height_text = normalized.split("x", 1)
    width = int(width_text)
    height = int(height_text)
    if width <= 0 or height <= 0:
        raise ValueError("video width and height must be positive integers")
    return width, height


def _draw_simulation_frame(
    ax,
    frame_idx,
    segments,
    transforms,
    all_points,
    end_effector_trajectory,
    ee_positions,
    show_frames,
):
    ax.cla()
    ax.set_title("Robot Simulation With Cylinder Links")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    _set_axes_equal_3d(ax, all_points)

    ax.plot(
        end_effector_trajectory[:, 0],
        end_effector_trajectory[:, 1],
        end_effector_trajectory[:, 2],
        linestyle='--',
        color='crimson',
        linewidth=2.0,
        label="End-effector trajectory"
    )

    traversed = ee_positions[:frame_idx + 1]
    ax.plot(
        traversed[:, 0], traversed[:, 1], traversed[:, 2],
        color='black', linewidth=2.5, label="Simulated EE path"
    )

    for segment in segments:
        vector = segment["end"] - segment["start"]
        length = np.linalg.norm(vector)
        if length < 1e-9:
            continue

        radius = np.clip(0.12 * length, 0.003, 0.018)
        color = "steelblue" if not segment["virtual"] else "darkorange"
        alpha = 0.9 if not segment["virtual"] else 0.45
        _plot_cylinder(ax, segment["start"], segment["end"], radius, color, alpha=alpha)

    if show_frames:
        frame_points = np.array([T[:3, 3] for T in transforms])
        ax.scatter(
            frame_points[:, 0], frame_points[:, 1], frame_points[:, 2],
            color='k', s=18, depthshade=True
        )

    ax.scatter(
        ee_positions[frame_idx, 0],
        ee_positions[frame_idx, 1],
        ee_positions[frame_idx, 2],
        color='limegreen', s=70, label="Current EE"
    )
    ax.legend(loc="upper left")


def _resample_trajectory_linear(points, target_frames):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError("points must be a 2D array")
    if points.shape[0] == 0:
        raise ValueError("points cannot be empty")
    if target_frames <= 1 or points.shape[0] == 1:
        return points.copy()

    src_t = np.linspace(0.0, 1.0, points.shape[0])
    dst_t = np.linspace(0.0, 1.0, target_frames)
    result = np.empty((target_frames, points.shape[1]), dtype=float)
    for col in range(points.shape[1]):
        result[:, col] = np.interp(dst_t, src_t, points[:, col])
    return result


def simulate_robot_cylinders(
    all_joint_angles,
    end_effector_trajectory=None,
    pause=0.15,
    show_frames=True,
    save_video_path=None,
    video_size=(640, 360),
    video_fps=20,
    video_dpi=100,
    video_duration=None,
    video_bitrate=4000,
    show_live=True,
):
    """
    Animate the robot using cylinders for all physical and virtual links.

    Parameters
    ----------
    all_joint_angles : array-like, shape (N, 6) or (6,)
        Joint angles in radians.
    end_effector_trajectory : array-like, optional
        Nx3 trajectory to overlay. If omitted, the trajectory is computed from the joint sequence.
    pause : float
        Delay between frames in seconds.
    show_frames : bool
        Whether to show frame markers at joint origins.
    """
    all_joint_angles = np.atleast_2d(np.array(all_joint_angles, dtype=float))
    if all_joint_angles.shape[1] != 6:
        raise ValueError("all_joint_angles must have shape (N, 6)")

    if video_duration is not None:
        if video_duration <= 0.0:
            raise ValueError("video_duration must be > 0 when provided")
        target_frames = max(int(np.ceil(video_duration * video_fps)), 2)
        if all_joint_angles.shape[0] != target_frames:
            all_joint_angles = _resample_trajectory_linear(all_joint_angles, target_frames)

    ee_positions = []
    segments_per_frame = []

    for joint_angles in all_joint_angles:
        segments, transforms = _build_link_segments(joint_angles)
        segments_per_frame.append((segments, transforms))
        ee_positions.append(transforms[-1][:3, 3])

    ee_positions = np.array(ee_positions)
    if end_effector_trajectory is None:
        end_effector_trajectory = ee_positions
    else:
        end_effector_trajectory = np.asarray(end_effector_trajectory, dtype=float)
        if end_effector_trajectory.ndim != 2 or end_effector_trajectory.shape[1] != 3:
            raise ValueError("end_effector_trajectory must have shape (N, 3)")
        if end_effector_trajectory.shape[0] != ee_positions.shape[0]:
            end_effector_trajectory = _resample_trajectory_linear(
                end_effector_trajectory,
                ee_positions.shape[0],
            )

    all_points = [end_effector_trajectory]
    for segments, transforms in segments_per_frame:
        all_points.append(np.array([T[:3, 3] for T in transforms]))
    all_points = np.vstack(all_points)

    width_px, height_px = video_size
    if video_fps <= 0:
        raise ValueError("video_fps must be > 0")
    if video_dpi <= 0:
        raise ValueError("video_dpi must be > 0")
    if video_bitrate <= 0:
        raise ValueError("video_bitrate must be > 0")

    if save_video_path:
        fig_width = width_px / float(video_dpi)
        fig_height = height_px / float(video_dpi)
        fig = plt.figure(figsize=(fig_width, fig_height), dpi=video_dpi)
    else:
        fig = plt.figure(figsize=(10, 8))

    ax = fig.add_subplot(111, projection='3d')

    if save_video_path:
        output_dir = os.path.dirname(os.path.abspath(save_video_path))
        if output_dir and not os.path.isdir(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        extension = os.path.splitext(save_video_path)[1].lower()
        if extension == ".gif":
            writer = PillowWriter(fps=video_fps)
        else:
            writer = FFMpegWriter(
                fps=video_fps,
                codec="libx264",
                bitrate=video_bitrate,
                extra_args=["-pix_fmt", "yuv420p"],
            )

        with writer.saving(fig, save_video_path, dpi=video_dpi):
            for frame_idx, (segments, transforms) in enumerate(segments_per_frame):
                _draw_simulation_frame(
                    ax,
                    frame_idx,
                    segments,
                    transforms,
                    all_points,
                    end_effector_trajectory,
                    ee_positions,
                    show_frames,
                )
                writer.grab_frame()

        print(
            f"Saved simulation video: {save_video_path} "
            f"({width_px}x{height_px} @ {video_fps} fps)"
        )

    if show_live:
        for frame_idx, (segments, transforms) in enumerate(segments_per_frame):
            _draw_simulation_frame(
                ax,
                frame_idx,
                segments,
                transforms,
                all_points,
                end_effector_trajectory,
                ee_positions,
                show_frames,
            )
            plt.draw()
            plt.pause(pause)
        plt.show()
    else:
        plt.close(fig)

# ------------------- MAIN -------------------
if __name__ == "__main__":
    args = _parse_args()

    # print(forward_kinematics(np.array([0,0,0,0,0,0])))
    
    # Load poses
    filepath = args.pose_file
    try:
        pose_array = load_data(filepath)
    except Exception as exc:
        print(f"Failed to load spiral pose file '{filepath}': {exc}")
        raise SystemExit(1)

    # Camera to Robot Transformation
    TCR = np.array([
        [0.997643, 0.005749, 0.068375, -0.088777],
        [-0.008092, 0.999388, 0.034038, -0.233068],
        [-0.068137, -0.034511, 0.997079, -0.063142],
        [0.0, 0.0, 0.0, 1.0]
    ])
    TCR_INV = np.linalg.inv(TCR)
    print("TCR:\n", TCR)

    # Initial guess for IK
    initial_guess = np.zeros((6,1))

    # ----------------- TOOL: BANDAGING -----------------
    # Tool frame relative to Joint 6 (T_J6_BD)
    # Euler angles are in degrees and follow [roll, pitch, yaw].
    # roll_bd, pitch_bd, yaw_bd = np.deg2rad([-50.0, -15.0, -90.0])
    roll_bd, pitch_bd, yaw_bd = np.deg2rad([-50.0, -15.0, -180.0])
    rot_BD = xyz_euler_to_rotation_matrix([roll_bd, pitch_bd, yaw_bd])
    
    T_J6_BD = np.eye(4)
    T_J6_BD[:3, :3] = rot_BD
    T_J6_BD[:3, 3] = [-0.09781, 0.04085, 0.14218]
    T_J6_BD_INV = np.linalg.inv(T_J6_BD)

    # First point (bandaging operation)
    p_cam_bd = pose_array[0]
    pose_cam_bd = np.eye(4)
    pose_cam_bd[:3, 3] = p_cam_bd[:3]
    
    # Euler angles from file are already in [roll, pitch, yaw] and converted to radians in load_data.
    pose_cam_bd[:3, :3] = xyz_euler_to_rotation_matrix(p_cam_bd[3:])
    
    # Target pose in robot base frame: T_R_EE = T_R_C @ T_C_P_cam @ T_P_EE_inv
    # where T_P_EE is the tool frame relative to the end-effector (J6)
    pose_rob_bd = TCR_INV @ pose_cam_bd
    T_R_EE_BD = pose_rob_bd @ T_J6_BD_INV # This calculates the required T_0_6 (end-effector)

    print(f"pose_rob_bd:\n{pose_rob_bd}")
    print(f"T_J6_BD:\n{T_J6_BD}")
    print(f"T_R_EE_BD:\n{T_R_EE_BD}")
    
    target_BD = matrix_to_pos_euler(T_R_EE_BD)
    #target_BD = np.array([target_BD_[0],target_BD_[1],target_BD_[2],target_BD_[5],target_BD_[4],target_BD_[3]])

    #target_BD = np.array([0.1006, 0.0385, 0.3176, 77.7*np.pi/180, 24.1*np.pi/180, 49.6*np.pi/180])
    #target_BD = np.array([0.0334, 0.1043, 0.226, -50*np.pi/180, -10*np.pi/180, -145*np.pi/180])

    q_BD, success_BD, msg_BD, _ = inverse_kinematics_dls(
        target_BD,
        initial_guess,
        max_iterations=args.ik_max_iterations,
        threshold=args.ik_threshold,
        damping_factor=args.ik_damping,
        position_weight=args.ik_position_weight,
        orientation_weight=args.ik_orientation_weight,
    )
    print("\nBANDAGING (Point 0):")
    print("IK Success:", success_BD, "→", msg_BD)
    print("Target Pose (X, Y, Z, Roll, Pitch, Yaw deg):", np.concatenate((target_BD[:3].round(4), np.rad2deg(target_BD[3:]).round(1))))
    print("Joints (deg):", np.rad2deg(q_BD.flatten()).round(2))

    # ----------------- TOOL: CLEANING -----------------
    # Tool frame relative to Joint 6 (T_J6_CL)
    # Euler angles are in degrees and follow [roll, pitch, yaw].
    # roll_cl, pitch_cl, yaw_cl = np.deg2rad([50.0, -15.0, 75.0])
    roll_cl, pitch_cl, yaw_cl = np.deg2rad([50.0, -15.0, 0.0])
    rot_CL = xyz_euler_to_rotation_matrix([roll_cl, pitch_cl, yaw_cl])
    T_J6_CL = np.eye(4)
    T_J6_CL[:3, :3] = rot_CL
    T_J6_CL[:3, 3] = [-0.0978, -0.0427, 0.1438]
    T_J6_CL_INV = np.linalg.inv(T_J6_CL)

    success_count = 0
    q_prev = initial_guess.copy()
    q_list = []
    target_spiral_positions = []
    target_spiral_rotations = []
    simulated_positions = []
    orientation_errors_deg = []
    ik_success_flags = []

    # Keep the same orientation behavior as before; only replace position path with a generated spiral.
    orientation_sequence = []
    first_target_position = None
    for i in range(len(pose_array)):
        p_cam_cl = pose_array[i]
        pose_cam_cl = np.eye(4)
        pose_cam_cl[:3, 3] = p_cam_cl[:3]
        pose_cam_cl[:3, :3] = xyz_euler_to_rotation_matrix(p_cam_cl[3:])

        pose_rob_cl = TCR_INV @ pose_cam_cl
        T_R_EE_CL = pose_rob_cl @ T_J6_CL_INV
        if first_target_position is None:
            first_target_position = T_R_EE_CL[:3, 3].copy()
        orientation_sequence.append(T_R_EE_CL[:3, :3].copy())

    generated_spiral = generate_planar_spiral(
        start_point=first_target_position,
        num_points=len(pose_array),
        turns=args.spiral_turns,
        max_radius=args.spiral_max_radius,
        z_span=args.spiral_z_span,
    )

    print("\nCLEANING SPIRAL:")
    for i in range(len(pose_array)):# len(pose_array)
        T_R_EE_CL = np.eye(4)
        T_R_EE_CL[:3, :3] = orientation_sequence[i]
        T_R_EE_CL[:3, 3] = generated_spiral[i]

        target_CL = matrix_to_pos_euler(T_R_EE_CL)
        target_spiral_positions.append(target_CL[:3].copy())
        target_spiral_rotations.append(T_R_EE_CL[:3, :3].copy())

        q, success, msg, _ = inverse_kinematics_dls(
            target_CL,
            q_prev,
            max_iterations=args.ik_max_iterations,
            threshold=args.ik_threshold,
            damping_factor=args.ik_damping,
            position_weight=args.ik_position_weight,
            orientation_weight=args.ik_orientation_weight,
        )
        if success:
            success_count += 1
            q_prev = q.copy()
            q_list.append(np.rad2deg(q).flatten())
            q_eval = q
        else:
            q_list.append(np.rad2deg(q_prev).flatten())
            q_eval = q_prev

        T_eval = _compute_all_transforms(*q_eval.flatten())[10]
        simulated_positions.append(T_eval[:3, 3].copy())
        ori_error_deg = np.rad2deg(_rotation_angle_error_rad(T_eval[:3, :3], T_R_EE_CL[:3, :3]))
        orientation_errors_deg.append(ori_error_deg)
        ik_success_flags.append(int(success))
            
        # else: q_prev remains the last successful configuration
        # This approach might lead to issues if the previous pose was far
        # A better approach might be to try different initial guesses or a more robust IK.

        #if i % 10 == 0 or not success:
        print(f"Point {i:02d}: {'OK' if success else 'FAIL'} | Pos: {target_CL[:3].round(4)} | Euler(deg): {np.rad2deg(target_CL[3:]).round(1)}")

    q_list = np.array(q_list)
    np.savetxt("joint_angles_deg.csv", q_list, delimiter=",", fmt="%.4f")
    print(f"\nCLEANING SUCCESS: {success_count}/{len(pose_array)}")

    target_spiral_positions = np.asarray(target_spiral_positions, dtype=float)
    simulated_positions = np.asarray(simulated_positions, dtype=float)
    position_error = target_spiral_positions - simulated_positions
    position_error_norm = np.linalg.norm(position_error, axis=1)
    orientation_errors_deg = np.asarray(orientation_errors_deg, dtype=float)

    rmse_pos_xyz = np.sqrt(np.mean(position_error ** 2, axis=0))
    rmse_pos_norm = float(np.sqrt(np.mean(position_error_norm ** 2)))
    rmse_ori_deg = float(np.sqrt(np.mean(orientation_errors_deg ** 2)))

    tracking_report = np.column_stack([
        target_spiral_positions,
        simulated_positions,
        position_error,
        position_error_norm,
        orientation_errors_deg,
        np.asarray(ik_success_flags, dtype=int),
    ])
    tracking_header = (
        "target_x,target_y,target_z,"
        "sim_x,sim_y,sim_z,"
        "err_x,err_y,err_z,err_norm_m,"
        "ori_err_deg,ik_success"
    )
    np.savetxt("spiral_tracking_report.csv", tracking_report, delimiter=",", fmt="%.6f", header=tracking_header, comments="")

    print(
        "Tracking RMSE | "
        f"pos_xyz(m)=({rmse_pos_xyz[0]:.6f}, {rmse_pos_xyz[1]:.6f}, {rmse_pos_xyz[2]:.6f}) | "
        f"pos_norm(m)={rmse_pos_norm:.6f} | ori(deg)={rmse_ori_deg:.4f}"
    )
    print("Saved trajectory tracking report: spiral_tracking_report.csv")
    print(
        "Generated spiral params | "
        f"turns={args.spiral_turns:.3f}, max_radius={args.spiral_max_radius:.4f} m, z_span={args.spiral_z_span:.4f} m"
    )

    show_simulation = args.show_simulation or os.environ.get("SHOW_SIMULATION", "0") == "1"
    video_size = _parse_video_size(args.video_size)
    if show_simulation or args.save_video:
        simulate_robot_cylinders(
            np.deg2rad(q_list),
            end_effector_trajectory=target_spiral_positions,
            pause=args.pause,
            save_video_path=args.save_video,
            video_size=video_size,
            video_fps=args.video_fps,
            video_dpi=args.video_dpi,
            video_duration=args.video_duration,
            video_bitrate=args.video_bitrate,
            show_live=show_simulation,
        )
    
    """
    print(forward_kinematics(np.array([0,0,0,-63.834*np.pi/180,-90.0*np.pi/180,200*np.pi/180])))
    """
