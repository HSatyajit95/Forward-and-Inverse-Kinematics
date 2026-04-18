# Forward and Inverse Kinematics (6-DOF Manipulator)

This repository implements forward and inverse kinematics for a 6-DOF robotic manipulator using Denavit–Hartenberg (DH) parameters and a numerically stable inverse kinematics solver based on Damped Least Squares (DLS).

---

## 📌 Features

- Forward kinematics using DH parameter chain
- Geometric Jacobian computation
- Inverse Kinematics via **Damped Least Squares (DLS)**
- Joint limit handling
- Spiral trajectory tracking
- 3D simulation with visualization
- Error analysis (position + orientation RMSE)

---

## ⚙️ Kinematics Model

### Forward Kinematics

The forward kinematics is computed as:

\[
T_{0}^{6} = \prod_{i=1}^{n} T_i(\theta_i)
\]

where each transformation is derived from DH parameters:

\[
T_i =
\begin{bmatrix}
R_i & p_i \\
0 & 1
\end{bmatrix}
\]

The end-effector pose is extracted as:

- Position: \( x, y, z \)
- Orientation: XYZ Euler angles

---

## 🔁 Inverse Kinematics Method

### Damped Least Squares (DLS)

The inverse kinematics problem is solved iteratively using:

\[
\Delta \theta = (J^T J + \lambda^2 I)^{-1} J^T e
\]

Where:

- \( J \) → Jacobian matrix
- \( e \) → task-space error
- \( \lambda \) → damping factor

---

### Error Formulation

The error vector combines:

#### Position error:
\[
e_p = x_{target} - x_{current}
\]

#### Orientation error:
\[
e_o = \frac{1}{2} \sum_{i=1}^{3} (R_c^i \times R_t^i)
\]

Final weighted error:

\[
e = 
\begin{bmatrix}
w_p e_p \\
w_o e_o
\end{bmatrix}
\]

---

## 🧠 Why DLS?

The standard pseudo-inverse:

\[
\Delta \theta = J^+ e
\]

fails near singularities.

DLS improves stability by:

- Regularizing \( J^T J \)
- Avoiding large joint updates
- Ensuring numerical robustness

---

## 📈 Convergence Behavior

### Convergence depends on:

- Initial guess
- Damping factor \( \lambda \)
- Jacobian conditioning
- Target reachability

### Observed behavior:

- Fast convergence in well-conditioned regions
- Slower convergence near singularities
- Stable tracking with small damping (\( \lambda \approx 0.01 \))

---

## 🚫 Failure Modes

- **Singularities** → mitigated by damping
- **Joint limits** → enforced via clipping
- **Unreachable targets** → leads to timeout

---

## 📊 Tracking Metrics

The system computes:

- Position RMSE:
\[
RMSE = \sqrt{\frac{1}{N} \sum ||x_t - x||^2}
\]

- Orientation error (angle-axis)

---

## 🌀 Trajectory

A planar spiral trajectory is generated:

- Controlled by:
  - number of turns
  - radius
  - optional Z variation

---

## ▶️ Usage

```bash
python inverse_kinematics.py --show-simulation
```

## Optional parameters:
```bash
--ik-damping 0.01
--ik-threshold 1e-6
--ik-max-iterations 1000
--save-video simulation.mp4
```