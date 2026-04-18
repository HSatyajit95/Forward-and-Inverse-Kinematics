# Forward and Inverse Kinematics (6-DOF Manipulator)

This repository implements forward and inverse kinematics for a 6-DOF robotic manipulator using Denavit–Hartenberg (DH) parameters and a numerically stable inverse kinematics solver based on Damped Least Squares (DLS).

---

## 📌 Features

* Forward kinematics using DH parameter chain
* Geometric Jacobian computation
* Inverse Kinematics via **Damped Least Squares (DLS)**
* Joint limit handling
* Spiral trajectory tracking
* 3D simulation with visualization
* Error analysis (position + orientation RMSE)

---

## ⚙️ Kinematics Model

### Forward Kinematics

The forward kinematics is computed as:

```
T₀⁶ = ∏ Tᵢ(θᵢ)
```

Each transformation matrix:

```
Tᵢ = [ Rᵢ  pᵢ
       0   1  ]
```

Where:

* Rᵢ → Rotation matrix
* pᵢ → Position vector

The end-effector pose is represented as:

* Position → (x, y, z)
* Orientation → XYZ Euler angles

---

## 🔁 Inverse Kinematics Method

### Damped Least Squares (DLS)

The joint update rule:

```
Δθ = (Jᵀ J + λ² I)⁻¹ Jᵀ e
```

Where:

* J → Jacobian matrix
* e → task-space error
* λ → damping factor

---

## 📐 Error Formulation

### Position Error

```
eₚ = x_target − x_current
```

### Orientation Error

Computed using rotation matrices:

```
eₒ = 0.5 * (R_c₁ × R_t₁ + R_c₂ × R_t₂ + R_c₃ × R_t₃)
```

### Weighted Error

```
e = [ wₚ eₚ
      wₒ eₒ ]
```

Where:

* wₚ → position weight
* wₒ → orientation weight

---

## 🧠 Why DLS?

Standard pseudo-inverse method:

```
Δθ = J⁺ e
```

Issues:

* Unstable near singularities
* Large joint updates

DLS improves stability by:

* Adding regularization term (λ²I)
* Preventing large updates
* Ensuring numerical robustness

---

## 📈 Convergence Behavior

Convergence depends on:

* Initial guess
* Damping factor (λ)
* Jacobian conditioning
* Target reachability

Observed behavior:

* Fast convergence in well-conditioned regions
* Slower convergence near singularities
* Stable tracking with λ ≈ 0.01

---

## 🚫 Failure Modes

* **Singularities** → mitigated by damping
* **Joint limits** → enforced via clipping
* **Unreachable targets** → leads to timeout

---

## 📊 Tracking Metrics

### Position RMSE

```
RMSE = sqrt( (1/N) * Σ ||x_target − x||² )
```

### Orientation Error

* Computed using rotation difference
* Expressed in degrees (angle-axis representation)

---

## 🌀 Trajectory Generation

A planar spiral trajectory is generated using:

* Number of turns
* Maximum radius
* Optional Z variation

Used for:

* Surface coverage
* Cleaning / bandaging simulation

---

## ▶️ Usage

Run the inverse kinematics simulation:

```bash
python inverse_kinematics.py --show-simulation
```

### Optional Parameters

```bash
--ik-damping 0.01
--ik-threshold 1e-6
--ik-max-iterations 1000
--save-video simulation.mp4
--video-fps 20
--video-size 640x360
```

---

## 📁 Repository Structure

```
ForwardInverseKinematicsTest/
│
├── inverse_kinematics.py        # Core IK + FK + simulation
├── run_ik_then_plot.py          # Pipeline execution
├── plot_spiral_tracking.py      # Visualization tools
├── joint_angles_deg.csv         # Generated joint outputs
├── spiral_tracking_report.csv   # Tracking error report
├── simulation.mp4               # Simulation output
```

---

## 🔬 Key Insight

DLS behaves similarly to **Levenberg–Marquardt optimization**:

* Small λ → faster convergence, less stable
* Large λ → more stable, slower convergence

Optimal tuning balances stability and speed.

---

## 🚀 Future Improvements

* Null-space optimization
* Redundancy resolution
* Collision avoidance
* Real-time control integration (e.g., Meca500)
* Integration with trajectory planners

---