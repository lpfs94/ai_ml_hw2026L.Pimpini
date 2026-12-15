import os
os.environ["MUJOCO_GL"] = "egl"

import time
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import mujoco

def set_seeds(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi

def compute_push_features(robot_xy, robot_yaw, box_xy, target_xy, box_mass, box_friction):
    dx_rb = box_xy[0] - robot_xy[0]
    dy_rb = box_xy[1] - robot_xy[1]
    robot_box_dist = np.hypot(dx_rb, dy_rb)
    robot_box_heading = wrap_angle(np.arctan2(dy_rb, dx_rb) - robot_yaw)

    dx_bt = target_xy[0] - box_xy[0]
    dy_bt = target_xy[1] - box_xy[1]
    box_target_dist = np.hypot(dx_bt, dy_bt)
    box_target_heading = wrap_angle(np.arctan2(dy_bt, dx_bt) - robot_yaw)

    return np.array([
        robot_box_dist,
        robot_box_heading,
        box_target_dist,
        box_target_heading,
        box_mass,
        box_friction,
    ], dtype=np.float32)

# --- Neural Architectures ---
class StandardMLP(nn.Module):
    def __init__(self, in_dim=6, out_dim=2, hidden_dim=128, num_layers=3, dropout=0.0):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(d, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = hidden_dim
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)

class ResidualMLP(nn.Module):
    def __init__(self, in_dim=6, out_dim=2, hidden_dim=256, num_blocks=2, dropout=0.0):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        h = self.in_proj(x)
        h = self.blocks(h)
        return self.out_proj(h)

class NormalizedPolicyWrapper(nn.Module):
    def __init__(self, core_model, mean, std, action_clip=5.0):
        super().__init__()
        self.core = core_model
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        self.action_clip = action_clip

    def forward(self, x):
        x_norm = (x - self.mean) / self.std
        out = self.core(x_norm)
        return torch.clamp(out, -self.action_clip, self.action_clip)

# --- MuJoCo Push Evaluator (from Colab1) ---
WHEEL_BASE = 0.34
WHEEL_RADIUS = 0.1

BASE_XML = f"""
<mujoco model="diff_drive">
    <compiler autolimits="true"/>
    <option integrator="implicitfast" timestep="0.01"/>
    <worldbody>
        <light diffuse=".5 .5 .5" pos="0 0 3" dir="0 0 -1"/>
        <geom name="floor" type="plane" size="10 10 0.1" condim="3" friction="1.0 0.001 0.001" rgba=".9 .9 .9 1"/>
        <body name="diffdrive" pos="0 0 0.1">
            <joint type="free" name="root"/>
            <geom type="box" pos="-0.1 0 0" size="0.2 {WHEEL_BASE/2-0.02-0.01} 0.05" rgba="0 0.9 0 1" density="1000"/>
            <body name="left_wheel" pos="0 {WHEEL_BASE/2} 0">
                <joint type="hinge" axis="0 1 0" name="left_wheel_joint"/>
                <geom type="cylinder" size="{WHEEL_RADIUS} 0.02" rgba="0.1 0.1 0.1 1" density="500" zaxis="0 1 0"/>
            </body>
            <body name="right_wheel" pos="0 {-WHEEL_BASE/2} 0">
                <joint type="hinge" axis="0 1 0" name="right_wheel_joint"/>
                <geom type="cylinder" size="{WHEEL_RADIUS} 0.02" rgba="0.1 0.1 0.1 1" density="500" zaxis="0 1 0"/>
            </body>
            <body name="caster" pos="-0.15 0 -0.05">
                <joint type="ball" name="caster_joint"/>
                <geom type="sphere" size="0.05" rgba="0.5 0.5 0.5 1" density="200"/>
            </body>
        </body>
    </worldbody>
    <actuator>
        <velocity joint="left_wheel_joint" ctrlrange="-5 5" kv="1.0" name="left_velocity_actuator"/>
        <velocity joint="right_wheel_joint" ctrlrange="-5 5" kv="1.0" name="right_velocity_actuator"/>
    </actuator>
</mujoco>
"""

def make_push_scene(box_mass, box_friction, box_pos, box_yaw, target_pos):
    scene_xml = BASE_XML.replace("</worldbody>", f"""
        <body name="box" pos="{box_pos[0]} {box_pos[1]} 0.15" quat="{np.cos(box_yaw / 2)} 0 0 {np.sin(box_yaw / 2)}">
            <freejoint name="box"/>
            <geom type="box" size="0.15 0.15 0.15" mass="{box_mass}" priority="1"
                  friction="{box_friction} 0.001 0.001" rgba="0.75 0.5 0.25 1"/>
        </body>
        <geom type="box" pos="{target_pos[0]} {target_pos[1]} 0.15" size="0.15 0.15 0.15"
              contype="0" conaffinity="0" rgba="0.3 0.8 0.3 0.35"/>
    </worldbody>
    <contact>
        <exclude body1="left_wheel" body2="box"/>
        <exclude body1="right_wheel" body2="box"/>
    </contact>""")
    model = mujoco.MjModel.from_xml_string(scene_xml)
    data = mujoco.MjData(model)
    return model, data

def yaw_from_rotation(xmat):
    rot = xmat.reshape(3, 3)
    return np.arctan2(rot[1, 0], rot[0, 0])

def evaluate_closed_loop(policy, device, n_episodes=50, seed=2026):
    rng = np.random.default_rng(seed)
    policy.eval()
    results = []
    sample_trajs = []

    for ep in range(n_episodes):
        box_mass = float(rng.uniform(0.5, 2.0))
        box_friction = float(rng.uniform(0.1, 0.3))
        box_offset = float(rng.uniform(-0.08, 0.08))
        box_yaw = float(rng.uniform(-0.25, 0.25))

        box_pos = np.array([0.30, box_offset])
        target_pos = np.array([0.90, 0.0])  # 0.60 m cell step
        model, data = make_push_scene(box_mass, box_friction, box_pos, box_yaw, target_pos)

        control_dt = 0.04
        substeps = int(round(control_dt / model.opt.timestep))
        max_steps = 125  # 5.0 seconds
        traj = [data.body("box").xpos[:2].copy()]

        for _ in range(max_steps):
            r_xy = data.body("diffdrive").xpos[:2]
            r_yaw = yaw_from_rotation(data.body("diffdrive").xmat)
            b_xy = data.body("box").xpos[:2]
            obs = compute_push_features(r_xy, r_yaw, b_xy, target_pos, box_mass, box_friction)
            with torch.no_grad():
                act = policy(torch.tensor(obs, device=device).unsqueeze(0)).squeeze(0).cpu().numpy()
            data.ctrl[0] = float(act[0])
            data.ctrl[1] = float(act[1])
            mujoco.mj_step(model, data, substeps)
            traj.append(data.body("box").xpos[:2].copy())
            if np.linalg.norm(data.body("box").xpos[:2] - target_pos) < 0.06:
                break

        final_b = data.body("box").xpos[:2].copy()
        final_err = float(np.linalg.norm(final_b - target_pos))
        success = int(final_err < 0.08)
        results.append({
            "ep": ep,
            "mass": box_mass,
            "friction": box_friction,
            "final_error_m": final_err,
            "success": success,
            "steps": len(traj) - 1,
        })
        if ep < 8:
            sample_trajs.append((box_mass, box_friction, np.array(traj), target_pos))

    return pd.DataFrame(results), sample_trajs

def main():
    set_seeds(2026)
    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Task 1 Push Policy on device: {device}")

    ds = dict(np.load("data/push_dataset.npz"))
    obs = ds["observations"].astype(np.float32)
    acts = ds["actions"].astype(np.float32)
    episodes = ds["episode"]

    # Verify feature alignment against row 0 poses
    ep0_rows = np.where(episodes == 0)[0]
    r0 = ds["robot_pose"][ep0_rows[0]]
    b0 = ds["box_pose"][ep0_rows[0]]
    t0 = ds["episode_target"][0]
    m0 = float(ds["episode_mass"][0])
    f0 = float(ds["episode_friction"][0])
    recomputed = compute_push_features(r0[:2], r0[2], b0[:2], t0, m0, f0)
    feat_diff = np.max(np.abs(recomputed - obs[ep0_rows[0]]))
    print(f"Feature alignment check max abs diff: {feat_diff:.6f}")

    # Episode-level split (800 train / 100 val / 100 test) -> zero trajectory leakage
    unique_eps = np.unique(episodes)
    rng = np.random.default_rng(2026)
    shuffled_eps = rng.permutation(unique_eps)
    train_eps = set(shuffled_eps[:800])
    val_eps = set(shuffled_eps[800:900])
    test_eps = set(shuffled_eps[900:])

    train_mask = np.isin(episodes, list(train_eps))
    val_mask = np.isin(episodes, list(val_eps))
    test_mask = np.isin(episodes, list(test_eps))

    X_train, Y_train = obs[train_mask], acts[train_mask]
    X_val, Y_val = obs[val_mask], acts[val_mask]
    X_test, Y_test = obs[test_mask], acts[test_mask]
    print(f"Split sizes -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    feat_mean = X_train.mean(axis=0)
    feat_std = X_train.std(axis=0) + 1e-8

    X_train_n = (X_train - feat_mean) / feat_std
    X_val_n = (X_val - feat_mean) / feat_std
    X_test_n = (X_test - feat_mean) / feat_std

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_n), torch.tensor(Y_train)),
        batch_size=512,
        shuffle=True,
    )
    X_val_t = torch.tensor(X_val_n, device=device)
    Y_val_t = torch.tensor(Y_val, device=device)
    X_test_t = torch.tensor(X_test_n, device=device)

    configs = [
        {"name": "MLP_Small (2x64, ReLU)", "type": "mlp", "hidden": 64, "layers": 2, "lr": 1e-3, "wd": 0.0, "drop": 0.0},
        {"name": "MLP_Medium (3x128, ReLU)", "type": "mlp", "hidden": 128, "layers": 3, "lr": 1e-3, "wd": 0.0, "drop": 0.0},
        {"name": "MLP_Large (3x256, ReLU)", "type": "mlp", "hidden": 256, "layers": 3, "lr": 1e-3, "wd": 1e-5, "drop": 0.05},
        {"name": "ResMLP_128 (2blk, SiLU+LN)", "type": "res", "hidden": 128, "layers": 2, "lr": 1e-3, "wd": 1e-5, "drop": 0.0},
        {"name": "ResMLP_256 (2blk, SiLU+LN)", "type": "res", "hidden": 256, "layers": 2, "lr": 1e-3, "wd": 1e-5, "drop": 0.0},
        {"name": "ResMLP_256_Reg (3blk, lr=5e-4)", "type": "res", "hidden": 256, "layers": 3, "lr": 5e-4, "wd": 1e-4, "drop": 0.05},
    ]

    epochs = 35
    criterion = nn.MSELoss()
    exp_rows = []
    histories = {}
    best_val_mse = float("inf")
    best_wrapper = None
    best_cfg = None

    for cfg in configs:
        set_seeds(2026)
        if cfg["type"] == "mlp":
            model = StandardMLP(6, 2, hidden_dim=cfg["hidden"], num_layers=cfg["layers"], dropout=cfg["drop"]).to(device)
        else:
            model = ResidualMLP(6, 2, hidden_dim=cfg["hidden"], num_blocks=cfg["layers"], dropout=cfg["drop"]).to(device)

        n_params = sum(p.numel() for p in model.parameters())
        optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        train_losses, val_losses = [], []
        best_ep_state = None
        best_ep_val = float("inf")

        t_start = time.perf_counter()
        for ep in range(epochs):
            model.train()
            running = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                pred = model(bx)
                loss = criterion(pred, by)
                loss.backward()
                optimizer.step()
                running += loss.item() * len(bx)
            scheduler.step()
            tr_mse = running / len(X_train)

            model.eval()
            with torch.no_grad():
                v_pred = model(X_val_t)
                v_mse = criterion(v_pred, Y_val_t).item()

            train_losses.append(tr_mse)
            val_losses.append(v_mse)
            if v_mse < best_ep_val:
                best_ep_val = v_mse
                best_ep_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        train_time = time.perf_counter() - t_start
        model.load_state_dict({k: v.to(device) for k, v in best_ep_state.items()})
        model.eval()
        with torch.no_grad():
            test_pred = np.clip(model(X_test_t).cpu().numpy(), -5.0, 5.0)

        test_mse = float(mean_squared_error(Y_test, test_pred))
        test_mae = float(mean_absolute_error(Y_test, test_pred))
        test_r2 = float(r2_score(Y_test, test_pred))

        wrapper = NormalizedPolicyWrapper(model, feat_mean, feat_std, action_clip=5.0).to(device)
        cl_df, cl_trajs = evaluate_closed_loop(wrapper, device, n_episodes=50, seed=2026)
        cl_succ = float(cl_df["success"].mean() * 100.0)
        cl_err = float(cl_df["final_error_m"].mean() * 100.0)  # in cm

        histories[cfg["name"]] = {"train": train_losses, "val": val_losses}
        exp_rows.append({
            "model_name": cfg["name"],
            "params": n_params,
            "lr": cfg["lr"],
            "weight_decay": cfg["wd"],
            "dropout": cfg["drop"],
            "best_val_mse": best_ep_val,
            "test_mse": test_mse,
            "test_mae": test_mae,
            "test_r2": test_r2,
            "closed_loop_success_pct": cl_succ,
            "closed_loop_mean_error_cm": cl_err,
            "train_time_sec": train_time,
        })
        print(
            f"{cfg['name']:32s} | Params: {n_params:6d} | Test MSE: {test_mse:.5f} | "
            f"R2: {test_r2:.4f} | Sim Success: {cl_succ:5.1f}% (err {cl_err:.2f} cm) | Time: {train_time:.1f}s"
        )

        if best_ep_val < best_val_mse:
            best_val_mse = best_ep_val
            best_wrapper = wrapper
            best_cfg = cfg
            best_cl_df = cl_df
            best_cl_trajs = cl_trajs

    res_df = pd.DataFrame(exp_rows)
    res_df.to_csv("results/task1_ml_experiments.csv", index=False)

    # Save best model checkpoint
    torch.save({
        "config": best_cfg,
        "mean": feat_mean,
        "std": feat_std,
        "state_dict": best_wrapper.cpu().state_dict(),
    }, "task1_sokoban/ml/best_push_policy.pt")
    print(f"\nBest model saved: {best_cfg['name']} (Val MSE: {best_val_mse:.5f})")

    # --- Plot 1: Training Curves & Model Comparison (English) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax = axes[0]
    for name, hist in histories.items():
        ax.plot(range(1, epochs + 1), hist["val"], linewidth=2, label=name)
    ax.set_yscale("log")
    ax.set_title("Validation MSE Loss Across Architectures (Log Scale)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("Validation MSE Loss (rad/s)^2", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8.5)

    ax2 = axes[1]
    x_pos = np.arange(len(res_df))
    bars = ax2.bar(x_pos, res_df["closed_loop_success_pct"], color="#2ca02c", edgecolor="black", alpha=0.85)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(res_df["model_name"], rotation=25, ha="right", fontsize=8.5)
    ax2.set_ylim(0, 112)
    ax2.set_title("Closed-Loop MuJoCo Push Success Rate (50 Unseen Episodes)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Success Rate (%)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    for bar, val in zip(bars, res_df["closed_loop_success_pct"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val:.0f}%", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig("results/task1_ml_training_curves.png", dpi=300)
    plt.close(fig)

    # --- Plot 2: Closed-Loop MuJoCo Execution (Trajectories & Mass-Friction Map) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax = axes[0]
    for idx, (m_val, f_val, traj, t_pos) in enumerate(best_cl_trajs):
        ax.plot(traj[:, 0], traj[:, 1], marker=".", markersize=3, linewidth=1.6,
                label=f"Ep {idx+1}: m={m_val:.2f}kg, mu={f_val:.2f}")
    ax.plot(0.90, 0.0, "g*", markersize=16, label="Target Cell Center (0.90, 0.00)")
    circle = plt.Circle((0.90, 0.0), 0.08, color="green", fill=False, linestyle="--", linewidth=1.5, label="Success Radius (8 cm)")
    ax.add_patch(circle)
    ax.set_title(f"Closed-Loop Box Trajectories in MuJoCo ({best_cfg['name']})", fontsize=11, fontweight="bold")
    ax.set_xlabel("World X Position (m)", fontsize=10)
    ax.set_ylabel("World Y Position (m)", fontsize=10)
    ax.set_xlim(0.25, 1.05)
    ax.set_ylim(-0.20, 0.20)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8, loc="upper left")

    ax2 = axes[1]
    succ_df = best_cl_df[best_cl_df["success"] == 1]
    fail_df = best_cl_df[best_cl_df["success"] == 0]
    ax2.scatter(succ_df["mass"], succ_df["friction"], c="tab:green", s=80, label="Success (< 8 cm)", edgecolors="black")
    if not fail_df.empty:
        ax2.scatter(fail_df["mass"], fail_df["friction"], c="tab:red", marker="X", s=100, label="Failure (>= 8 cm)", edgecolors="black")
    ax2.set_title("Closed-Loop Generalization Across Box Mass & Friction", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Box Mass (kg)", fontsize=10)
    ax2.set_ylabel("Floor-Box Friction Coefficient", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig("results/task1_ml_closed_loop_eval.png", dpi=300)
    plt.close(fig)
    print("Saved Task 1 ML plots in results/")

if __name__ == "__main__":
    main()
