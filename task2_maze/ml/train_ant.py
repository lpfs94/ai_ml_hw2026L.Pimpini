import os
os.environ["MUJOCO_GL"] = "egl"

import time, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib
matplotlib.use("Agg")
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

class StandardMLP(nn.Module):
    def __init__(self, in_dim=28, out_dim=8, hidden_dim=256, num_layers=3, dropout=0.0):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(num_layers):
            layers.extend([nn.Linear(d, hidden_dim), nn.ReLU()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = hidden_dim
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim), nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)

class ResidualMLP(nn.Module):
    def __init__(self, in_dim=28, out_dim=8, hidden_dim=256, num_blocks=2, dropout=0.0):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.Sequential(*[ResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
        self.out_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, out_dim))

    def forward(self, x):
        return self.out_proj(self.blocks(self.in_proj(x)))

class AntPolicyWrapper(nn.Module):
    def __init__(self, core, mean, std, ctrl_limit=1.0):
        super().__init__()
        self.core = core
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        self.ctrl_limit = ctrl_limit

    def forward(self, x):
        return torch.clamp(self.core((x - self.mean) / self.std), -self.ctrl_limit, self.ctrl_limit)

ANT_XML = """
<mujoco model="ant_walk">
    <compiler autolimits="true"/>
    <option integrator="implicitfast" timestep="0.01"/>
    <worldbody>
        <light diffuse=".6 .6 .6" pos="0 0 3" dir="0 0 -1"/>
        <geom name="floor" type="plane" size="15 15 0.1" condim="3" friction="1.0 0.001 0.001" rgba="0.85 0.88 0.92 1"/>
        <body name="ant" pos="0 0 0.142">
            <geom name="ant_geom" pos="0 0 0" size="0.05" type="sphere" rgba="1 0 0 1" density="1500"/>
            <geom name="eye1_geom" pos="0.04375 0.02 0.025" size="0.0125" type="sphere" rgba="0 0 0 1" mass="0.000001"/>
            <geom name="eye2_geom" pos="0.04375 -0.02 0.025" size="0.0125" type="sphere" rgba="0 0 0 1" mass="0.000001"/>
            <joint armature="0" damping="0" limited="false" margin="0.01" name="ant_freejoint" pos="0 0 0" type="free"/>
            <body name="front_left_leg" pos="0 0 0">
                <geom fromto="0 0 0 0.04 0.04 0" name="aux_1_geom" size="0.02" type="capsule"/>
                <body name="aux_1" pos="0.04 0.04 0">
                    <joint axis="0 0 1" name="hip_fl" pos="0 0 0" limited="true" range="-30 30" type="hinge"/>
                    <geom fromto="0 0 0 0.04 0.04 0" name="fl_leg_geom" size="0.02" type="capsule"/>
                    <body pos="0.04 0.04 0">
                        <joint axis="1 -1 0" name="ankle_fl" pos="0 0 0" limited="true" range="0 60" type="hinge"/>
                        <geom pos="0 0 -0.04" name="fl_ankle_geom" size="0.02 0.04" type="capsule"/>
                        <geom pos="0 0 -0.081" name="fl_tip" size="0.02" type="sphere" rgba="0 0 0 1"/>
                    </body>
                </body>
            </body>
            <body name="front_right_leg" pos="0 0 0">
                <geom fromto="0 0 0 0.04 -0.04 0" name="aux_2_geom" size="0.02" type="capsule"/>
                <body name="aux_2" pos="0.04 -0.04 0">
                    <joint axis="0 0 1" name="hip_fr" pos="0 0 0" limited="true" range="-30 30" type="hinge"/>
                    <geom fromto="0 0 0 0.04 -0.04 0" name="fr_leg_geom" size="0.02" type="capsule"/>
                    <body pos="0.04 -0.04 0">
                        <joint axis="-1 -1 0" name="ankle_fr" pos="0 0 0" limited="true" range="0 60" type="hinge"/>
                        <geom pos="0 0 -0.04" name="fr_ankle_geom" size="0.02 0.04" type="capsule"/>
                        <geom pos="0 0 -0.081" name="fr_tip" size="0.02" type="sphere" rgba="0 0 0 1"/>
                    </body>
                </body>
            </body>
            <body name="back_left_leg" pos="0 0 0">
                <geom fromto="0 0 0 -0.04 0.04 0" name="aux_3_geom" size="0.02" type="capsule"/>
                <body name="aux_3" pos="-0.04 0.04 0">
                    <joint axis="0 0 1" name="hip_bl" pos="0 0 0" limited="true" range="-30 30" type="hinge"/>
                    <geom fromto="0 0 0 -0.04 0.04 0" name="bl_leg_geom" size="0.02" type="capsule"/>
                    <body pos="-0.04 0.04 0">
                        <joint axis="1 1 0" name="ankle_bl" pos="0 0 0" limited="true" range="0 60" type="hinge"/>
                        <geom pos="0 0 -0.04" name="bl_ankle_geom" size="0.02 0.04" type="capsule"/>
                        <geom pos="0 0 -0.081" name="bl_tip" size="0.02" type="sphere" rgba="0 0 0 1"/>
                    </body>
                </body>
            </body>
            <body name="back_right_leg" pos="0 0 0">
                <geom fromto="0 0 0 -0.04 -0.04 0" name="aux_4_geom" size="0.02" type="capsule"/>
                <body name="aux_4" pos="-0.04 -0.04 0">
                    <joint axis="0 0 1" name="hip_br" pos="0 0 0" limited="true" range="-30 30" type="hinge"/>
                    <geom fromto="0 0 0 -0.04 -0.04 0" name="br_leg_geom" size="0.02" type="capsule"/>
                    <body pos="-0.04 -0.04 0">
                        <joint axis="-1 1 0" name="ankle_br" pos="0 0 0" limited="true" range="0 60" type="hinge"/>
                        <geom pos="0 0 -0.04" name="br_ankle_geom" size="0.02 0.04" type="capsule"/>
                        <geom pos="0 0 -0.081" name="br_tip" size="0.02" type="sphere" rgba="0 0 0 1"/>
                    </body>
                </body>
            </body>
        </body>
    </worldbody>
    <actuator>
        <motor name="eff0" joint="hip_fl" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
        <motor name="eff1" joint="ankle_fl" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
        <motor name="eff2" joint="hip_fr" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
        <motor name="eff3" joint="ankle_fr" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
        <motor name="eff4" joint="hip_bl" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
        <motor name="eff5" joint="ankle_bl" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
        <motor name="eff6" joint="hip_br" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
        <motor name="eff7" joint="ankle_br" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
    </actuator>
</mujoco>
"""

def encode_ant_state(model, data, target_xy):
    torso = data.body("ant")
    t_pos = torso.xpos[:2]
    t_rot = torso.xmat.reshape(3, 3)
    t_yaw = float(np.arctan2(t_rot[1, 0], t_rot[0, 0]))
    t_vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, torso.id, t_vel, 1)
    to_t = target_xy - t_pos
    dist = float(np.linalg.norm(to_t))
    ang = float(np.arctan2(to_t[1], to_t[0]) - t_yaw)
    return np.concatenate([
        [dist, np.cos(ang), np.sin(ang)],
        t_rot[2, :], t_vel[3:], t_vel[:3],
        data.qpos[7:15], data.qvel[6:14],
    ]).astype(np.float32)

def eval_ant_closed_loop(policy, device, n_eps=30, seed=2026):
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_string(ANT_XML)
    data = mujoco.MjData(model)
    substeps = int(round(0.04 / model.opt.timestep))
    policy.eval()
    rows, trajs = [], []

    for ep in range(n_eps):
        mujoco.mj_resetData(model, data)
        ang_d = float(rng.uniform(-np.pi, np.pi))
        rad_d = float(rng.uniform(0.5, 1.0))
        target = rad_d * np.array([np.cos(ang_d), np.sin(ang_d)])
        traj = [data.body("ant").xpos[:2].copy()]
        for _ in range(150):  # 6.0 s max
            obs = encode_ant_state(model, data, target)
            with torch.no_grad():
                ctrl = policy(torch.tensor(obs, device=device).unsqueeze(0)).squeeze(0).cpu().numpy()
            data.ctrl[:] = ctrl
            mujoco.mj_step(model, data, substeps)
            traj.append(data.body("ant").xpos[:2].copy())
            if np.linalg.norm(data.body("ant").xpos[:2] - target) < 0.08:
                break
        final_err = float(np.linalg.norm(data.body("ant").xpos[:2] - target))
        rows.append({"ep": ep, "final_err_m": final_err, "success": int(final_err < 0.12)})
        if ep < 6:
            trajs.append((target, np.array(traj)))
    return pd.DataFrame(rows), trajs

def main():
    set_seeds(2026); os.makedirs("results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = dict(np.load("data/walk_dataset.npz"))
    obs = ds["observations"].astype(np.float32); acts = ds["actions"].astype(np.float32); eps = ds["episode"]
    u_eps = np.random.default_rng(2026).permutation(np.unique(eps))
    n_tr, n_va = int(0.8 * len(u_eps)), int(0.1 * len(u_eps))
    tr_m = np.isin(eps, u_eps[:n_tr]); va_m = np.isin(eps, u_eps[n_tr:n_tr + n_va]); te_m = np.isin(eps, u_eps[n_tr + n_va:])
    X_tr, Y_tr = obs[tr_m], acts[tr_m]; X_va, Y_va = obs[va_m], acts[va_m]; X_te, Y_te = obs[te_m], acts[te_m]
    mean = X_tr.mean(axis=0); std = X_tr.std(axis=0) + 1e-8
    loader = DataLoader(TensorDataset(torch.tensor((X_tr - mean) / std), torch.tensor(Y_tr)), batch_size=512, shuffle=True)
    X_va_t = torch.tensor((X_va - mean) / std, device=device); Y_va_t = torch.tensor(Y_va, device=device)
    X_te_t = torch.tensor((X_te - mean) / std, device=device)
    cfgs = [
        {"name": "MLP_256 (3x256, ReLU)", "type": "mlp", "h": 256, "l": 3, "lr": 1e-3, "wd": 0.0, "drop": 0.0},
        {"name": "MLP_512 (3x512, ReLU)", "type": "mlp", "h": 512, "l": 3, "lr": 1e-3, "wd": 1e-5, "drop": 0.05},
        {"name": "ResMLP_256 (2blk, SiLU+LN)", "type": "res", "h": 256, "l": 2, "lr": 1e-3, "wd": 1e-5, "drop": 0.0},
        {"name": "ResMLP_512 (3blk, SiLU+LN)", "type": "res", "h": 512, "l": 3, "lr": 7e-4, "wd": 1e-4, "drop": 0.05},
    ]
    epochs, crit = 30, nn.MSELoss()
    exp_rows, hists = [], {}
    best_val, best_wrap, best_cfg, best_trajs = float("inf"), None, None, None
    for c in cfgs:
        set_seeds(2026)
        core = (StandardMLP(28, 8, c["h"], c["l"], c["drop"]) if c["type"] == "mlp" else ResidualMLP(28, 8, c["h"], c["l"], c["drop"])).to(device)
        opt = optim.AdamW(core.parameters(), lr=c["lr"], weight_decay=c["wd"])
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        v_losses, best_v, best_st = [], float("inf"), None
        t0 = time.perf_counter()
        for _ in range(epochs):
            core.train()
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad(); loss = crit(core(bx), by); loss.backward(); opt.step()
            sched.step(); core.eval()
            with torch.no_grad(): vm = crit(core(X_va_t), Y_va_t).item()
            v_losses.append(vm)
            if vm < best_v: best_v, best_st = vm, {k: v.cpu().clone() for k, v in core.state_dict().items()}
        dt_t = time.perf_counter() - t0
        core.load_state_dict({k: v.to(device) for k, v in best_st.items()}); core.eval()
        with torch.no_grad(): t_pred = np.clip(core(X_te_t).cpu().numpy(), -1.0, 1.0)
        tmse = float(mean_squared_error(Y_te, t_pred)); tmae = float(mean_absolute_error(Y_te, t_pred)); tr2 = float(r2_score(Y_te, t_pred))
        wrap = AntPolicyWrapper(core, mean, std, 1.0).to(device)
        cdf, trajs = eval_ant_closed_loop(wrap, device, n_eps=30, seed=2026)
        hists[c["name"]] = v_losses
        exp_rows.append({"model_name": c["name"], "params": sum(p.numel() for p in core.parameters()), "val_mse": best_v, "test_mse": tmse, "test_mae": tmae, "test_r2": tr2, "sim_success_pct": float(cdf["success"].mean() * 100.0), "sim_mean_err_cm": float(cdf["final_err_m"].mean() * 100.0), "train_time_sec": dt_t})
        print(f"{c['name']:28s} | Test MSE: {tmse:.5f} | R2: {tr2:.4f} | Sim Succ: {cdf['success'].mean()*100:5.1f}% | Time: {dt_t:.1f}s")
        if best_v < best_val: best_val, best_wrap, best_cfg, best_trajs = best_v, wrap, c, trajs
    pd.DataFrame(exp_rows).to_csv("results/task2_ml_experiments.csv", index=False)
    torch.save({"config": best_cfg, "mean": mean, "std": std, "state_dict": best_wrap.cpu().state_dict()}, "task2_maze/ml/best_ant_policy.pt")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, vl in hists.items(): axes[0].plot(range(1, epochs + 1), vl, lw=2, label=name)
    axes[0].set_title("Ant Walk Validation MSE Loss", fontsize=11.5, fontweight="bold"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Validation MSE"); axes[0].grid(True, linestyle="--", alpha=0.5); axes[0].legend(fontsize=8.5)
    for idx, (tg, trj) in enumerate(best_trajs):
        axes[1].plot(trj[:, 0], trj[:, 1], lw=1.8, label=f"Ep {idx+1} -> ({tg[0]:+.2f},{tg[1]:+.2f})")
        axes[1].scatter(tg[0], tg[1], marker="*", s=110)
    axes[1].set_title(f"Sample Closed-Loop Ant Trajectories ({best_cfg['name']})", fontsize=11.5, fontweight="bold"); axes[1].set_xlabel("World X (m)"); axes[1].set_ylabel("World Y (m)"); axes[1].set_aspect("equal"); axes[1].grid(True, linestyle="--", alpha=0.5); axes[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig("results/task2_ml_training_curves.png", dpi=300); plt.close(fig)
    print("Saved Task 2 ML results and English plots.")
if __name__ == "__main__": main()
