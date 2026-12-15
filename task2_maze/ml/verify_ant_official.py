import os
os.environ["MUJOCO_GL"] = "egl"
import json, sys
import numpy as np
import pandas as pd
import torch, mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath("task2_maze/ml"))
from train_ant import ResidualMLP, AntPolicyWrapper, encode_ant_state

# 1. Extract exact official mjcf_xml from Cell 5 of MLHW2_2026_ant.ipynb
nb = json.load(open("colab_originals/MLHW2_2026_ant.ipynb"))
ns = {"np": np, "mujoco": mujoco}
exec("".join(nb["cells"][5]["source"]), ns)
xml_str = ns["mjcf_xml"]
with open("task2_maze/ml/ant_official.xml", "w") as f:
    f.write(xml_str)
print("Extracted official XML -> task2_maze/ml/ant_official.xml")

# 2. Check dataset episode lengths & closed-loop success with official XML
ds = dict(np.load("data/walk_dataset.npz"))
max_ep_len = int(np.percentile(ds["episode_length"], 95))
print(f"Dataset 95th-pct episode length: {max_ep_len} steps ({max_ep_len*0.04:.1f}s)")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load("task2_maze/ml/best_ant_policy.pt", map_location=device, weights_only=False)
c = ckpt["config"]
core = ResidualMLP(28, 8, c["h"], c["l"], c["drop"])
policy = AntPolicyWrapper(core, ckpt["mean"], ckpt["std"], 1.0)
policy.load_state_dict(ckpt["state_dict"])
policy.to(device).eval()

model = mujoco.MjModel.from_xml_string(xml_str)
data = mujoco.MjData(model)
substeps = int(round(0.04 / model.opt.timestep))
rng = np.random.default_rng(2026)

rows, trajs = [], []
for ep in range(30):
    mujoco.mj_resetData(model, data)
    ang = float(rng.uniform(-np.pi, np.pi))
    rad = float(rng.uniform(0.5, 1.0))
    target = rad * np.array([np.cos(ang), np.sin(ang)])
    traj = [data.body("ant").xpos[:2].copy()]
    for _ in range(max(200, max_ep_len)):
        obs = encode_ant_state(model, data, target)
        with torch.no_grad():
            ctrl = policy(torch.tensor(obs, device=device).unsqueeze(0)).squeeze(0).cpu().numpy()
        data.ctrl[:] = ctrl
        mujoco.mj_step(model, data, substeps)
        traj.append(data.body("ant").xpos[:2].copy())
        if np.linalg.norm(data.body("ant").xpos[:2] - target) < 0.08:
            break
    err = float(np.linalg.norm(data.body("ant").xpos[:2] - target))
    fallen = int(data.body("ant").xmat.reshape(3, 3)[2, 2] < 0.5)
    rows.append({"ep": ep, "target_dist": rad, "final_err_m": err, "success": int(err < 0.12), "fallen": fallen, "steps": len(traj) - 1})
    if ep < 8:
        trajs.append((target, np.array(traj)))

df = pd.DataFrame(rows)
df.to_csv("results/task2_ml_closed_loop_eval.csv", index=False)
print(f"Official XML Closed-Loop -> Success: {df['success'].mean()*100:.1f}% | Mean Err: {df['final_err_m'].mean()*100:.2f} cm | Fallen: {df['fallen'].mean()*100:.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for idx, (tg, trj) in enumerate(trajs):
    axes[0].plot(trj[:, 0], trj[:, 1], lw=1.8, label=f"Ep {idx+1}")
    axes[0].scatter(tg[0], tg[1], marker="*", s=110)
axes[0].set_title(f"Closed-Loop Ant Trajectories on Official XML ({c['name']})", fontsize=11, fontweight="bold")
axes[0].set_xlabel("World X (m)"); axes[0].set_ylabel("World Y (m)"); axes[0].set_aspect("equal"); axes[0].grid(True, linestyle="--", alpha=0.5); axes[0].legend(fontsize=8, ncol=2)

axes[1].hist(df["final_err_m"] * 100.0, bins=12, color="#1f77b4", edgecolor="black", alpha=0.85)
axes[1].axvline(12.0, color="red", linestyle="--", lw=1.8, label="Success Threshold (12 cm)")
axes[1].set_title("Final Target Distance Error Distribution (30 Episodes)", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Final Position Error (cm)"); axes[1].set_ylabel("Episode Count"); axes[1].grid(True, linestyle="--", alpha=0.5); axes[1].legend()
plt.tight_layout(); plt.savefig("results/task2_ml_closed_loop_eval.png", dpi=300); plt.close(fig)
print("Saved results/task2_ml_closed_loop_eval.png")
