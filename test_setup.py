import os
os.environ["MUJOCO_GL"] = "egl"

import numpy as np
import torch
import mujoco
import unified_planning as up
from unified_planning.shortcuts import OneshotPlanner

print("1. PyTorch CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
print("2. MuJoCo version:", mujoco.__version__)

# Test rapido rendering EGL
xml = '<mujoco><worldbody><geom type="plane" size="1 1 0.1"/></worldbody></mujoco>'
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
r = mujoco.Renderer(m, height=240, width=320)
mujoco.mj_forward(m, d)
r.update_scene(d)
img = r.render()
r.close()
print("3. EGL Offscreen Render OK, shape:", img.shape)

# Test dataset
for name in ["data/push_dataset.npz", "data/walk_dataset.npz"]:
    if os.path.exists(name):
        ds = np.load(name)
        print(f"4. {name} OK -> obs: {ds['observations'].shape}, act: {ds['actions'].shape}")
    else:
        print(f"4. {name} NON TROVATO (scaricalo in data/)")

# Test Fast Downward
with OneshotPlanner(name="fast-downward-opt") as planner:
    print("5. Fast Downward Opt OK:", planner.name)
