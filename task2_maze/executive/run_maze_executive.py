import os
os.environ["MUJOCO_GL"] = "egl"
import sys
import numpy as np
import pandas as pd
import torch, mujoco, imageio

sys.path.extend([os.path.abspath("task2_maze/ai"), os.path.abspath("task2_maze/ml"), os.path.abspath("task2_maze/executive")])
from maze_ai import gen_maze, run_search, DIRS_4
from train_ant import ResidualMLP, AntPolicyWrapper, encode_ant_state
from maze_video_renderer import render_maze_ai_panel, render_maze_ml_panel

CELL_SIZE = 0.60
CONTROL_DT = 0.04

def cell_to_world(r, c, rows, cols):
    x = (c - (cols - 1) / 2.0) * CELL_SIZE
    y = ((rows - 1) / 2.0 - r) * CELL_SIZE
    return np.array([x, y], dtype=np.float64)

def world_to_cell(xy, rows, cols):
    c = int(np.clip(round(xy[0] / CELL_SIZE + (cols - 1) / 2.0), 0, cols - 1))
    r = int(np.clip(round((rows - 1) / 2.0 - xy[1] / CELL_SIZE), 0, rows - 1))
    return (r, c)

def build_ant_maze_mujoco(grid, start, goal):
    rows, cols = grid.shape
    with open("task2_maze/ml/ant_official.xml", "r") as f:
        base_xml = f.read()

    maze_geoms = []
    for r in range(rows):
        for c in range(cols):
            if grid[r, c] == 1:
                wxy = cell_to_world(r, c, rows, cols)
                maze_geoms.append(
                    f'<geom name="mw_{r}_{c}" type="box" pos="{wxy[0]:.3f} {wxy[1]:.3f} 0.15" '
                    f'size="{CELL_SIZE/2:.3f} {CELL_SIZE/2:.3f} 0.15" rgba="0.38 0.42 0.48 1"/>'
                )
    gxy = cell_to_world(goal[0], goal[1], rows, cols)
    maze_geoms.append(
        f'<geom name="maze_goal" type="box" pos="{gxy[0]:.3f} {gxy[1]:.3f} 0.003" '
        f'size="{CELL_SIZE*0.38:.3f} {CELL_SIZE*0.38:.3f} 0.003" contype="0" conaffinity="0" rgba="0.15 0.85 0.35 0.65"/>'
    )
    xml = base_xml.replace("</worldbody>", "\n".join(maze_geoms) + "\n</worldbody>")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    sxy = cell_to_world(start[0], start[1], rows, cols)
    data.qpos[0], data.qpos[1] = sxy[0], sxy[1]
    mujoco.mj_forward(model, data)
    return model, data

def run_ant_maze_episode(grid, start, goal, policy, device, unknown_mode=False, record_video_path=None, max_actions=20, max_wp_steps=90):
    rows, cols = grid.shape
    model, data = build_ant_maze_mujoco(grid, start, goal)
    substeps = int(round(CONTROL_DT / model.opt.timestep))
    goal_xy = cell_to_world(goal[0], goal[1], rows, cols)

    renderer, camera, frames = None, None, []
    if record_video_path:
        renderer = mujoco.Renderer(model, height=480, width=640)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.0, 0.0, 0.0]
        camera.distance = max(rows, cols) * 0.72
        camera.azimuth = 90.0; camera.elevation = -62.0

    known = np.full((rows, cols), -1, dtype=np.int32) if unknown_mode else grid.copy()
    def sense(rc):
        known[rc] = 0
        for dr, dc in DIRS_4.values():
            nr, nc = rc[0] + dr, rc[1] + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                known[nr, nc] = grid[nr, nc]

    curr_rc = start
    if unknown_mode:
        sense(curr_rc); known[goal] = 0

    ai_tick, replans, actions_done, sim_t = 1, 0, 0, 0.0
    mon_ok, mon_msg, reached = True, "INITIAL A* PLAN", False
    init_dist = float(np.linalg.norm(data.body("ant").xpos[:2] - goal_xy))

    for _ in range(max_actions):
        if curr_rc == goal:
            reached = True; break
        plan_grid = np.where(known == 1, 1, 0).astype(np.int32) if unknown_mode else grid
        res = run_search(plan_grid, curr_rc, goal, algo="astar")
        if not res["found"] or not res["path"]:
            mon_ok, mon_msg = False, "NO PATH FOUND"; break

        act_name, _, next_rc = res["path"][0]
        if unknown_mode and grid[next_rc] == 1:
            known[next_rc] = 1; replans += 1; mon_ok, mon_msg = False, f"WALL HIT -> REPLAN #{replans}"; continue

        path_cells = [curr_rc] + [step[2] for step in res["path"]]
        wp_xy = cell_to_world(next_rc[0], next_rc[1], rows, cols)
        ai_img = render_maze_ai_panel({
            "grid_view": known, "start": start, "goal": goal, "robot_rc": curr_rc, "path_cells": path_cells,
            "mode": "UNKNOWN MAZE (OPTIMISTIC)" if unknown_mode else "KNOWN MAZE (A*)",
            "ai_tick": ai_tick, "replans": replans, "step_idx": actions_done + 1, "plan_len": len(res["path"]),
            "monitor_ok": mon_ok, "monitor_msg": mon_msg, "current_action": f"walk({act_name}) -> {next_rc}",
        }) if renderer else None
        ai_tick += 1

        stall_cnt, kick_left = 0, 0
        rng_kick = np.random.default_rng(42 + ai_tick)
        for _ in range(max_wp_steps):
            obs = encode_ant_state(model, data, wp_xy)
            with torch.no_grad():
                ctrl = policy(torch.tensor(obs, device=device).unsqueeze(0)).squeeze(0).cpu().numpy()
            if np.linalg.norm(data.qvel[:2]) < 0.03 and np.abs(data.qvel[6:14]).max() < 0.5:
                stall_cnt += 1
            else:
                stall_cnt = 0
            if stall_cnt >= 5:
                kick_left = 4; stall_cnt = 0
            if kick_left > 0:
                ctrl = np.clip(ctrl + rng_kick.uniform(-0.6, 0.6, size=8), -1.0, 1.0)
                kick_left -= 1
            data.ctrl[:] = ctrl
            mujoco.mj_step(model, data, substeps)
            sim_t += CONTROL_DT
            r_xy = data.body("ant").xpos[:2]
            d_wp = float(np.linalg.norm(r_xy - wp_xy))
            if renderer:
                up_z = float(data.body("ant").xmat.reshape(3, 3)[2, 2])
                d_g = float(np.linalg.norm(r_xy - goal_xy))
                ml_img = render_maze_ml_panel(renderer, data, camera, {"sim_time": sim_t, "rx": r_xy[0], "ry": r_xy[1], "dist_wp": d_wp, "dist_goal": d_g, "upright": up_z})
                frames.append(np.concatenate([ai_img, ml_img], axis=1))
            if d_wp < 0.16:
                break

        actions_done += 1
        obs_rc = world_to_cell(data.body("ant").xpos[:2], rows, cols)
        if unknown_mode:
            sense(obs_rc)
        if obs_rc == next_rc:
            curr_rc = obs_rc; mon_ok, mon_msg = True, "WAYPOINT REACHED (OK)"
        else:
            curr_rc = obs_rc; replans += 1; mon_ok, mon_msg = False, f"CELL MISMATCH -> REPLAN #{replans}"
        if curr_rc == goal:
            reached = True; break

    final_dist = float(np.linalg.norm(data.body("ant").xpos[:2] - goal_xy))
    if renderer:
        renderer.close()
        if frames:
            imageio.mimsave(record_video_path, frames, fps=25)
            print(f"Saved split-screen video: {record_video_path} ({len(frames)} frames, {len(frames)/25:.1f}s)")
    return {"unknown_mode": unknown_mode, "success": reached, "replans": replans, "actions": actions_done, "init_dist_m": round(init_dist, 2), "final_dist_m": round(final_dist, 2), "sim_time_sec": round(sim_t, 2)}

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("task2_maze/ml/best_ant_policy.pt", map_location=device, weights_only=False)
    c = ckpt["config"]
    core = ResidualMLP(28, 8, c["h"], c["l"], c["drop"])
    policy = AntPolicyWrapper(core, ckpt["mean"], ckpt["std"], 1.0)
    policy.load_state_dict(ckpt["state_dict"]); policy.to(device).eval()

    os.makedirs("results", exist_ok=True); recs = []
    grid, start, goal = gen_maze(7, 7, seed=42, loop_ratio=0.20)
    r1 = run_ant_maze_episode(grid, start, goal, policy, device, unknown_mode=False, record_video_path="results/task2_maze_known_split.mp4", max_actions=14, max_wp_steps=75)
    print("Video 1 (Known Maze):", r1); recs.append({"case": "Video1_Known_7x7", **r1})

    r2 = run_ant_maze_episode(grid, start, goal, policy, device, unknown_mode=True, record_video_path="results/task2_maze_unknown_split.mp4", max_actions=14, max_wp_steps=75)
    print("Video 2 (Unknown Maze):", r2); recs.append({"case": "Video2_Unknown_7x7", **r2})

    for seed in [10, 20, 30]:
        g, st, gl = gen_maze(7, 7, seed=seed, loop_ratio=0.20)
        for um in [False, True]:
            res = run_ant_maze_episode(g, st, gl, policy, device, unknown_mode=um, max_actions=18, max_wp_steps=90)
            recs.append({"case": f"Bench_{'Unk' if um else 'Knw'}_s{seed}", **res})
            print(f"Bench {'Unknown' if um else 'Known':7s} seed={seed} -> {res}")

    pd.DataFrame(recs).to_csv("results/task2_executive_eval.csv", index=False)
    print("Saved Task 2 Executive evaluation -> results/task2_executive_eval.csv")

if __name__ == "__main__": main()
