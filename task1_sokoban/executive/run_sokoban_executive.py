import os
os.environ["MUJOCO_GL"] = "egl"

import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import mujoco
import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon

import unified_planning as up
from unified_planning.io import PDDLReader
from unified_planning.shortcuts import OneshotPlanner
from unified_planning.engines.results import POSITIVE_OUTCOMES

sys.path.append(os.path.abspath("task1_sokoban/ai"))
sys.path.append(os.path.abspath("task1_sokoban/ml"))

from generator import generate_sokoban_instance, export_pddl
from train_push import ResidualMLP, NormalizedPolicyWrapper, compute_push_features

up.shortcuts.get_environment().credits_stream = None

CELL_SIZE = 0.60
WHEEL_BASE = 0.34
WHEEL_RADIUS = 0.10
CONTROL_DT = 0.04  # 25 Hz

DIR_TO_YAW = {
    "e": 0.0,
    "n": np.pi / 2.0,
    "w": np.pi,
    "s": -np.pi / 2.0,
}

def wrap_angle(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi

def yaw_from_xmat(xmat):
    rot = xmat.reshape(3, 3)
    return float(np.arctan2(rot[1, 0], rot[0, 0]))

def cell_to_world(r, c):
    return np.array([c * CELL_SIZE, -r * CELL_SIZE], dtype=np.float64)

def world_to_cell(xy, rows, cols):
    c = int(np.clip(round(xy[0] / CELL_SIZE), 0, cols - 1))
    r = int(np.clip(round(-xy[1] / CELL_SIZE), 0, rows - 1))
    return (r, c)

def yaw_to_dir(yaw):
    best_d = "e"
    best_err = 999.0
    for d, target_y in DIR_TO_YAW.items():
        err = abs(wrap_angle(yaw - target_y))
        if err < best_err:
            best_err = err
            best_d = d
    return best_d

def build_sokoban_mujoco(instance, box_physics):
    rows, cols = instance["rows"], instance["cols"]
    walls = set(tuple(w) for w in instance["walls"])
    r_start = tuple(instance["robot_start"])
    r_yaw_deg = np.degrees(DIR_TO_YAW[instance["robot_dir"]])
    r_xy = cell_to_world(*r_start)

    world_items = []
    # Outer boundary walls
    for r in range(-1, rows + 1):
        for c in [-1, cols]:
            wxy = cell_to_world(r, c)
            world_items.append(
                f'<body name="outer_{r}_{c}" pos="{wxy[0]:.3f} {wxy[1]:.3f} 0.20">'
                f'<geom type="box" size="{CELL_SIZE/2:.3f} {CELL_SIZE/2:.3f} 0.20" rgba="0.35 0.38 0.42 1"/></body>'
            )
    for c in range(0, cols):
        for r in [-1, rows]:
            wxy = cell_to_world(r, c)
            world_items.append(
                f'<body name="outer_{r}_{c}" pos="{wxy[0]:.3f} {wxy[1]:.3f} 0.20">'
                f'<geom type="box" size="{CELL_SIZE/2:.3f} {CELL_SIZE/2:.3f} 0.20" rgba="0.35 0.38 0.42 1"/></body>'
            )

    # Internal walls
    for (wr, wc) in sorted(walls):
        wxy = cell_to_world(wr, wc)
        world_items.append(
            f'<body name="wall_{wr}_{wc}" pos="{wxy[0]:.3f} {wxy[1]:.3f} 0.20">'
            f'<geom type="box" size="{CELL_SIZE/2:.3f} {CELL_SIZE/2:.3f} 0.20" rgba="0.45 0.48 0.52 1"/></body>'
        )

    # Target cells (green pads on floor)
    for idx, (tr, tc) in enumerate(instance["targets"]):
        txy = cell_to_world(tr, tc)
        rgba = "0.15 0.75 0.85 0.55" if instance["scenario"] == 2 else "0.20 0.80 0.30 0.55"
        world_items.append(
            f'<geom name="target_{idx}" type="box" pos="{txy[0]:.3f} {txy[1]:.3f} 0.002" '
            f'size="{CELL_SIZE*0.42:.3f} {CELL_SIZE*0.42:.3f} 0.002" contype="0" conaffinity="0" rgba="{rgba}"/>'
        )

    # Boxes
    exclusions = []
    for bid, pos in sorted(instance["boxes"].items()):
        bxy = cell_to_world(pos[0], pos[1])
        mass, fric = box_physics[bid]
        # Color slightly darker for heavier boxes
        shade = np.clip(0.82 - 0.15 * (mass / 2.5), 0.35, 0.85)
        world_items.append(
            f'<body name="{bid}" pos="{bxy[0]:.3f} {bxy[1]:.3f} 0.15">'
            f'<freejoint name="{bid}_freejoint"/>'
            f'<geom name="{bid}_geom" type="box" size="0.15 0.15 0.15" mass="{mass:.3f}" priority="1" '
            f'friction="{fric:.4f} 0.001 0.001" rgba="{shade:.2f} 0.48 0.22 1"/>'
            f'</body>'
        )
        exclusions.append(f'<exclude body1="left_wheel" body2="{bid}"/>')
        exclusions.append(f'<exclude body1="right_wheel" body2="{bid}"/>')

    center_xy = cell_to_world((rows - 1) / 2.0, (cols - 1) / 2.0)

    xml = f"""
<mujoco model="sokoban_exec">
    <compiler autolimits="true"/>
    <option integrator="implicitfast" timestep="0.01"/>
    <asset>
        <texture name="grid" type="2d" builtin="checker" rgb1="0.88 0.90 0.93" rgb2="0.80 0.83 0.87"
                 width="300" height="300" mark="edge" markrgb="0.65 0.68 0.72"/>
        <material name="grid_mat" texture="grid" texrepeat="1 1" texuniform="true"/>
    </asset>
    <worldbody>
        <light diffuse=".75 .75 .75" pos="{center_xy[0]:.2f} {center_xy[1]:.2f} 4.5" dir="0 0 -1"/>
        <geom name="floor" type="plane" size="15 15 0.1" material="grid_mat" condim="3" friction="1.0 0.001 0.001"/>

        <body name="diffdrive" pos="{r_xy[0]:.3f} {r_xy[1]:.3f} 0.10" euler="0 0 {r_yaw_deg:.2f}">
            <joint type="free" name="root"/>
            <geom type="box" pos="-0.1 0 0" size="0.2 {WHEEL_BASE/2-0.03:.3f} 0.05" rgba="0.10 0.70 0.25 1" density="1000"/>
            <geom type="box" pos="0.06 0 0.055" size="0.04 0.06 0.01" rgba="0.95 0.85 0.10 1" mass="0.001"/>
            <body name="left_wheel" pos="0 {WHEEL_BASE/2:.3f} 0">
                <joint type="hinge" axis="0 1 0" name="left_wheel_joint"/>
                <geom type="cylinder" size="{WHEEL_RADIUS} 0.02" rgba="0.12 0.12 0.12 1" density="500" zaxis="0 1 0"/>
            </body>
            <body name="right_wheel" pos="0 {-WHEEL_BASE/2:.3f} 0">
                <joint type="hinge" axis="0 1 0" name="right_wheel_joint"/>
                <geom type="cylinder" size="{WHEEL_RADIUS} 0.02" rgba="0.12 0.12 0.12 1" density="500" zaxis="0 1 0"/>
            </body>
            <body name="caster" pos="-0.15 0 -0.05">
                <joint type="ball" name="caster_joint"/>
                <geom type="sphere" size="0.05" rgba="0.45 0.45 0.45 1" density="200"/>
            </body>
        </body>
        {''.join(world_items)}
    </worldbody>
    <contact>
        {''.join(exclusions)}
    </contact>
    <actuator>
        <velocity joint="left_wheel_joint" ctrlrange="-5 5" kv="1.0" name="left_velocity_actuator"/>
        <velocity joint="right_wheel_joint" ctrlrange="-5 5" kv="1.0" name="right_velocity_actuator"/>
    </actuator>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, center_xy

def diffdrive_wheels(v_lin, v_ang):
    w_l = (v_lin - v_ang * WHEEL_BASE / 2.0) / WHEEL_RADIUS
    w_r = (v_lin + v_ang * WHEEL_BASE / 2.0) / WHEEL_RADIUS
    return float(np.clip(w_l, -5.0, 5.0)), float(np.clip(w_r, -5.0, 5.0))

def render_ai_panel(state_dict, width_px=640, height_px=480):
    dpi = 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor("#11161d")

    # Left grid subplot + right telemetry text subplot
    ax_grid = fig.add_axes([0.04, 0.12, 0.50, 0.72])
    ax_info = fig.add_axes([0.56, 0.06, 0.41, 0.84])
    ax_info.axis("off")

    rows, cols = state_dict["rows"], state_dict["cols"]
    walls = set(tuple(w) for w in state_dict["walls"])
    targets = [tuple(t) for t in state_dict["targets"]]
    boxes = state_dict["boxes"]
    robot_rc = tuple(state_dict["robot_rc"])
    robot_dir = state_dict["robot_dir"]

    ax_grid.set_facecolor("#1b222c")
    for r in range(rows):
        for c in range(cols):
            x, y = c, rows - 1 - r
            if (r, c) in walls:
                color = "#4b5563"
            elif (r, c) in targets:
                color = "#065f46" if state_dict["scenario"] != 2 else "#155e75"
            else:
                color = "#26303d"
            rect = FancyBboxPatch(
                (x + 0.04, y + 0.04), 0.92, 0.92,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=color, edgecolor="#374151", linewidth=1.2
            )
            ax_grid.add_patch(rect)
            if (r, c) in targets:
                lbl = "SINK" if state_dict["scenario"] == 2 else "GOAL"
                ax_grid.text(x + 0.5, y + 0.16, lbl, color="#a7f3d0", fontsize=7, ha="center", fontweight="bold")

    # Draw boxes
    for bid, pos in boxes.items():
        if pos is None:
            continue
        br, bc = pos
        bx, by = bc, rows - 1 - br
        box_patch = FancyBboxPatch(
            (bx + 0.16, by + 0.16), 0.68, 0.68,
            boxstyle="round,pad=0.01,rounding_size=0.08",
            facecolor="#d97706", edgecolor="#fef3c7", linewidth=1.5
        )
        ax_grid.add_patch(box_patch)
        ax_grid.text(bx + 0.5, by + 0.5, bid.upper(), color="white", fontsize=8.5, ha="center", va="center", fontweight="bold")

    # Draw robot
    rr, rc = robot_rc
    rx, ry = rc + 0.5, rows - 1 - rr + 0.5
    rob_circle = Circle((rx, ry), 0.30, facecolor="#10b981", edgecolor="white", linewidth=1.8, zorder=5)
    ax_grid.add_patch(rob_circle)
    arrow_delta = {"e": (0.28, 0), "w": (-0.28, 0), "n": (0, 0.28), "s": (0, -0.28)}[robot_dir]
    ax_grid.annotate(
        "", xy=(rx + arrow_delta[0], ry + arrow_delta[1]), xytext=(rx, ry),
        arrowprops=dict(arrowstyle="->", color="white", lw=2.2), zorder=6
    )

    ax_grid.set_xlim(0, cols)
    ax_grid.set_ylim(0, rows)
    ax_grid.set_xticks([])
    ax_grid.set_yticks([])
    ax_grid.set_title("AI Symbolic Grid State (PDDL)", color="#f9fafb", fontsize=11, fontweight="bold", pad=8)

    # Top header
    fig.text(0.50, 0.94, "HIGH-LEVEL AI LAYER (PDDL + Fast Downward)", color="#38bdf8",
             fontsize=12.5, fontweight="bold", ha="center")
    fig.text(0.29, 0.04, f"Asynchronous AI Decision Tick #{state_dict['ai_tick']}  |  Replans: {state_dict['replans']}",
             color="#9ca3af", fontsize=8.5, ha="center")

    # Info panel text
    status_color = "#34d399" if state_dict["monitor_ok"] else "#f87171"
    ax_info.text(0.0, 0.96, f"Scenario {state_dict['scenario']} ({rows}x{cols} Grid)", color="#e5e7eb", fontsize=10, fontweight="bold")
    ax_info.text(0.0, 0.89, f"Plan Progress: Step {state_dict['step_idx']}/{state_dict['plan_len']}", color="#d1d5db", fontsize=9.2)
    ax_info.text(0.0, 0.82, f"Monitor: {state_dict['monitor_msg']}", color=status_color, fontsize=9.2, fontweight="bold")

    ax_info.text(0.0, 0.72, "Current Symbolic Action:", color="#93c5fd", fontsize=9, fontweight="bold")
    ax_info.text(0.0, 0.65, state_dict["current_action"], color="#fef08a", fontsize=8.3, family="monospace")

    ax_info.text(0.0, 0.54, "Upcoming Plan Queue:", color="#93c5fd", fontsize=9, fontweight="bold")
    queue = state_dict["upcoming_actions"][:6]
    for idx, q_act in enumerate(queue):
        prefix = "> " if idx == 0 else "  "
        col = "#ffffff" if idx == 0 else "#9ca3af"
        ax_info.text(0.0, 0.47 - idx * 0.065, f"{prefix}{q_act}", color=col, fontsize=7.8, family="monospace")

    ax_info.text(0.0, 0.04, f"Est. Params: m={state_dict['est_mass']:.2f}kg, mu={state_dict['est_fric']:.2f}",
                 color="#a5b4fc", fontsize=8.3)

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf

def render_ml_panel(renderer, data, camera, telemetry, width_px=640, height_px=480):
    renderer.update_scene(data, camera=camera)
    img = renderer.render().copy()

    dpi = 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis("off")

    # Top banner
    ax.add_patch(FancyBboxPatch((12, 10), width_px - 24, 34, boxstyle="round,pad=2,rounding_size=6",
                                facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.82, linewidth=1.2))
    ax.text(width_px / 2, 27, "LOW-LEVEL ML LAYER (MuJoCo 25Hz + ResMLP Policy)",
            color="#38bdf8", fontsize=11.5, fontweight="bold", ha="center", va="center")

    # Bottom telemetry bar
    ax.add_patch(FancyBboxPatch((12, height_px - 56), width_px - 24, 44, boxstyle="round,pad=2,rounding_size=6",
                                facecolor="#0f172a", edgecolor="#475569", alpha=0.85, linewidth=1.0))
    ax.text(24, height_px - 39, f"Controller: {telemetry['controller']}  |  Sim Time: {telemetry['sim_time']:.2f} s",
            color="#f8fafc", fontsize=9, fontweight="bold", va="center")
    ax.text(24, height_px - 21,
            f"Wheels (wL, wR): ({telemetry['wl']:+.2f}, {telemetry['wr']:+.2f}) rad/s  |  "
            f"Robot: ({telemetry['rx']:.2f}, {telemetry['ry']:.2f})  |  {telemetry['extra']}",
            color="#cbd5e1", fontsize=8.3, family="monospace", va="center")

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf

def solve_plan_model_b(instance, reader, tmp_prefix):
    prob_path = f"{tmp_prefix}.pddl"
    export_pddl(instance, prob_path, model_type="b")
    problem = reader.parse_problem("task1_sokoban/ai/domain_b.pddl", prob_path)
    with OneshotPlanner(name="fast-downward-opt") as planner:
        res = planner.solve(problem, timeout=10.0)
    if res.status not in POSITIVE_OUTCOMES or res.plan is None:
        return None
    return [a for a in res.plan.actions if a.action.name != "mark-goal"]

def run_integrated_episode(instance, true_box_physics, push_policy, device,
                           initial_param_prior=None, record_video_path=None, max_replans=5):
    rows, cols = instance["rows"], instance["cols"]
    model, data, center_xy = build_sokoban_mujoco(instance, true_box_physics)
    substeps = int(round(CONTROL_DT / model.opt.timestep))

    renderer = None
    camera = None
    frames = []
    if record_video_path is not None:
        renderer = mujoco.Renderer(model, height=480, width=640)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [center_xy[0], center_xy[1], 0.0]
        camera.distance = max(rows, cols) * 0.72
        camera.azimuth = 90.0
        camera.elevation = -55.0

    # Estimated box parameters (robot does not know true mass/friction a priori)
    est_physics = {}
    for bid in instance["boxes"]:
        if initial_param_prior is not None:
            est_physics[bid] = list(initial_param_prior)
        else:
            est_physics[bid] = list(true_box_physics[bid])

    # Current symbolic state copy
    sym_state = {
        "rows": rows,
        "cols": cols,
        "scenario": instance["scenario"],
        "num_boxes": instance["num_boxes"],
        "seed": instance["seed"],
        "walls": [list(w) for w in instance["walls"]],
        "robot_start": list(instance["robot_start"]),
        "robot_dir": instance["robot_dir"],
        "boxes": {k: list(v) for k, v in instance["boxes"].items()},
        "targets": [list(t) for t in instance["targets"]],
    }
    removed_boxes = set()

    reader = PDDLReader()
    tmp_prefix = f"task1_sokoban/executive/tmp_s{instance['scenario']}_seed{instance['seed']}"
    plan = solve_plan_model_b(sym_state, reader, tmp_prefix)
    if plan is None:
        return {"success": False, "replans": 0, "actions_executed": 0}

    ai_tick = 1
    replans = 0
    actions_executed = 0
    sim_time = 0.0
    monitor_ok = True
    monitor_msg = "INITIAL PLAN COMPUTED"

    def record_frame(ai_panel_cached, ctrl_name, wl, wr, extra_txt):
        if renderer is None:
            return
        r_xy = data.body("diffdrive").xpos[:2]
        ml_img = render_ml_panel(renderer, data, camera, {
            "controller": ctrl_name,
            "sim_time": sim_time,
            "wl": wl,
            "wr": wr,
            "rx": r_xy[0],
            "ry": r_xy[1],
            "extra": extra_txt,
        })
        combined = np.concatenate([ai_panel_cached, ml_img], axis=1)
        frames.append(combined)

    while plan is not None and len(plan) > 0:
        act = plan[0]
        act_name = act.action.name
        params = [str(p) for p in act.actual_parameters]
        act_str = f"{act_name}({', '.join(params)})"
        upcoming_strs = [f"{a.action.name}({','.join(str(p) for p in a.actual_parameters)})" for a in plan]

        # Render asynchronous AI update frame
        sample_bid = params[3] if "push" in act_name else sorted(sym_state["boxes"].keys())[0]
        ai_panel = render_ai_panel({
            "rows": rows,
            "cols": cols,
            "scenario": sym_state["scenario"],
            "walls": sym_state["walls"],
            "targets": sym_state["targets"],
            "boxes": {k: v for k, v in sym_state["boxes"].items() if k not in removed_boxes},
            "robot_rc": sym_state["robot_start"],
            "robot_dir": sym_state["robot_dir"],
            "ai_tick": ai_tick,
            "replans": replans,
            "step_idx": actions_executed + 1,
            "plan_len": actions_executed + len(plan),
            "monitor_ok": monitor_ok,
            "monitor_msg": monitor_msg,
            "current_action": act_str,
            "upcoming_actions": upcoming_strs,
            "est_mass": est_physics[sample_bid][0],
            "est_fric": est_physics[sample_bid][1],
        })
        ai_tick += 1
        # Hold AI decision frame for 6 frames (0.24s) so asynchronous tick is clearly visible
        for _ in range(6):
            record_frame(ai_panel, "AI Decision Sync", 0.0, 0.0, f"Action: {act_name}")

        # --- Execute low-level control in MuJoCo ---
        if act_name in ("turn-left", "turn-right"):
            target_dir = params[1]
            target_yaw = DIR_TO_YAW[target_dir]
            expected_robot_rc = tuple(sym_state["robot_start"])
            expected_dir = target_dir
            expected_box_update = None

            for _ in range(65):
                r_yaw = yaw_from_xmat(data.body("diffdrive").xmat)
                err = wrap_angle(target_yaw - r_yaw)
                if abs(err) < 0.025:
                    break
                v_ang = float(np.clip(2.8 * err, -1.6, 1.6))
                wl, wr = diffdrive_wheels(0.0, v_ang)
                data.ctrl[0], data.ctrl[1] = wl, wr
                mujoco.mj_step(model, data, substeps)
                sim_time += CONTROL_DT
                record_frame(ai_panel, "DiffDrive Turn Controller", wl, wr, f"Yaw err: {np.degrees(err):+.1f} deg")

            data.ctrl[0], data.ctrl[1] = 0.0, 0.0
            mujoco.mj_step(model, data, 3)
            sim_time += 3 * model.opt.timestep

        elif act_name == "move-forward":
            to_cell_str = params[1]  # c_r_c
            _, tr_s, tc_s = to_cell_str.split("_")
            tr, tc = int(tr_s), int(tc_s)
            goal_xy = cell_to_world(tr, tc)
            expected_robot_rc = (tr, tc)
            expected_dir = params[2]
            expected_box_update = None

            for _ in range(75):
                r_xy = data.body("diffdrive").xpos[:2]
                r_yaw = yaw_from_xmat(data.body("diffdrive").xmat)
                diff = goal_xy - r_xy
                dist = float(np.linalg.norm(diff))
                if dist < 0.025:
                    break
                desired_yaw = float(np.arctan2(diff[1], diff[0]))
                ang_err = wrap_angle(desired_yaw - r_yaw)
                v_lin = float(np.clip(1.6 * dist, 0.08, 0.45)) * max(0.0, np.cos(ang_err))
                v_ang = float(np.clip(3.2 * ang_err, -1.8, 1.8))
                wl, wr = diffdrive_wheels(v_lin, v_ang)
                data.ctrl[0], data.ctrl[1] = wl, wr
                mujoco.mj_step(model, data, substeps)
                sim_time += CONTROL_DT
                record_frame(ai_panel, "DiffDrive Drive Controller", wl, wr, f"Cell dist: {dist:.3f} m")

            data.ctrl[0], data.ctrl[1] = 0.0, 0.0
            mujoco.mj_step(model, data, 3)
            sim_time += 3 * model.opt.timestep

        elif act_name in ("push-forward", "push-forward-to-sink"):
            bcell_str = params[1]
            tocell_str = params[2]
            bid = params[3]
            d_str = params[4]
            _, br_s, bc_s = bcell_str.split("_")
            _, tr_s, tc_s = tocell_str.split("_")
            br, bc = int(br_s), int(bc_s)
            tr, tc = int(tr_s), int(tc_s)

            target_box_xy = cell_to_world(tr, tc)
            expected_robot_rc = (br, bc)
            expected_dir = d_str
            expected_box_update = (bid, (tr, tc), act_name == "push-forward-to-sink")

            est_m, est_f = est_physics[bid]
            push_policy.eval()

            for _ in range(115):
                r_xy = data.body("diffdrive").xpos[:2]
                r_yaw = yaw_from_xmat(data.body("diffdrive").xmat)
                b_xy = data.body(bid).xpos[:2]
                dist_to_cell = float(np.linalg.norm(b_xy - target_box_xy))
                if dist_to_cell < 0.065:
                    break

                obs = compute_push_features(r_xy, r_yaw, b_xy, target_box_xy, est_m, est_f)
                with torch.no_grad():
                    act_w = push_policy(torch.tensor(obs, device=device).unsqueeze(0)).squeeze(0).cpu().numpy()
                wl, wr = float(act_w[0]), float(act_w[1])
                data.ctrl[0], data.ctrl[1] = wl, wr
                mujoco.mj_step(model, data, substeps)
                sim_time += CONTROL_DT
                record_frame(ai_panel, f"ResMLP Push Policy ({bid})", wl, wr, f"Box->Target: {dist_to_cell:.3f} m")

            data.ctrl[0], data.ctrl[1] = 0.0, 0.0
            mujoco.mj_step(model, data, 5)
            sim_time += 5 * model.opt.timestep

        actions_executed += 1

        # --- Symbolic State Reconstruction & Execution Monitoring ---
        obs_robot_xy = data.body("diffdrive").xpos[:2]
        obs_robot_yaw = yaw_from_xmat(data.body("diffdrive").xmat)
        obs_robot_rc = world_to_cell(obs_robot_xy, rows, cols)
        obs_robot_dir = yaw_to_dir(obs_robot_yaw)

        obs_boxes = {}
        for k in sym_state["boxes"]:
            if k in removed_boxes:
                obs_boxes[k] = None
            else:
                bxy = data.body(k).xpos[:2]
                obs_boxes[k] = list(world_to_cell(bxy, rows, cols))

        # Check if observed symbolic state matches expected post-action state
        state_matches = (obs_robot_rc == expected_robot_rc) and (obs_robot_dir == expected_dir)
        if expected_box_update is not None:
            ubid, exp_b_rc, is_sink_push = expected_box_update
            if tuple(obs_boxes[ubid]) != exp_b_rc:
                state_matches = False
            elif is_sink_push:
                # Box reached sink cell: remove it physically & symbolically
                removed_boxes.add(ubid)
                obs_boxes[ubid] = None
                j_adr = model.joint(f"{ubid}_freejoint").qposadr[0]
                data.qpos[j_adr:j_adr + 3] = [30.0 + len(removed_boxes), 30.0, 0.15]
                mujoco.mj_forward(model, data)

        # Update symbolic state from simulator observations
        sym_state["robot_start"] = list(obs_robot_rc)
        sym_state["robot_dir"] = obs_robot_dir
        for k, v in obs_boxes.items():
            if v is not None:
                sym_state["boxes"][k] = v

        # Check goal completion
        targets_set = set(tuple(t) for t in sym_state["targets"])
        if sym_state["scenario"] == 2:
            goal_done = (len(removed_boxes) == len(sym_state["boxes"]))
        else:
            goal_done = all(tuple(pos) in targets_set for pos in sym_state["boxes"].values())

        if goal_done:
            monitor_ok = True
            monitor_msg = "GOAL ACHIEVED!"
            final_ai = render_ai_panel({
                "rows": rows, "cols": cols, "scenario": sym_state["scenario"],
                "walls": sym_state["walls"], "targets": sym_state["targets"],
                "boxes": {k: v for k, v in sym_state["boxes"].items() if k not in removed_boxes},
                "robot_rc": sym_state["robot_start"], "robot_dir": sym_state["robot_dir"],
                "ai_tick": ai_tick, "replans": replans,
                "step_idx": actions_executed, "plan_len": actions_executed,
                "monitor_ok": True, "monitor_msg": monitor_msg,
                "current_action": "NONE (Task Completed)", "upcoming_actions": [],
                "est_mass": est_physics[sample_bid][0], "est_fric": est_physics[sample_bid][1],
            })
            for _ in range(25):
                record_frame(final_ai, "Idle (Goal Reached)", 0.0, 0.0, "All boxes on target!")
            break

        if state_matches:
            monitor_ok = True
            monitor_msg = "STATE VERIFIED (OK)"
            plan.pop(0)
        else:
            # Push or move deviated -> adapt parameter estimate if push stalled & replan!
            replans += 1
            monitor_ok = False
            monitor_msg = f"MISMATCH -> REPLAN #{replans}"
            if expected_box_update is not None:
                ubid = expected_box_update[0]
                # Increase estimated mass/friction towards upper policy envelope
                est_physics[ubid][0] = min(2.0, est_physics[ubid][0] + 0.7)
                est_physics[ubid][1] = min(0.3, est_physics[ubid][1] + 0.1)

            if replans > max_replans:
                break

            # Rebuild PDDL problem from observed state (excluding removed boxes in Scenario 2)
            replan_inst = dict(sym_state)
            replan_inst["boxes"] = {k: v for k, v in sym_state["boxes"].items() if k not in removed_boxes}
            plan = solve_plan_model_b(replan_inst, reader, tmp_prefix)
            if plan is None:
                monitor_msg = "NO PLAN EXISTS -> STOP"
                break

    if renderer is not None:
        renderer.close()
        if frames:
            imageio.mimsave(record_video_path, frames, fps=25)
            print(f"Saved split-screen video: {record_video_path} ({len(frames)} frames, {len(frames)/25.0:.1f}s)")

    return {
        "success": bool(goal_done),
        "replans": replans,
        "actions_executed": actions_executed,
        "sim_time_sec": round(sim_time, 2),
    }

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("task1_sokoban/ml/best_push_policy.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    core = ResidualMLP(6, 2, hidden_dim=cfg["hidden"], num_blocks=cfg["layers"], dropout=cfg["drop"])
    policy = NormalizedPolicyWrapper(core, ckpt["mean"], ckpt["std"], action_clip=5.0)
    policy.load_state_dict(ckpt["state_dict"])
    policy.to(device)
    policy.eval()

    os.makedirs("results", exist_ok=True)
    eval_records = []

    # 1. Generate Split-Screen Video 1: Standard Scenario 3 (2 boxes, 2 targets, unknown masses/frictions)
    inst_s3 = generate_sokoban_instance(rows=5, cols=5, scenario=3, num_boxes=2, seed=103, wall_ratio=0.12)
    phys_s3 = {"b1": (0.85, 0.14), "b2": (1.75, 0.26)}
    res_v1 = run_integrated_episode(
        inst_s3, phys_s3, policy, device,
        initial_param_prior=(1.25, 0.20),
        record_video_path="results/task1_sokoban_split_ai_ml.mp4"
    )
    print("Video 1 (Scenario 3 Integrated AI+ML):", res_v1)
    eval_records.append({"case": "Video1_Scenario3_5x5", "scenario": 3, **res_v1})

    # 2. Generate Split-Screen Video 2: Heavy Box Online Replanning & Parameter Adaptation Demo
    inst_replan = generate_sokoban_instance(rows=5, cols=5, scenario=1, num_boxes=1, seed=101, wall_ratio=0.12)
    # Physical box is heavy & high friction, while initial prior assumes a very light/slippery box -> forces push failure + replan!
    phys_replan = {"b1": (2.25, 0.32)}
    res_v2 = run_integrated_episode(
        inst_replan, phys_replan, policy, device,
        initial_param_prior=(0.55, 0.10),
        record_video_path="results/task1_sokoban_replan_demo.mp4"
    )
    print("Video 2 (Heavy Box Replanning Demo):", res_v2)
    eval_records.append({"case": "Video2_ReplanDemo_5x5", "scenario": 1, **res_v2})

    # 3. Quantitative Executive Benchmark across 12 instances (Scenarios 1, 2, 3)
    rng = np.random.default_rng(2026)
    for sc in [1, 2, 3]:
        for seed in [10, 20, 30, 40]:
            n_b = 1 if sc == 1 else 2
            inst = generate_sokoban_instance(rows=5, cols=5, scenario=sc, num_boxes=n_b, seed=seed, wall_ratio=0.10)
            phys = {bid: (float(rng.uniform(0.6, 1.9)), float(rng.uniform(0.12, 0.28))) for bid in inst["boxes"]}
            res = run_integrated_episode(inst, phys, policy, device, initial_param_prior=(1.25, 0.20))
            eval_records.append({"case": f"Bench_S{sc}_seed{seed}", "scenario": sc, **res})
            print(f"Bench S{sc} seed={seed} -> {res}")

    df_exec = pd.DataFrame(eval_records)
    df_exec.to_csv("results/task1_executive_eval.csv", index=False)
    print("\nSaved Executive evaluation to results/task1_executive_eval.csv")
    print(f"Overall Integrated AI+ML Success Rate: {df_exec['success'].mean()*100:.1f}%")

if __name__ == "__main__":
    main()
