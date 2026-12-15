import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

def render_maze_ai_panel(st, w=640, h=480):
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    fig.patch.set_facecolor("#11161d")
    ax_g = fig.add_axes([0.04, 0.12, 0.52, 0.72])
    ax_i = fig.add_axes([0.58, 0.06, 0.39, 0.84])
    ax_i.axis("off")

    gview = st["grid_view"]
    rows, cols = gview.shape
    ax_g.set_facecolor("#0b0f14")

    for r in range(rows):
        for c in range(cols):
            x, y = c, rows - 1 - r
            val = gview[r, c]
            if (r, c) == st["goal"]:
                col = "#059669"
            elif (r, c) == st["start"]:
                col = "#1d4ed8"
            elif val == 1:
                col = "#4b5563"
            elif val == -1:
                col = "#111827"
            else:
                col = "#26303d"
            ax_g.add_patch(FancyBboxPatch((x + 0.04, y + 0.04), 0.92, 0.92, boxstyle="round,pad=0.01,rounding_size=0.06", facecolor=col, edgecolor="#374151", lw=0.8))

    if st["path_cells"]:
        px = [c + 0.5 for (_, c) in st["path_cells"]]
        py = [rows - 1 - r + 0.5 for (r, _) in st["path_cells"]]
        ax_g.plot(px, py, color="#facc15", lw=2.4, linestyle="--", zorder=4)

    gr, gc = st["goal"]
    ax_g.text(gc + 0.5, rows - 1 - gr + 0.5, "G", color="white", fontsize=9, ha="center", va="center", fontweight="bold", zorder=5)
    rr, rc = st["robot_rc"]
    ax_g.add_patch(Circle((rc + 0.5, rows - 1 - rr + 0.5), 0.30, facecolor="#ef4444", edgecolor="white", lw=1.6, zorder=6))

    ax_g.set_xlim(0, cols); ax_g.set_ylim(0, rows); ax_g.set_xticks([]); ax_g.set_yticks([])
    ax_g.set_title("AI Symbolic Maze Map (A*)", color="#f9fafb", fontsize=10.5, fontweight="bold", pad=8)

    fig.text(0.50, 0.94, "HIGH-LEVEL AI LAYER (Custom A* + Manhattan)", color="#38bdf8", fontsize=12, fontweight="bold", ha="center")
    fig.text(0.30, 0.04, f"AI Tick #{st['ai_tick']}  |  Replans: {st['replans']}  |  Dark = Unknown", color="#9ca3af", fontsize=8.3, ha="center")

    scol = "#34d399" if st["monitor_ok"] else "#f87171"
    ax_i.text(0.0, 0.95, st["mode"], color="#e5e7eb", fontsize=9.8, fontweight="bold")
    ax_i.text(0.0, 0.87, f"Grid: {rows}x{cols}  |  Step: {st['step_idx']}", color="#d1d5db", fontsize=9.0)
    ax_i.text(0.0, 0.79, f"Remaining A* Cost: {st['plan_len']}", color="#d1d5db", fontsize=9.0)
    ax_i.text(0.0, 0.71, f"Monitor: {st['monitor_msg']}", color=scol, fontsize=8.8, fontweight="bold")
    ax_i.text(0.0, 0.60, "Active Waypoint Command:", color="#93c5fd", fontsize=9, fontweight="bold")
    ax_i.text(0.0, 0.53, st["current_action"], color="#fef08a", fontsize=8.2, family="monospace")
    ax_i.text(0.0, 0.41, "Robot Cell -> Goal Cell:", color="#93c5fd", fontsize=8.8, fontweight="bold")
    ax_i.text(0.0, 0.34, f"{st['robot_rc']} -> {st['goal']}", color="#e5e7eb", fontsize=8.5, family="monospace")
    ax_i.text(0.0, 0.14, "Legend:\n Red Dot = Ant\n Yellow = Active A* Plan\n Grey = Wall | Dark = Unknown", color="#9ca3af", fontsize=7.8)

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf

def render_maze_ml_panel(renderer, data, camera, tel, w=640, h=480):
    renderer.update_scene(data, camera=camera)
    img = renderer.render().copy()
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img); ax.axis("off")
    ax.add_patch(FancyBboxPatch((12, 10), w - 24, 34, boxstyle="round,pad=2,rounding_size=6", facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.82, lw=1.2))
    ax.text(w / 2, 27, "LOW-LEVEL ML LAYER (MuJoCo Ant 8-DOF + ResMLP_512)", color="#38bdf8", fontsize=11, fontweight="bold", ha="center", va="center")
    ax.add_patch(FancyBboxPatch((12, h - 56), w - 24, 44, boxstyle="round,pad=2,rounding_size=6", facecolor="#0f172a", edgecolor="#475569", alpha=0.85, lw=1.0))
    ax.text(24, h - 39, f"Sim Time: {tel['sim_time']:.2f} s  |  Torso Upright (z): {tel['upright']:.2f}  |  Dist to WP: {tel['dist_wp']:.2f} m", color="#f8fafc", fontsize=8.8, fontweight="bold", va="center")
    ax.text(24, h - 21, f"Ant XY: ({tel['rx']:+.2f}, {tel['ry']:+.2f}) m  |  Dist to Maze Goal: {tel['dist_goal']:.2f} m", color="#cbd5e1", fontsize=8.4, family="monospace", va="center")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf
