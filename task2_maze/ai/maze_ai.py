import os, time, heapq
from collections import deque
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIRS_4 = {"n": (-1, 0), "s": (1, 0), "e": (0, 1), "w": (0, -1)}

def gen_maze(rows, cols, seed=42, loop_ratio=0.15):
    rng = np.random.default_rng(seed)
    r_odd = rows if rows % 2 == 1 else rows - 1
    c_odd = cols if cols % 2 == 1 else cols - 1
    grid = np.ones((rows, cols), dtype=np.int32)
    start = (1, 1)
    grid[start] = 0
    stack = [start]

    while stack:
        r, c = stack[-1]
        nbrs = [(r + 2 * dr, c + 2 * dc, r + dr, c + dc) for dr, dc in DIRS_4.values()
                if 1 <= r + 2 * dr < r_odd and 1 <= c + 2 * dc < c_odd and grid[r + 2 * dr, c + 2 * dc] == 1]
        if nbrs:
            nr, nc, wr, wc = nbrs[int(rng.integers(0, len(nbrs)))]
            grid[wr, wc] = 0; grid[nr, nc] = 0; stack.append((nr, nc))
        else:
            stack.pop()

    for r in range(1, rows - 1):
        if grid[r, cols - 2] == 0 and rng.random() < 0.5:
            grid[r, cols - 1] = 0
    for c in range(1, cols - 1):
        if grid[rows - 2, c] == 0 and rng.random() < 0.5:
            grid[rows - 1, c] = 0

    wall_cands = [(r, c) for r in range(1, rows - 1) for c in range(1, cols - 1)
                  if grid[r, c] == 1 and ((grid[r - 1, c] == 0 and grid[r + 1, c] == 0) or (grid[r, c - 1] == 0 and grid[r, c + 1] == 0))]
    if wall_cands and loop_ratio > 0:
        chosen = rng.choice(len(wall_cands), size=min(max(1, int(len(wall_cands) * loop_ratio)), len(wall_cands)), replace=False)
        for i in chosen:
            lr, lc = wall_cands[int(i)]
            grid[lr, lc] = 0

    free_cells = [(r, c) for r in range(rows) for c in range(cols) if grid[r, c] == 0]
    free_cells.sort(key=lambda cell: abs(cell[0] - start[0]) + abs(cell[1] - start[1]), reverse=True)
    goal = free_cells[int(rng.integers(0, max(1, len(free_cells) // 6)))]
    grid[start] = 0; grid[goal] = 0
    return grid, start, goal

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def run_search(grid, start, goal, algo="astar"):
    rows, cols = grid.shape
    t0 = time.perf_counter()
    pq, counter, came_from, best_g, closed, expanded = [], 0, {}, {start: 0}, set(), 0

    def prio(g_c, node):
        h_c = manhattan(node, goal)
        return (g_c + h_c) if algo == "astar" else (g_c if algo == "ucs" else h_c)

    heapq.heappush(pq, (prio(0, start), counter, 0, start))
    while pq:
        _, _, g_curr, curr = heapq.heappop(pq)
        if curr in closed:
            continue
        closed.add(curr); expanded += 1
        if curr == goal:
            path, node = [], curr
            while node != start:
                prev = came_from[node]
                dr, dc = node[0] - prev[0], node[1] - prev[1]
                act_name = next(k for k, v in DIRS_4.items() if v == (dr, dc))
                path.append((act_name, prev, node)); node = prev
            path.reverse()
            return {"found": True, "path": path, "cost": len(path), "expanded": expanded, "runtime_sec": time.perf_counter() - t0}
        for dr, dc in DIRS_4.values():
            nr, nc = curr[0] + dr, curr[1] + dc; nxt = (nr, nc)
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0 and nxt not in closed:
                ng = g_curr + 1
                if nxt not in best_g or ng < best_g[nxt]:
                    best_g[nxt] = ng; came_from[nxt] = curr; counter += 1
                    heapq.heappush(pq, (prio(ng, nxt), counter, ng, nxt))
    return {"found": False, "path": [], "cost": np.nan, "expanded": expanded, "runtime_sec": time.perf_counter() - t0}

def simulate_unknown_maze(true_grid, start, goal, slip_prob=0.05, max_steps=600, seed=2026):
    rng = np.random.default_rng(seed)
    rows, cols = true_grid.shape
    known = np.full((rows, cols), -1, dtype=np.int32)
    known[start] = 0; known[goal] = 0

    def sense(pos):
        for dr, dc in DIRS_4.values():
            nr, nc = pos[0] + dr, pos[1] + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                known[nr, nc] = true_grid[nr, nc]

    curr = start; sense(curr)
    traveled, replans, init_len = 0, 0, None
    for _ in range(max_steps):
        if curr == goal:
            return {"success": True, "traveled": traveled, "replans": replans, "initial_plan_len": init_len or 0}
        opt_grid = np.where(known == 1, 1, 0).astype(np.int32)
        res = run_search(opt_grid, curr, goal, algo="astar")
        if not res["found"] or not res["path"]:
            break
        if init_len is None:
            init_len = res["cost"]
        act_name, _, exp_next = res["path"][0]
        dr, dc = DIRS_4[act_name]
        cand = (curr[0] + dr, curr[1] + dc)
        if not (0 <= cand[0] < rows and 0 <= cand[1] < cols) or true_grid[cand] == 1:
            if 0 <= cand[0] < rows and 0 <= cand[1] < cols:
                known[cand] = 1
            replans += 1; continue
        if rng.random() < slip_prob:
            alt = [v for v in DIRS_4.values() if v != (dr, dc)]
            sdr, sdc = alt[int(rng.integers(0, len(alt)))]
            nxt = (curr[0] + sdr, curr[1] + sdc)
            curr = nxt if (0 <= nxt[0] < rows and 0 <= nxt[1] < cols and true_grid[nxt] == 0) else cand
        else:
            curr = cand
        traveled += 1; sense(curr)
        if curr != exp_next:
            replans += 1
    return {"success": curr == goal, "traveled": traveled, "replans": replans, "initial_plan_len": init_len or 0}

def main():
    os.makedirs("results", exist_ok=True)
    sizes = [(9, 9), (12, 16), (25, 25), (50, 50), (100, 100)]
    seeds = [1, 2, 3, 4, 5]
    algos = [("astar", "A* (Manhattan)"), ("ucs", "Uniform-Cost (UCS)"), ("greedy", "Greedy Best-First")]
    s_rows, u_rows = [], []

    for r, c in sizes:
        label = f"{r}x{c}"
        for s in seeds:
            grid, start, goal = gen_maze(r, c, seed=s, loop_ratio=0.15)
            vis, q = {start}, deque([start])
            while q:
                cr, cc = q.popleft()
                for dr, dc in DIRS_4.values():
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < r and 0 <= nc < c and grid[nr, nc] == 0 and (nr, nc) not in vis:
                        vis.add((nr, nc)); q.append((nr, nc))
            assert goal in vis, f"Unreachable goal on {label} seed={s}"
            opt_cost = np.nan
            for a_key, a_name in algos:
                out = run_search(grid, start, goal, algo=a_key)
                if a_key == "astar" and out["found"]:
                    opt_cost = out["cost"]
                s_rows.append({"grid_size": label, "rows": r, "cols": c, "seed": s, "algo_key": a_key, "algorithm": a_name,
                               "found": int(out["found"]), "path_cost": out["cost"], "expanded_nodes": out["expanded"], "runtime_sec": out["runtime_sec"]})
            if r <= 50:
                u_out = simulate_unknown_maze(grid, start, goal, slip_prob=0.05, max_steps=r * c * 4, seed=100 + s)
                u_rows.append({"grid_size": label, "rows": r, "seed": s, "known_optimal_cost": opt_cost,
                               "unknown_traveled": u_out["traveled"], "unknown_replans": u_out["replans"],
                               "unknown_success": int(u_out["success"]), "stretch_ratio": u_out["traveled"] / max(1.0, float(opt_cost))})
        print(f"Completed Maze AI benchmark for grid {label}")

    df_s = pd.DataFrame(s_rows); df_u = pd.DataFrame(u_rows)
    df_s.to_csv("results/task2_ai_search_benchmark.csv", index=False)
    df_u.to_csv("results/task2_ai_unknown_maze.csv", index=False)

    order_labels = [f"{r}x{c}" for r, c in sizes]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    palette = {"A* (Manhattan)": "#1f77b4", "Uniform-Cost (UCS)": "#2ca02c", "Greedy Best-First": "#d62728"}
    for _, a_name in algos:
        sub = df_s[df_s["algorithm"] == a_name].groupby("grid_size", sort=False)[["path_cost", "expanded_nodes", "runtime_sec"]].mean().reindex(order_labels)
        axes[0].plot(order_labels, sub["path_cost"], marker="o", lw=2, label=a_name, color=palette[a_name])
        axes[1].plot(order_labels, sub["expanded_nodes"], marker="s", lw=2, label=a_name, color=palette[a_name])
        axes[2].plot(order_labels, sub["runtime_sec"] * 1000.0, marker="^", lw=2, label=a_name, color=palette[a_name])

    axes[0].set_title("Mean Path Cost vs. Grid Size", fontsize=11, fontweight="bold"); axes[0].set_ylabel("Path Cost (Steps)", fontsize=9.5)
    axes[1].set_yscale("log"); axes[1].set_title("Expanded Nodes vs. Grid Size (Log)", fontsize=11, fontweight="bold"); axes[1].set_ylabel("Expanded Nodes (log scale)", fontsize=9.5)
    axes[2].set_yscale("log"); axes[2].set_title("Search Runtime vs. Grid Size (Log)", fontsize=11, fontweight="bold"); axes[2].set_ylabel("Runtime (ms, log scale)", fontsize=9.5)
    for ax in axes:
        ax.set_xlabel("Maze Grid Size", fontsize=9.5); ax.tick_params(axis="x", rotation=20); ax.grid(True, linestyle="--", alpha=0.5); ax.legend(fontsize=8.5)
    plt.tight_layout(); plt.savefig("results/task2_ai_search_scaling.png", dpi=300); plt.close(fig)

    u_order = [f"{r}x{c}" for r, c in sizes if r <= 50]
    u_grp = df_u.groupby("grid_size", sort=False)[["known_optimal_cost", "unknown_traveled", "unknown_replans"]].mean().reindex(u_order)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x, w = np.arange(len(u_order)), 0.36
    axes[0].bar(x - w / 2, u_grp["known_optimal_cost"], width=w, label="Known Maze Shortest Path (A*)", color="#1f77b4", edgecolor="black")
    axes[0].bar(x + w / 2, u_grp["unknown_traveled"], width=w, label="Unknown Maze Distance (Optimistic A*)", color="#ff7f0e", edgecolor="black")
    axes[0].set_xticks(x); axes[0].set_xticklabels(u_order, rotation=15); axes[0].set_title("Unknown Maze Distance vs. Known Shortest Path", fontsize=11, fontweight="bold"); axes[0].set_ylabel("Distance Traveled (Steps)", fontsize=9.5); axes[0].grid(True, linestyle="--", alpha=0.5); axes[0].legend(fontsize=8.5)
    axes[1].bar(x, u_grp["unknown_replans"], width=0.45, color="#9467bd", edgecolor="black")
    axes[1].set_xticks(x); axes[1].set_xticklabels(u_order, rotation=15); axes[1].set_title("Mean Replanning Count in Unknown Mazes", fontsize=11, fontweight="bold"); axes[1].set_ylabel("Number of Replans", fontsize=9.5); axes[1].grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout(); plt.savefig("results/task2_ai_unknown_maze.png", dpi=300); plt.close(fig)
    print("Saved Task 2 AI CSVs and English plots in results/")

if __name__ == "__main__":
    main()
