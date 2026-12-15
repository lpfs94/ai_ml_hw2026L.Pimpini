import os
import re
import time
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import unified_planning as up
from unified_planning.io import PDDLReader
from unified_planning.shortcuts import OneshotPlanner, PlanValidator
from unified_planning.engines.results import POSITIVE_OUTCOMES

from generator import generate_sokoban_instance, export_pddl, OPPOSITE

up.shortcuts.get_environment().credits_stream = None

TIME_LIMIT_SEC = 10.0
MEMORY_LIMIT_MB = 4096

def compute_model_a_cost_with_turns(plan, initial_dir):
    cur_dir = initial_dir
    total_b_cost = 0
    for act in plan.actions:
        name = act.action.name
        if name == "mark-goal":
            continue
        target_dir = str(act.actual_parameters[-1])
        if cur_dir == target_dir:
            turns = 0
        elif OPPOSITE[cur_dir] == target_dir:
            turns = 2
        else:
            turns = 1
        total_b_cost += turns + 1
        cur_dir = target_dir
    return total_b_cost

def extract_fd_metrics(res):
    expanded = None
    peak_mem_kb = None
    if res.metrics:
        for k, v in res.metrics.items():
            if "expanded" in k.lower():
                try:
                    expanded = int(v)
                except Exception:
                    pass
    if res.log_messages:
        full_log = "\n".join(str(m.message) for m in res.log_messages)
        m_exp = re.search(r"Expanded\s+(\d+)\s+state\(s\)", full_log)
        if m_exp:
            expanded = int(m_exp.group(1))
        m_mem = re.search(r"Peak memory:\s+(\d+)\s+KB", full_log)
        if m_mem:
            peak_mem_kb = int(m_mem.group(1))
    return expanded, peak_mem_kb

def run_benchmark():
    os.makedirs("task1_sokoban/ai/instances", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    configs = [
        (5, 5, 1, 1, 0.12),
        (5, 5, 2, 2, 0.12),
        (5, 5, 2, 3, 0.10),
        (5, 5, 3, 2, 0.12),
        (5, 5, 3, 3, 0.10),
        (10, 10, 1, 1, 0.12),
        (10, 10, 2, 2, 0.12),
        (10, 10, 2, 3, 0.12),
        (10, 10, 3, 2, 0.12),
        (10, 10, 3, 3, 0.12),
        (15, 15, 1, 1, 0.12),
        (15, 15, 2, 2, 0.12),
        (15, 15, 3, 2, 0.12),
    ]
    seeds = [10, 20, 30]
    planners = [
        ("Optimal (A* + LM-cut)", "fast-downward-opt"),
        ("Satisficing (LAMA-first)", "fast-downward"),
    ]

    reader = PDDLReader()
    records = []

    total_runs = len(configs) * len(seeds) * 2 * len(planners)
    run_idx = 0

    for rows, cols, sc, n_boxes, w_ratio in configs:
        size_label = f"{rows}x{cols}"
        for seed in seeds:
            inst = generate_sokoban_instance(
                rows=rows, cols=cols, scenario=sc, num_boxes=n_boxes, seed=seed, wall_ratio=w_ratio
            )
            inst_id = f"s{sc}_{size_label}_b{n_boxes}_seed{seed}"
            with open(f"task1_sokoban/ai/instances/{inst_id}.json", "w") as jf:
                json.dump(inst, jf, indent=2)

            for m_type in ["a", "b"]:
                dom_path = f"task1_sokoban/ai/domain_{m_type}.pddl"
                prob_path = f"task1_sokoban/ai/instances/{inst_id}_{m_type}.pddl"
                export_pddl(inst, prob_path, model_type=m_type)
                problem = reader.parse_problem(dom_path, prob_path)

                for p_label, p_engine in planners:
                    run_idx += 1
                    t0 = time.perf_counter()
                    with OneshotPlanner(name=p_engine) as planner:
                        res = planner.solve(problem, timeout=TIME_LIMIT_SEC)
                    elapsed = time.perf_counter() - t0

                    solved = res.status in POSITIVE_OUTCOMES and res.plan is not None
                    valid = False
                    plan_cost = np.nan
                    cost_with_turns = np.nan
                    expanded, peak_mem_kb = extract_fd_metrics(res)

                    if solved:
                        with PlanValidator(name="sequential_plan_validator") as val:
                            vres = val.validate(problem, res.plan)
                        valid = (vres.status.name == "VALID")
                        real_actions = [a for a in res.plan.actions if a.action.name != "mark-goal"]
                        plan_cost = len(real_actions)
                        if m_type == "a":
                            cost_with_turns = compute_model_a_cost_with_turns(res.plan, inst["robot_dir"])
                        else:
                            cost_with_turns = plan_cost

                    records.append({
                        "instance_id": inst_id,
                        "grid_size": size_label,
                        "rows": rows,
                        "scenario": f"Scenario {sc}",
                        "scenario_num": sc,
                        "num_boxes": n_boxes,
                        "seed": seed,
                        "model": f"Model {m_type.upper()}",
                        "planner": p_label,
                        "solved": int(solved),
                        "valid": int(valid),
                        "status": res.status.name,
                        "plan_cost": plan_cost,
                        "cost_in_model_b_units": cost_with_turns,
                        "runtime_sec": elapsed,
                        "expanded_states": expanded if expanded is not None else np.nan,
                        "peak_memory_kb": peak_mem_kb if peak_mem_kb is not None else np.nan,
                        "time_limit_sec": TIME_LIMIT_SEC,
                        "memory_limit_mb": MEMORY_LIMIT_MB,
                    })
                    print(
                        f"[{run_idx:3d}/{total_runs}] {inst_id} | Model {m_type.upper()} | {p_label:24s} "
                        f"-> solved={solved}, valid={valid}, cost={plan_cost}, time={elapsed:.3f}s"
                    )

    df = pd.DataFrame(records)
    csv_path = "results/task1_ai_benchmark.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nBenchmark saved to {csv_path}")
    generate_plots(df)

def generate_plots(df):
    df["config_label"] = df["model"] + " - " + df["planner"]
    configs_order = [
        "Model A - Optimal (A* + LM-cut)",
        "Model A - Satisficing (LAMA-first)",
        "Model B - Optimal (A* + LM-cut)",
        "Model B - Satisficing (LAMA-first)",
    ]
    colors = ["#1f77b4", "#6baed6", "#d95f02", "#fc8d62"]
    sizes_order = ["5x5", "10x10", "15x15"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel A: Solve Rate (%) by Grid Size
    ax = axes[0, 0]
    solve_rate = (
        df.groupby(["grid_size", "config_label"])["solved"]
        .mean()
        .unstack()
        .reindex(index=sizes_order, columns=configs_order)
        * 100.0
    )
    solve_rate.plot(kind="bar", ax=ax, color=colors, width=0.75, edgecolor="black", linewidth=0.6)
    ax.set_title("Solve Rate (%) Across Grid Sizes (Timeout = 10s)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Grid Size", fontsize=10)
    ax.set_ylabel("Solved Instances (%)", fontsize=10)
    ax.set_ylim(0, 115)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Model & Planner", fontsize=8, title_fontsize=9, loc="lower left")

    # Panel B: Mean Runtime (s, log scale) by Grid Size
    ax = axes[0, 1]
    runtime_mean = (
        df.groupby(["grid_size", "config_label"])["runtime_sec"]
        .mean()
        .unstack()
        .reindex(index=sizes_order, columns=configs_order)
    )
    for cfg, col in zip(configs_order, colors):
        ax.plot(sizes_order, runtime_mean[cfg], marker="o", linewidth=2, label=cfg, color=col)
    ax.set_yscale("log")
    ax.set_title("Mean Planning Runtime vs. Grid Size (Log Scale)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Grid Size", fontsize=10)
    ax.set_ylabel("Mean Runtime (seconds, log scale)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Model & Planner", fontsize=8, title_fontsize=9)

    # Panel C: Mean Plan Cost by Scenario & Box Count (Solved Instances)
    ax = axes[1, 0]
    df_solved = df[df["solved"] == 1].copy()
    df_solved["scen_box"] = "S" + df_solved["scenario_num"].astype(str) + " (" + df_solved["num_boxes"].astype(str) + "B)"
    sb_order = ["S1 (1B)", "S2 (2B)", "S2 (3B)", "S3 (2B)", "S3 (3B)"]
    cost_mean = (
        df_solved.groupby(["scen_box", "config_label"])["plan_cost"]
        .mean()
        .unstack()
        .reindex(index=sb_order, columns=configs_order)
    )
    cost_mean.plot(kind="bar", ax=ax, color=colors, width=0.75, edgecolor="black", linewidth=0.6)
    ax.set_title("Mean Plan Cost by Scenario & Number of Boxes", fontsize=12, fontweight="bold")
    ax.set_xlabel("Scenario (Number of Boxes)", fontsize=10)
    ax.set_ylabel("Mean Plan Cost (Actions)", fontsize=10)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Model & Planner", fontsize=8, title_fontsize=9)

    # Panel D: Mean Expanded States (Log Scale) by Grid Size
    ax = axes[1, 1]
    exp_mean = (
        df_solved.groupby(["grid_size", "config_label"])["expanded_states"]
        .mean()
        .unstack()
        .reindex(index=sizes_order, columns=configs_order)
    )
    for cfg, col in zip(configs_order, colors):
        ax.plot(sizes_order, exp_mean[cfg], marker="s", linewidth=2, label=cfg, color=col)
    ax.set_yscale("log")
    ax.set_title("Mean Expanded States vs. Grid Size (Log Scale)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Grid Size", fontsize=10)
    ax.set_ylabel("Expanded States (log scale)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Model & Planner", fontsize=8, title_fontsize=9)

    plt.tight_layout()
    out_summary = "results/task1_ai_benchmark_summary.png"
    plt.savefig(out_summary, dpi=300)
    plt.close(fig)
    print(f"Saved chart: {out_summary}")

    # Second chart: Model A Optimal (+ Turns) vs. Model B Optimal
    opt_a = df[(df["model"] == "Model A") & (df["planner"].str.startswith("Optimal")) & (df["solved"] == 1)]
    opt_b = df[(df["model"] == "Model B") & (df["planner"].str.startswith("Optimal")) & (df["solved"] == 1)]
    merged = pd.merge(opt_a, opt_b, on="instance_id", suffixes=("_A", "_B"))

    if not merged.empty:
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        scatter = ax2.scatter(
            merged["plan_cost_B"],
            merged["cost_in_model_b_units_A"],
            c=merged["scenario_num_A"],
            cmap="viridis",
            s=75,
            alpha=0.85,
            edgecolors="black",
        )
        max_val = max(merged["plan_cost_B"].max(), merged["cost_in_model_b_units_A"].max()) + 3
        ax2.plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Optimality Line (y = x)")
        ax2.set_title("Optimality Comparison: Lifted Model A Plan vs. Optimal Model B Plan", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Optimal Model B Plan Cost (Actions)", fontsize=10)
        ax2.set_ylabel("Optimal Model A Plan Cost + Required Turns (Actions)", fontsize=10)
        ax2.set_xlim(0, max_val)
        ax2.set_ylim(0, max_val)
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend(fontsize=9)
        plt.tight_layout()
        out_opt = "results/task1_ai_optimality_gap.png"
        plt.savefig(out_opt, dpi=300)
        plt.close(fig2)
        subopt_pct = (merged["cost_in_model_b_units_A"] > merged["plan_cost_B"]).mean() * 100.0
        print(f"Saved chart: {out_opt} | Suboptimal lifted Model A plans: {subopt_pct:.1f}% ({len(merged)} instances)")

if __name__ == "__main__":
    run_benchmark()
