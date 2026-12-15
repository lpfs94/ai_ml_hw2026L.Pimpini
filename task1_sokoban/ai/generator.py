import json
import random
from collections import deque

DIRS = {
    "n": (-1, 0),
    "s": (1, 0),
    "e": (0, 1),
    "w": (0, -1),
}
OPPOSITE = {"n": "s", "s": "n", "e": "w", "w": "e"}


def is_connected(rows, cols, walls):
    free = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in walls]
    if not free:
        return False
    visited = {free[0]}
    q = deque([free[0]])
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in walls and (nr, nc) not in visited:
                visited.add((nr, nc))
                q.append((nr, nc))
    return len(visited) == len(free)


def generate_sokoban_instance(rows=5, cols=5, scenario=3, num_boxes=2, seed=42, wall_ratio=0.12):
    """
    Generates a guaranteed-solvable Sokoban instance using Reverse-Play from a valid goal state.
    - Scenario 1: 1 box, 1 target cell
    - Scenario 2: num_boxes >= 2, 1 sink target cell (boxes disappear upon reaching it)
    - Scenario 3: num_boxes >= 2, num_boxes target cells (any box on any target)
    """
    rng = random.Random(seed)
    if scenario == 1:
        num_boxes = 1

    num_targets = 1 if scenario in (1, 2) else num_boxes

    for _attempt in range(200):
        # 1. Generate connected grid with internal walls
        walls = set()
        # Keep border cells free of dead-end corners where possible, place random internal walls
        candidates = [(r, c) for r in range(rows) for c in range(cols)]
        rng.shuffle(candidates)
        target_walls = int(rows * cols * wall_ratio)
        for cell in candidates:
            if len(walls) >= target_walls:
                break
            walls.add(cell)
            if not is_connected(rows, cols, walls):
                walls.remove(cell)

        free_cells = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in walls]
        if len(free_cells) < num_boxes + num_targets + 3:
            continue

        # 2. Place targets in cells that have at least 2 collinear free predecessors (so a box can be pushed into them)
        valid_targets = []
        for r, c in free_cells:
            for dr, dc in DIRS.values():
                p1 = (r + dr, c + dc)
                p2 = (r + 2 * dr, c + 2 * dc)
                if p1 in free_cells and p2 in free_cells:
                    valid_targets.append((r, c))
                    break

        if len(valid_targets) < num_targets:
            continue

        targets = rng.sample(valid_targets, num_targets)
        target_set = set(targets)

        # 3. Reverse-play from goal configuration
        boxes = {}  # box_id -> (r, c) or None if still inside sink (Scenario 2)
        if scenario in (1, 3):
            for i, t in enumerate(targets):
                boxes[f"b{i+1}"] = t
            non_goal_free = [c for c in free_cells if c not in target_set]
            if not non_goal_free:
                continue
            robot = rng.choice(non_goal_free)
        else:
            # Scenario 2: all boxes start inside the single sink cell
            for i in range(num_boxes):
                boxes[f"b{i+1}"] = None
            non_goal_free = [c for c in free_cells if c not in target_set]
            if not non_goal_free:
                continue
            robot = rng.choice(non_goal_free)

        # Perform reverse walk & reverse pull moves
        reverse_steps = rows * cols * 4
        for _ in range(reverse_steps):
            occupied_boxes = {pos for pos in boxes.values() if pos is not None}

            # Option A: If Scenario 2 and there is an unspawned box in the sink, try spawning it via reverse-push-to-sink
            unspawned = [bid for bid, pos in boxes.items() if pos is None]
            if scenario == 2 and unspawned and rng.random() < 0.45:
                sr, sc = targets[0]
                if (sr, sc) not in occupied_boxes and robot != (sr, sc):
                    dirs = list(DIRS.values())
                    rng.shuffle(dirs)
                    for dr, dc in dirs:
                        c1 = (sr + dr, sc + dc)
                        c0 = (sr + 2 * dr, sc + 2 * dc)
                        if (
                            c1 in free_cells and c0 in free_cells
                            and c1 not in occupied_boxes and c0 not in occupied_boxes
                            and c1 != targets[0] and c0 != targets[0]
                        ):
                            bid = unspawned[0]
                            boxes[bid] = c1
                            robot = c0
                            break
                continue

            # Option B: Reverse pull an active box adjacent to robot
            active_boxes = [(bid, pos) for bid, pos in boxes.items() if pos is not None]
            rng.shuffle(active_boxes)
            pulled = False
            if rng.random() < 0.65:
                for bid, (br, bc) in active_boxes:
                    dr, dc = robot[0] - br, robot[1] - bc
                    if (dr, dc) in DIRS.values():
                        r_back = (robot[0] + dr, robot[1] + dc)
                        if (
                            r_back in free_cells
                            and r_back not in occupied_boxes
                            and (scenario != 2 or robot != targets[0])
                        ):
                            boxes[bid] = robot
                            robot = r_back
                            pulled = True
                            break
            if pulled:
                continue

            # Option C: Simple reverse walk of the robot
            dirs = list(DIRS.values())
            rng.shuffle(dirs)
            for dr, dc in dirs:
                nr, nc = robot[0] + dr, robot[1] + dc
                if (nr, nc) in free_cells and (nr, nc) not in occupied_boxes:
                    robot = (nr, nc)
                    break

        # Ensure all boxes are spawned, none remain on target cells, and robot is not on a box
        active_positions = [pos for pos in boxes.values() if pos is not None]
        if len(active_positions) != num_boxes:
            continue
        if len(set(active_positions)) != num_boxes:
            continue
        if any(pos in target_set for pos in active_positions):
            continue
        if robot in set(active_positions):
            continue

        robot_dir = rng.choice(["n", "s", "e", "w"])
        return {
            "rows": rows,
            "cols": cols,
            "scenario": scenario,
            "num_boxes": num_boxes,
            "seed": seed,
            "walls": sorted(list(walls)),
            "robot_start": list(robot),
            "robot_dir": robot_dir,
            "boxes": {bid: list(pos) for bid, pos in sorted(boxes.items())},
            "targets": [list(t) for t in targets],
        }

    raise RuntimeError(f"Failed to generate solvable instance (rows={rows}, cols={cols}, scenario={scenario}, seed={seed})")


def export_pddl(instance, filename, model_type="a"):
    rows, cols = instance["rows"], instance["cols"]
    walls = {tuple(w) for w in instance["walls"]}
    robot = tuple(instance["robot_start"])
    robot_dir = instance["robot_dir"]
    boxes = {bid: tuple(pos) for bid, pos in instance["boxes"].items()}
    targets = [tuple(t) for t in instance["targets"]]
    scenario = instance["scenario"]

    cells = [f"c_{r}_{c}" for r in range(rows) for c in range(cols) if (r, c) not in walls]
    box_names = sorted(boxes.keys())
    occupied = {robot} | set(boxes.values())

    init_lines = [
        f"    (at-robot c_{robot[0]}_{robot[1]})",
        "    (= (total-cost) 0)",
    ]
    if model_type == "b":
        init_lines.append(f"    (facing {robot_dir})")
        init_lines += [
            "    (left-of n w) (left-of w s) (left-of s e) (left-of e n)",
            "    (right-of n e) (right-of e s) (right-of s w) (right-of w n)",
        ]

    for bid in box_names:
        br, bc = boxes[bid]
        init_lines.append(f"    (at-box {bid} c_{br}_{bc})")

    for tr, tc in targets:
        if scenario == 2:
            init_lines.append(f"    (is-sink c_{tr}_{tc})")
        else:
            init_lines.append(f"    (is-target c_{tr}_{tc})")

    for r in range(rows):
        for c in range(cols):
            if (r, c) in walls:
                continue
            if (r, c) not in occupied:
                init_lines.append(f"    (clear c_{r}_{c})")
            for d, (dr, dc) in DIRS.items():
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in walls:
                    init_lines.append(f"    (adj c_{r}_{c} c_{nr}_{nc} {d})")

    if scenario == 2:
        goal_lines = [f"      (removed {bid})" for bid in box_names]
    else:
        goal_lines = [f"      (on-target {bid})" for bid in box_names]

    pddl = f"""(define (problem sokoban-s{scenario}-{rows}x{cols}-b{len(box_names)}-seed{instance['seed']}-{model_type})
  (:domain sokoban-model-{model_type})
  (:objects
    {' '.join(cells)} - cell
    {' '.join(box_names)} - box
    n s e w - direction
  )
  (:init
{chr(10).join(init_lines)}
  )
  (:goal
    (and
{chr(10).join(goal_lines)}
    )
  )
  (:metric minimize (total-cost))
)
"""
    with open(filename, "w") as f:
        f.write(pddl)


if __name__ == "__main__":
    import unified_planning as up
    from unified_planning.io import PDDLReader
    from unified_planning.shortcuts import OneshotPlanner, PlanValidator

    up.shortcuts.get_environment().credits_stream = None
    reader = PDDLReader()

    for sc in [1, 2, 3]:
        inst = generate_sokoban_instance(rows=5, cols=5, scenario=sc, num_boxes=2, seed=100 + sc)
        with open(f"task1_sokoban/ai/sample_s{sc}.json", "w") as jf:
            json.dump(inst, jf, indent=2)
        for m in ["a", "b"]:
            p_file = f"task1_sokoban/ai/sample_s{sc}_{m}.pddl"
            export_pddl(inst, p_file, model_type=m)
            prob = reader.parse_problem(f"task1_sokoban/ai/domain_{m}.pddl", p_file)
            with OneshotPlanner(name="fast-downward-opt") as planner:
                res = planner.solve(prob)
            with PlanValidator(name="sequential_plan_validator") as val:
                vres = val.validate(prob, res.plan)
            real_acts = [a for a in res.plan.actions if a.action.name != "mark-goal"]
            print(f"Scenario {sc} | Model {m.upper()} | Status: {res.status.name} | Valid: {vres.status.name} | Cost: {len(real_acts)}")
