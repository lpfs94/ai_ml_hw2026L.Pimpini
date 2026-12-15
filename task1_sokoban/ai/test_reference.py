import os
import unified_planning as up
from unified_planning.io import PDDLReader
from unified_planning.shortcuts import OneshotPlanner, PlanValidator

up.shortcuts.get_environment().credits_stream = None

# Reference 5x5 instance from AI+ML2026_HW.pdf (Scenario 3)
# Coordinates: c_r_c (row 0..4 top-to-bottom, col 0..4 left-to-right)
ROWS, COLS = 5, 5
WALLS = {(2, 3), (4, 4)}
ROBOT_START = (2, 1)
ROBOT_DIR = "e"
BOXES = [(1, 1), (3, 1)]
TARGETS = [(0, 3), (3, 3)]

def write_reference_problem(filename, model_type="a"):
    cells = [f"c_{r}_{c}" for r in range(ROWS) for c in range(COLS) if (r, c) not in WALLS]
    boxes = [f"b{i+1}" for i in range(len(BOXES))]
    occupied = {ROBOT_START} | set(BOXES)

    init_lines = [
        f"    (at-robot c_{ROBOT_START[0]}_{ROBOT_START[1]})",
        "    (= (total-cost) 0)",
    ]
    if model_type == "b":
        init_lines.append(f"    (facing {ROBOT_DIR})")
        init_lines += [
            "    (left-of n w) (left-of w s) (left-of s e) (left-of e n)",
            "    (right-of n e) (right-of e s) (right-of s w) (right-of w n)",
        ]

    for i, (r, c) in enumerate(BOXES):
        init_lines.append(f"    (at-box b{i+1} c_{r}_{c})")

    for r, c in TARGETS:
        init_lines.append(f"    (is-target c_{r}_{c})")

    for r in range(ROWS):
        for c in range(COLS):
            if (r, c) in WALLS:
                continue
            if (r, c) not in occupied:
                init_lines.append(f"    (clear c_{r}_{c})")
            for d, (dr, dc) in [("n", (-1, 0)), ("s", (1, 0)), ("e", (0, 1)), ("w", (0, -1))]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS and (nr, nc) not in WALLS:
                    init_lines.append(f"    (adj c_{r}_{c} c_{nr}_{nc} {d})")

    goal_lines = [f"      (on-target {b})" for b in boxes]

    pddl = f"""(define (problem sokoban-ref-5x5-{model_type})
  (:domain sokoban-model-{model_type})
  (:objects
    {' '.join(cells)} - cell
    {' '.join(boxes)} - box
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

reader = PDDLReader()
for m_type, expected_cost in [("a", 11), ("b", 20)]:
    dom_path = f"task1_sokoban/ai/domain_{m_type}.pddl"
    prob_path = f"task1_sokoban/ai/ref_5x5_{m_type}.pddl"
    write_reference_problem(prob_path, m_type)

    problem = reader.parse_problem(dom_path, prob_path)
    with OneshotPlanner(name="fast-downward-opt") as planner:
        res = planner.solve(problem)

    # Filter out zero-cost mark-goal actions for true movement/push count
    real_actions = [a for a in res.plan.actions if a.action.name != "mark-goal"]
    with PlanValidator(name="sequential_plan_validator") as validator:
        val_res = validator.validate(problem, res.plan)

    print(f"=== MODEL {m_type.upper()} ===")
    print(f"Status: {res.status} | Valid: {val_res.status}")
    print(f"Action cost: {len(real_actions)} (expected: {expected_cost})")
    for i, a in enumerate(real_actions, 1):
        print(f"  {i:2d}. {a}")
    print()
