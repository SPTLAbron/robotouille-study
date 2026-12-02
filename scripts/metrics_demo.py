"""Generate integration-check inputs from the paired Robotouille scenarios."""

import argparse
from collections import deque
from copy import deepcopy
import json
from pathlib import Path

from metrics import read_rows
from pilot import load_scenarios, snapshot

PRIMITIVES = {
    "move": "move",
    "pick-up-item": "retrieve",
    "unstack": "retrieve",
    "place-item": "place",
}


def shortest_plan(initial):
    """Search the deterministic pilot over move, retrieve, and place skills."""
    frontier = deque([(initial, [])])
    seen = {tuple(snapshot(initial))}
    expansions = 0
    while frontier:
        state, plan = frontier.popleft()
        if state.is_goal_reached():
            return plan, expansions
        expansions += 1
        for action, bindings in state.get_valid_actions().items():
            if action.name not in PRIMITIVES:
                continue
            for args in bindings:
                successor = deepcopy(state)
                successor.step([(action, args)])
                key = tuple(snapshot(successor))
                if key not in seen:
                    seen.add(key)
                    frontier.append((successor, [*plan, (action, args)]))
    raise RuntimeError("No pilot plan found.")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_predictions_source", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    scenarios = dict(load_scenarios())
    attempts = list(read_rows(args.pilot_predictions_source))
    if sorted(row["scenario"] for row in attempts) != sorted(scenarios):
        raise ValueError("Expected one pilot attempt per scenario.")

    # The demo uses a fixed predictor. Its planning results use oracle BFS
    # solely to exercise the episode format with real simulator executions.
    metadata = {"coverage": "pilot", "representation": "fixed_demo", "seed": 0}
    targets = sorted({
        (predicate.name, tuple(obj.name for obj in predicate.params))
        for state in scenarios.values()
        for predicate in state.predicates
    })
    predictions = [
        row | metadata | {
            "eligibility_probability": 0.5,
            "success_probability": 0.5,
            "predicted_duration": 0,
            "predicted_post_state": row["pre_state"],
            "state_targets": targets,
        }
        for row in attempts
    ]
    episodes = []
    for label, state in scenarios.items():
        plan, expansions = shortest_plan(state)
        executed = 0
        invalid = 0
        for action, bindings in plan:
            if not action.is_valid(state, bindings):
                invalid += 1
                break
            state.step([(action, bindings)])
            executed += 1

        expected_length = {"accessible": 1, "covered": 5}[label]
        if len(plan) != expected_length or not state.is_goal_reached() or invalid:
            raise RuntimeError(f"Unexpected oracle plan for {label}.")

        episodes.append(metadata | {
            "task": label,
            "split": "oracle_demo",
            "shortest_skill_count": len(plan),
            "goal_success": state.is_goal_reached(),
            "invalid_skill_attempts": invalid,
            "executed_plan_length": executed,
            "search_expansions": expansions,
            "plan": [PRIMITIVES[action.name] for action, _ in plan],
        })

    write_rows(args.output_dir / "pilot_predictions.jsonl", predictions)
    write_rows(args.output_dir / "pilot_episodes.jsonl", episodes)


if __name__ == "__main__":
    main()
