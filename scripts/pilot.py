"""Log a controlled pair of attempts to retrieve the same ingredient."""

import json
from pathlib import Path
import sys

from smoke import DOMAIN, UPSTREAM

SCENARIOS = Path(__file__).resolve().parents[1] / "scenarios"
LOCATION_PREDICATES = {"loc", "item_at", "container_at", "has_item", "has_container"}


def snapshot(state, names=None):
    """Encode true predicates, sorted for reproducible logs."""
    return sorted(
        (predicate.name, tuple(obj.name for obj in predicate.params))
        for predicate, value in state.predicates.items()
        if value and (names is None or predicate.name in names)
    )


def retrieve(state, item, station):
    """Retrieve an exposed item at the robot's current station in one step."""
    for action, bindings in state.actions.items():
        if action.name not in {"pick-up-item", "unstack"}:
            continue
        for arguments in bindings:
            if (
                arguments["p1"] == state.current_player
                and arguments["i1"].name == item
                and arguments["s1"].name == station
                and action.is_valid(state, arguments)
            ):
                state.step([(action, arguments)])
                return action.name
    return None


def load_scenarios():
    if not DOMAIN.is_file():
        raise SystemExit("Run git submodule update --init --recursive first.")
    sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / "robotouille")]
    from env import build_state
    from environments.env_generator.builder import build_objects

    domain = json.loads(DOMAIN.read_text(encoding="utf-8"))
    for label in ("accessible", "covered"):
        scenario = json.loads((SCENARIOS / f"{label}.json").read_text(encoding="utf-8"))
        _, entities = build_objects(scenario)
        yield label, build_state(domain, entities)


def main():
    records = []
    for label, state in load_scenarios():
        pre_state = snapshot(state)
        location_only = snapshot(state, LOCATION_PREDICATES)
        player = state.current_player.name
        item, station = "lettuce1", "table1"

        if state.is_goal_reached():
            raise RuntimeError(f"{label}: goal already satisfied.")
        primitive = retrieve(state, item, station)
        post_state = snapshot(state)
        success = ("has_item", (player, item)) in post_state
        records.append({
            "scenario": label,
            "skill": "retrieve",
            "arguments": {"item": item, "station": station},
            "pre_state": pre_state,
            "location_only_pre_state": location_only,
            "eligible": primitive is not None,
            "success": success,
            "post_state": post_state,
            "duration": int(primitive is not None),
            "primitive_action": primitive,
        })
        if state.is_goal_reached() != success:
            raise RuntimeError(f"{label}: simulator goal disagrees with observed skill outcome.")

    accessible, covered = records
    if (
        accessible["location_only_pre_state"] != covered["location_only_pre_state"]
        or not accessible["eligible"]
        or not accessible["success"]
        or covered["eligible"]
        or covered["success"]
        or covered["pre_state"] != covered["post_state"]
    ):
        raise RuntimeError("Expected identical location inputs and opposite retrieval outcomes.")

    for record in records:
        print(json.dumps(record))


if __name__ == "__main__":
    main()
