"""Exercise the pinned Robotouille backend without a renderer or an LLM."""

import json
from pathlib import Path
import sys

UPSTREAM = Path(__file__).resolve().parents[1] / "vendor" / "robotouille"
DOMAIN = UPSTREAM / "domain" / "robotouille.json"
SCENARIO = "high_level_lettuce_burger.json"


def main():
    if not DOMAIN.is_file():
        raise SystemExit("Run git submodule update --init --recursive first.")

    # Load the backend directly. The upstream package initializer imports
    # rendering and LLM agents even when we only need the state builder.
    sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / "robotouille")]
    from env import build_state
    from environments.env_generator.builder import build_objects, load_environment

    domain = json.loads(DOMAIN.read_text(encoding="utf-8"))
    _, scenario = build_objects(load_environment(SCENARIO))
    state = build_state(domain, scenario)

    if len(state.get_players()) != 1 or state.is_goal_reached():
        raise RuntimeError("Expected an unsolved single-agent scenario.")

    _, valid_descriptions = state.get_valid_actions_and_str()
    action, arguments = next(
        (action, arguments)
        for action, bindings in state.get_valid_actions().items()
        if action.name == "move"
        for arguments in bindings
    )
    invalid_action, invalid_arguments = next(
        (action, arguments)
        for action, bindings in state.actions.items()
        if action.name == "move"
        for arguments in bindings
        if not action.is_valid(state, arguments)
    )

    before = state.predicates.copy()
    try:
        state.step([(invalid_action, invalid_arguments)])
    except AssertionError:
        if state.predicates != before:
            raise RuntimeError("Rejected action changed the predicates.")
    else:
        raise RuntimeError("Expected the simulator to reject an invalid action.")

    state.step([(action, arguments)])
    if state.predicates == before:
        raise RuntimeError("Expected a valid move to change the predicates.")

    reset = build_state(domain, scenario)
    if reset.predicates != before:
        raise RuntimeError("Rebuilding the scenario did not restore its predicates.")

    print(f"Loaded {SCENARIO} with {len(valid_descriptions)} valid initial actions.")
    print(f"Rejected: {invalid_action.get_language_description(invalid_arguments)}")
    print(f"Executed: {action.get_language_description(arguments)}")
    print("PASS: invalid action rejected, valid action changed state, rebuild restored state.")


if __name__ == "__main__":
    main()
