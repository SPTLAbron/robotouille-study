"""Verify the skill library and generate frozen, untrained experiment inputs."""

import argparse
from collections import Counter, deque
from itertools import pairwise
import json
from pathlib import Path
from random import Random

from metrics_demo import write_rows
from pilot import snapshot
from planning import project, run_episode
from skills import Skill, attempt, dispatch, load_backend, skill_bindings, transition

BASE = "bottombun1"
TOP = "topbun1"
SEEDS = range(5)
TRAIN_RECIPES = ("cheese", "onion")
VALIDATION_RECIPES = ("tomato", "potato")
TEST_RECIPES = ("lettuce", "patty", "chicken")


def skill(name, **arguments):
    return Skill(name, tuple(sorted(arguments.items())))


def recipe_scenario(filling, order, *, knife=True, supply=True, covered=False):
    coordinates = dict(zip(order, (1, 2, 3)))
    base, source, lid = (coordinates[key] for key in ("base", "filling", "top"))
    tools = [name for name, enabled in (
        ("knife_available", knife), ("spread_supply", supply)
    ) if enabled]
    return dict(
        width=5, height=3,
        stations=[
            dict(name="board", x=base, y=1, predicates=tools),
            dict(name="table", x=source, y=1),
            dict(name="table", x=lid, y=1),
        ],
        items=[
            dict(name="bottombun", x=base, y=1, **{"stack-level": 0}),
            dict(name=filling, x=base if covered else source, y=1,
                 predicates=["isfilling"], **{"stack-level": int(covered)}),
            dict(name="topbun", x=lid, y=1, **{"stack-level": 0}),
        ],
        players=[dict(name="robot", x=base, y=0, direction=[0, 1])],
        goal_description="Cut the assembled sandwich",
        goal=[dict(predicate="sandwich_cut", args=["bottombun"], ids=[1])],
    )


def recipe_steps(filling, order):
    source = "table1" if order.index("filling") < order.index("top") else "table2"
    lid = "table2" if source == "table1" else "table1"
    filling = f"{filling}1"
    return [
        skill("spread", i1=BASE, s1="board1"),
        skill("move", s1="board1", s2=source),
        skill("retrieve", i1=filling, s1=source),
        skill("move", s1=source, s2="board1"),
        skill("place_filling", i1=filling, i2=BASE, s1="board1"),
        skill("move", s1="board1", s2=lid),
        skill("retrieve", i1=TOP, s1=lid),
        skill("move", s1=lid, s2="board1"),
        skill("stack_bread", i1=TOP, i2=filling, i3=BASE, s1="board1"),
        skill("cut_sandwich", i1=BASE, i2=filling, i3=TOP, s1="board1"),
    ]


def trace(initial, plan, bindings):
    states = [initial]
    for candidate in plan:
        primitive = dispatch(states[-1], bindings[candidate])
        if primitive is None:
            raise RuntimeError(f"Reference skill is ineligible: {candidate}")
        states.append(transition(states[-1], primitive))
    return states


def shortest_plan(initial, bindings, goal=None):
    if goal is None:
        from operator import methodcaller

        goal = methodcaller("is_goal_reached")
    frontier = deque([(initial, ())])
    seen = {tuple(snapshot(initial))}
    expansions = 0
    while frontier:
        state, plan = frontier.popleft()
        if goal(state):
            return plan, expansions
        expansions += 1
        for candidate, grounded in bindings.items():
            primitive = dispatch(state, grounded)
            if primitive is None:
                continue
            successor = transition(state, primitive)
            key = tuple(snapshot(successor))
            if key not in seen:
                seen.add(key)
                frontier.append((successor, (*plan, candidate)))
    raise RuntimeError("No plan reaches the goal.")


def with_rollout(state, candidate, bindings, targets, **metadata):
    return attempt(state, candidate, bindings[candidate], targets) | metadata


def build_pool(load, recipes, order, targets):
    pool = []
    for filling in recipes:
        initial = load(recipe_scenario(filling, order))
        bindings = skill_bindings(initial)
        plan = recipe_steps(filling, order)
        states = trace(initial, plan, bindings)

        # Independent reset windows. The starting configuration can already
        # contain completed prep, so each rollout executes at most three skills.
        for window, (start, end) in enumerate(pairwise((0, 3, 6, 9, 10))):
            goal_facts = tuple(snapshot(states[end]))
            witness, _ = shortest_plan(states[start], bindings,
                                       lambda state: tuple(snapshot(state)) == goal_facts)
            if not 1 <= len(witness) <= 3:
                raise RuntimeError("Expected a short rollout.")
            for step, index in enumerate(range(start, end)):
                pool.append(with_rollout(states[index], plan[index], bindings, targets,
                            template=filling, rollout=window, step=step,
                            dependency_probe=False))

        # Exercise native placement away from the sandwich assembly.
        source = dict(plan[2].arguments)["s1"]
        place = skill("place", i1=f"{filling}1", s1=source)
        pool.append(with_rollout(states[3], place, bindings, targets,
                                template=filling, rollout="place", step=0,
                                dependency_probe=False))

        # Reproduce a cut-ready sandwich with no knife, and reach the
        # board holding the top before the filling has been placed.
        no_knife = load(recipe_scenario(filling, order, knife=False))
        ready = trace(no_knife, plan[:-1], skill_bindings(no_knife))[-1]
        early_top = trace(initial, (plan[5], plan[6], plan[7]), bindings)[-1]
        away_before_spread = trace(initial, (plan[1],), bindings)[-1]
        away_after_assembly = trace(states[9], (plan[5],), bindings)[-1]
        stacked = recipe_scenario(filling, order, covered=True)
        covered_state = load(stacked)
        stacked["items"][0]["stack-level"] = 1
        stacked["items"][1]["stack-level"] = 0
        exposed_state = load(stacked)
        if project(snapshot(covered_state), "location_only") != project(snapshot(exposed_state), "location_only"):
            raise RuntimeError("Stack-order control changed the location-only input.")
        if dispatch(exposed_state, bindings[plan[0]]) is None:
            raise RuntimeError("The exposed bread must allow spreading.")
        top_filling = skill("retrieve", i1=f"{filling}1", s1="board1")
        pool.append(with_rollout(covered_state, top_filling, bindings, targets,
                                template=filling, rollout="unstack", step=0,
                                dependency_probe=False))

        probes = [
            ("covered_surface", covered_state, plan[0], True),
            ("missing_spread", load(recipe_scenario(filling, order, supply=False)), plan[0], True),
            ("covered_ingredient", states[5], skill("retrieve", i1=BASE, s1="board1"), True),
            ("occupied_station", states[8], skill("place", i1=TOP, s1="board1"), True),
            ("missing_filling", early_top, plan[8], True),
            ("missing_knife", ready, plan[9], True),
            ("unassembled", states[0], plan[9], True),
            ("empty_hands", states[1], plan[4], True),
            ("wrong_move_origin", states[2], plan[1], False),
            ("wrong_retrieval_station", states[0], plan[2], False),
            ("wrong_placement_station", states[4], place, False),
            ("wrong_spread_station", away_before_spread, plan[0], False),
            ("wrong_filling_station", states[3], plan[4], False),
            ("wrong_stack_station", states[7], plan[8], False),
            ("wrong_cut_station", away_after_assembly, plan[9], False),
        ]
        for name, state, candidate, targeted in probes:
            pool.append(with_rollout(state, candidate, skill_bindings(state), targets,
                        template=filling, rollout=name, step=0, dependency_probe=targeted))

    verify_library(pool)
    return pool


def verify_library(rows):
    expected = {"move", "retrieve", "place", "spread", "place_filling",
                "stack_bread", "cut_sandwich"}
    observed = {(row["skill"], row["success"]) for row in rows}
    if observed != {(name, outcome) for name in expected for outcome in (True, False)}:
        raise RuntimeError(f"Missing skill outcomes: {observed}")
    for row in rows:
        success = row["success"]
        expected_success = isinstance(row["rollout"], int) or row["rollout"] in {"place", "unstack"}
        if (success != expected_success or success != row["eligible"]
                or not set(row["post_state"]) <= set(row["state_targets"])
                or row["duration"] != int(success)
                or (row["pre_state"] != row["post_state"]) != success):
            raise RuntimeError(f"Unexpected skill result: {row['template']} {row['rollout']}")
        if success:
            args = row["arguments"]
            expected_effect = {
                "move": ("loc", ("robot1", args.get("s2"))),
                "retrieve": ("has_item", ("robot1", args.get("i1"))),
                "place": ("item_on", (args.get("i1"), args.get("s1"))),
                "spread": ("spread_applied", (args.get("i1"),)),
                "place_filling": ("atop", (args.get("i1"), args.get("i2"))),
                "stack_bread": ("atop", (args.get("i1"), args.get("i2"))),
                "cut_sandwich": ("sandwich_cut", (args.get("i1"),)),
            }[row["skill"]]
            if expected_effect not in row["post_state"]:
                raise RuntimeError(f"Missing skill effect: {expected_effect}")


def training_rows(pool):
    """Vary dependency-probe coverage within matched per-skill budgets."""
    names = sorted({row["skill"] for row in pool})
    for seed in SEEDS:
        rng = Random(seed)
        for name in names:
            rows = [row for row in pool if row["skill"] == name]
            successes = rng.choices([row for row in rows if row["success"]], k=6)
            generic = rng.choices([row for row in rows
                                   if not row["success"] and not row["dependency_probe"]], k=6)
            targeted = [row for row in rows if row["dependency_probe"]]
            probes = rng.choices(targeted, k=5) if targeted else []
            for coverage, budget in (("low", 1), ("high", 5)):
                probe_count = budget if probes else 0
                selected = successes + generic[:6 - probe_count] + probes[:probe_count]
                for index, row in enumerate(selected):
                    yield row | dict(seed=seed, coverage=coverage, sample=index)


def task_rows(load):
    order = ("top", "base", "filling")
    for filling in TEST_RECIPES:
        scenario = recipe_scenario(filling, order)
        initial = load(scenario)
        bindings = skill_bindings(initial)
        reference = recipe_steps(filling, order)
        states = trace(initial, reference, bindings)
        for length in (3, 4, 6, 8):
            prefix = reference[:-length]
            start = states[-length - 1]
            plan, expansions = shortest_plan(start, bindings)
            result = run_episode(start, plan, bindings, expansions)
            if len(plan) != length or not result["goal_success"] or result["invalid_skill_attempts"]:
                raise RuntimeError(f"Unexpected shortest plan for {filling}/{length}: {len(plan)}")
            split = "same_length" if length == 3 else "unseen_long"
            yield dict(task=f"{filling}-{length}", template=filling, split=split,
                       shortest_skill_count=length, oracle_expansions=expansions,
                       scenario=scenario, reset_prefix=[encode(step) for step in prefix],
                       oracle_plan=[encode(step) for step in plan],
                       goal_state=scenario["goal"])


def encode(candidate):
    return dict(skill=candidate.name, arguments=dict(candidate.arguments))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pretraining"))
    args = parser.parse_args()
    load = load_backend()
    order = ("base", "filling", "top")
    validation_order = ("filling", "top", "base")
    test_order = ("top", "base", "filling")
    targets = sorted({
        (fact.name, tuple(obj.name for obj in fact.params))
        for recipes, layout in ((TRAIN_RECIPES, order), (VALIDATION_RECIPES, validation_order),
                                (TEST_RECIPES, test_order))
        for filling in recipes
        for fact in load(recipe_scenario(filling, layout)).predicates
    })
    training = list(training_rows(build_pool(load, TRAIN_RECIPES, order, targets)))
    validation = build_pool(load, VALIDATION_RECIPES, validation_order, targets)
    tasks = list(task_rows(load))
    counts = Counter((row["seed"], row["coverage"], row["skill"], row["success"])
                     for row in training)
    if len(counts) != len(SEEDS) * 2 * 7 * 2 or set(counts.values()) != {6}:
        raise RuntimeError("Training budgets or outcome balances differ.")
    manifest = dict(
        seeds=list(SEEDS),
        recipes=dict(train=TRAIN_RECIPES, validation=VALIDATION_RECIPES, test=TEST_RECIPES),
        skill_count=7,
        rows=dict(training=len(training), validation=len(validation), test_tasks=len(tasks)),
        training_budget_per_seed_and_coverage=84,
        test_horizons=dict(sorted(Counter(row["shortest_skill_count"] for row in tasks).items())),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("training", training), ("validation", validation), ("test_tasks", tasks)):
        write_rows(args.output_dir / f"{name}.jsonl", rows)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )
    print("Verified seven skills with positive and negative cases.")
    print(f"Wrote {len(training)} training attempts, {len(validation)} validation attempts, "
          f"and {len(tasks)} oracle-verified test tasks.")
    print(f"Test horizons: {dict(sorted(Counter(row['shortest_skill_count'] for row in tasks).items()))}")


if __name__ == "__main__":
    main()
