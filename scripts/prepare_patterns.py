"""Generate a fresh seven-skill experiment with three patterns per horizon."""

from collections import Counter
from itertools import pairwise
import argparse
import json
from pathlib import Path
from random import Random

from metrics_demo import write_rows
from planning import run_episode
from prepare import (
    SEEDS, TEST_RECIPES, TRAIN_RECIPES, VALIDATION_RECIPES, build_pool,
    encode, recipe_scenario, recipe_steps, shortest_plan, skill, trace, verify_library,
    with_rollout,
)
from skills import SKILLS, load_backend, skill_bindings

TRAIN_ORDER = ("base", "filling", "top")
VALIDATION_ORDER = ("filling", "top", "base")
TEST_ORDER = ("top", "base", "filling")
PER_OUTCOME = 18


def covered_steps(filling, order):
    normal = recipe_steps(filling, order)
    source = dict(normal[2].arguments)["s1"]
    return [
        skill("retrieve", i1=f"{filling}1", s1="board1"),
        normal[1],
        skill("place", i1=f"{filling}1", s1=source),
        normal[3],
        normal[0],
        *normal[1:],
    ]


def expanded_pool(load, recipes, order, targets, mode):
    rows = build_pool(load, recipes, order, targets)
    for filling in recipes:
        plan = covered_steps(filling, order)
        for supply, knife in ((True, True), (True, False)):
            scenario = recipe_scenario(filling, order, covered=True, supply=supply, knife=knife)
            initial = load(scenario)
            bindings = skill_bindings(initial)
            path = plan if knife else plan[:-1]
            states = trace(initial, path, bindings)
            # Training uses at most three executions after each independent reset.
            # Use different cut points for the held-out individual attempts.
            width = 3 if mode == "train" else 2
            ends = (*range(0, len(path), width), len(path))
            for start, end in pairwise(ends):
                for index in range(start, end):
                    rows.append(with_rollout(
                        states[index], path[index], bindings, targets,
                        template=filling, rollout=100 + start + 20 * int(knife),
                        step=index - start, dependency_probe=False,
                        fixture="covered", knife=knife,
                    ))
    verify_library(rows)
    return rows


def sample_training(pool):
    for seed in SEEDS:
        rng = Random(seed)
        for name in sorted(SKILLS):
            eligible = [row for row in pool if row["skill"] == name and row["success"]]
            generic = [row for row in pool if row["skill"] == name
                       and not row["success"] and not row["dependency_probe"]]
            targeted = [row for row in pool if row["skill"] == name and row["dependency_probe"]]
            # Cover distinct valid contexts before bootstrap resampling. Both
            # coverage conditions see identical positive examples.
            positives = rng.sample(eligible, len(eligible))
            positives = (positives + rng.choices(eligible, k=PER_OUTCOME))[:PER_OUTCOME]
            positioning = rng.choices(generic, k=PER_OUTCOME)
            probes = rng.choices(targeted, k=PER_OUTCOME) if targeted else []
            for coverage, requested in (("low", 3), ("high", 15)):
                count = requested if probes else 0
                rows = positives + positioning[:PER_OUTCOME - count] + probes[:count]
                for index, row in enumerate(rows):
                    yield row | dict(seed=seed, coverage=coverage, sample=index)


def patterns(filling):
    ids = {"bottombun": 1, filling: 2, "topbun": 3, "robot": 4}

    def goal(predicate, *args):
        return dict(predicate=predicate, args=list(args), ids=[ids[name] for name in args])

    cut = goal("sandwich_cut", "bottombun")
    spread = goal("spread_applied", "bottombun")
    filled = goal("atop", filling, "bottombun")
    stacked = goal("atop", "topbun", filling)
    holds_top = goal("has_item", "robot", "topbun")
    holds_filling = goal("has_item", "robot", filling)
    # prefix length, whether the filling initially covers the bread, and goal.
    return (
        (3, "carry-stack-cut", 7, False, [cut]),
        (3, "set-down-return-spread", 2, True, [spread]),
        (3, "retrieve-and-stack-top", 6, False, [stacked]),
        (4, "retrieve-stack-cut", 6, False, [cut]),
        (4, "clear-station-and-spread", 1, True, [spread]),
        (4, "collect-and-place-filling", 1, False, [filled]),
        (6, "finish-assembly-and-cut", 4, False, [cut]),
        (6, "clear-spread-and-retrieve", 1, True, [spread, holds_filling]),
        (6, "place-filling-and-collect-top", 1, False, [filled, holds_top]),
        (8, "assemble-from-filling-station", 2, False, [cut]),
        (8, "clear-spread-and-place-filling", 1, True, [spread, filled]),
        (8, "assemble-without-cutting", 1, False, [filled, stacked]),
    )


def test_tasks(load):
    records = []
    for filling in TEST_RECIPES:
        for length, pattern, reset_length, covered, goals in patterns(filling):
            scenario = recipe_scenario(filling, TEST_ORDER, covered=covered)
            scenario["goal"] = goals
            scenario["goal_description"] = pattern.replace("-", " ").capitalize()
            state = load(scenario)
            bindings = skill_bindings(state)
            reference = covered_steps if covered else recipe_steps
            prefix = reference(filling, TEST_ORDER)[:reset_length]
            start = trace(state, prefix, bindings)[-1]
            try:
                plan, expansions = shortest_plan(start, bindings)
            except RuntimeError as error:
                raise RuntimeError(f"No valid plan for {filling}/{pattern}.") from error
            execution = run_episode(start, plan, bindings, expansions)
            if len(plan) != length or not execution["goal_success"]:
                raise RuntimeError(f"{filling}/{pattern} expected {length}, got {len(plan)}: {plan}")
            records.append(dict(
                task=f"{filling}-{length}-{pattern}", pattern=pattern, template=filling,
                split="same_length" if length == 3 else "unseen_long", shortest_skill_count=length,
                oracle_expansions=expansions, scenario=scenario, goal_state=goals,
                reset_prefix=[encode(step) for step in prefix],
                oracle_plan=[encode(step) for step in plan],
            ))
    for length in (3, 4, 6, 8):
        signatures = {
            tuple(step["skill"] for step in row["oracle_plan"])
            for row in records if row["shortest_skill_count"] == length
        }
        if len(signatures) != 3:
            raise RuntimeError(f"Expected three distinct plans of length {length}: {signatures}")
    covered_skills = {step["skill"] for row in records for step in row["oracle_plan"]}
    if covered_skills != set(SKILLS):
        raise RuntimeError(f"Missing skills in verified shortest plans: {set(SKILLS) - covered_skills}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/patterns/inputs"))
    args = parser.parse_args()
    load = load_backend()
    targets = sorted({
        (fact.name, tuple(obj.name for obj in fact.params))
        for recipes, order in ((TRAIN_RECIPES, TRAIN_ORDER), (VALIDATION_RECIPES, VALIDATION_ORDER),
                               (TEST_RECIPES, TEST_ORDER))
        for filling in recipes
        for fact in load(recipe_scenario(filling, order)).predicates
    })
    pool = expanded_pool(load, TRAIN_RECIPES, TRAIN_ORDER, targets, "train")
    training = list(sample_training(pool))
    validation = expanded_pool(load, VALIDATION_RECIPES, VALIDATION_ORDER, targets, "validation")
    tasks = test_tasks(load)
    counts = Counter((row["coverage"], row["seed"], row["skill"], row["success"]) for row in training)
    if len(counts) != 2 * len(SEEDS) * len(SKILLS) * 2 or set(counts.values()) != {PER_OUTCOME}:
        raise RuntimeError("Training budgets are not balanced.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("training", training), ("validation", validation), ("test_tasks", tasks)):
        write_rows(args.output_dir / f"{name}.jsonl", rows)
    manifest = dict(
        seeds=list(SEEDS), training_rows=len(training), validation_rows=len(validation),
        test_tasks=len(tasks), test_tasks_per_horizon=dict(Counter(
            row["shortest_skill_count"] for row in tasks
        )),
        training_templates=TRAIN_RECIPES, validation_templates=VALIDATION_RECIPES,
        test_templates=TEST_RECIPES,
    )
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
