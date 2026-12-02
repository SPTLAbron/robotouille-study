"""Evaluate frozen exact-match models on matched controls and new dependencies."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

from metrics import evaluate, read_rows
from metrics_demo import write_rows
from pilot import snapshot
from planning import run_episode
from prepare import TEST_RECIPES, encode, recipe_scenario, recipe_steps, shortest_plan, trace
from skills import Skill, load_backend, skill_bindings
from train import Model, prepare_tasks, relative_names, rename_skill, score_validation, test_model
from numpy import quantile

ORDER = ("top", "base", "filling")
SEARCH = {"depth": 8, "budget": 128}


def goal(predicate, *args):
    return dict(predicate=predicate, args=list(args), ids=list(args))


def scenario_for(filling, goals):
    scenario = recipe_scenario(filling, ORDER)
    for entity in scenario["stations"] + scenario["items"] + scenario["players"]:
        entity["id"] = entity["name"]
    for key, station in zip(("base", "filling", "top"), scenario["stations"]):
        # The recipe builder lists stations by role, regardless of coordinates.
        station["id"] = key
    scenario["goal"] = goals
    scenario["goal_description"] = " and ".join(entry["predicate"] for entry in goals)
    return scenario


def place_entity(entity, x, y, level=0):
    entity.update(x=x, y=y)
    entity["stack-level"] = level


def same_length(filling):
    goals = [goal("has_item", "robot", "topbun"), dict(predicate="loc", args=["robot", "board"], ids=["robot", "base"])]
    familiar = scenario_for(filling, goals)
    prefix = recipe_steps(filling, ORDER)[:5]
    novel = scenario_for(filling, goals)
    board, _, source = novel["stations"]
    bread, ingredient, top = novel["items"]
    robot = novel["players"][0]
    robot.update(x=source["x"], y=source["y"] - 1)
    place_entity(ingredient, robot["x"], robot["y"])
    place_entity(top, board["x"], board["y"], 1)
    return (
        ("familiar_3", familiar, prefix, ("move", "retrieve", "move")),
        ("novel_3", novel, (), ("place", "move", "retrieve")),
    )


def new_dependencies(filling):
    base = goal("spread_applied", "bottombun")
    filled = goal("atop", filling, "bottombun")
    stacked = goal("atop", "topbun", filling)
    cut = goal("sandwich_cut", "bottombun")
    for pattern, goals in (
        ("cover_then_spread", [base]),
        ("cover_then_prepare_filling", [base, filled]),
        ("cover_then_assemble", [base, filled, stacked]),
        ("cover_and_split_tools", [cut]),
    ):
        scenario = scenario_for(filling, goals)
        board, _, _ = scenario["stations"]
        place_entity(scenario["items"][2], board["x"], board["y"], 1)
        if pattern == "cover_and_split_tools":
            board["predicates"].remove("knife_available")
            scenario["stations"].append(dict(
                name="table", id="knife", x=4, y=1, predicates=["knife_available"],
            ))
        yield pattern, scenario


def verified_task(load, filling, split, pattern, scenario, prefix, expected, sequence=None):
    state = load(scenario)
    bindings = skill_bindings(state)
    start = trace(state, prefix, bindings)[-1]
    plan, expansions = shortest_plan(start, bindings)
    execution = run_episode(start, plan, bindings, expansions)
    if (len(plan) != expected or not execution["goal_success"]
            or execution["invalid_skill_attempts"]):
        raise RuntimeError(f"Unexpected plan for {filling}/{pattern}: {plan}")
    if sequence and tuple(candidate.name for candidate in plan) != sequence:
        raise RuntimeError(f"Unexpected control pattern: {plan}")
    return dict(
        task=f"{filling}-{pattern}-{expected}", template=filling, split=split,
        pattern=pattern, shortest_skill_count=expected, scenario=scenario,
        reset_prefix=[encode(step) for step in prefix],
        oracle_plan=[encode(step) for step in plan],
        oracle_expansions=expansions,
    )


def make_tasks(load):
    tasks = []
    for filling in TEST_RECIPES:
        for split, scenario, prefix, sequence in same_length(filling):
            tasks.append(verified_task(load, filling, split, split, scenario, prefix, 3, sequence))
        for pattern, scenario in new_dependencies(filling):
            initial = load(scenario)
            plan, _ = shortest_plan(initial, skill_bindings(initial))
            split = "split_tools" if pattern == "cover_and_split_tools" else "new_cover"
            for horizon in (4, 6, 8):
                # Leave an optimal suffix as the task. The reset uses the
                # simulator and is hidden from the model.
                if len(plan) >= horizon:
                    tasks.append(verified_task(
                        load, filling, split, pattern, scenario, plan[:-horizon], horizon,
                    ))
    return tasks


def verify_held_out(load, prepared, prior_inputs):
    def signature(entry):
        _, state, _, goals = entry
        return tuple(snapshot(state)), frozenset(goals)

    prior = {signature(entry) for entry in prepare_tasks(
        load, read_rows(prior_inputs / "test_tasks.jsonl"),
    )}
    if prior.intersection(signature(entry) for entry in prepared):
        raise RuntimeError("A confirmation start state and goal duplicate an earlier test.")

    windows = defaultdict(dict)
    for row in read_rows(prior_inputs / "training.jsonl"):
        if row["success"] and isinstance(row["rollout"], int):
            key = tuple(row.get(name) for name in
                        ("seed", "coverage", "template", "rollout", "fixture", "knife"))
            windows[key][row["step"]] = row["skill"]
    signatures = {tuple(steps[index] for index in (0, 1, 2))
                  for steps in windows.values() if len(steps) == 3}
    for task, *_ in prepared:
        if task["split"] in {"familiar_3", "novel_3"}:
            sequence = tuple(entry["skill"] for entry in task["oracle_plan"])
            if (sequence in signatures) != (task["split"] == "familiar_3"):
                raise RuntimeError(f"Training sequence check failed for {task['task']}.")


def first_oracle_block(model, task, state, bindings):
    filling = task["template"]
    for entry in task["oracle_plan"]:
        candidate = Skill(entry["skill"], tuple(sorted(entry["arguments"].items())))
        prediction, _ = model.predict(model.project_state(snapshot(state)), candidate, filling)
        if min(prediction.eligibility_probability, prediction.success_probability) < 0.5:
            key = rename_skill(candidate, relative_names(filling, candidate))
            grounded = model.examples.get(key, ())
            reason = "no_positive_binding" if not any(label[1] for _, label in grounded) else (
                "rejected_state"
            )
            return candidate.name, reason
        state = trace(state, (candidate,), bindings)[-1]
    return "none", "none"


def paired_control(episodes):
    pairs = defaultdict(dict)
    for row in episodes:
        if row["split"] in {"familiar_3", "novel_3"}:
            key = (row["seed"], row["coverage"], row["representation"], row["template"])
            pairs[key][row["split"]] = row["goal_success"]
    by_seed = defaultdict(list)
    for key, scores in pairs.items():
        by_seed[key[0]].append(int(scores["novel_3"]) - int(scores["familiar_3"]))
    seed_gaps = [mean(gaps) for gaps in by_seed.values()]
    rng = Random(0)
    samples = [mean(rng.choices(seed_gaps, k=len(seed_gaps))) for _ in range(1000)]
    return dict(pairs=len(pairs), novel_minus_familiar=mean(seed_gaps),
                ci95=quantile(samples, [0.025, 0.975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("outputs/patterns/exact"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/confirmation"))
    parser.add_argument("--prior-inputs", type=Path, default=Path("outputs/patterns/inputs"))
    args = parser.parse_args()
    model_path = args.baseline / "models.jsonl"
    models = list(read_rows(model_path))
    if len(models) != 40 or any(row["matching"] != "exact" for row in models):
        raise ValueError("Expected 40 frozen exact-match models.")
    load = load_backend()
    tasks = make_tasks(load)
    prepared = list(prepare_tasks(load, tasks))
    verify_held_out(load, prepared, args.prior_inputs)
    predictions = list(read_rows(args.baseline / "validation_predictions.jsonl"))
    # Check restoration on the original held-out examples before applying
    # the unmodified models to the new tasks.
    validation_groups = defaultdict(list)
    for row in predictions:
        validation_groups[row["coverage"], row["seed"], row["representation"]].append(row)
    episodes = []
    oracle_blocks = Counter()
    for artifact in models:
        fields = ("coverage", "seed", "representation")
        identity = {name: artifact[name] for name in fields}
        model = Model.from_artifact(artifact)
        original = validation_groups[tuple(identity.values())]
        for old, restored in zip(original, score_validation(model, original, identity), strict=True):
            for key in ("success_probability", "eligibility_probability", "predicted_post_state",
                        "predicted_duration"):
                if json.dumps(old[key]) != json.dumps(restored[key]):
                    raise RuntimeError(f"Restored model disagrees on {key}.")
        episodes.extend(test_model(model, prepared, identity, **SEARCH))
        for task, state, bindings, _ in prepared:
            name, reason = first_oracle_block(model, task, state, bindings)
            oracle_blocks[task["split"], task["shortest_skill_count"], name, reason] += 1

    grouped = defaultdict(list)
    task_by_id = {row["task"]: row for row in tasks}
    for episode in episodes:
        key = (episode["split"], episode["shortest_skill_count"],
               task_by_id[episode["task"]]["pattern"])
        grouped[key].append(episode)
    outcomes = [
        dict(split=split, horizon=horizon, pattern=pattern, episodes=len(rows),
             solved=sum(row["goal_success"] for row in rows),
             no_plan=sum(row["planned_skills"] is None for row in rows),
             invalid=sum(row["invalid_skill_attempts"] for row in rows))
        for (split, horizon, pattern), rows in sorted(grouped.items())
    ]
    metrics = evaluate(predictions, episodes, "success_error")
    report = dict(
        frozen_models=len(models), model_sha256=sha256(model_path.read_bytes()).hexdigest(),
        search=SEARCH, tasks=len(tasks), outcomes=outcomes,
        paired_control=paired_control(episodes), rank_correlation=metrics["rank_correlation"],
        first_oracle_blocks=[
            dict(split=split, horizon=horizon, skill=skill, reason=reason, count=count)
            for (split, horizon, skill, reason), count in sorted(oracle_blocks.items())
        ],
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "test_tasks.jsonl", tasks)
    write_rows(args.output_dir / "test_episodes.jsonl", episodes)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Evaluated {len(episodes)} episodes on {len(tasks)} verified tasks.")
    print(Counter((row["split"], row["shortest_skill_count"]) for row in tasks))


if __name__ == "__main__":
    main()
