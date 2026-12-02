"""Compare three-skill plans with a shared goal and observed action bindings."""

from collections import Counter, defaultdict
import json
from pathlib import Path

from confirm import (
    ORDER, SEARCH, first_oracle_block, goal, paired_control, scenario_for, verified_task,
)
from metrics import read_rows
from metrics_demo import write_rows
from prepare import TEST_RECIPES, recipe_steps
from skills import Skill, load_backend
from train import Model, prepare_tasks, relative_names, rename_skill, test_model

ROOT = Path("outputs/patterns")
DESTINATION = Path("outputs/matched-composition")


def grounded(entry, filling):
    candidate = Skill(entry["skill"], tuple(sorted(entry["arguments"].items())))
    return rename_skill(candidate, relative_names(filling, candidate))


def training_sequences():
    windows = defaultdict(dict)
    for row in read_rows(ROOT / "inputs/training.jsonl"):
        if row["success"] and isinstance(row["rollout"], int):
            key = tuple(row.get(field) for field in
                        ("seed", "coverage", "template", "rollout", "fixture", "knife"))
            windows[key][row["step"]] = grounded(row, row["template"])
    return {tuple(window[index] for index in range(3))
            for window in windows.values() if set(window) == {0, 1, 2}}


def tasks_for(load, filling):
    destination = dict(predicate="item_on", args=[filling, "table"], ids=[filling, "filling"])
    scenario = scenario_for(filling, [destination, goal("spread_applied", "bottombun")])
    scenario["goal_description"] = "Spread the bread and stage the filling on its table"
    recipe = recipe_steps(filling, ORDER)
    for split, prefix, sequence in (
        ("familiar_3", recipe[:5], ("retrieve", "move", "place")),
        ("novel_3", recipe[1:3], ("place", "move", "spread")),
    ):
        yield verified_task(load, filling, split, split, scenario, prefix, 3, sequence)


def main():
    load = load_backend()
    tasks = [task for filling in TEST_RECIPES for task in tasks_for(load, filling)]
    observed = training_sequences()
    names = {tuple(step.name for step in sequence) for sequence in observed}
    for task in tasks:
        sequence = tuple(grounded(entry, task["template"]) for entry in task["oracle_plan"])
        familiar = task["split"] == "familiar_3"
        if (sequence in observed) != familiar or (tuple(s.name for s in sequence) in names) != familiar:
            raise RuntimeError(f"Sequence familiarity check failed for {task['task']}.")
    prepared = list(prepare_tasks(load, tasks))
    episodes = []
    blocks = Counter()
    models = list(read_rows(ROOT / "exact/models.jsonl"))
    if len(models) != 40 or any(row["matching"] != "exact" for row in models):
        raise RuntimeError("Expected 40 saved exact-match models.")
    for row in models:
        identity = {key: row[key] for key in ("coverage", "representation", "seed")}
        model = Model.from_artifact(row)
        for task, state, bindings, _ in prepared:
            for entry in task["oracle_plan"]:
                key = grounded(entry, task["template"])
                if not any(label[1] for _, label in model.examples.get(key, ())):
                    raise RuntimeError(f"Unseen positive binding {key} for {identity}.")
            name, reason = first_oracle_block(model, task, state, bindings)
            blocks[task["split"], name, reason] += 1
        episodes.extend(test_model(model, prepared, identity, **SEARCH))
    totals = Counter((row["split"], row["goal_success"]) for row in episodes)
    by_model = defaultdict(Counter)
    for row in episodes:
        by_model[row["representation"]][row["split"], row["goal_success"]] += 1
    def results(counts):
        return {
            split: dict(solved=counts[split, True], episodes=counts[split, True] + counts[split, False])
            for split in ("familiar_3", "novel_3")
        }

    report = dict(
        results=results(totals),
        by_representation={name: results(counts) for name, counts in sorted(by_model.items())},
        paired_control=paired_control(episodes),
        oracle_blocks=[
            dict(split=split, skill=name, reason=reason, count=count)
            for (split, name, reason), count in sorted(blocks.items())
        ],
    )
    DESTINATION.mkdir(parents=True, exist_ok=True)
    write_rows(DESTINATION / "test_tasks.jsonl", tasks)
    write_rows(DESTINATION / "test_episodes.jsonl", episodes)
    data = json.dumps(report, indent=2) + "\n"
    (DESTINATION / "metrics.json").write_text(data, encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
