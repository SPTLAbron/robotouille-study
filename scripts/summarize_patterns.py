"""Summarize the pattern experiment from its task and prediction logs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from metrics import read_rows


def proportion(counts, key, value):
    return dict(correct=counts[key, value], total=sum(counts[key, flag] for flag in (True, False)))


def summarize(root):
    tasks = {row["task"]: row for row in read_rows(root / "inputs" / "test_tasks.jsonl")}
    training = Counter(row["skill"] for row in read_rows(root / "inputs" / "training.jsonl"))
    results = {}
    for mode in ("nearest", "exact"):
        validation = Counter()
        plans = Counter()
        horizons = Counter()
        representations = Counter()
        executed = Counter()
        rejected = Counter()
        failures = Counter()
        reports = root / mode
        for row in read_rows(reports / "validation_predictions.jsonl"):
            correct = (row["success_probability"] >= 0.5) == row["success"]
            validation[row["skill"], correct] += 1
        for row in read_rows(reports / "test_episodes.jsonl"):
            task = tasks[row["task"]]
            horizon = task["shortest_skill_count"]
            success = row["goal_success"]
            plans[(horizon, task["pattern"]), success] += 1
            horizons[horizon, success] += 1
            representations[row["representation"], success] += 1
            skills = row["planned_skills"] or []
            length = row["executed_plan_length"]
            executed.update(step["skill"] for step in skills[:length])
            if row["invalid_skill_attempts"]:
                rejected[skills[length]["skill"]] += 1
            if not success:
                reason = ("no_plan" if row["planned_skills"] is None else
                          "invalid_action" if row["invalid_skill_attempts"] else "goal_not_reached")
                failures[reason] += 1
        results[mode] = dict(
            validation={name: proportion(validation, name, True) for name in sorted(training)},
            patterns=[
                dict(horizon=horizon, pattern=pattern,
                     **proportion(plans, (horizon, pattern), True))
                for horizon, pattern in sorted({key for key, _ in plans})
            ],
            horizons={key: proportion(horizons, key, True)
                      for key in sorted({key for key, _ in horizons})},
            representations={key: proportion(representations, key, True)
                             for key in sorted({key for key, _ in representations})},
            executed_skills=dict(executed), rejected_skills=dict(rejected),
            failures=dict(failures),
        )
    return dict(training_per_skill=dict(training), runs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/patterns"))
    args = parser.parse_args()
    report = summarize(args.root)
    destination = args.root / "summary.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
