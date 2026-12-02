"""Fit and evaluate a nearest-neighbor skill-outcome baseline."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

from metrics import evaluate, read_rows
from metrics_demo import write_rows
from pilot import snapshot
from planning import Prediction, bounded_plan, project, run_episode
from prepare import trace
from skills import Skill, load_backend, skill_bindings

REPRESENTATIONS = ("full", "learned", "incomplete", "location_only")


def atoms(value):
    return tuple(sorted((name, tuple(args)) for name, args in value))


def encode_training_row(row):
    candidate = Skill(row["skill"], tuple(sorted(row["arguments"].items())))
    names = relative_names(row["template"], candidate)
    return (
        rename(atoms(row["pre_state"]), names),
        rename_skill(candidate, names),
        row["eligible"],
        row["success"],
        rename(atoms(row["post_state"]), names),
        row["duration"],
    )


def relative_names(filling, candidate):
    names = {f"{filling}1": "filling1", f"is{filling}": "is_recipe_filling"}
    station = next((name for _, name in candidate.arguments if name.startswith("table")), None)
    if station == "table2":
        names.update(table1="table2", table2="table1")
    return names


def rename(facts, names):
    return tuple(sorted(
        (names.get(predicate, predicate), tuple(names.get(arg, arg) for arg in args))
        for predicate, args in facts
    ))


def rename_skill(candidate, names):
    return Skill(candidate.name, tuple((key, names.get(value, value))
                                      for key, value in candidate.arguments))


def select_features(examples):
    """Select predicate families by within-binding eligibility variance reduction."""
    groups = defaultdict(list)
    predicates = {name for before, *_ in examples for name, _ in before}
    for before, candidate, eligible, *_ in examples:
        groups[candidate].append((before, eligible))

    def score(name):
        reduction = 0.0
        for rows in groups.values():
            rate = sum(outcome for _, outcome in rows) / len(rows)
            partitions = defaultdict(list)
            for before, outcome in rows:
                partitions[tuple(args for predicate, args in before if predicate == name)].append(outcome)
            reduction += sum(len(part) * (sum(part) / len(part) - rate) ** 2
                             for part in partitions.values())
        return reduction

    scores = {name: score(name) for name in predicates}
    return frozenset(name for name, value in scores.items() if value > 0)


class Model:
    def __init__(self, examples, representation, match):
        self.representation = representation
        self.match = match
        self.features = select_features(examples) if representation == "learned" else None
        self.examples = defaultdict(list)
        for before, candidate, *label in examples:
            key = frozenset(self.project_state(before))
            self.examples[candidate].append((key, tuple(label)))
            if match == "exact" and all(not value.startswith("table") for _, value in candidate.arguments):
                # The two ordinary tables are interchangeable for board skills.
                swap = {"table1": "table2", "table2": "table1"}
                eligible, success, after, duration = label
                reflected = frozenset(rename(key, swap))
                self.examples[candidate].append((
                    reflected, (eligible, success, rename(after, swap), duration),
                ))
        self.predict = lru_cache(maxsize=32768)(self._predict)

    @classmethod
    def from_artifact(cls, row):
        """Restore a frozen model without fitting or augmenting examples."""
        model = cls.__new__(cls)
        model.representation = row["representation"]
        model.match = row["matching"]
        selected = row["selected_predicates"]
        model.features = frozenset(selected) if selected is not None else None
        model.examples = defaultdict(list)
        for example in row["examples"]:
            candidate = Skill(example["skill"], tuple(sorted(example["arguments"].items())))
            label = (example["eligible"], example["success"],
                     atoms(example["post_state"]), example["duration"])
            model.examples[candidate].append((frozenset(atoms(example["features"])), label))
        model.predict = lru_cache(maxsize=32768)(model._predict)
        return model

    def project_state(self, facts):
        return project(facts, self.representation, self.features)

    def _predict(self, features, candidate, filling):
        names = relative_names(filling, candidate)
        relative_candidate = rename_skill(candidate, names)
        examples = self.examples.get(relative_candidate)
        if not examples:
            # Unobserved argument bindings are conservatively rejected.
            return Prediction(0.0, 0.0, features), 0.0
        query = frozenset(rename(features, names))
        distances = [len(query ^ before) for before, _ in examples]
        closest = min(distances)
        if self.match == "exact" and closest:
            return Prediction(0.0, 0.0, features), 0.0
        neighbors = [label for distance, (_, label) in zip(distances, examples)
                     if distance == closest]
        eligibility = sum(label[0] for label in neighbors) / len(neighbors)
        success = sum(label[1] for label in neighbors) / len(neighbors)
        outcome = success >= 0.5
        compatible = [label for label in neighbors if label[1] == outcome]
        # Reuse the most frequent predicted state within the chosen outcome.
        counts = defaultdict(int)
        for label in compatible:
            counts[label[2]] += 1
        predicted = max(counts, key=counts.get)
        inverse = {value: key for key, value in names.items()}
        duration = sum(label[3] for label in neighbors) / len(neighbors)
        return Prediction(eligibility, success, rename(predicted, inverse)), duration

    def artifact(self):
        return {
            "representation": self.representation,
            "matching": self.match,
            "selected_predicates": sorted(self.features) if self.features is not None else None,
            "examples": [
                dict(skill=candidate.name, arguments=dict(candidate.arguments), features=sorted(before),
                     eligible=label[0], success=label[1], post_state=label[2], duration=label[3])
                for candidate, examples in self.examples.items()
                for before, label in examples
            ],
        }


def score_validation(model, rows, identity):
    for row in rows:
        before = atoms(row["pre_state"])
        candidate = Skill(row["skill"], tuple(sorted(row["arguments"].items())))
        prediction, duration = model.predict(model.project_state(before), candidate, row["template"])
        yield row | identity | dict(
            eligibility_probability=prediction.eligibility_probability,
            success_probability=prediction.success_probability,
            predicted_post_state=prediction.post_state, predicted_duration=duration,
        )


def prepare_tasks(load, tasks):
    for task in tasks:
        state = load(task["scenario"])
        bindings = skill_bindings(state)
        prefix = [Skill(entry["skill"], tuple(sorted(entry["arguments"].items())))
                  for entry in task["reset_prefix"]]
        initial = trace(state, prefix, bindings)[-1]
        goal_sets = [frozenset((fact.name, tuple(arg.name for arg in fact.params)) for fact in group)
                     for group in initial.goal]
        yield task, initial, bindings, goal_sets


def test_model(model, tasks, identity, depth, budget):
    for task, initial, bindings, goal_sets in tasks:
        filling = task["template"]

        def predict(features, candidate):
            return model.predict(features, candidate, filling)[0]

        def goal(facts):
            return any(group.issubset(facts) for group in goal_sets)

        before = model.project_state(snapshot(initial))
        plan, expansions = bounded_plan(before, bindings.keys(), predict, model.project_state,
                                        goal, max_depth=depth, budget=budget)
        yield identity | {
            key: task[key] for key in ("task", "template", "split", "shortest_skill_count")
        } | run_episode(initial, plan, bindings, expansions) | dict(
            planned_length=None if plan is None else len(plan),
            planned_skills=None if plan is None else [
                dict(skill=candidate.name, arguments=dict(candidate.arguments)) for candidate in plan
            ],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("outputs/pretraining"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/training"))
    parser.add_argument("--match", choices=("nearest", "exact"), default="nearest")
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--budget", type=int, default=128)
    args = parser.parse_args()
    if args.depth < 1 or args.budget < 1:
        parser.error("Search depth and budget must be positive.")

    validation = list(read_rows(args.inputs / "validation.jsonl"))
    tasks = list(prepare_tasks(load_backend(), read_rows(args.inputs / "test_tasks.jsonl")))
    training = defaultdict(list)
    for row in read_rows(args.inputs / "training.jsonl"):
        training[row["coverage"], row["seed"]].append(encode_training_row(row))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions, episodes, models = [], [], []
    for (coverage, seed), examples in sorted(training.items()):
        for representation in REPRESENTATIONS:
            identity = dict(coverage=coverage, seed=seed, representation=representation)
            model = Model(examples, representation, args.match)
            predictions.extend(score_validation(model, validation, identity))
            results = list(test_model(model, tasks, identity, args.depth, args.budget))
            episodes.extend(results)
            models.append(identity | model.artifact())
        print(f"Evaluated four models for coverage={coverage}, seed={seed}.", flush=True)

    write_rows(args.output_dir / "models.jsonl", models)
    write_rows(args.output_dir / "validation_predictions.jsonl", predictions)
    write_rows(args.output_dir / "test_episodes.jsonl", episodes)
    report = evaluate(predictions, episodes, "success_error")
    report["matching"] = args.match
    report["search"] = dict(depth=args.depth, budget=args.budget)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(f"Saved {len(models)} models, {len(predictions)} predictions, and {len(episodes)} episodes.")


if __name__ == "__main__":
    main()
