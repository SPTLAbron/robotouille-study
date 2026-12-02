"""Score held-out skill attempts and planning episodes from JSON Lines."""

import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean

from numpy import quantile

from scipy.stats import spearmanr


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error


def binary_error(rows, actual, probability):
    errors = []
    for row in rows:
        prediction = row[probability]
        if not isfinite(prediction) or not 0 <= prediction <= 1:
            raise ValueError(f"{probability} must be between zero and one.")
        errors.append((prediction >= 0.5) != row[actual])
    return mean(errors)


def prediction_metrics(rows):
    failures = [row for row in rows if not row["success"]]
    return {
        "attempts": len(rows),
        "eligibility_error": binary_error(rows, "eligible", "eligibility_probability"),
        "success_error": binary_error(rows, "success", "success_probability"),
        "failure_count": len(failures),
        "failure_recall": mean(row["success_probability"] < 0.5 for row in failures)
        if failures else None,
        "resulting_state_error": mean(state_error(row) for row in rows),
        "duration_mae": mean(abs(row["predicted_duration"] - row["duration"]) for row in rows),
    }


def state_error(row):
    def atoms(field):
        return {tuple([name, *args]) for name, args in row[field]}

    universe = atoms("state_targets")
    actual = atoms("post_state")
    predicted = atoms("predicted_post_state")
    if not universe or (actual | predicted) - universe:
        raise ValueError("Provide a nonempty common state target set containing both states.")
    return len(actual ^ predicted) / len(universe)


def planning_metrics(rows):
    return {
        "episodes": len(rows),
        "goal_success_rate": mean(row["goal_success"] for row in rows),
        "invalid_skill_attempts_mean": mean(row["invalid_skill_attempts"] for row in rows),
        "invalid_skill_attempts_total": sum(row["invalid_skill_attempts"] for row in rows),
        "executed_plan_length_mean": mean(row["executed_plan_length"] for row in rows),
        "search_expansions_mean": mean(row["search_expansions"] for row in rows),
    }


def grouped(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def rank_correlation(values):
    errors, rates = zip(*values)
    if len(set(errors)) < 2 or len(set(rates)) < 2:
        return None
    return float(spearmanr(errors, rates).statistic)


def seed_interval(by_seed):
    if len(by_seed) < 5:
        return None
    seed_groups = list(by_seed.values())
    rng = Random(0)
    draws = []
    for _ in range(1000):
        sample = rng.choices(seed_groups, k=len(seed_groups))
        rho = rank_correlation([pair for group in sample for pair in group])
        if rho is not None:
            draws.append(rho)
    if len(draws) < 950:
        return None
    return quantile(draws, [0.025, 0.975]).tolist()


def evaluate(predictions, episodes, error_metric):
    model_fields = ("coverage", "representation", "seed")
    plan_fields = ("shortest_skill_count", "split", *model_fields)
    stored_targets = {}
    for row in predictions:
        target_key = (row["coverage"], row["seed"])
        targets = {tuple([name, *args]) for name, args in row["state_targets"]}
        if stored_targets.setdefault(target_key, targets) != targets:
            raise ValueError("State targets must match across attempts and representations.")

    prediction_by_model = {
        key: prediction_metrics(rows)
        for key, rows in grouped(predictions, model_fields).items()
    }
    planning = []
    pairs = defaultdict(lambda: defaultdict(list))
    for key, rows in sorted(grouped(episodes, plan_fields).items()):
        length, split, coverage, representation, seed = key
        scores = planning_metrics(rows)
        planning.append(dict(zip(plan_fields, key)) | scores)
        model = prediction_by_model.get((coverage, representation, seed))
        if model is not None:
            pairs[length, split, coverage][seed].append((model[error_metric], scores["goal_success_rate"]))

    correlations = []
    for (length, split, coverage), by_seed in sorted(pairs.items()):
        values = [pair for group in by_seed.values() for pair in group]
        rho = rank_correlation(values)
        correlations.append({
            "shortest_skill_count": length, "split": split, "coverage": coverage,
            "prediction_metric": error_metric, "matched_models": len(values),
            "spearman_rho": rho,
            "seed_count": len(by_seed),
            "spearman_rho_ci95": seed_interval(by_seed) if rho is not None else None,
        })

    return {
        "prediction": [
            dict(zip(model_fields, key)) | scores
            for key, scores in sorted(prediction_by_model.items())
        ],
        "planning": planning,
        "rank_correlation": correlations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("--error-metric", default="success_error",
                        choices=("success_error", "eligibility_error", "resulting_state_error"))
    args = parser.parse_args()
    report = evaluate(list(read_rows(args.predictions)), list(read_rows(args.episodes)),
                      args.error_metric)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
