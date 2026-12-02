"""Bounded search on model predictions and execution against Robotouille."""

from collections import deque
from dataclasses import dataclass

from pilot import snapshot
from skills import ACCESSIBILITY, LOCATION, dispatch, transition


@dataclass(frozen=True)
class Prediction:
    eligibility_probability: float
    success_probability: float
    post_state: tuple


def project(facts, representation, learned_features=None):
    if representation == "full":
        return tuple(facts)
    if representation == "incomplete":
        return tuple(fact for fact in facts if fact[0] not in ACCESSIBILITY)
    if representation == "location_only":
        return tuple(fact for fact in facts if fact[0] in LOCATION)
    if representation == "learned" and learned_features is not None:
        return tuple(fact for fact in facts if fact[0] in learned_features)
    raise ValueError("Expected a known representation and fitted features for learned mode.")


def bounded_plan(initial, candidates, predict, project_state, goal, *, max_depth, budget):
    """Search using only supplied features, candidates, and predicted transitions.

    predict(features, skill) returns a Prediction over common target predicates.
    goal(post_state) checks goal predicates in that common target space.
    """
    candidates = tuple(candidates)
    frontier = deque([(initial, ())])
    seen = {initial}
    expansions = 0
    while frontier and expansions < budget:
        features, plan = frontier.popleft()
        if len(plan) >= max_depth:
            continue
        expansions += 1
        for candidate in candidates:
            prediction = predict(features, candidate)
            if min(prediction.eligibility_probability, prediction.success_probability) < 0.5:
                continue
            next_plan = (*plan, candidate)
            if goal(prediction.post_state):
                return next_plan, expansions
            successor = project_state(prediction.post_state)
            if successor not in seen:
                seen.add(successor)
                frontier.append((successor, next_plan))
    return None, expansions


def run_episode(state, plan, bindings, expansions):
    """Execute an open-loop plan, recording the first rejected invocation."""
    executed = 0
    invalid = 0
    for candidate in plan or ():
        if state.is_goal_reached():
            break
        primitive = dispatch(state, bindings[candidate])
        if primitive is None:
            invalid += 1
            break
        state = transition(state, primitive)
        executed += 1
    return dict(goal_success=state.is_goal_reached(), invalid_skill_attempts=invalid,
                executed_plan_length=executed, search_expansions=expansions,
                final_state=snapshot(state))
