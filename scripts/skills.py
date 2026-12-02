"""Scripted sandwich skills backed by Robotouille's transition engine."""

from copy import copy
from dataclasses import dataclass
import json
import sys

from pilot import snapshot
from smoke import DOMAIN, UPSTREAM


SKILLS = {
    "move": ("move",),
    "retrieve": ("pick-up-item", "unstack"),
    "place": ("place-item",),
    "spread": ("spread",),
    "place_filling": ("place-filling",),
    "stack_bread": ("stack-bread",),
    "cut_sandwich": ("cut-sandwich",),
}
LOCATION = {"loc", "item_at", "has_item"}
ACCESSIBILITY = {"clear", "atop", "item_on", "station_empty"}


@dataclass(frozen=True, order=True)
class Skill:
    name: str
    arguments: tuple


def rule(predicate, *params, truth=True):
    return {"predicate": predicate, "params": list(params), "is_true": truth}


def action(name, preconditions, effects):
    return dict(name=name, precons=preconditions, immediate_fx=effects,
                sfx=[], language_description=name)


def domain_definition():
    """Keep native movement and handling, adding sandwich-specific rules."""
    domain = json.loads(DOMAIN.read_text(encoding="utf-8"))
    definitions = {entry["name"]: entry for entry in domain["action_defs"]}
    for name, kind in (
        ("spread_supply", "station"), ("knife_available", "station"),
        ("isfilling", "item"), ("spread_applied", "item"), ("sandwich_cut", "item"),
    ):
        domain["predicate_defs"].append(dict(
            name=name, param_types=[kind], language_descriptors={"0": "{0} " + name},
        ))
    stack = definitions["stack"]
    location = rule("loc", "p1", "s1")
    base = rule("isbottombun", "i1")
    at_base = rule("item_at", "i1", "s1")
    native = [definitions[name] for name in ("move", "pick-up-item", "unstack", "place-item")]
    domain["action_defs"] = native + [
        action("spread", [
            location, base, at_base, rule("clear", "i1"), rule("nothing", "p1"),
            rule("spread_supply", "s1"), rule("spread_applied", "i1", truth=False),
        ], [rule("spread_applied", "i1")]),
        action("place-filling", stack["precons"] + [
            rule("isfilling", "i1"), rule("isbottombun", "i2"), rule("spread_applied", "i2"),
        ], stack["immediate_fx"]),
        action("stack-bread", stack["precons"] + [
            rule("istopbun", "i1"), rule("isfilling", "i2"),
            rule("atop", "i2", "i3"), rule("isbottombun", "i3"),
        ], stack["immediate_fx"]),
        action("cut-sandwich", [
            location, base, at_base, rule("nothing", "p1"), rule("knife_available", "s1"),
            rule("isfilling", "i2"), rule("istopbun", "i3"),
            rule("atop", "i2", "i1"), rule("atop", "i3", "i2"), rule("clear", "i3"),
            rule("spread_applied", "i1"), rule("sandwich_cut", "i1", truth=False),
        ], [rule("sandwich_cut", "i1")]),
    ]
    return domain


def load_backend():
    if not DOMAIN.is_file():
        raise RuntimeError("Run git submodule update --init --recursive first.")
    sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / "robotouille")]
    from env import build_state
    from environments.env_generator.builder import build_objects

    domain = domain_definition()

    def load(scenario):
        _, entities = build_objects(scenario)
        return build_state(domain, entities)

    return load


def skill_bindings(state):
    """Group grounded primitives by public skill and arguments before filtering."""
    by_name = {action.name: (action, bindings) for action, bindings in state.actions.items()}
    grouped = {}
    for name, primitives in SKILLS.items():
        for primitive in primitives:
            action_def, bindings = by_name[primitive]
            for args in bindings:
                # The support below a retrieved item is chosen by the script.
                parameters = ("i1", "s1") if name == "retrieve" else (
                    parameter for parameter in sorted(args) if parameter != "p1"
                )
                key = Skill(name, tuple((param, args[param].name) for param in parameters))
                grouped.setdefault(key, []).append((action_def, args))
    return dict(sorted(grouped.items()))


def dispatch(state, bindings):
    return next(((action_def, args) for action_def, args in bindings
                 if action_def.is_valid(state, args)), None)


def transition(state, primitive):
    # These actions have immediate effects only and never add/remove objects.
    successor = copy(state)
    successor.predicates = state.predicates.copy()
    successor.special_effects = []
    successor.step([primitive])
    return successor


def attempt(state, skill, bindings, targets):
    primitive = dispatch(state, bindings)
    before = snapshot(state)
    after = snapshot(transition(state, primitive)) if primitive else before
    return dict(
        skill=skill.name, arguments=dict(skill.arguments), pre_state=before,
        location_only_pre_state=[fact for fact in before if fact[0] in LOCATION],
        incomplete_pre_state=[fact for fact in before if fact[0] not in ACCESSIBILITY],
        eligible=primitive is not None, success=primitive is not None,
        post_state=after, duration=int(primitive is not None),
        state_targets=targets,
    )
