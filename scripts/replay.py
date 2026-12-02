"""Watch the Robotouille pilot's oracle agent in the terminal or a browser."""

import argparse
from base64 import b64encode
import json
from pathlib import Path
import sys
from time import sleep

from metrics import read_rows
from metrics_demo import shortest_plan
from pilot import load_scenarios, snapshot
from prepare import trace
from skills import Skill, dispatch, load_backend, skill_bindings, transition
from smoke import UPSTREAM


def capture_frame(state, step, description):
    facts = snapshot(state)
    robot = state.current_player.name
    location, = (args[1] for name, args in facts if name == "loc" and args[0] == robot)
    held = [args[1] for name, args in facts if name == "has_item" and args[0] == robot]
    bases = {args[1]: args[0] for name, args in facts if name == "item_on"}
    above = {args[1]: args[0] for name, args in facts if name == "atop"}

    tables = {}
    for station in sorted(args[0] for name, args in facts if name in {"istable", "isboard"}):
        stack = []
        item = bases.get(station)
        while item is not None:
            stack.append(item)
            item = above.get(item)
        tables[station] = list(reversed(stack))
    return dict(step=step, description=description, location=location, held=held, tables=tables)


def show_frame(frame, animate):
    if animate:
        print("\033[2J\033[H", end="")
    location = frame["location"]
    held = ", ".join(frame["held"]) or "nothing"
    print(f"Step {frame['step']}  {frame['description']}")
    print(f"Robot at {location} | Holding {held}")
    for station, stack in frame["tables"].items():
        marker = " <-- robot" if station == location else ""
        print(f"  {station}: {' > '.join(stack) or '(empty)'}{marker}")
    print("  Stacks read top to bottom.", flush=True)


def write_html(path, frames):
    template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    assets = {}
    directory = UPSTREAM / "assets"
    for kind in ("floorkitchen", "robot_front", "board", "table", "bottombun",
                 "topbun", "lettuce", "cheese", "onion", "tomato", "patty",
                 "chicken", "potato"):
        encoded = b64encode((directory / f"{kind}.png").read_bytes()).decode("ascii")
        assets[kind] = "data:image/png;base64," + encoded
    data = json.dumps(dict(frames=frames, assets=assets)).replace("<", chr(92) + "u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("__REPLAY_FRAMES__", data), encoding="utf-8")


def task_frames(task_id, task_file):
    task = next((row for row in read_rows(task_file) if row["task"] == task_id), None)
    if task is None:
        raise ValueError(f"Unknown test task {task_id!r} in {task_file}")

    def decode(entries):
        return [Skill(row["skill"], tuple(sorted(row["arguments"].items()))) for row in entries]

    state = load_backend()(task["scenario"])
    bindings = skill_bindings(state)
    state = trace(state, decode(task["reset_prefix"]), bindings)[-1]
    frames = [capture_frame(state, 0, f"{task_id} · Starting state")]
    for number, candidate in enumerate(decode(task["oracle_plan"]), 1):
        primitive = dispatch(state, bindings[candidate])
        if primitive is None:
            raise RuntimeError(f"Oracle skill became ineligible: {candidate}")
        action, arguments = primitive
        state = transition(state, primitive)
        description = action.get_language_description(arguments)
        if candidate.name in {"stack_bread", "cut_sandwich"}:
            description = {"stack_bread": "Stack the top bread",
                           "cut_sandwich": "Cut the assembled sandwich"}[candidate.name]
        frames.append(capture_frame(state, number, description))
    if not state.is_goal_reached() or len(frames) - 1 != task["shortest_skill_count"]:
        raise RuntimeError("Replay did not match the verified task.")
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?", choices=("accessible", "covered"),
                        default="covered")
    parser.add_argument("--task", help="replay a test task such as lettuce-4")
    parser.add_argument("--task-file", type=Path,
                        default=Path("outputs/pretraining/test_tasks.jsonl"))
    parser.add_argument("--delay", type=float, default=1.2, help="seconds per frame")
    parser.add_argument("--html", type=Path, help="export a graphical replay to this file")
    args = parser.parse_args()
    if args.delay < 0:
        parser.error("--delay must be nonnegative")

    if args.task:
        frames = task_frames(args.task, args.task_file)
        if args.html is not None:
            write_html(args.html, frames)
            print(args.html.resolve())
        else:
            for frame in frames:
                show_frame(frame, False)
            print(f"Goal reached in {len(frames) - 1} skills.")
        return

    state = dict(load_scenarios())[args.scenario]
    plan, _ = shortest_plan(state)
    animate = sys.stdout.isatty() and args.delay > 0
    frames = [capture_frame(state, 0, "Starting state")]
    if args.html is None:
        show_frame(frames[0], animate)
    for step, (action, bindings) in enumerate(plan, 1):
        if animate and args.html is None:
            sleep(args.delay)
        state.step([(action, bindings)])
        frame = capture_frame(state, step, action.get_language_description(bindings))
        frames.append(frame)
        if args.html is None:
            show_frame(frame, animate)
    if not state.is_goal_reached():
        raise RuntimeError("Replay ended without reaching the goal.")
    if args.html is not None:
        write_html(args.html, frames)
        print(args.html.resolve())
    else:
        print(f"Goal reached in {len(plan)} skills.")


if __name__ == "__main__":
    main()
