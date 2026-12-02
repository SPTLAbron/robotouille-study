# CSCI 2951X Robotouille study

**Research question.** Does held-out single-skill outcome prediction error forecast planning success on longer, unseen compositions of the same skills?

WE are studying this question in the single-agent Robotouille kitchen. The simulator and task examples are pinned as a Git submodule at `vendor/robotouille`. The study uses Robotouille's predicate state and transition engine directly.

## Set up a checkout

Run from the study repository root. Use Python 3.12.

```sh
git submodule update --init --recursive
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python scripts/smoke.py
```

The smoke check loads the stock lettuce-burger scenario, checks rejection of an invalid move, executes a valid move, and verifies that rebuilding the scenario restores its initial predicates. The vendored Gym dependency emits a maintenance notice on import. NumPy is pinned to the compatible 1.x series.

## Run the first pilot

```sh
mkdir -p outputs
.venv/bin/python scripts/pilot.py > outputs/pilot.jsonl
cat outputs/pilot.jsonl
```

The two files in `scenarios/` swap the stack order of lettuce and a bun at the same table. The robot tries the same `retrieve` skill in both cases. The script checks that the location-only inputs match, the exposed lettuce is retrieved in one primitive step, and the covered lettuce is rejected with zero steps and an unchanged state. This pilot measures a deterministic, single-step skill, so eligibility and success coincide here.

## Watch the pilot

```sh
.venv/bin/python scripts/replay.py covered
```

To watch a graphical replay in your browser on macOS, export the simulator frames and open the result.

```sh
.venv/bin/python scripts/replay.py covered --html outputs/covered-replay.html
open outputs/covered-replay.html
```

Click **Play**, or move through the frames with **Previous** and **Next**.

The terminal displays the robot's station, the item it is holding, and each table's stack after every simulator step. Use `accessible` to watch the one-skill case or `--delay 0` to print every frame at once. The replay executes the oracle plan from the pilot.

## Milestones

1. **Build a skill adapter.** Use a fixed library of parameterized scripts such as pick up, chop, stack, and unstack. Count each scripted invocation as one skill and record its duration in primitive actions. Log the pre-state, skill arguments, eligibility, success, post-state, and duration for each attempt. Define the label for an immediately rejected invocation and the handling of partial execution before collecting data.
2. **Pilot one dependency.** Construct paired scenarios with an ingredient at the same location and different preparation or top-of-stack status. Confirm a scripted skill behaves differently and that masking the corresponding predicates can make the inputs identical. Use the simulator's eligibility oracle to label attempts, and give the learned planner candidate skills without exposing the oracle's valid-action list.
3. **Build an oracle task suite.** Search the simulator's transitions over the fixed scripted skills to verify feasibility and shortest skill counts. Collect training rollouts of one to three skills. Hold out task templates and dependency configurations for validation and test, including a same-length novelty control and targets of four, six, and eight skills. Vary coverage of the chosen dependency with matched training-data budgets.
4. **Train and evaluate.** Compare full predicate state, learned features, an explicit dependency mask, and a location-only representation. Hold the data, skill library, model family, and planning budget fixed across representations in each coverage condition. Freeze models before testing. Compare held-out prediction error and failure recall with paired-task success, invalid attempts, executed plan length, and search expansions. Report rank correlations by horizon and coverage with uncertainty across at least five independent seeds.

Robotouille supplies chopping and stacking mechanics for the pilot. Spreading and cutting an assembled sandwich would need separate confirmation or extension if they become essential.

[Cornell Robotouille project](https://portal.cs.cornell.edu/robotouille/) · [Brown CSCI 2951X](https://cs.brown.edu/courses/cs2951x/#project)

## Evaluate the metrics

After generating `outputs/pilot.jsonl` as above, run the integration demo.

```sh
.venv/bin/python scripts/metrics_demo.py outputs/pilot.jsonl outputs
.venv/bin/python scripts/metrics.py outputs/pilot_predictions.jsonl outputs/pilot_episodes.jsonl > outputs/pilot_metrics.json
cat outputs/pilot_metrics.json
```

The demo supplies a fixed prediction baseline and runs the two scenarios with oracle breadth-first search over move, retrieve, and place. It checks the input and scoring pipeline. The prediction and planning results in this demo come from different methods.

For the experiment, feed the scorer held-out prediction logs and test episode logs from the same models. Each row uses `coverage`, `representation`, and `seed` to identify the trained model.

- **Prediction rows** include the observed `eligible`, `success`, `post_state`, and `duration`, along with `eligibility_probability`, `success_probability`, `predicted_post_state`, and `predicted_duration`. Provide the same nonempty `state_targets` across representations and attempts within a coverage/seed block. Represent predicates as `[name, [arguments]]`, with true predicates listed in each state. The scorer uses a 0.5 threshold for label errors, recalls unsuccessful attempts as the positive class for failure recall, computes Hamming error over state targets, and computes duration MAE in primitive steps.
- **Episode rows** include `split`, `shortest_skill_count`, `goal_success`, `invalid_skill_attempts`, `executed_plan_length`, and `search_expansions`. Use oracle shortest skill count to group tasks, count executed skills separately from rejected attempts, and count expansions when search generates successors. Give each model the same paired test tasks within its test condition.
- **Correlation** pairs each model's validation error with its test goal-success rate by shortest length, split, and coverage. By default it uses success error. Pass `--error-metric eligibility_error` or `--error-metric resulting_state_error` for sensitivity analyses. The scorer reports null for undefined recall or correlation. With at least five matched seeds it estimates a 95% percentile interval for Spearman's rho by resampling whole seed groups together. The interval is null if more than 5% of bootstrap samples are undefined.

## Prepare the full sandwich experiment

```sh
.venv/bin/python scripts/prepare.py
```

This command checks positive and negative cases for retrieve, spread, place filling, stack bread, and cut sandwich, plus move and ordinary placement. Robotouille provides movement, pickup, unstacking, and placement. The local overlay adds spreading and whole-sandwich cutting and specializes stacking for the filling and top bread. Spread and knife availability are station predicates. All current skills attempt one deterministic primitive, so eligibility and success coincide and duration is either zero or one.

The output under `outputs/pretraining/` contains training and validation skill attempts, shared predicate targets, and paired test tasks. Training uses one- to three-skill reset windows and separate failed probes. The low- and high-coverage datasets use the same number of attempts and successes per skill and seed. Coverage changes how often failures involve the targeted preparation dependencies rather than generic positioning errors. Move has no targeted preparation dependency. Each seed resamples the same training templates with replacement.

Training, validation, and test recipes use disjoint fillings and fixed layouts by split. The same-length control has a shortest horizon of three skills. The longer tests have oracle-verified horizons of four, six, and eight skills. The suite uses reset prefixes to initialize partially prepared sandwiches within one recipe family. The oracle plan, reset prefix, and oracle expansion count are evaluator data. Give the planner only the initial representation, goal, and unfiltered grounded skill candidates.

`scripts/planning.py` provides projection, bounded search over predicted transitions, and execution that emits the proposal's planning metrics. The learned representation takes fitted predicate names, which will come from training. Use the same search depth, expansion budget, candidates, and test task IDs across conditions.

## Train and evaluate skill-outcome models

```sh
.venv/bin/python scripts/prepare.py
.venv/bin/python scripts/train.py
.venv/bin/python scripts/train.py --match exact --output-dir outputs/training-exact
```

The first run fits a nearest-neighbor baseline for each representation, training coverage, and seed. Training data determines the learned predicate mask by within-binding eligibility variance reduction. Models align filling identities and use argument-relative table names. Planning uses frozen predictions, unfiltered grounded candidates, and common budgets of eight steps and 128 expansions. Each output directory contains fitted prototype tables, validation predictions, test episode traces, and the metrics report.

The exploratory exact-match run rejects unsupported projected states and mirrors the two interchangeable tables for skills with no ordinary table argument. It was added after inspecting the initial test failures. Treat its scores as exploratory until confirmed on a fresh test suite. The held-out three-skill tasks have no matched familiar-task control in this run.

## Run the three-pattern experiment

```sh
.venv/bin/python scripts/prepare_patterns.py
.venv/bin/python scripts/train.py --inputs outputs/patterns/inputs --match nearest --output-dir outputs/patterns/nearest
.venv/bin/python scripts/train.py --inputs outputs/patterns/inputs --match exact --output-dir outputs/patterns/exact
.venv/bin/python scripts/summarize_patterns.py
```

The expanded experiment trains all seven skills on balanced positive and negative attempts collected using short reset windows. The test suite verifies three distinct shortest skill sequences at each of 3, 4, 6, and 8 skills. It instantiates each pattern with three held-out fillings. Intermediate goals include spreading exposed bread and staging a filling or top bun. The sandwich-cut tasks from the earlier suite serve as comparison tasks. All seven skills occur in verified shortest test plans.

Both matching rules were fixed before running the expanded suite. Prior test results informed the stricter rule, and the sandwich-cut tasks overlap the earlier evaluation. Interpret the pooled results as a follow-up comparison. Per-pattern goal completion and per-skill validation classification accuracy are in `outputs/patterns/summary.json`.

## Evaluate the frozen models on the confirmation suite

```sh
.venv/bin/python scripts/confirm.py
```

The script loads the saved exact-match models from the three-pattern experiment without fitting again. It checks their original validation predictions, keeps the eight-skill depth and 128-expansion budget, and rejects any task that duplicates an earlier test start state and goal. The matched three-skill comparison uses the same goal and fillings with different starting states. One shortest skill sequence appeared in the training rollouts and the other did not. The longer tests introduce a top bun covering the bread and a separate tool-station stress test with a previously unseen cutting location. Some test resets start after earlier preparation, so the logged oracle plan gives the skills actually required in each episode. The report and episode logs are under `outputs/confirmation/`.
