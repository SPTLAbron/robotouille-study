# CSCI 2951X Robotouille study

**Research question.** Does held-out single-skill outcome prediction error forecast planning success on longer, unseen compositions of the same skills?

Sai Pranav Theerthala and Smrita Pandey are studying this question in the single-agent Robotouille kitchen. The simulator and task examples are pinned as a Git submodule at `vendor/robotouille`. The study uses Robotouille's predicate state and transition engine directly, with a Python 3.12 virtual environment and no graphical renderer or LLM credentials.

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

## Milestones

1. **Build a skill adapter.** Use a fixed library of parameterized scripts such as pick up, chop, stack, and unstack. Count each scripted invocation as one skill and record its duration in primitive actions. Log the pre-state, skill arguments, eligibility, success, post-state, and duration for each attempt. Define the label for an immediately rejected invocation and the handling of partial execution before collecting data.
2. **Pilot one dependency.** Construct paired scenarios with an ingredient at the same location and different preparation or top-of-stack status. Confirm a scripted skill behaves differently and that masking the corresponding predicates can make the inputs identical. Use the simulator's eligibility oracle to label attempts, and give the learned planner candidate skills without exposing the oracle's valid-action list.
3. **Build an oracle task suite.** Search the simulator's transitions over the fixed scripted skills to verify feasibility and shortest skill counts. Collect training rollouts of one to three skills. Hold out task templates and dependency configurations for validation and test, including a same-length novelty control and targets of four, six, and eight skills. Vary coverage of the chosen dependency with matched training-data budgets.
4. **Train and evaluate.** Compare full predicate state, learned features, an explicit dependency mask, and a location-only representation. Hold the data, skill library, model family, and planning budget fixed across representations in each coverage condition. Freeze models before testing. Compare held-out prediction error and failure recall with paired-task success, invalid attempts, executed plan length, and search expansions. Report rank correlations by horizon and coverage with uncertainty across at least five independent seeds.

Robotouille supplies chopping and stacking mechanics for the pilot. Spreading and cutting an assembled sandwich would need separate confirmation or extension if they become essential.

[Cornell Robotouille project](https://portal.cs.cornell.edu/robotouille/) · [Brown CSCI 2951X](https://cs.brown.edu/courses/cs2951x/#project)
