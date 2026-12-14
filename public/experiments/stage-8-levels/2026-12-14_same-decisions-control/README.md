# Weight editing against random edits that change as many decisions (J3r)

| Field | Value |
|---|---|
| Stage / date | stage 8, 2026-12-14. Follows `2026-12-13_random-edit-sizes` |
| Question | Does the agent's repair beat a random edit that changes just as many decisions? |
| Networks | the 7 repair attempts (pilot, Opus 1-3, Fable a5-a7), their final edits, all from the same unedited DDQN |
| Machine | Baruh's PC, CPU only, no training, no Claude tokens |
| Code | `run_control.py` (`prepare`, `play`, `table`), run in this order |

## Why
The old control matched the **size** of the change. Such random edits change 28-60% of the decisions and wreck the play, while the
agent's change 0.2-6.6%. So it was open whether any edit with a small effect would have helped.

## Method
Decisions are compared on 5,000 pictures from the unedited network's own play on 1-1 (20% random buttons, seed 4001), ten times more than
before. For each attempt, 20 random edits of each kind, every one fitted to the agent's share of changed decisions (within 10%):

| Kind | What it is |
|---|---|
| scattered | random weights, random changes, same number of weights as the agent; then scaled |
| structured | the agent's own changes moved to random units, inputs and signs; then scaled |
| rule | one hidden unit that never fires is rewritten to "the screen looks like picture p: press the other button". p and the unit are random, the threshold is fitted |

**Why `rule`, added before any game was played:** the fitted scattered and structured edits are tiny (often below 1% of the agent's
size) and change only near-ties. Where they change the decision, the unedited network's two values differ by 0.01-0.16 (median). For the agent it is
0.29-0.71, for `rule` 0.34-0.83. So `rule` is the fair opponent: same number of decisions, about as clear, the same trick
(an unused unit), only the place is random.

## How it will be read (fixed and pushed before the games)
- Every network plays the 30 final games (seed 1000) and the 30 practice games (seed 3000) of 1-1. All are reported.
- **An attempt passes** if the agent's final score is above at least 18 of 20 random edits of every kind, and at least 57 of all 60.
- **Verdict:** at least 6 of 7 attempts pass: shown. 4 or 5: mostly shown. Fewer: not shown.
- **Second reading, not part of the verdict:** pick the best of N random edits on the practice games, with N = the number of networks the
  agent scored, and look at its final score. This asks whether trying N times and keeping the best is enough.
- **Check first:** the unedited network and the 7 agents must replay their recorded final scores here.

## Limits known beforehand
- All attempts start from one network, so this is about repairing this network.
- The pictures come from the part of the level the unedited network reaches.
