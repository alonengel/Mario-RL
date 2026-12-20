# Weight editing against random edits that change as many decisions (J3r)

| Field | Value |
|---|---|
| Stage / date | stage 8, 2026-12-14. Follows `2026-12-13_random-edit-sizes` |
| Question | Does the agent's repair beat a random edit that changes just as many decisions? |
| Networks | the 7 repair attempts (pilot, Opus 1-3, Fable a5-a7), their final edits, all from the same unedited DDQN |
| Machine | Baruh's PC, CPU only, no training, no Claude tokens |
| Code | `run_control.py` (`prepare`, `play`, `table`), run in this order |

## Result: shown, 7 of 7 attempts pass

Gain over the unedited network (1104.5) on the 30 final games of 1-1. Random columns: mean of 20 edits.

| Attempt | Decisions changed | Agent | scattered | structured | rule | Best of 60 | Below the agent | Best of N by practice |
|---|---|---|---|---|---|---|---|---|
| Fable pilot | 2.4% | **+180** | +33 | −17 | −31 | +134 | 60 of 60 | −5 (N = 1) |
| Opus 1 | 2.6% | **+131** | +41 | −5 | −25 | +139 | 59 of 60 | +55 (N = 6) |
| Opus 2 | 1.6% | **+202** | +50 | +13 | −31 | +132 | 60 of 60 | +21 (N = 4) |
| Opus 3 | 2.2% | **+183** | +13 | +34 | +9 | +247 | 59 of 60 | +88 (N = 7) |
| Fable a5 | 11.1% | **+429** | −0 | −4 | −204 | +194 | 60 of 60 | +49 (N = 6) |
| Fable a6 | 2.9% | **+208** | +57 | −28 | −5 | +142 | 60 of 60 | +54 (N = 5) |
| Fable a7 | 4.5% | **+350** | +26 | +7 | −104 | +137 | 60 of 60 | +24 (N = 7) |

- **The agent's edit beats 418 of the 420 random edits** that change just as many decisions. The two exceptions are one scattered edit in
  Opus 1 (+139 against +131) and one random rule in Opus 3 (+247 against +183).
- **On average random edits of this effect do not help** (140 of each kind): scattered +31 on the final games but −7 on the practice games,
  structured +0 and −13, rule −56 and −60.
- **Trying N times and keeping the best does not explain the gain either:** it would give +21 to +88 for the six full attempts, the agents got +131 to +429.
- **So the gain comes from which decisions are changed, and to what.** This closes the gap left by `2026-12-13_random-edit-sizes`.
- **Checks:** the unedited network and all 7 agents replay their recorded final scores; 428 networks x 60 games, none missing.
- **Limits:** all comparisons share 30 final games and one starting network, so 418 of 420 is not 420 independent tests. The gain of one
  attempt has a standard error of 46-130 points. A `rule` is one unit that pushes one way; the agents' edits use 1-8 units, and four of the seven change
  decisions in both directions.
- **Level 1-1 only.** The agents' edits did not help on 1-2 or on the 7 test levels. On 1-3 the three Fable edits reached about 558 against 374; this control was
  not run there.
- **Reviewed 2026-12-15** by a second agent: shares recomputed for all 428 networks, the rule edits replayed, all table numbers reproduced.

Files: `summary.json`, `results.csv` (every network: changed share, how clear the changed decisions were, both scores). Networks and games:
`A:\mario-rl\runs\weight-editing\2026-12-14_j3r-same-decisions`. `prepare` is not bit-identical between runs (multi-threaded sums), so the saved
networks are the record.

## Why
The old control matched the **size** of the change. Such random edits usually change 28-60% of the decisions (12 of 14) and wreck the play, while the
agent's change 0.2-6.6% on the old 500 pictures (1.6-11.1% on the 5,000 used here). So it was open whether any edit with a small effect would have helped.

## Method
Decisions are compared on 5,000 pictures from the unedited network's own play on 1-1 (20% random buttons, seed 4001), ten times more than
before. For each attempt, 20 random edits of each kind, every one fitted to the agent's share of changed decisions (within 10%):

| Kind | What it is |
|---|---|
| scattered | random weights, random changes, same number of weights as the agent; then scaled |
| structured | the agent's own changes moved to random units, inputs and signs; then scaled |
| rule | one hidden unit that never fires is rewritten to "the screen looks like picture p: press the other button". p and the unit are random, the threshold is fitted |

**Why `rule`, added before any game was played:** most fitted scattered and structured edits are tiny (170 of 280 below 1% of the agent's
size, 40 larger than it) and change mainly near-ties. Where they change the decision, the unedited network's two values differ by 0.01-0.16 (median). For the agent it is
0.29-0.71, for `rule` 0.34-0.83. So `rule` is the fair opponent: same number of decisions, about as clear, the same trick
(an unused unit), but the situation and the direction are random.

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
