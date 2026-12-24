# Final talk: 15 minutes, slide by slide

Stage: stage-5-report · Author: Baruh (agent) · Rewritten 2026-12-15, updated 2026-12-20 to match the report draft
(stages 1–10). The earlier version (2026-11-24, stages 1–4 only) is in git at `b5dc051`. · Status: **draft** ·
How to turn this into a deck: [`README.md`](README.md)

Rules for this file:
- Every number is in the report (`../sections/`) or in the record named under **Source**. Change the report first,
  then this file.
- Charts are drawn from the numbers written on the slide; the existing report figures are named where they fit.
- Clips are **not in git**. They exist already (see "Clips" below). No live training and no live emulator in the room.
- The final deck goes to `public/submissions/` only after Baruh or Michelle approves (🔒).
- Still open, marked `[[TBD]]`: talk date, who presents which block, final commit hash.

**The story in one line:** which algorithm wins depends on the settings; what the agent *sees* decides whether it copes
with a new level; and a language model can repair, or even write, a network that plays.

## Time budget

| # | Slide | Block | Minutes | Cumulative |
|---|---|---|---|---|
| 1 | Title and the three questions | A | 0.50 | 0.50 |
| 2 | Why Mario is hard | A | 0.75 | 1.25 |
| 3 | The problem as an MDP | A | 1.25 | 2.50 |
| 4 | Two algorithms: Double DQN and PPO | A | 1.00 | 3.50 |
| 5 | A fair test | B | 1.00 | 4.50 |
| 6 | First answer: Double DQN is ahead | B | 1.00 | 5.50 |
| 7 | Better answer: it depends on the settings | B | 1.25 | 6.75 |
| 8 | On a new level, every picture agent trained on 1-1 fails | C | 1.25 | 8.00 |
| 9 | A black sky is enough to break an agent | C | 0.75 | 8.75 |
| 10 | What helps on new levels: a map of objects | C | 1.50 | 10.25 |
| 11 | A good state makes the future predictable | D | 1.00 | 11.25 |
| 12 | A language model repairs our network | D | 1.50 | 12.75 |
| 13 | A language model writes a network from zero | D | 1.00 | 13.75 |
| 14 | Conclusions and limits | D | 1.25 | 15.00 |
| | **Total** | | **15.00** | |
| B1–B12 | Backup slides (questions only, not timed) | | 0 | |

Four speakers, one block each (A 3.50, B 3.25, C 3.50, D 4.75 min): [[TBD: who takes which block]]. Rehearse to 14:00.
If time runs short, cut slide 11 first (it becomes a backup slide).

## Clips
Each clip is the median of that agent's 30 test games, so it shows typical play, not the best game. They are on Baruh's
PC in `A:\mario-rl\runs\talk\clips\`; copy them next to the deck and onto a USB stick.

| Clip | Shows | Length | Slide |
|---|---|---|---|
| `random.mp4` | random play on 1-1, dies at 722 | 11 s | 2 |
| `ppo.mp4` | a strong PPO agent on 1-1, reaches 1,782 | 17 s | 8 |
| `ppo12.mp4` | the same agent on 1-2, dies at 179 | 2 s | 8 |
| `fable.mp4` | the DDQN repaired by a language model, reaches 1,531 | 15 s | 12 (optional) |
| `zero.mp4` | the network written from zero, reaches the flag | 36 s | 13 |
| `b12warp.mp4` | the first Opus network, takes the warp pipe, reaches the flag | 21 s | 13 (optional) |

---

## Slide 1: Title and the three questions (0:30)
**On the slide**
- *Learning to Play Super Mario Bros: Comparing RL Algorithms, Reward Functions, and Generalization*
- Baruh, Michelle, Alon, Ori · Introduction to Reinforcement Learning (214.3704), University of Haifa · [[TBD: talk date]]
- 1. Which algorithm learns level 1-1 better? 2. Does a better reward help? 3. Does it carry over to new levels?

**Figure:** one frame of level 1-1.

**Speaker notes:** Read the three questions. Then: "The third one turned out to be the hard one, and it led us to change
what the agent sees."

**Source:** report "Overview".

---

## Slide 2: Why Mario is hard (0:45)
**On the slide**
- The agent sees only the screen
- The flag is far away: about 3,160 pixels
- One mistake ends the game
- Random play gets to 845 on average

**Figure:** clip `random.mp4`.

**Speaker notes:** While the clip plays: "This is random play. It is our zero line. Whenever we show a score, compare it
with 845." Score = how far Mario gets, averaged over 30 games.

**Source:** report "The non-learning floor" (844.6); flag at 3,161.

---

## Slide 3: The problem as an MDP (1:15)
**On the slide**

| Part | In our project |
|---|---|
| State | the last 4 screens, gray, 84 × 84 |
| Actions | run right, or run right + jump |
| Reward | progress to the right, minus time, minus dying |
| Transition | deterministic: same state, same action, same result |
| Discount γ | 0.9 for DDQN, 0.99 for PPO |
| Train / test | level 1-1 / level 1-2 |

**Figure:** screen → gray → 84 × 84 → stack of 4.

**Speaker notes:** Why 4 screens: one picture does not show speed. Strictly this is still a POMDP, because enemy timers are
hidden. Two actions mean that one state has at most two next states. We come back to that on slide 11. We judge by distance
and by reaching the flag, not by the reward.

**Source:** report "Problem formulation"; `public/project/src/baseline_ddqn/env.py`.

---

## Slide 4: Two algorithms: Double DQN and PPO (1:00)
**On the slide**

| | Double DQN | PPO |
|---|---|---|
| Learns | the value of each action | the policy itself |
| Data | replays old experience | only fresh experience, 8 games at once |
| Key idea | one network picks the next action, another scores it | small, clipped policy updates |

- Same network body, about 1.69 million weights

**Figure:** one shared CNN with two different heads.

**Speaker notes:** One value-based and one policy-gradient method, both from the course. Double DQN fixes the overestimation
that comes from taking a max over noisy values (van Hasselt et al., 2016). PPO's clip keeps each update close to the old
policy (Schulman et al., 2017).

**Source:** report "Algorithms".

---

## Slide 5: A fair test (1:00)
**On the slide**
- Same game, same network body, same 1 million steps, 3 seeds each
- Scored on 30 games with small random disturbances
- The rule for the score was fixed before the runs
- Random play gets the same disturbances: 662 becomes 845

**Figure:** two bars: random play in plain games 662, with the test's disturbances 845.

**Speaker notes:** The game is deterministic, so without disturbances a fixed policy plays one identical game 30 times. The
disturbances: up to 30 random start steps, and 5% random buttons. They help random play too. PPO's first score, 793, looks
like learning against 662, and like nothing against 845. Every run can be repeated with one command.

**Source:** report "Evaluation protocol", "The non-learning floor", "Comparison with prior work".

---

## Slide 6: First answer: Double DQN is ahead (1:00)
**On the slide**
- Double DQN **1,176** · PPO **793** · random 845
- Every DDQN seed beats every PPO seed
- A shaped reward: no detectable difference for either algorithm

**Figure:** `fig_stage2_node.png`, or a dot per seed: DDQN 1,192 / 1,077 / 1,259; PPO 636 / 1,029 / 715; line at 845.

**Speaker notes:** Difference +383, 95% interval +153 to +570. This answers question 2 as well: we replaced the reward with
our own, with a bonus for the flag and a penalty for dying and standing still. DDQN changed by −185 and PPO by −12, both
inside the noise between runs. With 3 seeds, effects under about 240 to 330 cannot be seen. No reward hacking was flagged.

**Source:** report tables "Stage 2" and "Stage 3".

---

## Slide 7: Better answer: it depends on the settings (1:15)
**On the slide**

| Change | Before → after on 1-1 |
|---|---|
| PPO: normalise the reward (from the unscaled reward) | 638 → **1,863** |
| PPO: γ = 0.9 and smaller minibatches | 793 → **1,922** |
| DDQN: 3-step returns + dueling | 1,176 → **1,771** |

- On 5 fresh seeds the two algorithms **tie**: DDQN 1,775 · PPO 1,735

**Figure:** the table as a before/after chart.

**Speaker notes:** With the raw reward every PPO run collapsed into one action. Normalising the reward fixed that. A lower
discount means caring about the next few jumps, and it helped PPO in all six settings we tried. 1,922 is the best of 12
settings, so it is optimistic. That is why we retrained the winners on five new seeds, and there they tie. If asked: an exact
rerun of the main DDQN gave 849, so 1,176 was a good draw.

**Source:** report "Novelty", table "All main agents on 1-1", "Later settings and longer training".

---

## Slide 8: On a new level, every picture agent trained on 1-1 fails (1:15)
**On the slide**

| Agent | 1-1 (trained) | 1-2 (new) |
|---|---|---|
| Double DQN | 1,122 | 448 |
| PPO, normalised reward | 1,740 | 368 |
| PPO, γ = 0.9 | 1,912 | 412 |
| Random play | 845 | **648** |

- All of them are **worse than random** on 1-2

**Figure:** clips `ppo.mp4`, then `ppo12.mp4`.

**Speaker notes:** Play the two clips one after the other: the same agent, two levels. On 1-2 it dies at the first pair of
enemies. Being good on 1-1 did not help. Our main PPO simply held "right + jump" in 86 of 90 games there. The 1-1 numbers here are
the final networks, so they differ a little from the last slide.

**Source:** report "Zero-shot generalization", table "All main agents on 1-1", "Looks or layout?".

---

## Slide 9: A black sky is enough to break an agent (0:45)
**On the slide**
- Same level 1-1, same enemies. Only the sky is black.
- DDQN 1,122 → **546** · PPO 1,912 → **775** · random 845
- 4 of 5 groups of agents fell to about random play or below

**Figure:** the two frames side by side (`public/experiments/stage-7-innovation/2026-12-07_b0-recolor/sample_frames.png`).

**Speaker notes:** The agents learned what 1-1 looks like, not what an enemy is. The exception is PPO with normalised reward: it
fell from 1,740 to 1,206, still above random, and yet it fails on 1-2. So the look explains part of the problem, not all of it.

**Source:** record `stage-7-innovation/2026-12-07_b0-recolor`.

---

## Slide 10: What helps on new levels: a map of objects (1:30)
**On the slide**
- 22 levels for training, 7 other levels only for the test
- Score on the 7 new levels, where random play = 1.00:

| PPO, 10 million steps | New levels |
|---|---|
| Picture, trained on 1-1 only | 1.07 |
| Picture, trained on 22 levels | 1.21 |
| **Map of objects, trained on 22 levels** | **1.75** |

**Figure:** a game screen next to its 13 × 16 map (empty, solid, enemy, Mario); bars for the three scores with a line at 1.00.

**Speaker notes:** We split the levels before seeing any result. The map looks the same in every level, whatever the colours. Every map
run beat every picture run trained on the same 22 levels. More levels alone are not proven to help: our rule asked every
22-level run to beat every 1-1 run, and one missed narrowly (1.131 against 1.138). Be open about the catch: the map is read from the game's
memory. It shows how much a good state is worth. It does not show that pictures cannot work.

**Source:** report table "Training on many levels and reading a map".

---

## Slide 11: A good state makes the future predictable (1:00)
**On the slide**
- No network: group game states into cells, count what follows what, solve with **value iteration**

| Size of the cells | Next cells per action | Score on 1-1 |
|---|---|---|
| Coarse | about 4 | 485 |
| Medium | 2.9–3.0 | 2,349 |
| Fine | 2.3–2.4 | **2,606** |

**Figure:** the table as a line: fewer possible next cells, higher score.

**Speaker notes:** In the real game an action has exactly one next state. The closer our cells come to that, the better the plan.
This is the Bellman equation from the course, solved exactly. It reads game memory and memorises 1-1, so it is not a race
against the pixel agents. Same idea with a network: 32 numbers trained to predict the next state were the best small code on
average (backup B7).

**Source:** report "Planning on a small state space".

---

## Slide 12: A language model repairs our network (1:30)
**On the slide**
- Claude got our DDQN's weights and a scoring tool. No training, no gradients.
- 1-1: **1,105 → 1,433** (average of 3 attempts by Fable 5.2)
- Is it luck? 420 random edits that change as many decisions: **−8** on average
- The AI's edit beat **418 of 420**

**Figure:** all 420 random edits as dots, the AI's 7 edits as larger marks (data: `results.csv` of the record).

**Speaker notes:** The idea comes from a recent MIT blog post (Takehi et al., 2026). All 7 attempts improved 1-1, by 131 to 429,
counting Opus 5.5 and a short pilot. The random edits are the important part: they change just as many decisions, so what matters is *which*
decisions change. Limits: one starting network, one level, the same 30 games. On 1-2 the repair did not help.

**Source:** report table "Weight editing on 1-1"; record `stage-8-levels/2026-12-14_same-decisions-control`.

---

## Slide 13: A language model writes a network from zero (1:00)
**On the slide**
- All weights start at 0. The AI writes them by hand and the network reads the map.
- Same two buttons as our agents: **65 of 90 games reach the flag** (3 attempts)

| Reads the map, 2 buttons | 1-1 | 7 new levels, distance |
|---|---|---|
| Written by Fable 5.2 (mean of 3) | **2,765** | **783** |
| Our three simple rules | 1,891 | 713 |
| Trained DDQN | 2,264 | 517 |
| Random play | 845 | 407 |

- With 12 buttons, Opus 5.5 (2 attempts) takes the **warp pipe**: 57 of 60 games reach the flag

**Figure:** clip `zero.mp4`. Optional: `b12warp.mp4`, the warp pipe (21 s; if both are too long, show only the pipe).

**Speaker notes:** Talk over the clip. Inside are readable rules, such as "edge of a pit ahead: press jump". All attempts beat the bar we had fixed
before: our three rules. Say the limits out loud: the model was told the rules of the game and knows Mario already. The warp pipe shows it best: one of the two
Opus sessions wrote down where the pipe is and where it leads before it had seen a single game; the other planned it after its first 30 games. Fable's three attempts with
12 buttons did not use it: 2,759 on average. If asked: a third Opus session was planned, but the model's own safety filter stopped it, and four more tries, before they wrote anything. On new levels the order turns around: Fable 632 (mean of 3), Opus 511, random 285.

**Source:** report table "Networks that read the object map"; records `stage-8-levels/2026-12-20_write-from-zero-three-attempts`,
`2026-12-18_fable-twelve-buttons`, `2026-12-21_opus-write-from-zero`.

---

## Slide 14: Conclusions and limits (1:15)
**On the slide**
1. **Algorithm:** DDQN won with the fixed settings. With better settings they tie.
2. **Reward:** our shaped reward made no detectable difference.
3. **New levels:** agents that learn from the picture of 1-1 fail on 1-2. What the agent sees matters most.
- A lead on 3 runs may not hold: one of ours vanished on 5 new runs
- Limits: few seeds · the map and the planner read game memory · the AI edits start from one network
- Next: learn the map from pixels

**Figure:** none. Small print: repository and commit [[TBD: final commit hash]].

**Speaker notes:** Close with the lesson: "How we tested mattered as much as what we trained. Without the right random baseline, PPO's 793
would have looked like success." The vanished lead is the separate-goals test (backup B11). Outside games: test a robot or a car under changed looks before trusting it. Then questions.

**Source:** report "Conclusion", "Practical impact", "Limitations".

---

## Backup slides (not timed; for questions)

Short source names used in B1–B6 (under `public/reports/`): **S1** `stage-1-baseline/baselines-and-pilot.md` · **S2**
`stage-2-dqn-vs-ppo/main-node-2026-11-22.md` · **S2g** `stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md` · **S3m**
`stage-3-reward-shaping/main-gtx1080-2026-11-22.md` · **S4** `stage-4-generalization/main-node-2026-11-22.md`

### B1: The default reward in full
Per frame: progress (new best x only, ≤ 5 px), time (clock change), death −25, score/100, 5 per
coin, 5 × power-up change, +50 at the flag; sum clipped to [−15, 15] by nes-py; the agent step sums
4 frames. **Source:** stage-3 README "default" table.

### B2: Full hyperparameters
DDQN: lr 2.5e-4, Adam, SmoothL1, batch 32, learn every 3, sync 10k, buffer 100k, burn-in 10k,
γ 0.9, linear ε 1.0 → 0.05 over 100k steps. PPO: 8 envs, n_steps 128, batch 256, 4 epochs, lr
2.5e-4 linear decay, clip 0.1, ent 0.01, vf 0.5, max grad norm 0.5, γ 0.99, λ 0.95, reward scale
1/15. **Source:** S2 setup table; main-run `summary.json` (`alt9_ppo_rs15_s*`: reward_scale 0.0667).

### B3: Why perturbed evaluation
Always-Right reached the first Goomba in the same state 10 of 10 times even with a random
2-action prefix; the "mixed" start (NOOP / right / right+A) plus ε 0.05 gives distinct episodes.
**Source:** stage-2 README §3; `mario_common/evaluate.py` docstring.

### B4: PPO: deterministic vs sampled evaluation (decision 8)
Main runs (node, reward 1/15, last 3 eval points): top action 636.3 / 1028.7 / 714.6, sampled
709.5 / 881.1 / 684.6 (S2 §2). GTX 1080 final checkpoints (reward 1.0), 30 episodes, same eval
seed, mean max-x per seed (s0 / s1 / s2):

| | 1-1 | 1-2 |
|---|---|---|
| PPO deterministic | 543.2 / 600.6 / 964.8 | 416.6 / 274.2 / 386.7 |
| PPO sampled | 895.9 / 874.1 / 745.9 | 530.7 / 555.3 / 472.4 |
| Sampled − deterministic | +352.7 / +273.4 / −218.8 | +114.1 / +281.1 / +85.7 |

Sampling helps 2 of 3 seeds on 1-1 and all 3 on 1-2. On 1-2, deterministic PPO runs into the
2,000-step cap in 11 of 90 episodes, sampled PPO in none. **Source:** S2 §2; S2g §2; S4 §2–3.

### B5: Compute and throughput
| | Wall time per run (s) | Training steps/s |
|---|---|---|
| DDQN, RX 7900 XTX (main) | 8,397 / 7,891 / 7,962 | 122.8 / 130.0 / 130.0 |
| PPO 1/15, RX 7900 XTX (main) | 1,548 / 1,561 / 2,384 | 726.3 / 731.0 / 479.3 |
| DDQN, GTX 1080 (replication) | 13,156.8 ± 324.6 | 78.2 ± 1.8 |
| PPO 1.0, GTX 1080 (replication) | 1,882.6 ± 374.9 | 657.1 ± 126.8 |

Two DDQN runs side by side on the GTX 1080 cost only ≈ 4 % per-run throughput. **Source:** S2
record `scores.csv`; S2g §5. Stage 3 (DDQN shaped, GTX 1080, 3 side by side): 13,750 / 13,796 /
13,710 s, 72.7 / 72.5 / 72.9 steps/s (S3m Setup).

Reproducibility: on the RX 7900 XTX, same-seed DDQN reruns drifted (MIOpen times the batch-1
action-pass kernel per process; `--deterministic` does not help) until `MIOPEN_FIND_MODE=FAST`
(PR #11): since then same-seed 1M reruns are bit-identical. The earlier node runs are reruns that share a seed and
their early training (13 runs: 1,014 ± 197; intraclass correlation ≈ 0, per Alon, which 3 seeds cannot rule out). On the GTX 1080 (CUDA), killed-and-resumed runs were bit-identical
to uninterrupted ones in the resume test (with `--deterministic`; the main runs ran without it). **Source:** S3m "Reproducibility"; Alon's comms
2026-11-23T0420 / T1140.

### B6: All nine stage-2 decisions (3 seeds × 1M each, node; score = last-3 mean max-x)
| # | Agreed | Alternatives |
|---|---|---|
| 1 DDQN ε | linear → 0.05 by 100k: 1,176 | 0.1 at 200k 982; 0.1 at 100k 772; tutorial 658 |
| 2 DDQN γ | 0.9: 1,176 | 0.99: 753 |
| 3 actions | 2 (main) | 7 actions: 1,533 (extra result) |
| 4 budget | 1M | — |
| 5 eval | mixed starts, ε 0.05 | 2-action starts DDQN 1,246 / PPO 620; sticky DDQN 1,044 / PPO 611 |
| 6 PPO | 8 envs, tutorial CNN: 638 | 16 envs 656; NatureCNN 681 |
| 7 node | 3 DDQN runs at once, compact buffer | one at a time |
| 8 PPO eval | top action: 793 | sampled 758 |
| 9 PPO reward | × 1/15: 793 | × 1: 638 (collapse 3/3) |

**Source:** S2 §2; record `analysis/groups.csv`.

### B7: Next-state encoder, all results
PPO learns from a frozen code of 32 numbers. Final networks on 1-1, mean ± SD over 9 networks (3 encoders × 3 seeds); picture: 3 networks.

| What PPO sees | Top action | Sampled | Games finished |
|---|---|---|---|
| Code that predicts the next state | 1,686 ± 351 | 1,653 ± 216 | 59 of 270 |
| Code that redraws the picture | 1,523 ± 202 | 1,399 ± 127 | 19 of 270 |
| Random code | 1,588 ± 231 | 1,379 ± 184 | 25 of 270 |
| The picture itself | 1,872 ± 130 | 1,534 ± 104 | – |

It does not transfer either (1-2: 276 top action, 379 sampled). **Source:** report "Predicting the next state".

### B8: Weight editing, every attempt and both controls
| Attempt | Decisions changed | AI's gain on 1-1 | Random edits it beat |
|---|---|---|---|
| Fable pilot | 2.4% | +180 | 60 of 60 |
| Opus 1 / 2 / 3 | 2.6 / 1.6 / 2.2% | +131 / +202 / +183 | 59 / 60 / 59 of 60 |
| Fable 1 / 2 / 3 | 11.1 / 2.9 / 4.5% | +429 / +208 / +350 | 60 / 60 / 60 of 60 |

- Earlier control, random edits of the same *size*: they change far more decisions and usually wreck the play.
- Edit, then train 200k steps more: 1,492 ± 155, against 1,139 ± 304 unedited and 1,382 ± 102 for a nearly unedited network. A head
  start is **not shown**.

**Source:** records `stage-8-levels/2026-12-14_same-decisions-control`, `2026-12-13_random-edit-sizes`, `2026-12-11_j3-c3-scores`.

### B9: Other things we tried
| Try | Result |
|---|---|
| Combine PPO and DDQN | 1,901 against 1,740 for PPO alone: less than PPO's seed spread (225) |
| Train on six levels | 1-2: 448, still below random (648) |
| Augmentation, random starts, sticky actions (DDQN) | each cost 314–408 on 1-1; all three together reached 584 on 1-2, not proven |
| Colour picture, 22 levels | 1.22 on new levels, the same as gray (1.21) |
| 5 million steps | DDQN 1,708, PPO 1,905: the gap is inside PPO's seed spread |
| Learning rate × batch (DDQN) | flat: the default is kept |

**Source:** record `stage-7-innovation/2026-12-07_b3-hybrid` (first row); report "Novelty", "Later settings", "Training on many levels" (colour), "Hyperparameter sensitivity and tuning".

---

### B10: The same agents with all 12 buttons
Mean distance, 30 games per level. Compare distances: random play differs between button sets.

| Agent | 1-1, before → 12 buttons | 7 new levels, before → 12 buttons |
|---|---|---|
| DDQN, 3-step + dueling | 1,471 → 2,349 (from 2) | 414 → 331 |
| DDQN with the map | 2,264 → 2,651 (from 2) | 517 → 487 |
| PPO, γ 0.9 | 1,912 → 1,894 (from 2) | 418 → 427 |
| PPO, map, 22 levels | 2,576 → 2,447 (from 7) | 658 → **693** |
| Box solver | 2,606 → 1,365 (from 2) | 354 → 364 |
| Random play | 845 → 561 (from 2) | 407 → 285 |

No general gain. **Source:** record `stage-8-levels/2026-12-17_all-twelve-buttons`.

### B11: Separate goals: a lead that did not hold
One value each for staying alive, getting ahead and points; the agent presses the button with the best sum. Score = mean of 8 levels.

| Runs | Separate goals | One reward | Gap |
|---|---|---|---|
| First 3 each | 802 | 746 | +56 |
| **5 new each (these decide)** | **776** | **794** | **−17** (SE 19) |

"Reach the end" decides about 9 of 10 presses. The cost of dying was learned at the right size in only 1 of 8 networks, so this tests separate goals as we
train them, not the idea in general. **Source:** records `stage-10-goals/2026-12-19_*` and `2026-12-20_*`.

### B12: How good is a person?
A team member played 1-1 with a keyboard and 12 buttons: 1,159 on average over 40 games, 1 finish; 839 in the first ten games, 1,466 in the last ten. No random start and no
random presses, so it is a yardstick, not a race. **Source:** record `stage-8-levels/2026-12-19_human-baseline`.

---

## References
Same keys and entries as [`../references.md`](../references.md). On the slides, cite only: van Hasselt et al. (2016), Schulman et al.
(2017), Mnih et al. (2015), Kauten (2018, the game environment), Feng et al. (the PyTorch tutorial), Takehi et al. (2026).
