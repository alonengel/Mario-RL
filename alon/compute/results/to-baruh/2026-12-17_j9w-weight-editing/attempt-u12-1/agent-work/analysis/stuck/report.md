# Stuck states: how the network gets trapped, and a minimal edit that escapes and crosses

Area: `work/analysis/stuck/`. Everything here comes from call 0 (the baseline). It uses offline replay of `forward()` on the recorded
observations. No game was played. Scripts are listed in section 6. Images are in `img/`.

## 0. Short answer

* **The trap.** Mario reaches the base of a tall pipe (pipe 3 at x≈722, pipe 4 at x≈898) holding A, with no height.
  A group of "blocked" hidden units fires: 349, 322, 367, 379 and 432. They are nearly silent in open running and push
  Q to about 0. In each of their `9.weight` columns the most-preferred action is a left action and the least-preferred
  is R+A+B. For 349 the full order is **L+A+B > L+A > L+B > L > A > up > … > R+A > R > R+B ≫ R+A+B**. They are
  "back off to the left" units.
  So Mario walks left with A held, which cannot start a jump. He ends at the left screen edge, where he stays:
  * on top of pipe 2 at x≈611 (camera 611, Mario at screen x 0): episodes 3, 4, 15 and 28, about 1 900 decisions each;
  * on the ground at x≈812 (camera 812): episode 24, 1 700 decisions.

  These 5 games are 9 532 of the 10 526 stuck rows. In the trap A is still released 51 to 185 times per game. In
  episodes 4, 15 and 28, 121 to 130 of these releases are the network's own `up`. But the press that follows is `A`
  (straight up) or `L+A+B` (up-left, blocked by the screen edge). The result is 39 to 153 hops in place per game and
  never a jump to the right.
* **What escapes.** Stand against the pipe pressing **R+A**. As soon as A is not held for one decision, the next R+A
  starts a standing jump along the pipe. The network itself then holds A (R+A+B, Q climbs from about 2 to about 90) and
  clears the 4-tile pipe. In the data this happened 4 times out of 4 (episodes 5, 18 and 24 at pipe 3, episode 17 at
  pipe 4). The release comes from the 5 % random actions: a random non-A action occurs on 2.9 % of decisions, so the mean
  wait is about 34 decisions (median about 23).
* **The edit (E1, one number).** `9.weight[2, 367] += 0.20` (R+A row, unit 367; from 0.0344 to 0.2344). Unit 367 is the
  most specific stuck unit: 8 to 13 in stuck states, 99th percentile 4.4 in normal running. The replay gives:
  * In stuck situations the greedy action becomes a right action: 100 % on the pipe-2 top, 100 % at the x-812 edge,
    99 % at the pipe-3 base and 90 % at the pipe-4 base.
  * **No recorded decision changes from holding A to releasing it**, so no jump can be cut.
  * 39 of 2 448 non-stuck decisions change (approach and normal rows).
  * The cost: 27 of the network's own A-releases near pipe bases outside the two traps become R+A, so those escapes wait
    for a random release instead.
* A lower-collateral variant **E2** is `9.weight[2, 379] += 0.10`. It fixes the two traps but leaves some back-off from
  the bases. **E3** removes only the back-off: `9.weight[6..9, 367] -= 0.15`.

## 1. Every stuck episode

`s01_overview.py`. Stuck means max Q < 5. 10 526 rows are stuck, 80.1 % of all rows. By x:

| x | stuck rows |
|---|---|
| 400–600 | 548 |
| 600–640 | 7 629 |
| 640–700 | 139 |
| 700–760 | 243 |
| 800–900 | 1 958 |

### 1a. Long traps (time limit)

Sources: `s02_trajectory.py`, `s03_longstuck.py` and `s22_release_table.py`. Release counts are random / policy.
Outcomes are measured over the next 16 decisions: a hop is a rise with \|dx\| ≤ 10 px, jump R is a rise with dx > 20 px.

| ep | entered | trap (camera = x, Mario at screen x 0) | stuck rows | policy actions in trap | A releases (rand/policy) | outcome of releases |
|---|---|---|---|---|---|---|
| 3 | base x 721 at step 73 (after a Goomba-stomp bounce at x 697–709) | L+A+B walk to x 643–650, `up`×3, L+A+B jump onto the pipe-2 top x 612 (step 110) | 1 927 | A 891, L+A+B 874, R+A 50, up 9 | 63 (58/5) | 52 hops, 1 jump R (to x 632 and back), 9 no rise |
| 4 | base x 722 at step 94 (stomp bounce at x 699–711) | same, pipe-2 top x 611 | 1 906 | A 510, L+A+B 1065, up 244, R+A 13 | 157 (33/124) | 132 hops, 0 jump R |
| 15 | jump from x 660 reached feet row 49 (pipe-top height) but only at x 716–722, and slid down the pipe face at step 80 | same, x 611 | 1 919 | A 426, L+A+B 1116, up 263, R+A 12 | 173 (52/121) | 147 hops, 0 jump R |
| 28 | long jump from the pipe-2 top, bounce, base x 721 at step 82 | same, x 611 | 1 918 | A 435, L+A+B 1087, up 285, R+A 9 | 185 (55/130) | 153 hops, 0 jump R |
| 24 | waited at the pipe-3 base with R+A for 70 decisions (steps 128–198), then **crossed** after a random R+B at step 197. At pipe 4: backed off, wandered x 813–871 with non-A actions, made one `up`/R+A jump (steps 279–280) that its own L+B cut at step 282, and landed at the pipe-4 base (step 287, Q 0.2) | L+A+B walk to the left edge x 812, on the ground, step 299 | 1 862 | A 1 194, L+A+B 437 (rest at the base) | 51 (49/2) | 39 hops, 2 jump R (both were the pipe crossings before the trap) |

**Posture in the traps.** On the pipe-2 top the feet are at row 56 for 1 000 to 1 400 rows per game. The remaining rows
are hops (rows 33–52). At the x-812 edge Mario stands on the ground (row 72) in front of the hill. Pictures:
`img/ep3_entry.png`, `img/ep3_p2top.png`, `img/ep24_edge.png`. In the ep-3 frames the two Goombas between pipes 3 and 4
walk right near the hill. The Goomba between pipes 2 and 3 was stomped on the way in, which is why these games survive
1 900 decisions.

**What a release does in the trap** (`img/ep3_hop.png`). A random L+B at step 136 releases A, the random A at 137
presses it, and Mario hops straight up to the top of the screen and lands back on pipe 2. After a policy `up` (episodes
4, 15 and 28) the same thing happens with A or L+A+B. Yet in P2TOP standing rows R+A is on average only 0.22 below the
top action, and R+A+B 2.0 below (section 2).

### 1b. Short stuck phases

| ep | stuck | what happened |
|---|---|---|
| 1, 13, 19, 22, 23 | 2–14 rows at x 719–723 | The jump at the pipe-3 approach was too low. Episodes 1, 13 and 23 released A on the 2nd decision of the jump (`noop` at x 675–678, small gaps). In episode 22 a random `up` cut the jump at x 694. Episode 19 jumped from the pipe-2 top too far out. Mario landed at the base with A held, and the bouncing Goomba between pipes 2 and 3 walked into him within 2–14 decisions (`img/ep13_deathzoom.png`). |
| 2, 6, 10, 12, 22, 26 | 52–210 decisions (GAP12) | Pipe-2 base (x 594) after the pipe-1 jump. L+A+B back-off to the left edge x 483, hopping around with Q 2–6. **All 6 crossed pipe 2 eventually**, with release plus press and R+A+B held. |
| 5, 12, 17, 18, 24, 26, 2 | 3–118 stuck rows before crossing pipe 3 | **Escaped** (`s08_crossings.py 736`). Each time A was released (random 0/L/R+B, or the policy's own R+B in episodes 5, 17, 18 and 26), then R+A, A, L+A or L+A+B pressed it, then R+A+B was held for 6–8 decisions and Mario cleared the pipe. From a standstill at x 722: episode 5 (steps 157–165), episode 18 (106–114), episode 24 (198–206, `img/ep24_basejump.png`). |
| 17 (pipe 4) | 52 rows | Escaped from x 898: policy R+B at step 311, A at 312, R+A+B held, cleared at 319–321. Episodes 5, 20 and 21 died at 890–899. |

## 2. The representation

### Stuck units

Mean activation (10th–90th percentile in `s13_sitmeans.py`). Labels: P2TOP = x 609–640, q<5. GAP23 = x 641–714, q<5.
P3BASE = x 715–724, q<5. EDGE812 = x 800–859, q<5. P4BASE = x 860–900, q<5. GAP12 = x 480–600, q<8.
APP_Pn = the same x regions with higher Q (approach and jump). NORMAL = everything else.

| situation | n | 349 | 322 | 367 | 379 | 432 | 463 | 148 | 446 |
|---|---|---|---|---|---|---|---|---|---|
| P2TOP | 7 633 | 14.0 | 15.1 | 8.3 | 9.6 | 11.3 | 8.0 | 54.4 | 50.2 |
| GAP23 | 161 | 16.5 | 16.1 | 10.4 | 9.9 | 11.5 | 12.3 | 54.9 | 50.2 |
| P3BASE | 217 | 19.2 | 17.4 | 12.0 | 9.4 | 12.8 | 16.1 | 56.8 | 55.2 |
| EDGE812 | 1 862 | 12.1 | 14.3 | 6.2 | 11.3 | 10.0 | 10.7 | 51.3 | 57.1 |
| P4BASE | 96 | 19.0 | 18.1 | 12.9 | 11.3 | 12.9 | 20.1 | 53.6 | 54.5 |
| GAP12 | 627 | 10.0 | 10.0 | 6.3 | 4.1 | 6.9 | 13.0 | 34.7 | 44.7 |
| APP_P2 | 270 | 3.2 | 3.2 | 0.7 | 0.5 | 3.2 | 2.4 | 35.6 | 55.3 |
| APP_P3 | 267 | 5.6 | 9.0 | 2.0 | 4.7 | 2.6 | 3.6 | 42.4 | 58.7 |
| APP_P4 | 114 | 9.3 | 9.5 | 5.0 | 5.1 | 7.6 | 6.6 | 50.9 | 58.4 |
| NORMAL | 1 797 | 0.2 | 0.4 | 0.1 | 0.1 | 1.0 | 0.9 | 34.8 | 63.2 |

* **Graded detectors of being blocked, not specific to the left edge.** Correlation with max Q is −0.90 (349), −0.85
  (367) and −0.89 (432). Activity is equal at the pipe bases and in the left-edge traps. The units also fire in the last
  decisions of a normal pipe approach: 349 > 3 in 17 % of rows with max Q > 5. In the ep-13 and ep-9 approaches,
  322 = 16 at the jump start at x 668 and 349 = 7–12 just before the pipe.
* **367 is the most specific unit.** APP_P2 90th percentile 3.1, APP_P3 7.9, NORMAL 99th percentile 4.4
  (`s16_h367.py`, `s20_thresh.py`).
* **Beyond x 950** the stuck units are mostly silent (`s21_lastunits.py`). Only 17 of 233 rows there have h367 > 3 or
  h379 > 7:
  * episodes 9 and 12 just after pipe 4 (x 951–968);
  * episode 2 at x 1686–1720 (379 only, R+A 7–18 below the top);
  * the pit deaths of episodes 17 and 26 (379, while Mario is already falling).
* **Not a "static camera" detector** (`s27_scroll.py`). With max Q ≥ 50 and no scrolling (mostly at the start, 236
  rows) the units are about 0. With max Q < 5 and scrolling they are still high (367 about 11).
* **Where they look** (`s26_maps.py`). This is the mean contribution of each 7×7 feature cell, summed over channels. The
  largest positive input comes from feature rows 4–5, cols 1–5: the ground-level band of the view, which contains the
  body of the blocking pipe. For 349 it is up to +4.6 per cell in P2TOP and +4.3 in P3BASE. In normal running the middle
  band (row 3) and the bottom row (6) contribute −1 to −2.6 per cell instead.
* **Posture is not encoded.** No hidden unit separates falling from standing inside stuck states (best \|d\| = 0.53,
  unit 463; `s11_posture_units.py`). Only 67 of the 512 units are ever active; the other 445 are never active
  (`s15_dead.py`).

### Their 9.weight columns (`s25_weights.py`)

| unit | noop | R | R+A | R+B | R+A+B | A | L | L+A | L+B | L+A+B | down | up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 349 | −.170 | −.207 | −.172 | −.434 | **−1.306** | −.135 | −.115 | −.086 | −.105 | **−.011** | −.161 | −.151 |
| 322 | −.278 | −.352 | −.294 | −.569 | −.696 | −.263 | −.247 | −.181 | −.236 | −.157 | −.290 | −.272 |
| 367 | −.036 | −.098 | .034 | −.209 | −.806 | −.002 | .045 | .059 | .012 | .041 | −.005 | −.002 |
| 379 | −.223 | −.272 | −.216 | −.301 | −.469 | −.216 | −.204 | −.167 | −.203 | −.160 | −.238 | −.213 |
| 432 | −.252 | −.300 | −.390 | −.345 | −.638 | −.188 | −.142 | −.164 | −.160 | −.093 | −.202 | −.226 |

All five columns are negative, so these units lower the value. In each column the most-preferred action is a left
action and the least-preferred is R+A+B.

### What part of Q comes from them

Centred Q in P2TOP, from `s04_units.py`:

| contribution | R+A+B | L+A+B |
|---|---|---|
| unit 349 | −14.7 | +3.4 |
| units 322, 367, 379, 432 together | −18.0 | +6.1 |
| pro-R+A+B units 148, 446, 137, 463 together | +28.8 | −8.3 |

These contributions nearly cancel. The net centred Q is R+A+B −1.58, R+B −0.32, R+A +0.19, A +0.38, L+A+B +0.36,
up +0.35. So decisions are made on gaps of 0.003 to 0.3.

**Gap to the top action by posture** (`s06_posture.py`):

| situation | R+A | R+B | R+A+B | greedy actions |
|---|---|---|---|---|
| P2TOP standing | −0.22 | −0.74 | −2.00 | A 1 709, L+A+B 2 050, up 396, R+A 81 |
| P3BASE standing | −0.24 | −1.39 | −4.81 | R+A 125/173 (already), L+A+B 41 |
| EDGE812 standing | −0.76 | −0.83 | −1.24 | A 1 008, L+A+B 199 |

At P3BASE the R+A choices are what let episodes 5, 18 and 24 escape. The L+A+B choices are what start the walk into the
traps.

## 3. The escape problem for a memoryless policy

* **Why it cannot escape by itself.** While Mario stands still, the 4-frame stack looks the same whether A is held or
  not. A fixed policy that holds A never jumps. One that does not hold A never jumps either, unless the action changes
  the picture.
  * In the traps L/L+A+B change nothing, because the screen edge blocks Mario. So only random actions and the network's
    own `up` produce release-press pairs.
  * Those pairs go up or up-left, so Mario hops in place (table 1a).
* **The pattern that works, as seen in the data.**
  * Be pressed against the pipe with **R+A**.
  * On the first decision without A, R+A is pressed again and Mario rises along the pipe face.
  * The network's own in-air choice is then R+A+B, ahead of R+B by 5–22 Q units (Q rises from about 2 to 30–90). A stays
    held for 6–8 decisions and he lands on the pipe top (4 of 4 standing base jumps).
  * From a left-edge trap the same action walks Mario right: off the pipe-2 top, along GAP23 to the pipe-3 base; or from
    x 812 to the pipe-4 base. The stuck units stay on during such walks (GAP23 mean 349 = 16.5, 367 = 10.4). Recorded
    examples, all with Q < 4: episode 3 steps 185–195 (on the pipe-2 top), episode 17 steps 210–212 and episode 12
    steps 208–211 (walking right on the ground toward the pipe-3 base), with h367 between 9 and 15.
  * Releases come from random non-A actions: 0.0289 of decisions in the data, as expected (0.05 × 7/12). The wait is
    geometric: mean 34, median 23, more than 100 decisions in 5 % of cases. A random non-A action during the
    7-decision rise (about 19 %) can cut a jump; Mario then lands and waits again.
* **The random schedule is fixed per game**, because the generator is seeded by episode and makes one draw per
  decision, plus one when the decision is random. So it does not depend on the network. Release opportunities after
  reaching the base, from `s24_schedule.py`:
  * ep 3: steps 109, 136, 168, … (61 by step 2000);
  * ep 4: 107, 187, … (43);
  * ep 15: 109, 166, … (60);
  * ep 28: 103, 141, … (66);
  * ep 24 at the pipe-4 base: 310, 388, … (48).

  With E1 these games first diverge exactly on arrival at the pipe-3 base (steps 73, 95, 81, 83). The first jump
  attempts should therefore come at about steps 110, 108, 110 and 104.
* **Rejected patterns.** They were replayed in `s12_replay.py` and `s23_compare.py`.
  * *Run right releasing A (R+B).* At the base R+B pushes without changing the picture, so it repeats forever. Worse,
    R+B votes from the stuck units flip in-air R+A+B decisions to R+B and cut jumps. With 367 voting +0.2 for both R+A
    and R+B, 646 rows change from holding A to releasing it. Examples: episode 20 step 107 in mid-crossing at x 721,
    episode 21 steps 142–148, episode 24 step 86, episode 2 step 265.
  * *Keep the network's `up` release and redirect only the press* (R+A and up +0.2 on 367). `up` then takes over the
    traps (7 454 of 7 633 P2TOP rows), and Mario stands still with A released forever.
  * *Release while falling, press when standing.* No existing unit separates these postures (section 2). It would need
    a new hand-built detector from conv features, so it is not proposed.

## 4. Candidate edits and offline replay

All candidates are one or a few entries of `9.weight`, saved under `work/analysis/stuck/` as `cand_<name>.npz` (float32,
other arrays identical to `base.npz`). `make_cands.py` checked every file with the exact `forward()` on all 13 053
replayable rows. Because only `9.*` changes and the cached hidden activations are exact, the replay is exact for the
recorded states. Only argmax changes are counted.

### E1 `367ra20` — stuck unit 367 votes for R+A (recommended first)

**Change:** `9.weight[2, 367] += 0.20` (0.0344 → 0.2344).

**Choice of δ.** δ is from the need statistic `(qmax − Q[R+A]) / h367` (`s10_need.py`):
* 99th percentile 0.089 on P2TOP, 0.116 on GAP23, 0.169 on EDGE812;
* 95th percentile 0.15 on P3BASE.

So 0.20 covers more than 99 % of trap rows and about 97 % of P3BASE rows. The new R+A lead has median 1.4 (P2TOP),
0.4 (EDGE812) and 2.5 (P3BASE).

**Mechanism:** in stuck states R+A replaces the back-off. Mario never walks into the left-edge traps; if he is in one he
walks right; at a pipe base he pushes with A held, and the first release produces a standing jump that the network
holds over the pipe.

**Replay.** Situation counts are from `s12_replay.py 367ra20` and `s23_compare.py`. Columns: % changed / % right action
/ % left action after the edit.

| situation | E1 | E2 `379ra10` | E3 `367left15` | E2+E3 |
|---|---|---|---|---|
| P2TOP (7 633) | 99/100/0 | 99/100/0 | 57/2/0 | 99/100/0 |
| GAP23 (161) | 68/99/1 | 64/96/4 | 46/37/0 | 68/99/0 |
| P3BASE (217) | 32/99/1 | 24/91/9 | 28/71/0 | 33/98/0 |
| EDGE812 (1 862) | 100/100/0 | 97/98/1 | 26/2/0 | 98/98/0 |
| P4BASE (96) | 81/90/10 | 55/64/31 | 43/12/3 | 83/74/3 |
| GAP12 (627) | 37/66/22 | 4/37/33 | 33/35/1 | 37/41/1 |
| APP_P2 / APP_P3 / APP_P4 / NORMAL changed | 1 / 15 / 22 / 1 | 1 / 7 / 4 / 2 | 3 / 3 / 12 / 5 | 4 / 9 / 13 / 7 |
| decisions changed from holding A to releasing (can cut a jump) | **0** | **0** | 101 (85 are L+A+B→up on the pipe-2 top; the rest are mostly L+A/L+A+B→down/up at the pipe-4 base and in the air) | 11 |
| policy releases turned into an A action, outside the two traps | 27 | 16 | 31 (L+B→A in GAP12) | 47 |

Before the edit the right/left % is: P2TOP 2/57, GAP23 34/46, P3BASE 70/28, EDGE812 2/26, P4BASE 12/46, GAP12 34/34.

**E1 collateral** (all 39 non-stuck changes are listed by `s12_replay.py 367ra20 --list 60`):
* R+A+B→R+A while already holding A in the air or on the ground (B only, harmless): episode 5 step 115, episode 12
  step 213, episode 17 steps 216 and 309–310, episode 18 steps 90 and 92, episode 20 step 107, episode 24 steps 86, 100
  and 103, episode 26 step 177.
* A→R+A while already holding A: episode 6 step 109, episode 12 steps 197 and 235.
* L+A, L+A+B or L+B→R+A near pipes 3 and 4: in the air in episode 5 steps 181, 194 and 195 and episode 24 steps
  110–111, 281 and 282; on the ground at the pipe-4 base in episode 21 steps 130–132. Episode 24 step 282 is the L+B release that cut the baseline's pipe-4
  jump; under E1 that jump would keep A.
* **Suppressed releases** near pipe bases at max Q 5–8: episode 17 steps 94 and 311 (R+B), episode 21 steps 133–141
  (up, down, R+B), episode 24 step 279 (up), episode 26 step 178 (R+B before its successful jump at 179). These escapes
  would wait for a random release instead (about 34 decisions on average).
* 1 NORMAL row: episode 12 step 245, L→R+A at x 956.

**Per episode: where the game first diverges** (`s19_firstchange.py`, random steps skipped). Only this first decision is
certain to be visited. If it falls after the game already reached its final max x, the edit cannot lower that game's
score.

| | E1 | E2 |
|---|---|---|
| no change at all | 0, 7, 8, 9, 11, 14, 16, 25, 27, 29 | 0, 6, 7, 8, 11, 14, 16, 20, 25, 27, 29 |
| first change after max x (upside only) | **1, 3, 4, 13, 15, 19, 21, 23, 28**: the 4 pipe-2-top traps at their base arrival, 4 Goomba deaths at the pipe-3 base, episode 21 at the pipe-4 base | same 9 |
| first change before max x (at risk) | 2, 10, 12, 20, 22, 26 (L+A+B→R+A on reaching the pipe-2 base: push and wait instead of backing off); 5, 18 (pipe-3 base: A or L+A+B→R+A); 17 (step 94, R+B→R+A); 24 (step 86, R+A+B→R+A in the air); 6 (step 109, A→R+A at x 584) | 2, 10, 12, 22, 26 (pipe-2 region); 5, 17, 18, 24; **9** (step 64, A→R+A at x 509 with max Q 73: normal play) |

Expected effect of E1 (reasoned, not measured):
* Episodes 3, 4, 15 and 28 stop ending at the time limit at 722. They should cross pipe 3 about 10–40 decisions after
  reaching the base, and then face the two live Goombas between pipes 3 and 4, and pipe 4 (where E1 applies again).
* Episode 24 diverges early (step 86, B only). If it reaches the pipe-4 base again it should jump at the first release.
* Episodes that died at the pipe-3 base (1, 13, 19, 23) are unchanged in outcome, because the Goomba arrives within
  2–14 decisions.
* At-risk games: the pipe-2 approach in 6 games changes from back-off (which took 52–210 decisions) to push-and-wait
  (about 34 on average). Downstream luck changes, and that includes the high scorers 2 (1 792), 12 (1 231) and 26 (1 122).
* Rough scenario: +150 to +400 px on each of the 5 trapped games is +25 to +65 on the 30-game mean. It is reduced by any
  losses in the at-risk games.

### E2 `379ra10` — lower-collateral alternative

**Change:** `9.weight[2, 379] += 0.10` (−0.2162 → −0.1162).

Unit 379 is higher in the traps (P2TOP 9.6, EDGE812 11.3) than around pipe 2 (GAP12 4.1, 99th percentile 7.0). The
trap need has 99th percentile 0.094 (`s17_releases.py`).

**Effect:** it converts the two traps and leaves the pipe-2 region almost untouched (GAP12 4 % changed). It has the
fewest non-stuck changes (14) and suppressed releases (16).

**Weakness:** on arrival at a base the first L+A+B decisions remain (P3BASE 9 % left: episode 3 steps 75, 77 and 78,
episode 18 steps 72 and 75, …; P4BASE 31 % left, with R+A still up to 5.3 below the top; `s18_remaining.py 379ra10
P3BASE P4BASE`). Mario backs off a few steps and is then turned around in
GAP23/EDGE812, where R+A wins.

### E3 `367left15` — "stop backing off" only

**Change:** `9.weight[6, 367]`, `[7, 367]`, `[8, 367]`, `[9, 367]` −= 0.15 (L, L+A, L+B, L+A+B).

**Effect:** no left choice survives at the bases (P3BASE: R+A 145, A 64, R+B 5, R+A+B 3). The network's own R+B/up
releases are untouched. The traps are no longer entered, but a Mario already in a trap just hops in place (P2TOP becomes
A). It is weaker than E1 and changes the pipe-2 back-off into A in place.

**E2+E3** (`cand_379ra10_367left15.npz`) combines both: almost no left at P3BASE, P2TOP or EDGE812, but more changes
than E2 alone (11 hold-to-release changes, 33 non-stuck changes).

### Also replayed and rejected

| candidate | why rejected |
|---|---|
| `349ra12` (R+A via unit 349, +0.12) | Same stuck coverage as E1, but 53 non-stuck changes. Its first change falls in ordinary approaches: episodes 1, 6, 9, 12, 14 and 26 in APP_P2 at max Q 49–73, and episodes 4 and 5 in APP_P3. 349 also fires in normal approaches. |
| `367rarb20` | Cuts jumps (646 hold-to-release changes). |
| `367raup20` | `up` takes over the traps. |
| `right10` (+0.1 on all four right actions for 349 and 367) | Turns 1 087 EDGE812 holds into releases (R, R+B) and 146 GAP12 holds into releases. |

### What to check after scoring E1 (or E2)

1. Episodes 3, 4, 15 and 28 should show an R+A jump at the pipe-3 base around steps 104–110 and x > 740 soon after.
2. Rows with max Q < 5 should drop from 10 526 to a few hundred.
3. Check max x in episodes 2, 12, 17 and 26.
4. The pipe-3 approach is not addressed by these edits: the jump cut by `noop` on its 2nd decision at x 675–678
   (episodes 1, 13, 23) still sends Mario to the base, where the Goomba kills him. In those decisions 322 ≈ 11–12 and
   349 = 0, and R+A+B trails by 1.0–1.7. That belongs to the jump-holding question.

## 5. Caveats

* The replay covers only recorded states. After the first changed decision a game visits new states, for example Mario
  walking right from x 611 with A held. These closely resemble recorded GAP23 and P3BASE states (R+A in 99 % of them
  under E1), but they were not observed.
* Whether the Goombas between pipes 3 and 4 are alive differs per game. The two edits cannot dodge an enemy while
  waiting at a base, and neither could the baseline.
* E1's argument relies on the 5 % random actions supplying the release. They are part of the test protocol, so the
  argument also holds for unseen games, but the mean wait is about 34 decisions.
* The posture columns come from the shared state table. Its feet-row jitter is ±1, and Mario is half hidden at the left
  edge. All posture claims here are aggregates over hundreds of rows.

## 6. Scripts

All are under `work/analysis/stuck/` and run as `cd <packet> && <python> work/analysis/stuck/<script> ARGS`.

**Helpers and data**
* `slib.py` – situation labels, loaders, exact Q for `9.*` edits.
* `cache_000.npz` – exact hidden activations and Q for the 13 053 replayable rows (`s09_cache.py`).
* `cands.py` – the candidate edits.
* `make_cands.py NAME…` – writes and verifies `cand_<NAME>.npz`.

**Analysis**
* `s01_overview.py` – stuck segments per episode.
* `s02_trajectory.py EP [FROM TO] [--rle]` and `s05_epunits.py EP FROM TO` – per-decision listings.
* `s03_longstuck.py` – long traps and release events.
* `s04_units.py` – activations and Q decomposition by situation.
* `s06_posture.py` – greedy action by posture.
* `s07_where349.py UNIT` – where a unit fires.
* `s08_crossings.py PIPE_X` – how pipes were crossed.
* `s10_need.py` – needed δ per situation.
* `s11_posture_units.py` – discriminating units.
* `s13_sitmeans.py`, `s16_h367.py`, `s20_thresh.py` – activation distributions.
* `s14_rbra.py` – R+B−R+A statistics.
* `s15_dead.py` – never-active units.
* `s17_releases.py` – policy releases vs traps.
* `s21_lastunits.py` – deaths beyond pipe 4.
* `s22_release_table.py` – release outcomes.
* `s24_schedule.py` – fixed random schedule.
* `s25_weights.py` – 9.weight columns.
* `s26_maps.py` – spatial contribution maps.
* `s27_scroll.py` – camera scroll vs activation.

**Replay**
* `s12_replay.py CAND [--list N]` – per situation and per episode.
* `s18_remaining.py CAND SIT…` – rows still not choosing a right action.
* `s19_firstchange.py CAND…` – first divergence per episode.
* `s23_compare.py CAND…` – comparison table.

**Pictures**
* `show2.py`, `show3.py` write to `img/`.
* Images: `ep3_entry`, `ep3_p2top`, `ep3_hop`, `ep13_death`, `ep13_deathzoom`, `ep24_edge`, `ep24_basejump`, `ep26_base`.
