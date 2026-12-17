# Pipes: how the network jumps over pipes, why it fails at pipes 3 and 4, and what edit helps

Area: `work/analysis/pipes/`. Data: call 0 (baseline, 30 games, 13143 decisions; 13053 with a full 4-frame
observation). Everything here is offline (trace, state table, `forward()` replays). `mario_tool.py` was never run.

## 0. Short answer

* **How it jumps.** At pipes 3 and 4 the network takes off with R+A+B at x 660-675 (pipe 3) or 820-860 (pipe 4),
  usually right on the landing frame after coming down from pipe 2 / pipe 3. A jump clears a 4-block pipe only if
  A stays held long enough:
  * run-up speed >= 7 px/decision: about 4+ decisions of A (rise 26-30 rows, about 83 px);
  * walking or standing take-off: about 8+ decisions (rise 22-23 rows, about 63-66 px, for a 22-row/64-px pipe).

  Cleared run-up jumps held A for 9-13 decisions. Failed ones held it for 1-3, except ep 15, which held fully but
  took off too early and too slowly.
* **Why it fails at pipe 3.** I classified the 20 first arrivals at the pipe-3 base (x 722) by hand:

  | outcome at first arrival | n | episodes |
  |---|---|---|
  | cleared | 6 | 2, 9, 10, 20, 21, 26 |
  | **F1**: A released 1-3 decisions after a run-up take-off | 6 | 1, 13, 17, 23, 24 greedy; 22 by a random action |
  | **F2**: the previous jump comes down in front of the pipe with A held, so no new jump is possible | 7 | 3, 4, 5, 18 (stomp the Goomba at x 697), 12, 19, 28 |
  | **F3**: take-off too early and too slow even with a full hold | 1 | 15 |

  Three more episodes (6, 14, 25) died to the Goomba at x 681-686 before arriving.
* **Why it fails at pipe 4.** 9 episodes reached it. 4 cleared at the first arrival. F1 in 2 (ep 5, 24), F2 in 3
  (ep 17 stomp bounce, ep 20, ep 21).
* **Why A is released.** At take-off+1 the network is indifferent: the best-A minus best-non-A gap (a_pref) has
  quartiles +0.01 / +0.28 / +0.72 in the pipe-3 run-up, against a gap of +3 to +9 at the take-off itself. Units
  447, 322 and 429 push noop over R+A+B by about 17-20 in total. Units 148, 446 and 244 push the other way by about
  18-20.

  The root cause is that the network cannot tell "1 decision after take-off" from "1 decision before landing".
  Mario is 2-6 rows above the ground in both, at the same x. No hidden unit, conv feature or older-frame (motion)
  contribution separates them (section 4.3). So the network releases A about half the time in that state. F1 comes
  from releasing it when rising; F2 from pressing it when falling.
* **Edit.** Candidate **C1** is a thresholded copy of unit 153 (an "airborne in the approach to a tall pipe"
  detector) placed in dead unit 0 and pushing only R+A+B:
  * 7.weight[0,:] = 7.weight[153,:]
  * 7.bias[0] = 7.bias[153] - 12
  * 9.weight[:,0] = 0, except 9.weight[4,0] = +0.35

  Offline it changes 55 of 13053 greedy decisions (0.4%). There are 0 changes at the pipe bases, in the stuck
  states (9960 rows) and in the first-Goomba area. It flips 6 of the 7 greedy early releases at the pipe-3/4 run-ups
  to R+A+B. Collateral: it also suppresses 3 useful pre-landing releases in front of the pipes (ep 20, ep 12, ep 10).
  In call-0 terms that is about +4 crossings against -2 or -3. It is an improvement, not a full fix; the limit is
  the representation.
* **Bigger lever, outside this area.** F2 ("A pressed late in the descent and held through the landing") is the most
  common failure in the whole run:
  * 6 of the 7 first-Goomba deaths;
  * 7 of the 20 pipe-3 first arrivals;
  * 3 at pipe 4;
  * the pit death of ep 26 at x 1122.

## 1. Method and scripts (all in `work/analysis/pipes/`, run as `cd <packet> && python work/analysis/pipes/X.py 0`)

| script | what it does |
|---|---|
| `common.py` | shared imports, action sets, pipe geometry (p1 448/434, p2 608/594, p3 736/722, p4 912/898 = left edge / blocking x) |
| `dump.py CALL EP [FROM TO]` | per-decision dump: x, dx, camera, action, feet row, dy, on_ground/landing, can_jump, jump_start, a_run, qmax, a_pref, top-3 Q |
| `jumps.py CALL` | every take-off (`jump_start`), hold length, release decision (action, a_pref, random), apex, landing, pipe ahead, outcome; writes `jumps_000.npz` |
| `arrivals.py`, `arrival_traj.py CALL BX` | first arrival at a tall pipe and the 12 decisions before it (used for the manual F1/F2/F3 classification) |
| `apref_traj.py` | a_pref along take-off+0..9 for every pipe-3/4 jump; hold fractions and take-off+1 a_pref by region |
| `rise_vs_speed.py`, `zone_ground.py` | jump height vs run-up speed / hold length; take-off distance vs outcome; ground behaviour in the run-up zones |
| `units_ascent.py`, `phase_units.py`, `unit_traj.py`, `unit_map.py`, `h153_dist.py` | hidden-unit statistics: early-ascent sets, per-phase means, per-row traces, x/phase maps of a unit, dead units |
| `vel_units.py`, `local_vel.py`, `matched_vel.py`, `vel_features.py`, `matched_feat.py`, `motion_probe.py`, `gate_check.py` | search for a rising-vs-falling signal (hidden units, conv features, static-frame probe, pre-activations at labelled rows) |
| `candidates.py`, `replay.py CALL CAND/FILE.npz`, `changes.py`, `tradeoff.py` | hand-designed edits, exact offline replay (forward() on recorded observations), change lists, consequence classification |
| `make_candidates.py` | writes `cand_C1_thr153_T12_d035.npz`, `cand_C1b_thr153_T12_d030.npz`, `cand_C2_u153_rab_010.npz` (full float32 weight files, protected arrays bit-identical) |
| `show_jumps.py`, `zoom.py` | picture montages in `img/` (`p3_approaches.png`, `f2_zoom.png`, `stomp_zoom.png`, `ep12_p4.png`) |

Definitions:
* take-off = state-table `jump_start`;
* hold = consecutive A-holding decisions from the take-off;
* release = first non-A decision after it;
* a_pref = max Q over A actions minus max Q over non-A actions;
* d = blocking x minus take-off x.

Checking the state table against pictures caught two false take-offs, both Goomba stomp bounces: ep 17 s248 and
ep 5 s184. It also caught one "landing" that was Mario behind the bush (ep 10 s299).

## 2. Every approach, per pipe

### Pipe 1 (x 448, 2 blocks) and pipe 2 (x 608, 3 blocks): never terminal

* **Pipe 1.** 17 of 21 episodes cleared it on the first jump. Most jumped from the brick row (x 341-385, feet row
  49-50) or made long running jumps from x 244-254.
  * 4 episodes (6, 21, 23, 28) hopped off the bricks with A held 1 decision and landed at the base (x 434).
  * All 4 then cleared with a standing jump from the base (hold 5-6).
* **Pipe 2.** 15 of the 23 episodes that got past the first Goomba cleared it with a long running jump from
  x 521-582 (hold 2-12). The other 8 cleared it from the base (x 592-594, hold 5-10) after short hops or dithering.
  * 11 of the clears land on top of pipe 2 (feet row 53-56). That is the origin of the "top of pipe 2" stuck state
    (another area).
* A 2-block pipe needs about 11 rows of rise and a 3-block pipe about 16. A hold of 1 gives 14 rows and a hold of 2
  gives 16, so early release is harmless here.

### Pipe 3 (x 736, 4 blocks, blocking x 722): all ground take-offs towards it (`zone_ground.py`)

| d (px) | x0 | run-up dx | hold | release (k, action, a_pref) | apex row | outcome | ep/step |
|---|---|---|---|---|---|---|---|
| 62 | 660 | 6 | 13 | none | 49 | blocked (too early/slow) | 15/71 |
| 62 | 660 | 6 | 3 | k3 noop -0.51 | 53 | blocked | 24/77 |
| 57 | 665 | 6 | 3 | k3 noop -0.25 | 53 | blocked | 17/86 |
| 55 | 667 | 8 | 1 | k1 noop -0.99 | 58 | blocked, died 722 | 1/77 |
| 54 | 668 | 10 | 1 | k1 noop -1.31 | 58 | blocked, died 723 | 13/74 |
| 54 | 668 | 10 | 1 | k1 noop -1.25 | 58 | died 723 | 23/80 |
| 52 | 670 | 8 | 13 | none (k1 a_pref **+0.002**) | 43 | **cleared** | 9/79 |
| 51 | 671 | 12 | 1 | (Goomba killed him at take-off) | - | died | 14/71 |
| 47 | 675 | 9 | 2 | k2 **random** U | 53 | blocked, died 722 | 22/136 |
| 34 | 688 | 10 | 10 | none | 43 | **cleared** | 21/105 |
| 13 | 709 | 7 | 11 | none | 43 | **cleared** | 17/215 |
| 9 | 713 | 5 | 9 | none | 50 | **cleared** | 12/213 |
| 8 | 714 | 5 | 10 | none | 49 | **cleared** | 2/296 |
| 6 | 716 | 9 | 11 | none | 43 | **cleared** | 26/179 |
| 0 | 722 | 0 | 1 / 2 / 3 | k1 RB -0.37; random D; random noop | 61/57/55 | blocked | 5/124, 24/106, 24/119 |
| 0 | 722 | 0 | 9 | none | 49 | **cleared** | 5/157, 18/106, 24/198 |

* Take-offs at d <= 34 cleared 5 of 5. Take-offs at d 47-62 cleared 1 of 9.
* Close take-offs climb the pipe wall in states that look like the pipe base, where the network holds A firmly.
  Far take-offs spend take-off+1..+3 in the ambiguous low-air state (section 4).
* At the base, greedy standing jumps cleared 3 of 4. The one that failed released at k1.

First arrivals at x 722, by type (`arrival_traj.py 0 722`):
* **Run-up after falling off the top of pipe 2, landing at x <= 670.** Take-off on the landing frame, then
  take-off+1 at x 675-680, feet row 68-69.
  * Ep 1, 13, 23: released at k1 with noop.
  * Ep 17, 24: released at k3.
  * Ep 15: held fully but took off too early and slow.
  * Ep 9: held, with a k1 margin of +0.002.
* **Same fall, landing at x >= 675.** A non-A action at the landing frame or just before (ep 20 s103 noop, ep 21
  s101-104 noop, ep 22 s134-135 R+B), then take-off at 675-689.
  * Ep 20 and 21 cleared.
  * Ep 22 lost the jump to a random U.
* **Long jump over pipe 2 from x 569-581 (apex row 44 at x 637).**
  * A is released at the apex, re-pressed at x 673 (row 59) and held.
  * Ep 3, 4, 5, 18: Mario lands on the Goomba at x ~697 (a "100" pop-up is visible in `stomp_zoom.png`). He gets a
    weak bounce of 5-6 rows with A held and falls to the base still holding A.
  * Ep 12: lands at x 705 holding A.
  * Ep 19, 28: the flight itself ends at the base.
  * After arriving at the base holding A, the network alternates A-holding actions, walks left and often ends on
    top of pipe 2 until the time limit (ep 3, 4, 28).

### Pipe 4 (x 912, blocking x 898)

| d | x0 | dx | hold | release | outcome | ep/step |
|---|---|---|---|---|---|---|
| 79 | 819 | 9 | 11 | none | **cleared** | 2/315 |
| 75 | 823 | 12 | 1 | k1 U -0.40 | blocked, died 899 | 5/174 |
| 53 | 845 | 10 | 13 | none | **cleared** | 9/95 |
| 38 | 860 | 9 | 11 | none (after releasing A during a double-stomp bounce at s231) | **cleared** | 12/232 |
| 29 | 869 | 10 | 2 | k2 L+B -0.19 | blocked | 17/301 |
| 27 | 871 | 5 | 2 | k1 L+A, k2 L+B -0.52 | blocked, time limit | 24/280 |
| 13 | 885 | 3 | 4 | k4 random R+B | blocked | 5/209 |
| 0 | 898 | 0 | 9 | none | **cleared** | 17/312 |

F2 at pipe 4:
* Ep 20 held A from x 818 (a low hop or bounce) through the landing at 865 and on the ground to the base (890),
  then died.
* Ep 21 held A on the ground from x 845 to the base and died.
* Ep 17 stomp-bounced with A held into the base.

### Same mechanism elsewhere (relevant for other areas)

* **First Goomba.** 6 of the 7 deaths at x 301-306 (ep 0, 7, 8, 11, 16, 27) follow the F2 pattern:
  * a jump comes down at x 222-266;
  * A is re-pressed in the late descent (R+A / R+A+B at feet rows 56-69);
  * Mario lands holding A (a_run 2-3) and keeps holding it on the ground (a_pref +1..+8.6: the network "wants" to
    jump);
  * he walks into the Goomba.

  In ep 7 the press came from random actions; in the other 5 it was the network's own choice.
* **First pit.** Ep 26 died in the pit at x 1122 the same way: A re-pressed at x 1007 just after the apex, then R+A+B
  held for 11 decisions (8 of them on the ground) up to the edge. Ep 2 survived the same spot only because a random R
  at s343 released A.

## 3. What decides success (quantified)

* **Hold length → height** (`rise_vs_speed.py`, all ground take-offs). Rise in rows: hold 1 → 14, 2 → 16, 3 → 21,
  4 → 26, 5+ → 28-29. Pipes 3 and 4 need 22 rows (standing row 49-50 against ground 71-72).
* **Speed → height with a full hold.**
  * Run-up speed 0-6 px/decision: 22-23 rows (about 63-66 px), just enough, and the apex must happen at the wall.
  * 7-12 px/decision: 29-30 rows (about 83 px).

  This matches SMB's jump table: faster runs get a larger initial speed.
* **Main failure at pipe 3.** "A released during the ascent" (F1) and "landing in front with A held" (F2) are about
  equally common at the first arrival (6 vs 7). Take-off position and speed matter in two ways:
  * too early and slow fails even with a full hold (ep 15; probably ep 24 and 17 too);
  * far take-offs are exactly the ones exposed to the ambiguous take-off+1 state.

  All F1 cases with run-up dx >= 8 (ep 1, 13, 23, and ep 5 at pipe 4) would very likely have cleared with a hold of
  4 or more, like ep 9 (x0 670, dx 8) and ep 2 at pipe 4 (x0 819, dx 9).
* **Random actions.** 1 of the 6 pipe-3 F1 cases was a random release (ep 22), and 2 of the 3 failed base jumps (ep
  24). With p = 0.05 and 7 of 12 actions being non-A, a 4-decision hold is broken by chance about 11% of the time and
  an 8-decision hold about 21%.

## 4. Representation

### 4.1 The pivotal decision

* **Gap by region** (`apref_traj.py`). a_pref at take-off+1 (greedy rows), quartiles:

  | take-off x | quartiles | holds A |
  |---|---|---|
  | 640-722 | +0.01 / +0.28 / +0.72 | 83% |
  | 448-608 | +0.24 / +1.06 / +5.12 | |
  | > 912 | +1.47 / +2.23 / +3.21 | |

  At the take-off decision itself a_pref is +5 to +9. Higher up in the jump it grows to +10..+27.
* **Which units push** (`units_ascent.py`). Decomposition of Q[R+A+B] - Q[noop] at the take-off+1 rows (ep 1, 13,
  23, 9, 15, 17, 22, 24):
  * against R+A+B: unit 447 (-10.3..-12.4), 322 (-4.1..-5.0), 429 (-2.9..-3.8), 102 (about -2), 129 (-1.7..-2.4);
  * for R+A+B: 148 (+8.0..+10.0), 446 (+7.3..+8.3), 244 (+2.1..+2.8), 471 (+2.0..+2.4), 335 (+1.2..+1.6);
  * net -1.7..+0.8; ep 9 succeeded at +0.01.
* **What changes between take-off and take-off+1.** Unit 447 rises from 4.5-13 to 17-20 and 429 from 0-7 to 13-15
  as soon as Mario leaves the ground. Both are high when Mario runs on the ground elsewhere (447 has a mean of 13 on
  running ground rows) and when he is low in the air. Unit 349 (the "stuck" unit) is 0 there.

### 4.2 Unit 153 = "airborne in the run-up to a tall pipe"

Unit 153 (`unit_map.py 0 153`, `unit_traj.py`). Mean activation by context:

| context | mean h153 |
|---|---|
| airborne, x 660-715 (before pipe 3) | 12-21 |
| airborne, x 830-880 (before pipe 4) | 6-13 |
| on the ground in those zones | 1-5 |
| pipe bases, top of pipe 2, all stuck states (qmax < 5) | 0 |
| ascents at x 200-300 | median 10 |
| x 944-1100 | 6-7 |
| x > 1100 | low |

* At take-off+1 near pipe 3 h153 is 16.6-23.6; near pipe 4, 17.4-28.5.
* Its 9.weight column is value-like (+0.31..+0.66 for all actions; R+A+B +0.378), so today it does not push A.

Other units active in the early ascent near pipes:
* 93 (+0.16 for R+A+B);
* 244, 322, 349, 367, 379, which are also strongly active at the bases and in stuck states.

### 4.3 Rising vs falling is not represented

* **Matched hidden contrast** (`matched_vel.py`). In the pipe-3/4 zones, rows 55-71: 50 rising (take-off+1..3) vs 64
  falling. Best |d| = 0.66 (units 429, 230, 92, 329, 162, 79, ...); every unit's ranges overlap.
* **Pre-activations at labelled rows** (`gate_check.py`). Units 153, 244, 322, 93, 447, 429, 349 at 20 "hold helps"
  rows and 21 "release needed" rows overlap for the decisive cases, such as ep 22 s135 and ep 20 s103 against ep 13
  s75.
* **Conv features** (`vel_features.py`, `matched_feat.py`). Best single feature |d| = 0.84 on the matched set, with
  overlapping ranges. Best position-invariant channel sum |d| = 0.17 on the global rising-vs-falling set (647 vs 403
  rows).
* **Motion probe** (`motion_probe.py`): all 4 frames replaced by the newest one.
  * In falling rows the older frames lower a_pref from +3.15 to +0.82; in rising rows they change nothing
    (+2.17 → +2.18).
  * They act through the same running-type units (230, 429, 92, 79, 480), with deltas of the same sign in both
    cases.

So the network partly learned "release before landing" but has no clean velocity feature. A hand edit cannot gate
on it without building a detector from features that do not separate the cases.

## 5. Candidate edits and offline replay

Replay = exact `forward()` on all 13053 recorded observations (`replay.py`, `tradeoff.py`). The categories:
* **EPa**: take-off+1..3 of pipe-3/4 run-up jumps (76 rows);
* **P34air / P34gnd**: other air / ground rows at x 640-722 and 820-898;
* **BASE**: on the ground at x 715-723 / 890-899 (228 rows);
* **STUCK**: qmax < 5 (9960 rows);
* **G1**: x 200-330 (320 rows).

Consequence classes for decisions whose A status flips:
* **HOLD**: early ascent, now holds A (good);
* **JUMP**: on the ground with A released, now presses A (a new take-off);
* **PRESS**: in the air after a release, now presses A (bad if it is held to the landing);
* **SUPP**: previous decision held A, base network released, edit holds. Bad when the release was productive.

### C1 (recommended): thresholded copy of unit 153 in dead unit 0, pushing R+A+B — `cand_C1_thr153_T12_d035.npz`

Exact edit:
* `7.weight[0, :] = 7.weight[153, :]`
* `7.bias[0] = 7.bias[153] - 12.0` (= -11.849)
* `9.weight[:, 0] = 0`, then `9.weight[4, 0] = 0.35`

Unit 0 is zero on all 13143 recorded rows (one of 445 dead units). Its old 9.weight column (max |w| 0.054) is
removed, so nothing else changes. The new unit is relu(pre153 - 12): it fires only where h153 > 12.
* The threshold sits above the falling states at x 200-330 (90th percentile 8.2, never above 12) and the ground near
  pipes (90th percentile 10.6).
* It sits below the run-up ascents (17-24).

Edit size: 7.weight 3136 entries (L2 5.69), 7.bias 1 (L2 11.81), 9.weight 12 (L2 0.33). The scale is free: using
s·row, s·bias and 0.35/s gives the same function, if the lead wants a smaller 7.bias change.

Offline effect:
* **Overall.** 55 greedy changes (0.4%), all towards R+A+B; 18 non-A → A, 0 A → non-A.
* **By category.** BASE 0/228, STUCK 0/9960, G1 0/320, EPa 12/76 (greedy-A 0.83 → 0.91), P34air 18/288,
  P34gnd 13/314, other air 7/1246, other ground 5/621.
* **Pivotal decisions fixed** (now R+A+B, new margin):

  | pipe | episode / step | take-off+k | margin |
  |---|---|---|---|
  | 3 | ep 1 s78 | k1 | +0.97 |
  | 3 | ep 13 s75 | k1 | +0.60 |
  | 3 | ep 23 s81 | k1 | about +0.8 |
  | 3 | ep 17 s89 | k3 | flipped |
  | 3 | ep 24 s80 | k3 | flipped |
  | 4 | ep 5 s175 | k1 | +3.01 |

  Successful jumps keep holding with larger margins (ep 9 k1 0.00 → +3 with R+A+B).
* **Not fixed.** Pipe-4 cases close to the wall (ep 24 s282, ep 17 s303 at x 880-890, where h153 = 0) and the random
  release of ep 22.
* **Collateral.**
  * Productive releases suppressed: ep 20 s103 (landing frame at x 678, margin only 0.16); ep 12 s231 (double-stomp
    bounce before pipe 4); ep 10 s298.
  * Press just before a landing: ep 22 s135 (that jump failed anyway).
  * Harmless: ep 25 s68 (ep 25 died to the Goomba anyway); ep 4 s90/91 (a random R+A+B happened there anyway); ep 2
    s334 and ep 26 s216 (a press one decision earlier than the base network's own press).
  * New take-offs at x 681 (ep 6) and x 678 (ep 21, one decision earlier than the base).
* **Call-0 counterfactual (rough).**
  * Gains: ep 1, 13, 23 at pipe 3 (run-up dx 8-10, like ep 9 which cleared); ep 5 at pipe 4.
  * Losses: ep 20 at pipe 3 (if the 0.16 margin flips); ep 12 at pipe 4; maybe ep 10.
  * Net about +1 to +3 crossings out of about 28 attempts. In score terms: gains of +176..+900 px per fixed game,
    losses of 170-330 px.

Why it should generalise: the edit is keyed to a trained, consistent visual context (approaching a tall pipe in the
air), not to recorded timings. It leaves the bases, the stuck states, the first-Goomba area and the level after
pipe 4 unchanged, so it combines additively with stuck- or enemy-area edits (use a different dead unit than 0).

### C1b: same with 9.weight[4,0] = 0.30 — `cand_C1b_thr153_T12_d030.npz`

47 changes, 16 flips. ep 13's k1 margin is only +0.27 and ep 17 s89 does not flip. The collateral is the same minus
ep 25. Softer, but the main fix becomes fragile.

### C2 (simplest, one weight): 9.weight[4,153] += 0.10 — `cand_C2_u153_rab_010.npz`

* 71 changes, 37 flips: HOLD 7 (4 at pipes), JUMP 7, PRESS 12, SUPP 11.
* It includes 5 changes in the first-Goomba area, among them presses just before landing at x 202 and x 242. That is
  F2 risk where 6 of 7 deaths already come from F2.
* ep 13's k1 margin is only +0.14.
* Increasing it to 0.15 / 0.20 gives 50 / 61 flips with more collateral.

Not recommended over C1.

### Considered and rejected

* **Larger δ or all A actions on unit 153.** Each pivotal release and each useful pre-landing release needs about
  the same push per unit of h153. With a push on R+A+B only, the k1 releases of ep 1, 13, 23 need 0.056-0.093; the
  pre-landing releases of ep 21 and ep 22 flip at 0.062-0.065. Pushing all A actions gives the same overlap. No
  value separates them.
* **A threshold or a 2-unit conjunction** (153 with 244, 429, 447, 322). The pre-activations overlap at the deciding
  rows (`gate_check.py`). Tuning coefficients to split specific recorded rows would be overfitting.
* **Pushing R+B together with R+A+B.** At ep 13 s75, Q(R+B) > Q(R+A+B), so the release would just switch from noop
  to R+B.
* **A rising/falling detector from conv features.** No usable feature (section 4.3).
* **"Release-biased" opposite edit.** Push non-A in the low air before the pipes, so Mario always lands with A
  released and jumps at once (close take-off or from the base).
  * It would fix F2 but turn every run-up jump into a short one.
  * It relies on base standing jumps: 3/4 greedy successes, a marginal 66 px for a 64 px pipe, the roaming Goomba,
    and a habit of walking left from the base.
  * Not replayed as a candidate. It is the opposite side of the same trade-off and may be worth one scoring call
    only if C1 disappoints.

## 6. Recommendations for the lead

1. Score **C1** (`work/analysis/pipes/cand_C1_thr153_T12_d035.npz`). Look at pipe-3/4 crossings and deaths at
   722-723 / 898-899. C1 changes no stuck or base decision, so it can be stacked with a stuck-area edit that makes
   the network release A at the bases. That edit would also turn both F1 and F2 failures into quick base jumps.
2. The biggest remaining lever is **F2**: A pressed in the last 1-2 decisions of a descent and held through the
   landing. It accounts for 6/7 first-Goomba deaths, 7/20 pipe-3 first arrivals, 3 pipe-4 failures and the pit death
   of ep 26.
   * It needs "release before/at landing". The network cannot distinguish that state from the early ascent near the
     same obstacle.
   * Edits for it should be evaluated with the same consequence classes (`tradeoff.py`); the replay accepts any
     .npz.
3. Check new calls with `replay.py CALL FILE.npz` and `jumps.py CALL` (`arrival_traj.py CALL 722` gives the
   per-episode crossing story).
