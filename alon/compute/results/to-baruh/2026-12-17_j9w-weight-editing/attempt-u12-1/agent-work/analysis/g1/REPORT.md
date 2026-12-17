# First Goomba (G1, deaths at x 305-313): what is fixable, and a narrow edit

Area: `work/analysis/g1/`. Data: calls 000 (base) and 001 (step 1 = `work/try1.npz`), both calls' recorded
observations, the state tables, and the round-1 object table. Everything is offline: exact `forward()` replays of
recorded observations, statistics, and pictures. `mario_tool.py` was never run. Nothing was fitted or searched. Every
candidate is built on `work/try1.npz` and compared with try1. The scripts are listed in section 10.

## 0. Short answer

* **The 7 deaths are the same in both calls.** All 30 games are identical in calls 0 and 1 up to x 549 or later
  (`g00_overview.py`). The mechanism is the round-1 "F2" pattern: Mario reaches the take-off zone in the air, A is pressed
  while he falls, he lands with A held and cannot jump again.
  * **Policy, fixable by a narrow edit: ep 11 and ep 16.** A high early hop (x 132/139, held 5/4) lands at x 258/259. The
    network presses A in the last falling decision (x 246/247, aPref +2.7/+9.3).
  * **Policy, not narrowly fixable: ep 8 and ep 27.** A hop at x 182/183 is held 2 decisions. A is pressed at x 242, 254
    and 266, the last one with aPref +16. They land at x 275/274 with the Goomba only 54/48 px ahead.
  * **Random-driven: ep 0, 7, 29.** In ep 0 a random L+A at x 202 starts the hop. In ep 7 a random A while falling and a
    random L+A+B at the landing hold A. In ep 29 a random R cuts a correct take-off at k1. Ep 29 is pure bad luck.
* **Route (a), suppressing the useless early hops, has no narrow handle.** 22 of 30 games hop at x 95-183 (24 hop
  starts). No live unit, M-family unit, thresholded copy, or negated thresholded copy separates the early stretch from
  the rest of the level:
  * 0% of hop starts exceed the maximum over other A decisions for every live unit;
  * the best units are 132 (8%) and 213 (2%) for early A decisions in general;
  * only near-constant dead units exceed it, by ~0.03-0.06 of pre-activation.

  The network's own "not yet at the take-off point" veto, unit 37, is active all over the level. Pushing R+B through it
  (`x37rb25`) suppresses 58% of the hop starts but removes 12-16% of the later jump starts, including pit-1 and pit-2
  take-offs. **Do not use.**
* **Route (b), releasing A while falling, is not representable.** No unit isolates the harmful presses (`g12 FALL`). The
  decisive press at x 266, one decision before the x 274-275 landings of ep 8/27 (feet 69, aPref +16), is the twin of
  the k1 hold of a take-off at x 254 (x 266, feet 68, aPref +20).
* **Route (c), one release at the landing followed by the press the network already wants, works where a landing signal
  exists.** Only unit **139** carries a G1 landing transient. It reaches 13.3-14.0 at the fatal landings of ep 11/16 and
  ~13.7 at their last falling decision. Everywhere else in both calls it stays ≤ 11.66, including the take-offs from a
  landing frame of passing games (9.75-11.04).
* **Candidate `L139a` (recommended, narrow):** a thresholded copy of 139 in dead unit 10 that votes R+B (run right with B,
  A released).
  * Exact edit: `7.weight[10,:] = 7.weight[139,:]`; `7.bias[10] = 7.bias[139] - 12`; `9.weight[:,10] = 0`, then
    `9.weight[3,10] = 2.0`.
  * Replay on both calls: **3 changed decisions in 60 games**, all intended. RAB→RB at ep 11 s34/s35 and ep 16 s46.
    Nothing changes at x ≥ 330, in stuck states, at the pipes or in any passing game.
  * Counterfactual on call 1 (try1's own play):
    * ep 11 releases at the landing (x 258) and **starts a jump at x 270** (Goomba +65 px);
    * ep 16 does the same at **x 271** (Goomba ~+65);
    * the other 28 games are identical.
  * Caveat: those take-offs are 16-30 px later than any recorded pass (passes: x 241-254, Goomba +71..+101). Coverage in
    unseen phases depends on 139 exceeding 12 at the landing, which it did in both recorded cases with margins of
    1.3-2.0.
* **Wider variants exist only as trade-offs.**
  * `L139b` (threshold 4) also releases ep 7 and ep 8 (jumps at x 276/282). It also delays the G1 take-off of 2-3 passing
    games by a decision and acts at the pit-1 approach.
  * Round-1 `R7`, rebuilt on try1, gives new jumps at x 270-283 in ep 0, 7, 11 and 16. It changes ~20 decisions per call
    elsewhere, including presses while falling near other Goombas.
  * Neither is recommended blind.
* **Score at stake.** A G1 death costs about 23 points of the 30-game mean (call-1 passing games average 1013 against
  ~310). L139a could recover up to ~2 such games per 30 if unseen phases behave like ep 11/16.

## 1. Data, tools and checks

* `g01_cache.py` builds caches for the valid rows of calls 0 and 1 (13053 and 3391 rows): try1 Q and hidden, Linear-7
  pre-activations, conv features.
  * Exactness: max |Q − recorded| is 4.3e-5 (call 0, base) and 5.3e-5 (call 1, try1), with 100% argmax agreement.
* `g10_replay.py FILE.npz` replays a candidate against try1 on both calls. It reports:
  * greedy changes by situation and A↔non-A flips;
  * every changed decision of the 7 death games;
  * the first changed decision of every game;
  * all changes at x ≥ 330.

  Candidates that change 7.* rows are run through the exact `mario_tool.forward` (util.qh) on all rows.
* `g21_chain.py FILE.npz` is a counterfactual chain. It follows each recorded game (call 1 = try1's own play) with the
  candidate's choices until the first **physical** divergence:
  * new jump, removed jump, cut or added hold, or a direction/B change (MOVE);
  * A-only differences on the ground with no jump either way are not divergences;
  * A-only differences while falling are not divergences either.

  Up to the divergence the recorded observations are exactly what the candidate would see.
* **Physics check** (`g18_fall_physics.py`): holding A does not change a fall measurably.
  * Increment of the fall speed at dy +5: 2.01 rows/decision with A held against 1.98 without (n 194/49).
  * At dy +7: −0.04 against 0.00.
  * At most 0.45 rows at dy +2.
* **Detector gap:** the state table loses Mario in front of the small hill at x 270-283. At ep 11 s36/s37 and ep 16
  s47/s48 the feet are at row 72-73 but the rows are labelled airborne (`g22_state_check.py`). The chain tool treats
  feet row 70-75 while not rising or falling as ground.
* **Random schedule** (`g28_schedule.py`): rebuilt from the RNG definition (seed [3000, ep], one draw per decision). It
  matches every recorded random decision of both calls. It is independent of the network, so it can be extended past
  the recorded end of a game.
* Round-1 tools run on try1 and on the candidates agree:
  * `pipes/replay.py 0`: L139a equals try1 in every category except G1 (3 RAB→RB); the pipe-3/4 pivots are identical;
  * `enemies/replay.py --npz`: L139a flips pivots 11/34, 11/35 and 16/46 and nothing else.
* Pictures (all in `img/`):
  * `ep14_run.png`: a clean run-up;
  * `ep8_hop.png`: the x-182 hop and the A-held landing;
  * `ep11_ep16_landing.png` and `zoom_g1_landings.png`: falls and landings of ep 11, 16 and 8, and ep 15's take-off from
    a landing frame;
  * `stacks_139.png`: the 4-picture observations that unit 139 sees.

  Mario is on the ground in front of the small hill at ep 11 s35-s37 and ep 16 s46-s48, and the Goomba approaches on
  the ground.

## 2. The seven deaths (identical in both calls; `g02_dump.py`, `g15_goomba_dist.py`, `g23_landings139.py`)

The key fact, from all 14 landings in x 230-300 (`g23`):
* In the passing games the last falling decision before the landing lies at **x 221-242**. The network releases there
  (aPref −0.4..−7.3), lands with A released at x 233-254, and jumps.
* In every A-held landing caused by the network's own presses (ep 0, 8, 11, 16, 27) the last falling decision lies at
  **x 246-266**, inside the position trigger of the take-off, and the network presses (aPref +2.7..+16.3).
* So, apart from random actions, the fatal condition is a landing at x ≳ 256.

| ep | origin | presses while falling (x, feet, aPref) | landing (x, Goomba) | ground decisions after (greedy, aPref) | class |
|---|---|---|---|---|---|
| 11 | policy hop x 132 (aP +1.91), held 5, apex row 44 | 246 / 66 / +2.74 | 258, +80 | RAB +1.49, RA +5.85, RAB +6.81, LA, noop | policy; **L139a fixes** |
| 16 | policy hop x 139 (aP +0.12), held 4, apex 46 | 247 / 66 / +9.28 | 259 | RAB +0.80, RAB +2.56, RAB +7.07, LA | policy; **L139a fixes** |
| 8 | hop x 108, then a hop at x 182 (aP +1.08), held 2 (k1 RA +2.39 at x 194) | 242/56/+1.52, 254/62/+2.05, 266/69/**+16.29** | 275, +54 | RAB +3.83, RA +1.61, RAB +2.01, RB | policy; no narrow fix |
| 27 | hop x 183 (aP +6.58), held 2 (k1 RA +2.32) | 242/+1.74, 254/+2.32, 266/**+16.16** | 274, +48 | RAB +3.09, RA +2.92, RAB +2.46, RB | policy; no narrow fix |
| 0 | random L+A at x 202 | 248/59/+1.25, 260/65/+4.86 | 271, +57 | RAB +2.84, LA, LA, RAB, RAB | random start; F2 |
| 7 | random R+A at x 90 (held 8), random A at x 234 (falling), random L+A+B at the landing x 246 | (random) | 246, +92 | RAB ×5 (+1.3..+8.6) | random-driven |
| 29 | hop x 123 (aP +0.01) + random R+A+B in the air; landed at 243 with A released and took off correctly | none | 243 | random R at k1 (x 255) cut the jump | bad luck |

Goomba distances at the passing take-offs are +71 (ep 10, x 254) to +101.

## 3. Route (a): suppress the early hops (`g03`, `g06`, `g07`, `g08`, `g09`, `g17`, `g19`; candidates `x37rb15/25`)

* **The hops.** There are 24 policy hop starts in 22 games: 21 at x 95-139 and 3 at x 182-183, all R+A+B, aPref +0.01 to
  +6.58.
  * They come from a weak, uniform reduction of the R+A+B vetoes (447, 339, 20, 102, 37) relative to the non-hop ground
    decisions at the same x (`g08`).
  * Mario sits at screen x 90-105 there because the camera lags (`g09`). That position is unique to x 100-170 in call 1.
    No unit encodes it.
* **No narrow handle.** For every live unit, 0% of hop starts exceed that unit's maximum over all other greedy-A decisions
  of both calls (`g07`, `g17`). Over all early A decisions (holds included) the best are unit 132 (8.3%) and unit 213
  (1.7%).
  * The M (start-screen) family is negative at the hop starts (means −4..−16), because the camera has left 0 by x 100.
    37 (mean 7.1) and 370 (1.4) are the exceptions.
  * Negated copies relu(c − pre) reach at most 4% (units 26, 93; `g19`).
  * Only dead units separate anything, by ~0.03-0.06 of pre-activation, which is noise (`g06`).
* **Measured anyway: unit 37 → R+B.** 37 is the network's own "before the take-off point" veto: active at x < 236, 0 at
  the take-off and at climb k1-k3.

  | edit (on try1) | early hop starts suppressed | early-air A holds cut | jump starts at x ≥ 330 removed (call 0 / 1) | air A holds at x ≥ 330 cut | non-random changes (call 0 / 1) |
  |---|---|---|---|---|---|
  | `x37rb15`: `9.weight[3,37] += 0.15` | 9/24 | 23/89 | 14/122 (11.5%) / 13/105 (12.4%) | 4.0% / 4.2% | 192 / 195 |
  | `x37rb25`: `+= 0.25` | 14/24 | 45/89 | 15/122 (12.3%) / 17/105 (16.2%) | 6.4% / 6.6% | 294 / 307 |

  * Among the removed take-offs: call 1 ep 3 s186 (x 1008, the pit-1 take-off), ep 5 s311 (x 1345, pit 2) and ep 6 s168
    (k1 of a pit-1 jump).
  * x37rb25 changes the first 200 px of 29 of the 30 games, so even its G1 effect cannot be judged by replay.
  * Not recommended. It is the same class as the round-1 unit-89 edit.

## 4. Route (b): release A while falling at x 234-270 (`g12 FALL`, `g14`, `g02`)

* No unit's pre-activation at the 14 harmful falling presses exceeds its maximum over the other greedy-A rows. The best
  is unit 181: 50% of the targets are above its 99.5th percentile, but its maximum (37.4) is above every target.
* The presses one decision before the landing (x 266, feet 69, aPref +16.2/+16.3) look like the k1 holds of take-offs at
  x 253-266 (feet 68, aPref +4.5..+20). For example, ep 10 s55 at x 266 has aPref +19.9. Units 153, 227 and 20 rise with
  x the same way in both. The earlier presses at x 242-254 do not matter once the x-266 press happens.
* The only falling presses that differ are ep 11/16's at x 246/247 (139 = 13.7). Releasing them is equivalent to the
  landing release below, so route (b) reduces to (c).

## 5. Route (c): one release at the landing, then the press the network already wants (`g12 LAND1`, `g13`, `g16`, `g20`, `g23`, `g24`, `g27`)

* **Why one release is enough.** On the ground with A already held, R+B and R+A+B are physically identical. The next
  observation is therefore the recorded one, and the network's next greedy action holds A in every case:
  * ep 11 RA +5.85; ep 16 RAB +2.56; ep 8 RA +1.61; ep 27 RA +2.92; ep 7 RAB +1.30;
  * ep 0 is the exception: L+A (a left jump).

  The difficulty is releasing **once**. Releasing at every ground decision means no jump at all.
* **A landing signal exists only in unit 139.**
  * In live units the landing transient is weak: units that are higher at the first ground decision than at the second
    are position-driven, falling with x (181, 89, 20, 305; `g16`).
  * 139 (E family; column R+A −0.18, R+A+B −0.12) is active in 1.2% / 4.2% of rows. Its distribution over both calls has
    median −16.1, q99 2.7, q99.9 10.7 and max 14.9 (`g20`).
  * Top values (`g13`):
    * 14.89: ep 0's final decision;
    * 14.00 and 13.30: the A-held landings of ep 11 and 16;
    * 13.74 and 13.68: their last falling decisions;
    * then a gap down to 11.66 and 11.10 (final decisions of ep 16/11), 11.31 (x 1219, greedy R+B), and 11.04/9.75 (ep 15
      and ep 23 taking off on a landing frame at x 244/243, aPref +7.2/+7.7).
  * At the other A-held landings 139 is 6.29 (ep 8), 4.78 (ep 27) and 3.63 (ep 0). G1 climb holds reach 5.4-6.6.
* **What 139 sees** (`g24` maps, `img/stacks_139.png`). A scene baseline comes from the G1 bricks and ? block in the
  upper right (grid rows 0-4, cols 5-6): +13..+22 in total, about the same at the landings and in the climb. The
  decisive part comes from Mario's cells at the bottom middle (rows 5-6, cols 1-4):

  | row | contribution of Mario's cells |
  |---|---|
  | ep 11 s35 landing (14.0) | +1.3 |
  | ep 16 s46 landing (13.3) | −2.3 |
  | ep 15 s33 landing-frame take-off (11.0) | −4.4 |
  | ep 8 s41 landing (6.3) | −4.6 |
  | the next decision after ep 11's landing (2.2) | −6.4 |
  | rising Mario at k1, ep 14 s31 (−1.9) | −13.9 |

  The stacks show Mario coming down from above the bush in the older pictures. It is a "landing after a high fall, in
  the G1 scene" detector, and its selectivity comes from the falling-Mario pattern, not from x.
* **The limit of route (c).** At a landing the network cannot see whether A is held.
  * A release is right after an A-held landing. It costs one decision after an A-released landing (a delayed take-off).
  * 139 separates the two only where it is very high **and** the A preference is weak. That is true at ep 11/16's
    landings (139 13.3-14.0, aPref +0.8/+1.5) and false at the landing-frame take-offs (139 ≤ 11.04, aPref ≥ +7.2).
  * For ep 8 the landing (139 6.29, aPref +3.83) has the same 139 level as ep 10's successful take-off from a landing
    (6.93, aPref +3.00). The two need opposite actions, so no threshold covers ep 8 without delaying ep 10.

## 6. Candidate L139a (recommended): `cand_L139a.npz`

**Edit** (`g11_make.py L139a`; dead unit 10 has recorded hidden 0 everywhere and try1 pre max −0.98):
* `7.weight[10,:] = 7.weight[139,:]`
* `7.bias[10] = 7.bias[139] − 12` (−0.1230 − 12 = −12.123)
* `9.weight[:,10] = 0`, then `9.weight[3,10] = 2.0` (R+B)

The new unit is relu(pre139 − 12).

**Size and justification.**
* T = 12 sits inside the gap of the pre139 distribution: the targets are 13.30-14.00, and the highest greedy-A
  non-target is 11.04.
* The push needed at the weakest target (ep 16 s46) is 1.6 / 1.30 = 1.23 per unit. w = 2.0 gives margin ×1.6.
* A take-off from a landing frame (aPref ≥ +7.2) would flip only if pre139 > 15.6, above the recorded maximum of 14.89.
* Edit size: 7.weight row 3136 entries (L2 of change 6.85), 7.bias 1 entry, 9.weight column 12 entries (L2 2.02).
* As with C1 the scale is free: (s·row, s·bias, 2/s) is the same function.

**Replay, both calls** (`out_L139a.txt`):

| | call 0 | call 1 |
|---|---|---|
| greedy changes (non-random) | 3 of 12420 | 3 of 3229 |
| A→non-A / non-A→A | 3 / 0 | 3 / 0 |
| changes at x ≥ 330, stuck rows, jump starts, climb holds, pipe pivots | 0 | 0 |
| changed decisions | ep 11 s34 (x 246, falling, RAB→RB), s35 (x 258, landing, RAB→RB); ep 16 s46 (x 259, landing, RAB→RB) | same |
| first change in passing games | none (23/23 identical) | none |

**Counterfactual chain, call 1** (`g21_chain.py`):
* ep 11: s34-s35 release (no physical effect), then **NEW JUMP at s36, x 270**, with R+A (aPref +5.85, unit 10 = 0 there,
  pre139 2.2). Goomba +65.
* ep 16: s46 release, then **NEW JUMP at s47, x 271**, with R+A+B (aPref +2.56). Goomba ≈ +65, interpolated between +89
  at x 247 and +53 at x 283.
* The 28 other games have no divergence.
* Random schedule (`g28`): the next random decisions are ep 11 s48 (R+B) and s56, after the climb (s37-s42); ep 16 s50
  (random A, which keeps A held) and s70.
* The other pivots of the round-1 list (0/42-44, 8/38-41, 27/38-41, 16/45, 6/187, 18/130, 2/410, 26/217) are unchanged.

**Will the late jump work?** This is not certain.
* Passing take-offs at x 241-254 reach the brick row (x 320-400, top at feet row ~50) near their apex.
* A take-off at x 270 reaches the bricks' left edge at about k4, with the feet near row 50. It may clip the corner and
  climb on, or be stopped against the side.
* It passes over the Goomba at k ≥ 4 with the feet ~60 px up.
* My estimate: likely, but this is the main risk of the candidate. An R+A take-off from x 270 has never been observed.

**Generalisation.** The trigger is a trained unit's strong landing response in the G1 scene. It is not a recorded x or
timing.
* It covers the "high early hop, landing at ≈ x 255-262" pattern, which is 2 of the 30 games here.
* In other phases 139 may stay below 12 (no fix, no harm).
* It may also exceed 12 at a take-off from a landing frame with a weak A preference; that take-off is then delayed one
  decision, which is mild.
* Expected test gain: small but positive, up to ~+45 points if both recorded cases recur and their jumps succeed.
  Collateral risk: about nil.

## 7. Other candidates (all replayed on both calls; full lists in `out_*.txt`)

| candidate (on try1) | G1 effect (call-1 chain) | passing G1 games | elsewhere (non-random changes at x ≥ 330, call 0 / 1) | verdict |
|---|---|---|---|---|
| **L139a** relu(pre139−12) → R+B 2.0 | ep 11 jump x 270, ep 16 jump x 271 | unchanged | 0 / 0 | **recommended** |
| **L139b** relu(pre139−4) → R+B 2.0 | ep 7 jump x 276 (+56); ep 8 release at x 254/275 then jump x 282 (+44; chain ends at the x-254 falling R+A→R+B, which adds B); ep 11 / 16 as L139a; ep 0 / 27 unchanged | **ep 10 take-off at x 254 removed; ep 15's take-off from a landing frame at x 244 removed (call 0: also ep 23 at x 243)** → delayed, outcome unknown | 8 / 6: releases while falling on the pit-1 approach (x 1014-1021: ep 2, 17, 26 — A pressed again next decision), x 1221-1226, x 1513; call-1 ep 6 new jump at x 1224 | only with a scoring test; trades a few delayed passes for ep 7/8 |
| **R7** `9.weight[3,122] += 0.15; 9.weight[4,26] += 0.8` (round 1, on try1) | ep 0 right jump x 279 (+48); ep 7 x 276 (+56); ep 11 x 270; ep 16 x 283 (+53); ep 8 / 27 no release (RA→RAB, A still held) | unchanged | 22 / 19, incl. presses while falling near other Goombas (x 657-677, 1219-1222, 1686) and air moves near the pipe-3/4 Goombas (8 games outside G1 diverge in call 1: ep 3, 5, 6, 9, 13, 18, 21, 28) | not recommended (F2 risk elsewhere) |
| **x37rb15 / x37rb25** unit 37 → R+B | changes the first 200 px of most games | most games diverge before x 200 | 95-142 changes; 11-16% of jump starts removed (pit take-offs) | do not use |

## 8. Luck versus fixable policy

* **Bad luck:** ep 29 (random cut at k1), largely ep 7 (two random actions in a row) and the start of ep 0 (random
  hop).
  * A random non-A action hits k1 or k2 of the G1 climb in about 6% of games (2 × 0.05 × 7/12), which turns the climb
    into a short hop onto the Goomba.
  * Random A presses also start or prolong early hops.
  * So some G1 deaths will remain whatever the policy.
* **Fixable in principle, but not representable:**
  * ep 8 and 27 (hop at x 182-183 held 2), and ep 0's own presses. Fixing them needs "do not hold A in useless early
    hops", an early-stretch detector the network lacks;
  * or "release A at every A-held landing", the general F2 cure. It needs an A-held or landing feature that the network
    does not compute (round 1: best landing AUC 0.68; route (c) above).
  * Building such a detector from conv features would mean fitting a classifier, which the rules exclude.
* **Fixed narrowly:** ep 11 and 16 (L139a), in replay.
* Score at stake: ~23 points of the 30-game mean per G1 death. All 7 are ~164 points, but realistically only the two L139a
  cases are addressable now.

## 9. Notes for the lead

* L139a uses only dead unit 10. Units 11 and 12 are still free. It is additive with C1/E1 and with edits from other areas
  as long as they leave unit 139's row and the R+B row margins at the two landings roughly intact. The margins after the
  edit are ep 11 s35 −2.5 and ep 16 s46 −0.97 (aPref).
* Re-check any combined file with:
  * `g10_replay.py FILE.npz`, which compares with try1, both calls;
  * `g21_chain.py FILE.npz`, the call-1 chain;
  * `enemies/replay.py --npz FILE.npz`, which compares with base and has the G1 pivots.
* What to watch if it is scored:
  * ep 11 and ep 16 should not die at x ~310; they should jump at x 270/271.
  * Every other game is unaffected by this edit (identical replay chain).
  * If ep 11/16 still die, the late take-off (Goomba +65, brick corner) is the reason, and route (c) is exhausted for G1.

## 10. Scripts and files (all in `work/analysis/g1/`; run as `cd <packet> && <python> work/analysis/g1/NAME.py ARGS`)

**Library, cache and replay**
* `g1lib.py`: shared loaders, exact Q for candidates, situations.
* `g01_cache.py`: caches (`cache_00N.npz`, `feat_00N.npy`; regenerable).
* `g10_replay.py FILE...`: replay against try1, both calls.
* `g21_chain.py FILE`: counterfactual chains.
* `g26_all_outputs.py`: verifies every `cand_*.npz` (float32, all keys, protected arrays bit-identical) and writes
  `out_<name>.txt` from g10 + g21.

**Episodes, Goomba, physics, schedule**
* `g00_overview.py`: per-game hops, and call 0 = call 1 up to x ≥ 549.
* `g02_dump.py CALL XLO XHI EP... [--units]`: decisions with try1 greedy, aPref and units.
* `g15_goomba_dist.py`: Goomba distance per decision.
* `g18_fall_physics.py`: A while falling.
* `g22_state_check.py`: detector gap at x 270-283.
* `g28_schedule.py`: random schedule, verified and extended.

**Route (a)**
* `g03_zone_units.py`, `g06_zone_sep.py`, `g07_zone_sep_A.py`, `g17_family_M.py`, `g19_low_sep.py`: early-stretch
  separability.
* `g08_hop_decomp.py`: what drives the hops.
* `g09_screenx.py`: camera lag.

**Routes (b) and (c), unit 139**
* `g12_target_sep.py FALL|LAND1`, `g14_pair_decomp.py`, `g16_landing_units.py`.
* `g13_top_rows.py U`, `g20_dead_check.py`, `g23_landings139.py`, `g24_map139.py`: unit 139.

**Pictures and candidates**
* `g04_unit_profile.py`, `g05_show.py`, `g25_zoom.py`, `g27_stacks.py`: profiles and pictures (`img/`).
* `g11_make.py NAME`: builds `cand_L139a.npz`, `cand_L139b.npz`, `cand_R7.npz`, `cand_x37rb15.npz`, `cand_x37rb25.npz`.
* `g29_verify_L139a.py`: explicit value check of the recommended file. It confirms:
  * unit-10 row = row 139, bias = b139 − 12, column = R+B 2.0;
  * everything else equals try1;
  * the protected arrays equal base.npz.
