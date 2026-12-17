# SYNTHESIS: baseline failures, unit map, ranked hand edits (call 000)

Analyst: synthesis. Inputs: `work/BRIEF.md`, `README.md`, the seven analyst reports (low-regime, jump-phase, first-goomba,
pipe-zone, unit-atlas-A/B/C), plus my own checks on `log/calls/000`. All scripts, outputs, candidate networks and PNGs are in
`work/analysis/synthesis/`. Everything is offline: no `baseline/score/step/tokens` calls, no game play, no fitting, and no
weight search. Each edit below was specified by hand, and I give the reasoning for its size.

Conventions:
- "Changed rows" are argmax changes on the 13053 rebuilt rows, computed from exact float32 hidden activations
  (`low-regime/hidden_exact.npz`: max |dQ| against the record 4e-5, argmax agreement 100%; evaluator `synthesis/evalx.py`).
- LOW / MID / HIGH = baseline Qmax <= 5 / 5-50 / > 50. d = px to the next pipe block (594, 722, 898).
- Phases G/U/D (ground/up/down) come from the jump-phase labels.
- Do not use `work/scripts/edit_tools.effect` to count changes from small edits. It compares float16 cached features
  with the recorded Q and flags 18 rows (17 LOW) as changed **on the unedited network** (`s13_noise_floor.py`).

## 0. Bottom line

1. **Where the 30 games end.** The 758.8 score breaks down as:
   - 7 deaths at the first Goomba (x 305-313);
   - 12 games that end before pipe 3 (x 681-723, including 4 time-outs);
   - 6 that end between pipes 3 and 4 (x 800-899, including 1 time-out);
   - 5 that get further (x 1122-1792).

   Games that pass a milestone end on average at x 896 (first Goomba), 1095 (pipe 3) and 1360 (pipe 4). Each first-Goomba
   save is therefore worth about +586 x; each pipe-3 time-out converted into a pass about +373.
2. **One mechanism runs through 22 of 30 games: A held into a landing (the A-trap).** The net cannot see whether A is
   held. It presses A on scene cues whether or not Mario stands (unit 15 at x 241-254; the approaches to pipes 3/4), and
   it keeps choosing A-actions after landing, so no new jump can start.
   - This is the whole story of all 7 first-Goomba deaths.
   - It is part of 14 of the 18 pipe-zone failures, and of ep 26's death at the pit.
3. **Second mechanism: retreat at a tall pipe base.** The net picks L+A+B there, Mario reaches the left screen edge, and
   he hops in place there until the time limit. This accounts for all 5 time-outs (9131 of the 10526 LOW decisions).
4. **Smaller mechanisms:**
   - a Goomba walks in from behind while Mario is stuck at a base (6 deaths);
   - a running jump is cut one decision after the ground press (eps 1, 13, 23, plus ep 5 at pipe 4);
   - braking with L+A in the air (eps 10, 25).
5. **No hidden unit codes "descending".** The best unit, u89, has AUC 0.57 against rising; the best conv feature has AUC
   <= 0.69. A general "release A while falling" is therefore not available as a W9 edit. The usable levers are
   situation-specific units:
   - u122: Goomba close ahead while Mario stands;
   - u349/u367: tall pipe lip at screen centre with Mario below it;
   - u463: Mario stopped in front of an obstacle.
6. **Proposed first scoring call: `work/analysis/synthesis/cand_E2_E1chalf.npz`** (3 entries of `9.weight`).
   - In the offline replays, first-Goomba take-offs start in eps 7, 8, 11, 16 and 27, and every stuck state becomes
     "push right with R+A+B".
   - Rough ceiling: +100 to +140 if the side effects are neutral. This is not a prediction.

## 1. Consolidated causal picture

### 1.1 Per game

Sources: FG = first-goomba, PZ = pipe-zone, LR = low-regime, SY = my checks.

| ep | max x | end | what kills it | addressed by |
|---|---|---|---|---|
| 0 | 305 | died | 1st Goomba: random L+A* hop (x 202); A-action while descending (x 248); A held on the ground p19-25 (FG) | E2: release p21, then the recorded L+A (leftward jump, unclear) |
| 1 | 722 | died | ground press at x 667, then noop at x 675 (beats R+A+B by 0.99, SY); air press at x 684 held into the pipe-3 base; L+A+B; Goomba from behind | none of R1-R3 |
| 2 | 1792 | died | passed everything; pipe-2 stall of 189 decisions | - |
| 3 | 722 | time | stomp bounce; air press at x 673 held into the base; retreat onto pipe 2 (x 612); hop loop of 1757 decisions | E1c |
| 4 | 722 | time | as ep 3 (loop of 1852 decisions) | E1c |
| 5 | 899 | died | pipe-3 A-trap for 41 decisions (escaped via a policy R+B); pipe 4: jump cut by up (x 835), air press at x 847, retreat to x 818, Goomba walking left | E1c (partly) |
| 6 | 686 | died | air press just before landing on pipe 2; walked off its top with A held; landed in front of a Goomba | - |
| 7 | 312 | died | random A*/L+A+B* at landing (x 234/246); R+A+B x5 on the ground | E2: take-off at x 276 (Goomba 21.6 px ahead) |
| 8 | 309 | died | own hop from x 182 lands at x 266; A-actions in the air at x 242-266 | E2: take-off at x 282 (14.6 px) |
| 9 | 1244 | died | later | - |
| 10 | 800 | died | cleared pipe 3 high; L+A x4 in the air; landed between the two Goombas | - |
| 11 | 310 | died | own hop lands at x 258; air press at x 246 | E2: take-off at x 270 (24.6 px) |
| 12 | 1231 | died | later | - |
| 13 | 723 | died | as ep 1 (noop at x 678 beats R+A+B by 1.73) | - |
| 14 | 683 | died | stood on pipe 2 with A released (up, noop, noop) and walked off; air press at x 671 | - |
| 15 | 722 | time | slow (6.7 px/decision after braking); hit the pipe face; retreat; loop of 1870 decisions | E1c |
| 16 | 310 | died | own hop; air press at x 247 | E2: noop at x 259, then R+A at x 271 (probable) |
| 17 | 1410 | died | later (second pit) | - |
| 18 | 864 | died | air press at x 819 held through the landing; ran into a Goomba | - |
| 19 | 722 | died | re-jumped from the pipe-2 top; air press at x 670 held into the base; Goomba from behind | (R3?) |
| 20 | 890 | died | A held on the ground at x 841-889; collapse at the pipe-4 base; L+A+B retreat into a Goomba | E1c (partly) |
| 21 | 898 | died | A-trap at the pipe-4 base for 19 decisions; Goomba from behind | (R3?) |
| 22 | 722 | died | slow; short press; air press at x 704; A-trap for 15 decisions; Goomba from behind | (R3?) |
| 23 | 723 | died | as ep 1 (noop at x 678 beats R+A+B by 1.63) | - |
| 24 | 898 | time | air press at x 872 held into the pipe-4 base; retreat; loop at x 812 for 1693 decisions | E1c |
| 25 | 681 | died | airborne since x 548; L+A braking; landed on a Goomba | - |
| 26 | 1122 | died | first pit: in-air R+A+B at x 1007, held until x 1110 (A-trap) | - |
| 27 | 308 | died | own hop from x 183; air press at x 242 | E2: take-off at x 282 (13.6 px) |
| 28 | 721 | time | air press at x 694 held into the base; retreat; loop of 1877 decisions | E1c |
| 29 | 313 | died | a random R* cut its real take-off at x 243 to one decision | not fixable by one decision |

### 1.2 Mechanisms (reach, evidence, why the net does it)

**M1 A-trap (22 games: the 7 first-Goomba deaths, 14 pipe-zone failures, ep 26).** Ep 29's re-press at x 267 is also
in the air and held into the landing, but the random cut before it makes it unfixable by one decision.
- Landings with A held (jump-phase): 464 of 617 (75%), or 50% outside the time-outs and 41% with Qmax > 20. After such a
  landing the next take-off comes after a median 8 ground decisions, versus 2 when A was released.
- In the pipe zone, 76 of 175 fresh presses happen in the air and 39 of 62 landings happen with A held (PZ).
- At the first Goomba, every survivor presses at x 241-254 while standing with A released; every death is airborne at
  that spot. This is visible in `m_first_goomba_e8.png`:
  - ep 8: R+A at x 242-266 in the air, then R+A+B/R+A on the ground (Q 41 -> -6);
  - ep 2: R+B while descending, then R+A+B from the ground at x 250.
- The trigger is a place cue (unit 15, R+A+B +0.48, keyed on the far-left bush). On the death's first standing frame the
  hidden vector has cosine 0.95-0.99 to a survivor's take-off frame. The only real difference is the invisible button
  state (FG).

**M2 Retreat and edge loop (5 time-outs, and ep 20 / ep 5 deaths).**
- At the pipe-face contact u349 rises 3 -> 18 and u367, u432, u463 switch on, while about 20 running units switch off.
  Qmax collapses to 0-3, R+A+B falls about 4 below a near-tie of R+A, A, up and L+A+B, and L wins by a median 0.43 (max
  1.75; SY) in the first 5 decisions.
- Because the camera never scrolls back, the pipe stays at screen centre and the same units stay on at the edge
  (u349 14.0 at the edge vs 17.7 at the base).
- At the edge, the best right action trails by a median 0.23 at x 611 and 0.75 at x 812 (SY), yet it is chosen in only
  1.2% / 0.1% of decisions. See `m_base_escape_and_edges.png`, rows 3-4: Mario cut off on the pipe-2 top at x 612, and on
  the ground at x 812, A held, Q about 0.

**M3 Goomba from behind at a base (eps 1, 13, 19, 22, 23, 21).**
- Mario stands 0-19 decisions at the base with A held. The Goomba he jumped over walks in (offset -13 to -40 px on
  arrival).
- Only a release followed by a press within about 2-3 decisions would save him (PZ). Patience-type fixes (R2) do not.

**M4 Jump cut right after a ground press.**
- 43 policy cuts happen at press+1 with Qmax > 20. u153 is about 0 in all but four of them: the failed running jumps
  before pipe 3 (eps 1, 13, 23; noop wins by 0.99-1.73) and ep 5 at pipe 4 (up wins by 0.40). In those four, u153 is
  17.6-21.7 (`s5_cuts.py`).
- Survivor ep 9 kept R+A+B there on a 0.00 tie with noop. The noop advantage comes mostly from u447 (+10.9 to +12.4
  for noop over R+A+B; `s4_takeoff.py`). The montage `m_pipe3_noopcut_e1.png` shows this sequence for ep 1.

**M5 Speed loss / air braking.** Noop is chosen in 34% of decisions at x 640-700, and L+A in 17% just after pipe 2 (PZ).
This makes the approach slow (eps 15, 22, 24, 17) or drops Mario onto Goombas (eps 10, 25).

### 1.3 Contradictions reconciled

- **"LOW units push against R+A+B" (LR, PZ, brief) vs "this subset pushes for R+A+B" (atlas A).** Both are true. The
  regime is a balance of large opposing terms:
  - against R+A+B: u349 +16.8, u322 +7.2, u367 +6.6, u432 +5.3, u379 +2.7;
  - for R+A+B: u148 -15.0, u446 -7.9, u137 -6.6, u463 -4.4, u244 -2.0;
  - net gap 2.22, of which the bias contributes -0.48 (LR exact decomposition).

  Consequence: LOW decisions are near-ties (median top-2 gap 0.04 at x 611, 0.24 at a settled base). Atlas "flip" counts
  overstate the roles of single units in LOW, and any edit of 1-2 Q-units reorders the whole regime. The per-row
  decomposition is the stronger evidence.
- **Edge-loop gap: PZ "best R action 0.19-0.26 below the max" vs LR "R+A -0.38, R+B -0.82".** PZ quotes medians and LR
  quotes means. I measured the medians: R+A 0.23 / R+B 0.78 / R+A+B 2.17 at x 611, and 0.77 / 0.87 / 1.35 at x 812.
- **"Press earlier before pipe 3" (initial framing) vs PZ.** The failed ground presses (x 660-678) were not later than
  the successful ones (670-689). What separates the groups is whether the press is made standing and whether A stays
  held. My press+1 check confirms this.
- **Landings with A held: jump-phase 75% vs PZ 63%.** The populations differ. The jump-phase figure includes the hop loops
  (89% in LOW); without the time-outs it is 50%, and 41% with Qmax > 20.
- **u122 "silent in the air" (FG) vs E2 changing 5 descending rows at x 770-804.** u122 also fires during some descents
  near the Goomba pair between pipes 3 and 4. There E2 mostly releases A (R+A+B -> R+B), which is harmless or helpful,
  but it turns two rows into a leftward choice.
- **u89 as the best "DOWN" unit (jump-phase) vs u89 as a long-held-jump unit (atlas C).** These are consistent: u89 tracks
  hold length and height, not vertical velocity. It already favours R+B (+0.13) over R+A (-0.20), and boosting it cuts
  32-36% of early-ascent A-choices.
- **"Edge and base differ only in degree" (LR).** My state table refines this (`s2_base_states.py`):

  | state | u463 | u379 |
  |---|---|---|
  | settled at the base | 16.9 | 7.8 |
  | edge, x 611 | 8.0 | 9.6 |
  | edge, x 812 | 10.4 | 11.3 |
  | airborne at the base | 10.8 | |
  | first ground rows | 15.9-20.5 | |
  | rising | 10.0 | |

  So u463 separates "standing at the base" from both the edge and the air, but not rising from falling. R3 is built on
  this.
- **Prevention shares (PZ: (b) landing with A released 50-60%, (a) never retreat 20-30%).** Both are judgements. Only (a)
  can be implemented with today's units, plus E2 as a special case of (b).

## 2. Unit map (units that matter for the failures)

The cols column gives centred W9 entries (W9[a,u] - mean over actions). "Value" is the column mean, which shifts every Q
equally. Activation levels are means over the LOW / HIGH rows from `s14_unitcols.py`; detections come from the atlases.

| group | unit | detects | key output (centred) | level LOW / HIGH |
|---|---|---|---|---|
| pipe-blocked (LOW) | 349 | tall-pipe lip at screen centre, Mario not above it (layout only; static/real 1.00) | R+A+B **-1.05**, R+B -0.18, L+A+B +0.24 | 13.6 / 0.2 |
| | 367 | twin of 349 (r 0.95) | R+A+B **-0.73**, R+B -0.13 | 7.9 / 0.1 |
| | 322, 379 | pipe 0-80 px ahead, static scene | R+A+B -0.38 / -0.23, R+B -0.25 / -0.06, L+A+B +0.16 / +0.08 | 14.8 / 0.3; 9.6 / 0.2 |
| | 432 | blocked by a pipe or touching a Goomba | R+A+B -0.38, R+A -0.13, L+A+B +0.17 | 10.8 / 0.9 |
| counterweights | 137, 463, 244, 335 | Mario left of a tall pipe / stopped at an obstacle (463: 2x at the base vs the edge) / pipe next to him / touching the pipe | R+A+B +0.52 / +0.41 / +0.28 / +0.16 | 10.6, 9.0, 5.5, 3.0 / <= 1.6 |
| pipe-2 retreat | 382, 329 | left of an upcoming pipe (pipe-2 stalls) / pipe-2 cloud place cell | L+A+B +0.38 / +0.14, R+A+B -0.73 / -0.30 | rare |
| tonic | 148, 446 | always on; 148 higher when stuck, 446 lower | R+A+B +0.24 / +0.12 (148 gives about +12.8 to R+A+B in each LOW row) | 52.8 / 35.3; 51.3 / 62.8 |
| running and value | 471, 79, 170, 389, 92, 310, 313, 480, 179, 166, 234, 248, 280, 102, 267, 162, 427, 132, 305 | Mario at the scroll column with a clear path; off at pipe faces | column means +0.13..+0.26, together about +28 on every Q; action leanings <= 0.12 | 0 / 20-30 |
| running, action-relevant | 447 | clear path, on or above the bricks | R+A+B **-0.53**; drives the noop at press+1 | 0 / 19.7 |
| | 230, 339, 20, 37 | open ground / brick areas / scrolling / pits | anti-A: R+A+B -0.23, -0.12, -0.31, -0.61 | 0 / 5-15 |
| jump / air | 153 | take-off and whole arcs near tall pipes (17-26), also descents | R+A +0.21, R+B -0.13 | 0 / 3.0 |
| | 89, 227 | long-held jump (A >= 9 decisions) / airborne with an enemy below | R+B +0.13, R+A -0.20 / R+A +0.37 | 0 / 5-7 |
| | 70, 448, 228, 189, 93 | airborne over an obstacle / rising / under blocks | 70: R+A+B -0.39, R+A +0.19; 448: R+B -0.27 | 0 / 4-6 |
| place cells | 15, 429 | first-Goomba take-off scene (bush / hill cues) | 15: R+A+B **+0.48** (the x 241-254 trigger); 429: value -0.59 per unit | 0 / 8-17 |
| | 17 | start screen with Mario left of the scroll column | noop +0.20, up +0.22, R+A+B -0.73 (79 start noops) | 0 / 0.7 |
| danger | 122 | Goomba within about 20 px ahead **while standing** (0 in the air at the first Goomba) | flat about -0.6 for every action (value only) | 0 / 0.6 |
| | 139 | coming down in front of a hazard (sparse) | R+A -0.18, R+A+B -0.12 | 0 / 0.2 |

## 3. Ranked candidate hand edits

### R1. E2: `9.weight[4,122]` -0.5955 -> -0.7755 (-0.18; R+A+B row, one entry)

**Mechanism.** u122 is 14.5-24 on the first standing row of a first-Goomba death and at most 7.8 at survivor take-offs.
Penalising only R+A+B there releases A (R+B or noop). On the next row the net presses with R+A, which is not penalised,
or with R+A+B once its lead has grown. Generality: u122 means "Goomba close ahead, Mario standing" for any Goomba, though
it is active in only 0-6% of rows outside x 150-345.

**Size.** A row flips when d > margin / h122 (FG `s5_thresholds`):
- release rows need 0.05-0.16;
- press rows that must not flip allow at most 0.21 (ep 7) and 0.30 (ep 16);
- survivor take-offs allow at most 0.41 or more.

0.18 lies inside the 0.16-0.21 window.

**Offline effect (verified exactly).** 16 of 13053 rows change: LOW 0, MID 6 (1.1%), HIGH 10 (0.5%).

Replays (`s10_e2_replay.py`) are exact until the first real take-off:

| ep | release | press | Goomba distance at take-off |
|---|---|---|---|
| 7 | R+B at x 265 | R+A+B at x 276 | 21.6 px |
| 8 | R+B at x 275 | R+A at x 282 | 14.6 px |
| 11 | R+B at x 258 | R+A at x 270 | 24.6 px |
| 27 | R+B at x 274 | R+A at x 282 | 13.6 px |
| 16 | noop at x 259 | R+A at x 271 | |

Ep 0 releases and then takes the recorded L+A (leftward). Ep 29 is unchanged. In the baseline, take-offs 12.6-16.6 px
from the Goomba survived 2 of 2, and take-offs 24.6-34.6 px away survived 22 of 23.

Other HIGH changes, in the Goomba-pair zone:
- e17 at x 763 (ground R+A+B -> down) and at x 770 / 776 (descending -> R+B);
- e10 at x 797 and e24 at x 804 (descending -> R+B);
- e20 at x 799 (-> L);
- e18 at x 766 (rising R+A+B -> L+A).

**Expected gain.** 4-5 first-Goomba saves, about +78 to +98, if the saved games then behave like the 23 survivors.

**Risks.**
- The window comes from 30 games and is narrow.
- Ep 17, the only game that got past the Goomba pair, is altered at x 763-776.
- If a death's R+A+B lead never outgrows the penalty, Mario keeps releasing and still dies (no worse than the baseline).

### R2. E1c-half: `9.weight[4,349]` -1.3056 -> -0.7799 (+0.526) and `9.weight[4,367]` -0.8063 -> -0.4434 (+0.363)

Full E1c (LR) is the same change at twice the size (+1.051 / +0.726), which sets both entries to their column means.

**Mechanism.** u349 and u367 are the largest terms against R+A+B whenever a tall pipe stands at screen centre with Mario
below its lip: at the base, at the edge, and while arriving. Halving their R+A+B penalty makes R+A+B the argmax of the
whole stuck regime. The effects:
- no L+A+B retreat;
- Mario walks back from any edge;
- every jump started at a base is held, since rising rows are MID and already prefer R+A+B by a median 5.5 (p10 1.1).

This applies to every tall pipe (2, 3, 4).

**Size.** Half the distance to the column mean adds +10.3 to R+A+B at the x 611 edge, +8.4 at x 812, and +13.6 at a
settled base (mean u349 / u367 there). The R+A+B deficits are 2.2, 1.4 and 4.3, and 7.6 on the first ground rows. The
resulting median margins are 7-10. The full version gives margins of 15-24 and leaks more into MID/HIGH.

**Offline effect** (`s12_e1c_half.py`):
- LOW: 10348 of 10526 rows change (98.3%). Both edges become 100% R+A+B, the settled base 205/209, retreat-move 846/854.
  Only 25 LOW rows keep another argmax, none of them at an edge.
- MID: 171 of 553 rows (30.9%). The base becomes 136/136 R+A+B. The approach (d 6-80 px) becomes 247/298 R+A+B; its
  noop rows are unchanged.
- HIGH: 26 of 1974 rows (1.3%):
  - 16 in the pipe-2 approach at x 509-560 (eps 1, 9, 13, 14, 15, 19, 22, 23, 25, 28): R+B/A/R+A -> R+A+B with old gaps
    0.03-2.46, i.e. one decision earlier or with B added;
  - 7 at x 769-890;
  - 2 descents of ep 12 at x 949-951;
  - ep 26's pit-death row.
- Full E1c: LOW 98.5%, MID 33.3%, HIGH 41 rows.
- No change below x 412, so it is disjoint from E2.

**Expected behaviour.** Each stall becomes "push right with A held until a random non-A action releases it (2.9% per
decision, about 34 decisions on average), then a held jump". Baseline support:
- all 4 stays at a base with no live Goomba escaped (13-89 decisions);
- fresh base presses held >= 9 decisions cleared 8 of 8 (PZ).

**Expected gain.** The 5 time-outs: eps 3, 4, 15, 28 (pipe 3: +373 each) and ep 24 (pipe 4: +462), up to about +65.
Partial help for eps 20 and 5.

**Risks.**
1. It removes the policy's own R+B flicker releases, which caused 7 of the 13 baseline escapes.
2. Base deaths from Goombas behind (1, 13, 19, 22, 23, 21) are not helped.
3. The earlier A press before pipe 2 in about 9 games has an unknown effect.
4. In the MID approach to pipes 3/4, A/L+A+B choices become R+A+B: more rightward motion, with A still held.

### R3. SEQ, a follow-up for M3 (6 entries; try only after R2's trace)

**Change.**
- `9.weight[3,322]` += 0.25 and `9.weight[4,322]` += 0.25;
- `9.weight[4,463]` += 0.1155 and `9.weight[3,463]` -= 0.1155;
- `9.weight[4,379]` -= 0.075 and `9.weight[3,379]` += 0.075.

**Intent.** This is LR's preferred policy:
- away from the pipe: R+B, so A is released and Mario walks right;
- settled at the base: R+B and R+A+B nearly tied, so normal row-to-row noise (the baseline flickers in 24% of base rows)
  yields release -> press pairs, and therefore fast base jumps;
- in the air: unchanged.

**Size.** These are hand solutions at the state means:
- the differential 0.231·h463 - 0.15·h379 brings R+A+B - R+B to about 0 at a settled base (baseline about -2.9) and keeps
  R+B ahead at the x 611 edge (baseline about -1.2);
- the shared 0.25·h322 (+3.7..3.9) lifts both actions above A, L+A+B and up, which are within 1.3 of the max there.

**Offline effect** (`s9_eval_more.py`): 97.2% of LOW rows change.
- Edge x 611: R+B 7398/7491.
- Edge x 812: R+A+B 1191, R+B 542. This is not what was intended.
- Settled base: R+A+B 97, R+B 91, L+A+B 18, A 3 (median gap -0.07; p10 -2.7, p90 +1.9).
- MID: rising rows at the base keep an A-action in 93% of cases (99% in the baseline), so it cuts about 5 rises. In the
  approach, R+B goes from 17 to 76 rows.
- HIGH: 24 rows.

**Assessment.** This is the only candidate that could address M3, but its margins are thin and it relies on flicker.

### R4. E1a (alternative to R2, not preferred)

**Change.** `9.bias[4]` += 3 and `9.weight[4,:]` -= (3/90)·(mean over actions of `9.weight`), i.e. a bonus of 3(1 - v/90)
to R+A+B, where v is the value readout. This touches 513 entries.

**Effect.** 83.2% of LOW rows change, but the arrival rows keep L+A+B (43 of 62 first ground rows, 46 of 209 settled
rows), so the retreat still starts. It also changes 85 HIGH near-ties all over the level, because the bonus there ranges
from -0.55 to +1.36.

### Evaluated, not recommended

- **T1: `9.weight[4,153]` += 0.10** (hold R+A+B at take-off).
  - What it would fix: the four M4 cuts, which need 0.056, 0.092, 0.086 and 0.018.
  - Why not: u153 is 17-26 along whole jump arcs near tall pipes, including descents. Of its 71 changes, 13 non-LOW
    descending rows gain an A-action (8 of them cancel a release).
  - At the first Goomba it turns survivor ep 10's descending release at x 242 into R+A+B and adds a press at x 200 in
    ep 13, which recreates M1 (`s15_t1_detail.py`).
- **FG's E1 (u139, all A-actions -0.35):** delays survivor ep 19's take-off (margin 0.19).
- **Jump-phase u89 / 4-unit release edits:** flip 31-36% of early-ascent A-choices.
- **PZ's "lower the L-actions on the stuck units" on its own:** A and up then win at the edges (within 0.05-0.12 of the
  max), so Mario still never moves right. R2 supersedes it.
- **A W7 "falling detector" (recruiting a dead unit):** no conv feature separates DOWN from UP (AUC <= 0.69), and a
  combination of features would have to be fitted. Not designable by hand from current evidence.

## 4. First scoring step, what to look for, open questions

**Step.** Score `work/analysis/synthesis/cand_E2_E1chalf.npz`.
- It was built and validated with `edit_tools.check_and_save`: float32, only 3 entries of `9.weight` changed, L2 0.664.
  `make_candidates.py` also wrote `cand_E2.npz` and `cand_E2_E1c.npz`.
- E2 and E1c-half change disjoint rows (E2 at x >= 258 in the Goomba zones, E1c-half at x >= 412 near pipes), so each
  game's change can be attributed.
- Use E2 alone if a single-mechanism test is wanted first.

**What to check in its trace** (`compare.py 000 NNN`, then per game):
1. **Determinism.** This is assumed by FG's replays but not verified. If the 30 games are fixed, the rows must equal call
   000 until each game's first changed decision. All 23 first-Goomba survivors should match up to x 345, since neither
   edit changes a row of theirs there.
2. **First Goomba (eps 0, 7, 8, 11, 16, 27, 29).** Expected sequence: R+B or noop on the first standing row (u122 > 10),
   an A-action on the next, UP labels, and x > 345. Expect 4-5 passes. Repeated releases followed by a death mean that
   row's margin was larger than its window (FG thresholds).
3. **Pipe bases.**
   - Expect 0 time-outs and about 0 L-actions at bases.
   - Measure each stall's length (LOW rows within 6 px of 594/722/898) and expect about 35 decisions on average. A stall
     longer than 300 means the release is not happening.
   - Check how each stall ends (a random non-A action, then R+A+B) and the hold length of the jump (>= 9 clears).
4. **Pipe-2 approach** (eps 1, 9, 13, 14, 15, 19, 23, 25, 28): press x compared with the baseline 521-582, and whether
   pipe 2 is cleared or stalls.
5. **Deaths.** How many come from a Goomba behind at a base (expect 5-6), and whether new deaths appear at x 763-804
   (E2 rows, especially ep 17). Also count the games passing x 345 / 730 / 905.

**Open questions.**
- The general A-trap (M1) needs a "descending / just landed" signal that the hidden layer lacks. Can a hand-made W7 unit
  do it without fitting?
- If R2 works but M3 deaths persist, does R3's flicker produce base jumps within 2-3 decisions? Only a scoring call can
  tell.
- E2's 0.16-0.21 window may not hold on unseen games. Its mechanism (release when a Goomba is close and Mario stands,
  keep R+A unpenalised) is general; the exact number is not.
- Is a random release (2.9% per decision) fast enough on unseen games? The timing of Goombas behind Mario differs.
- Not addressed by any candidate: eps 6, 14, 25 (open-ground Goombas near pipe 3), 10 and 18 (the Goomba pair), 26 (A-trap
  at the pit), 29 (random cut), and the noop cuts of M4. The README measures edit size against `base.npz`; R1+R2 change
  3 entries.

## 5. Files (`work/analysis/synthesis/`)

- **Scripts.** All are run from the packet folder; `syn_common.py` and `evalx.py` are shared by the others.

  | script | what it does |
  |---|---|
  | `syn_common.py` | loader: trace, exact hidden, analysts' phase / sub-situation / geometry labels |
  | `evalx.py` | per-state argmax-change evaluator |
  | `s1_verify.py` | headline numbers |
  | `s2_base_states.py` | units by base / edge / air state |
  | `s3_sequences.py` | decision timelines |
  | `s4_takeoff.py`, `s5_cuts.py`, `s7_u153.py`, `s15_t1_detail.py` | M4 and T1 |
  | `s6_eval_core.py` | E2, T1, E1c, E1a |
  | `s8_gates.py` | candidate LOW-gate units |
  | `s9_eval_more.py` | SEQ, E2+E1c, T1 |
  | `s10_e2_replay.py` | E2 first-Goomba replays |
  | `s11_checks.py` | E1c locations, edge gaps, L margins, milestone means |
  | `s12_e1c_half.py` | half-strength E1c |
  | `s13_noise_floor.py` | edit_tools float16 noise floor |
  | `s14_unitcols.py` | W9 columns for the unit map |
  | `make_candidates.py` | candidate networks |
  | `mont.py`, `font.py` (copy of atlas-B's) | labelled montages |
- **Candidate networks:** `cand_E2.npz`, `cand_E2_E1chalf.npz`, `cand_E2_E1c.npz`.
- **Images (all viewed):**
  - `m_first_goomba_e8.png`: ep 8 death vs ep 2 survivor;
  - `m_pipe3_noopcut_e1.png`: ep 1 ground press, noop cut, air press, base, retreat;
  - `m_base_escape_and_edges.png`: ep 5 base release -> press -> held rise; the edge loops of ep 3 (x 612) and ep 24
    (x 812).
