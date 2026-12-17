# Pit 1 (gap x 1104-1136): every approach in calls 0-4, why the network dies there, and a "no braking over a tall pipe" edit

Area: `work/analysis/pit1/`. Nothing was played; `mario_tool.py` was never run. Nothing was fitted or searched by an
objective. The candidates are thresholded copies of one trained unit (227) placed in the reserved dead unit 12, built
on `work/try3.npz` (step 3).

Notation (as in `pits/REPORT.md`):
* d = 1100 − x: the distance to the last standing x before pit 1. A landing beyond the pit needs x ≥ 1124.
* "hop" = a ground take-off at d > 101 (x < 999) after the pipe-4 landing.
* "long jump" (LJ) = the network's take-off at d 62-101.
* F2 = A held through a landing, so no jump can start on the ground.
* a_pref = best A-action Q minus best non-A Q.
* "brake" = a greedy Left decision with Mario on top of or above pipe 4 (x 898-965, feet row ≤ 66, before the landing).

## 0. Short answer

* **Every pit-1 approach is classified** in section 2: 50 recorded approaches, 44 unique trajectories (call-2 games
  1, 6, 9, 13, 17, 24 repeat call-1 games up to pit 1). There are 9 unique deaths:
  * **6 are the network's own "hop + F2" deaths**: c0 e26, c1(=c2) e1, and all four call-4 deaths (e1, e5, e12, e13).
    Each one follows the same chain:
    1. a hop at the pipe-4 landing (x 965-989, d 111-135);
    2. A pressed again in the hop's air (x 1003-1021);
    3. an A-held landing at 1016-1059;
    4. 4-10 ground decisions holding A (a_pref up to +14), so no jump starts, and Mario runs into the gap.
  * **3 are random-action deaths**:
    * c1/c2 e17: a random L at k1 of a long jump, a landing at the edge, then Left.
    * c2 e5: a random L+A+B hop at the landing, then F2.
    * c3 e14: a random L+A+B take-off at d 101, cut by the network at k1, then F2.
  * **The long jump itself is reliable.** It takes off at d 62-101, holds 4-8 and lands at 1134-1175.
    * In the 30 approaches without a hop it crossed 29 times. The one death is the random k1 cut (c1 e17).
    * c0 e17's long jump was also cut by a random R+B at k2, but it landed at d 9 with A released and jumped again.
    * The 4 long jumps that followed an early hop all crossed too.
* **The hop is caused upstream, by braking on and over pipe 4** (`p15_braking.py`, `table.md`):

  | greedy brakes on/over pipe 4 | approaches | landing x (median) | network hops | network hop+F2 deaths | random deaths |
  |---|---|---|---|---|---|
  | 0-1 | 22 | 991-996 | **1** | **0** | 2 |
  | 2+ | 22 | 963-984 | **11** | **6** | 1 |

  * One-sided Fisher exact tests (`p28_coverage.py`): hops p = 0.0008; network-caused deaths p = 0.011.
  * Mechanism: Left is the only action that slows Mario in the air. L+A on the pipe top and just past it drops the speed
    from 11-12 to 3-7 px per decision. Mario then lands at x 957-986 beside the bush instead of 985-1005.
  * After such slow, short landings the network hops on a coin flip: a_pref +0.03 … +0.71 in 10 of the 12 network
    hops, and +3.6 / +5.9 after five brakes and a 3-4 px/decision landing.
  * Call 3 (no Left at all) is the natural experiment: 8 crossings of pipe 4, landings 987-1004, no network hop,
    1 pit-1 death (random).
  * Pictures: `img/c4e5_pipe4_to_pit1.png` and `img/c4e12_pipe4_to_pit1.png` (the camera stalls on pipe 4 while Mario
    brakes) against `img/c4e18_pass.png`.
* **Route (a), "just landed after the pipe-4 jump → push R+B": no handle.**
  * No unit and no conv feature separates the landing zone (x 944-999 on the ground) from the long-jump run-up and
    ascent and from the rest of the level (`p06_scan.py`, `p11_convscan.py`).
  * The units that do mark it (227, 230, 305, 307, 486) also fire during the pipe-3 crossing and the pipe ascents. In
    those rows the greedy action holds A in 63-100 % of cases, so an R+B push would cut those jumps.
  * The difference between hop rows and non-hop landing rows is spread over the big running units (`p07_decomp.py`).
  * Unit 139's landing signal is suppressed in this scene: median −35 to −40 at the pipe-4 landing (`p14`).
  * The pushes needed also overlap (`p12_needed.py`): 10 of 12 hops need ≤ 0.71 on R+B, but long-jump take-offs only
    12-40 px further need 0.01-1.7.
* **Route (b), Left at the pit-1 edge: no fixable death** (`p23_edge.py`).
  * On the ground at the edge, Left occurs only in games that are already lost:
    * c1/c2 e17 after a random cut, landing at d 1-4;
    * c4 e12 during the F2 run, where the L was in fact the needed release.
    In these states the best non-Left action is D or R+B, which is no jump either.
  * Left at the long-jump apex costs a few px. It never killed an uncut long jump.
* **The edit that is justified: veto Left where unit 227 marks "on or above a tall pipe"** (`p16_leftscan.py`,
  `p17_u227left.py`).
  * Among the step-3 greedy-Left decisions of calls 0-4, pre227 reaches at most **15.19 before pipe 3** (823 rows,
    including all pipe-2 apex brakes) and **15.08 after x 965** (149 rows).
  * It exceeds 16 on **97 of the 99 braking rows on/over pipe 4**.
  * A Left veto can only change decisions whose greedy action is Left, so its collateral is limited by construction.
* **Candidates** (built and checked by `p20_make.py`):
  * **`cand_nobrake.npz`** (recommended): unit 12 = relu(pre227 − 16), with −3.0 on L, L+A, L+B and L+A+B.
  * `cand_nobrake2.npz`: the same with −2.0, the size of step 3's unit 4.
* **Replay against step 3 on calls 0-4** (exact forward(); section 7):
  * Changed decisions: 17 / 23 / 29 / 19 / 33. All are **Left → non-Left**; none goes from non-Left to Left.
  * They lie only on and over pipe 4 (94 of 99 brakes vetoed), on the pipe-3 top and early descent (24 of 83 pipe-3
    greedy-Left rows), and on 3 landing frames right behind those pipes.
  * 0 pit-1 long-jump take-off or ascent rows are cut (0 of 239).
  * All step-1/2/3 pivots are kept (2367 / 299 / 426 rows), and all pipe-2 apex brakes are kept (20/20, 20/20, 21/21,
    37/37 in `gap23/g20_replay.py`).
  * All late pivots (`late/l30_replay.py`), the post-pit-2 pair rows (`pairs/r01_replay.py`) and the named pipe-zone
    pivots (`pipezone/p20_replay.py`) are unchanged.
  * In call 4 the first change of all four pit-1 deaths is their first brake on pipe 4:

    | game | step | x | change |
    |---|---|---|---|
    | e1 | s100 | 934 | L+A → R+A |
    | e5 | s112 | 915 | L+A → R+A |
    | e12 | s239 | 946 | L+A → R+A+B |
    | e13 | s96 | 928 | L+A → R+A+B |

    Their estimated landings without braking are 994 / 999 / 994 / 1012. That is the regime where only 2 hops
    occurred in 29 recorded approaches.
* **Cost and risk**:
  * 16 of 30 call-4 games re-roll from x 766-961: 10 at pipe 4 and 6 at pipe 3, including the two best games, 3 and 18.
  * The pipe-3 part follows step 3's own rationale against braking behind tall pipes. It has only weak recorded support:
    games with such braking over pipe 3 died in the gap 3-4 in 35 % of cases, against 13 % without, a comparison
    confounded by network.
  * The threshold sits 0.8 above the highest pre-pipe-3 greedy-Left value. An unseen early state above 16 would only
    lose a Left choice.
  * Expected gain on this test: about +20 … +35 on the mean, from fixing about 4 pit-1 deaths per 30 games at roughly
    +250 px each, plus noise from the re-rolls.

## 1. Data, tools, exactness

* Calls 0-4 (`log/calls/000-004`):
  * 13 053 / 3 391 / 3 864 / 2 621 / 4 024 valid rows, i.e. rows whose 4 pictures are recorded;
  * the state tables `work/analysis/state/state_00N.npz`;
  * the pit geometry from `pits/pit_geometry.json`: pit 1 = [1104, 1136), last standing x 1100.
* **Step-3 cache** (`p02_cache.py` → `cache3_00N.npz`): exact step-3 Q and all 512 pre-activations of every valid row,
  plus the conv features of the zone rows.
  * Check on call 4 (played by try3): max |dQ| 4.6e-5, argmax agreement 100 %.
  * Live units' 7.weight rows were never edited, so their pre-activations are the same under every call's network.
    That is why calls 0-4 can be pooled for unit statistics.
* **Conv features** of all valid rows in float16 (`p10_featcache.py` → `feat_00N.npy`). Error against float32 is at
  most 0.004.
* **Zones** (`p05_zones.py` → `zones.npz`): DESC (pipe-4 descent, air), LAND (ground x 944-999 after the landing), HOP,
  RUN (ground from x 1000 to the long-jump take-off), LJTO, LJASC, HOPAIR, F2GND, P1AIR.
* **Replay** (`p21_replay.py`): exact forward() (via `util.qh`) of the candidate on every valid row of calls 0-4,
  compared with the step-3 cache.
  * The fast path (step-3 Q + new unit) agrees to 1.5e-5.
  * Changes are counted on non-random rows only.
* Per-decision dumps of every game past pipe 4: `dumps_00N.txt` (`p03_dump.py`), with recorded Q and, for calls 0-3,
  the step-3 greedy action on the same observation.

## 2. Every pit-1 approach, calls 0-4 (`p04_approaches.py` → `approaches.txt`/`.json`; `p27_table.py` → `table.md`)

How the columns are defined:
* Landing = first ground-level row (feet 70-74) at x ≥ 944 after the pipe-4 jump.
* dx = speed in the decision before the landing.
* Hop a_pref = the recorded value (that call's network).
* F2 rows = ground decisions with A held after the hop's landing.
* "No-brake est." = x(first brake) + n × dx(before it). This is valid because Left changes only the horizontal speed in
  the air.

| game | brakes p4 | landing x / dx / A held | hop (x, d, a_pref) | air re-press | A-held landing, F2 rows (max a_pref) | LJ d / hold / release | outcome | cause | no-brake est. |
|---|---|---|---|---|---|---|---|---|---|
| c0 e2 | 2 | 975 / 7 / no | 975, 125, +0.12 | LAB* @1009 | yes at 1028, 6 (+11.9) | 4 / 1 / U* | crossed | hop + F2, saved by random R at 1084 | 995 |
| c0 e9 | 5 | 957 / 3 / no | 957, 143, +3.59 | RAB @971 | yes at 982, 2 (+1.5) | 100 / 7 / 0 | crossed | hop, own release at 990, LJ | 1011 |
| c0 e12 | 4 | 956 / 5 / no | - | - | - | 92 / 7 / 0 | crossed | LJ | 1010 |
| c0 e17 | 3 | 1035 / 7 / no | - | - | - | 65 / 2 / RB* | crossed | high jump from the pipe top, LJ | - |
| **c0 e26** | 2 | 973 / 7 / no | 973, 127, +0.49 | RAB @1007 | yes at 1029, 8 (+12.0) | - | **died 1122** | **hop + F2** | 993 |
| **c1 e1 (= c2 e1)** | 5 | 959 / 5 / yes | 965, 135, +0.71 | RAB @1019 | yes at 1052-1059, 6-7 (+13.5) | - | **died 1125** | **hop + F2** | 1011 |
| c1 e3 | 2 | 988 / 10 / yes | - | - | - | 92 / 7 / L | crossed | LJ | 993 |
| c1 e5 | 2 | 987 / 10 / no | - | - | - | 78 / 6 / D | crossed | LJ | 995 |
| c1 e6 (= c2) | 1 | 987 / 11 / no | - | - | - | 101 / 8 / 0 | crossed | LJ | 985 |
| c1 e9 (= c2) | 5 | 958 / 3 / no | 958, 142, +0.22 | RAB @974 (rising) | no (landed 993) | 98 / 7 / 0 | crossed | early hop, landed A-released, LJ | 1012 |
| c1 e10 | 1 | 986 / 12 / no | - | - | - | 78 / 6 / 0 | crossed | LJ | 988 |
| c1 e13 (= c2) | 2 | 962 / 6 / yes | - | - | - | 89 / 6 / 0 | crossed | LJ | 982 |
| **c1 e17 (= c2)** | 1 | 993 / 12 / no | - | - | - | 71 / **1** / **L*** | **died 1115-1119** | **random L at k1**, landed at the edge, then Left | 995 |
| c1 e24 (= c2) | 2 | 993 / 10 / no | - | - | - | 86 / 7 / L | crossed | LJ | 997 |
| c1 e26 | 1 | 948 / 0 / yes | 966, 134, +0.03 | RAB @981 (rising) | no (landed 1003) | 97 / 8 / L | crossed (landing 1134) | early hop, LJ | 953 |
| c2 e3 | 1 | 992 / 11 / yes | - | - | - | 72 / 6 / D | crossed | LJ | 995 |
| **c2 e5** | 2 | 982 / 10 / no | **982 random LAB** | RAB @1020 | yes at 1042, 8 (+13.9) | - | **died 1126** | **random hop + F2** | 992 |
| c2 e10 | 1 | 991 / 12 / no | - | - | - | 75 / 6 / D | crossed | LJ | 993 |
| c2 e11 | 2 | 981 / 7 / no | - | - | - | 79 / 6 / D | crossed | LJ | 993 |
| c2 e21 | 3 | 965 / 6 / no | 965, 135, +0.36 | RAB @979 (rising), @1007 | no (landed 1007) | 93 / 8 / 0 | crossed | early hop, LJ | 985 |
| c2 e26 | 2 | 985 / 10 / no | 985, 115, +0.04 | LA* @1006 | yes at 1052, 2 (+2.8) | 24 / 2 / LB | crossed | hop + F2, saved by random R at 1064 | 993 |
| c3 e0, e2, e6, e13, e15, e21, e23 | 0 | 995-1004 / 12 / no | - | - | - | 64-96 / 4-6 | crossed | LJ (no Left network) | - |
| **c3 e14** | 0 | 987 / 12 / no | - | - | - | **101 random LAB** / 1 / RB | **died 1128** | **random take-off at d 101, cut at k1 by the network, re-press, F2** | - |
| **c4 e1** | 2 | 974 / 7 / no | 974, 126, +0.63 | RAB @1009 | yes at 1030, 8 (+12.2) | - | **died 1131** | **hop + F2** | 994 |
| c4 e3 | 1 | 992 / 11 / yes | - | - | - | 72 / 6 / D | crossed | LJ | 995 |
| c4 e4 | 4 | 964 / 5 / yes | - | - | - | 87 / 7 / L | crossed (RB at 982 by only 0.14) | LJ, lucky coin flips | 1005 |
| **c4 e5** | 5 | 962 / 4 / yes | 973, 127, **+5.85** | RAB @1009 | yes at 1016, 10 (+14.1) | - | **died 1122** | **hop + F2** | 999 |
| c4 e6 | 1 | 985 / 11 / no | - | - | - | 82 / 6 / 0 | crossed | LJ | 991 |
| c4 e9 | 3 | 987 / 11 / no | - | - | - | 90 / 7 / 0 | crossed | LJ | 998 |
| c4 e10 | 1 | 986 / 6 / yes | - | - | - | 84 / 6 / 0 | crossed | A-held landing, own release at 995, LJ | 1018 |
| c4 e11 | 1 | 993 / 12 / no | - | - | - | 62 / 6 / L | crossed (landing 1150 after LA, LA, L) | LJ | 995 |
| **c4 e12** | 2 | 986 / 10 / no | 986, 114, +0.37 | RAB @1021 (rising) | yes at 1057, 4 (+2.1), then L at 1092 (release), RAB at 1100 too late | - | **died 1116** | **hop + F2** | 994 |
| **c4 e13** | 3 | 984 / 7 / yes | 989, 111, +0.65 | RAB @1003 (rising) | yes at 1031, 5 (+13.2) | - | **died 1128** | **hop + F2** | 1012 |
| c4 e16 | 1 | 989 / 12 / no | - | - | - | 89 / 7 / L | crossed | LJ | 991 |
| c4 e17 | 1 | 995 / 12 / no | - | - | - | 69 / 6 / D | crossed | LJ | 994 |
| c4 e18 | 1 | 993 / 11 / no | - | - | - | 95 / 5 / RB* | crossed | LJ (take-off a_pref +0.01) | 997 |
| c4 e24 | 2 | 994 / 11 / no | - | - | - | 94 / 8 / 0 | crossed | LJ | 998 |
| c4 e26 | 0 | 991 / 12 / no | - | - | - | 73 / 6 / D | crossed | LJ | - |

### Totals over the 44 unique trajectories

* **Long jump with no hop: 30.** 29 crossed; 1 died, from a random cut (c1 e17).
* **Network hop at d > 101: 12.**
  * 6 died through F2.
  * 2 crossed only because a random action released A during F2 (c0 e2, c2 e26).
  * 1 released by itself after an A-held landing (c0 e9).
  * 3 hopped so early (x 958-966) that the hop landed at 993-1007 with A released, and then took off (c1 e9, c1 e26,
    c2 e21).
* **Random take-off: 2** (c2 e5, c3 e14). Both died through F2.

### The four questions from the task

* **The coin-flip hop at x 957-989.**
  * Recorded a_pref: +0.03, +0.04, +0.12, +0.22, +0.36, +0.37, +0.49, +0.63, +0.65, +0.71, and +3.59 / +5.85.
  * Seven of the 12 hops happen on the landing frame itself.
  * Under step 3 the needed R+B push at the hop rows is the same order (0.03-0.71, 3.6, 5.9; `needed.txt`).
* **A pressed while falling.**
  * In all 6 hop deaths, A was pressed again after the hop's release, at x 1003-1021.
  * Three of those presses happen while Mario is still rising (c4 e12 at 1021 dy −3; c4 e13 at 1003 dy −6; c1 e9 at
    974). A press after a release does not extend the jump.
  * A press in the pipe-4 descent before the landing (c1 e1 at 954, c4 e5 at 958, c4 e13 random LA at 977, c4 e10 at
    975) gives an A-held landing at 959-986. The network then releases at the next decision, which leaves the hop open.
* **A held at landing.** There are 11 unique F2 runs.
  * The network released A in time by itself only once: c0 e9 at x 990 (a_pref −3.3), far from the pit.
  * c4 e12 released at x 1092 with an L, one decision too late.
  * c0 e2 and c2 e26 were released by random actions.
  * In the other 7 it held A to the edge, for 4-10 ground decisions.
  * a_pref peaks at x 1059-1075 (+9 … +14). This is the network's own strongest jump wish (d 25-41), and it cannot be
    acted on because A is already held.
* **Left at the edge and random actions.** See section 5.
  * The 3 random-caused deaths are bad luck as such.
  * F2 is what makes a random hop fatal, and F2 has no handle (sections 4 and 8).

## 3. The upstream cause: braking on and over pipe 4 (`p15_braking.py`, `braking.txt`; pictures)

* Brakes are counted as greedy Left with Mario on the pipe top or in the air at x 898-965. Walk-backs at the pipe-4
  base are excluded.
  * Every network-caused pit-1 death had 2-5 such brakes.
  * The 0-1-brake approaches had 1 network hop in 22 and no network-caused death (table in section 0).
* By landing x (unique trajectories):

  | landing x | approaches | network hops | hop+F2 deaths |
  |---|---|---|---|
  | 940-969 | 9 | 6 | 2 |
  | 970-984 | 6 | 4 | 4 |
  | 985-999 | 26 | 2 | 1 (c4 e12 at 986) |
  | ≥ 1000 | 3 | 0 | 0 |

* **Why braking matters.**
  * In the air only Left slows Mario (`pits/REPORT.md` 1.2): about −0.7 to −1.1 px per decision. On the pipe top, L+A
    brakes harder, e.g. c4 e5 went 11 → 10 → 8 → 6 → 4.
  * The slow crossing stalls the camera: pipe 4 stays at the same screen position for 6-8 pictures
    (`img/c4e5_pipe4_to_pit1.png`, rows 1-2; `img/c4e12_pipe4_to_pit1.png`, frames 4-7).
  * Mario then lands right beside the pipe, at x 957-986 instead of 985-1005.
  * There the network's hop preference sits near zero. The same states after a full-speed landing give R+B by 0.7-3.6
    (`p12_needed.py`).
* **Pictures checked**:
  * `img/c4e5_pipe4_to_pit1.png`: 5 brakes, a landing at 962, the hop at 973, an A-held landing at 1016, the run into
    the gap.
  * `img/c4e12_pipe4_to_pit1.png`: 2 brakes, a landing at 986, a k1 hop, the re-press, an A-held landing at 1057,
    L at 1092, the press at 1100 too late.
  * `img/c4e18_pass.png`: one brake; the camera keeps scrolling, the landing is at 993 with pit 1 at the right edge,
    and the long jump from 1005 clears.
* **Natural experiment.** Call 3 (step 2 with every Left vetoed by bias) crossed pipe 4 eight times. Its landings were
  at 987-1004, with no network hop at pit 1 and one random death.
* **Step 3 does not cover this.** Its unit 4 = relu(pre230 − 31) vetoes Left in the later descent. At the 93 recorded
  brakes on/over pipe 4, pre230 has quartiles 25.2 / 28.2 / 30.7; only 15 rows are above 31. The decisive first brakes
  (x 915-947) are untouched.

## 4. Route (a), "just landed after the pipe-4 jump → R+B": why there is no handle

* **Unit selectivity** (`p06_scan.py`, `scan.txt`).
  * Target: 85 ground rows at x 944-999 after the landing (zones LAND + HOP).
  * Against the long-jump run-up/take-off/ascent (284 rows) and the rest of the level (25 987 rows), no live unit has
    more than 2 target rows above both maxima.
  * Best against the long-jump zone alone: 129 (an enemy unit, max 25 elsewhere), 307, 227, 305, 486, 379 (stuck).
* **Where those units fire elsewhere** (`p09_where.py`): greedy action holds A in 63-100 % of those rows.

  | unit (threshold) | where it fires elsewhere |
  |---|---|
  | 227 (20), 230 (26), 305 (30) | the pipe-3 crossing/descent, x 750-849, 280-345 rows |
  | 307 (12) | every pipe ascent (x 400-449, 550-599, 700-799, 900-949) |
  | 486 (10) | G1 jumps and the block group |

  An R+B push there would cut those jumps.
* **Conv features** (`p11_convscan.py`): the best feature is above its maximum elsewhere on only 10 of 85 target rows.
  The 1-1 background repeats every 768 px, so the bush and hill behind the landing are the same as at x 192-294.
* **Hop vs non-hop landings** (`p07_decomp.py`).
  * Q[R+A+B] − Q[R+B] is +0.63 on hop rows and −2.23 on landing rows where R+B is greedy.
  * The difference is spread over the big running units (447, 230, 20, 305, 132 …), which are all lower on hop rows,
    the slow landings. There is no single carrier.
* **Unit 139** (the step-2 landing handle; `p13_u139cells.py`, `p14_u139pit1.py`).
  * In the pipe-4 landing scene pre139 has median −35 (LAND) and −40 (HOP), so it does not fire.
  * Its Mario-cell part (grid rows 5-6, cols 1-4) does not separate landings from ground, rising or falling anywhere in
    the level: medians −4.1 to −5.0 in every class.
* **Push sizes** (`p12_needed.py`). The hops need R+B +0.03 … +0.71 (two need 3.6 / 5.9). The long-jump take-off rows
  12-40 px further need only 0.01 (c4 e18), 0.26, 0.43, 0.80, 1.28 … A unit that is not sharply off by x ≈ 1000 would
  delay or remove take-offs.
* **F2 break on the ground instead** (release once at x 1016-1090, then press). Rejected:
  * F2 rows (a_pref +0.45 … +14) and A-released take-off rows (+0.01 … +7.45) look the same.
  * A uniform release push of 5 would never let c4 e12 press (its a_pref stays ≤ +4.3 after 1057).
  * A position window narrow enough to release exactly once would have to be built from labels.

## 5. Route (b), Left at the pit-1 edge (`p23_edge.py`, `edge.txt`)

* There are 42 Left rows at x 1060-1110 in calls 0-4 (step-3 greedy, or random).
* **On the ground** (8 rows):
  * c1 e17 s161, s163 and c2 e17 s161-162: a landing at d 1-4 after a random cut. The next best is R+B or D; s163 is
    already falling.
  * c3 e14 s121: step 3 would choose LB, but the recording network had no Left.
  * c4 e12 s251-252 (F2 run): the L at 1092 was the release that F2 needed; the press at 1100 came too late.
  * c4 e12 s254: already falling.

  A Left veto there gives D or R+B, which is no jump either, so it rescues nothing.
* **In the air** (the long-jump apex at x 1068-1108, feet 43-50):
  * L / L+A costs about 1 px per decision.
  * All 29 uncut long jumps crossed. The tightest was c1 e26, landing at 1134 after L+A, L and a random L+A.
  * Step 2's EDGE unit fires at the apex where pre37 > 16.5 (c0 e12 s256-257, c3 e2 s155, c4 e4 s153: pre37
    16.7-17.1). Its veto there is only 0.2-0.6 and does not flip them.
* **A lower EDGE threshold is not clean.**
  * pre37 on the ground at d 0-40 has median 5.1, q90 11.7, max 15.7.
  * Outside the pit zones it reaches 16.5-18.5 per call.
  * So a copy at T ≈ 11 would fire elsewhere and would still not create a jump.
* **Verdict: no edit.** The deaths with Left at the edge are bad luck (a random k1 cut) or F2, not Left.

## 6. The handle that exists: unit 227 at greedy-Left decisions (`p16_leftscan.py`, `p17_u227left.py`)

* **Unit 227**: a running-family unit with column R+A +0.57, L+A +0.25, R+B +0.03, R+A+B −0.07.
  * It is high in the air over and behind tall pipes: x 750-849 and 900-1000, up to 27-28.
  * It is also high in G1 jumps (x 250-349, up to 27). There the greedy action is A in 100 % of rows (119 rows).
* **Scan.**
  * Target: step-3 greedy-Left rows on/over pipe 4 (99 rows).
  * Protected: greedy-Left rows before pipe 3 (x < 736; 823 rows: start, G1, pipe-2 apex brakes, gap 2-3).
  * Only unit 227 lies above the protected maximum on all target rows. The next best are 370 (83 rows, but also 37 late
    rows) and 230 (65 rows).

| greedy-Left rows | n | pre227 |
|---|---|---|
| before pipe 3 (x < 736) | 823 | max **15.19** (one early hop at x 180, the same state in all 5 calls: lead 0.11, next U); then 14.20 (G1 air, x 322) and 14.02 (x 363) |
| after x 965 | 149 | max **15.08** (block group x 1242); then 14.34 (x 1539) |
| on/over pipe 4 (target) | 99 | min 15.41, q10 16.96, q25 18.14, median 20.51; **97 above 16** |
| pipe 3 / gap 3-4 / pipe-4 base (x 736-897) | 145 | 27 above 16, all on the pipe-3 top or the start of its descent (x 746-776); none at the pipe-4 base (pre227 −33 there) |

* **Threshold T = 16**: 0.8 above the protected maximum (15.19) and 0.9 above the late maximum (15.08).
* **Veto size.**
  * Needed per unit (Left lead over the best non-Left action, divided by pre227 − 16) at the target rows: quartiles
    0.14 / 0.24 / 0.41, q90 0.88.
  * The weakest covered rows are the first brakes at x 915-927 (h 0.4-1.0), needing 1.3-2.0.
  * **−3.0** vetoes 94 of the 99 target rows. The 5 it misses:
    * two below T: c4 e9 s100 (x 914, 15.41) and c0 e12 s238 (x 926, 15.76);
    * three with h ≤ 0.42 whose lead is too large: c1/c2 e1 s99 (x 915, needs 3.54) and c1 e26 s161 (h 0.02).
  * −2.0 (the size of step 3's unit 4) flips the same pipe-4 rows in the replay but has almost no margin at c0 e9 s101.
* **Unit 305** would be pipe-4-only (0 pipe-3 rows above its early maximum 30.19). But at T 30.5 it covers only 22 of
  the 99 target rows and none of the first brakes at x 915-935 (`p22_unitleft.py`). Rejected.
* **No pipe-4-only restriction of 227 without labels.** Pipes 3 and 4 have the same shape and height. Separating them
  through 227's cells would mean choosing cells by a pipe-3 vs pipe-4 contrast, which is fitting.

## 7. Candidates and replay

### 7.1 Definitions (`p20_make.py`; `p19_deadcheck.py`; `p29_editsize.py`)

| file | edit (only unit 12 changes) |
|---|---|
| **`cand_nobrake.npz`** | `7.weight[12] = 7.weight[227]`, `7.bias[12] = 7.bias[227] − 16` (= −15.882), `9.weight[:,12] = 0` then `9.weight[6..9, 12] = −3.0` |
| `cand_nobrake2.npz` | the same with −2.0 |

* Unit 12 was dead under step 3: max pre-activation −2.26 over calls 0-4.
* Both files are full float32 weight files with all arrays, built on `work/try3.npz`.
* The protected arrays 0.*, 2.* and 4.* are bit-identical to base.npz.
* The only differences from try3 are 7.weight row 12, 7.bias[12] and 9.weight[:, 12].
* **Edit size against try3**: 7.weight 3 136 entries (L2 7.31); 7.bias 1 entry (L2 15.85); 9.weight 12 entries
  (L2 5.99 for nobrake, 3.99 for nobrake2).
* **Against base**: 7.weight 21 952 entries; 7.bias 7; 9.weight 86.
* As with the earlier copies, the scale is free: (s·row, s·bias, −3/s) is the same function.

### 7.2 Replay against step 3, calls 0-4 (`p21_replay.py` → `replay_cand_nobrake.txt`, `replay_cand_nobrake2.txt`)

Changes are counted on non-random rows; "/" separates calls 0 / 1 / 2 / 3 / 4.

| | cand_nobrake | cand_nobrake2 |
|---|---|---|
| changed decisions | 17 / 23 / 29 / 19 / 33 | 17 / 22 / 28 / 18 / 32 |
| Left → non-Left | all | all |
| non-Left → Left | 0 | 0 |
| A-hold → release | 5 / 9 / 12 / 3 / 10 | 5 / 8 / 11 / 3 / 9 |
| release → A | 1 / 0 / 0 / 0 / 0 | same |
| by zone: G34 (pipe 3) | 2 / 4 / 6 / 7 / 6 | 2 / 3 / 5 / 6 / 5 |
| by zone: P4 (x 898-943) | 7 / 7 / 9 / 5 / 13 | same |
| by zone: PIT1 (x 944-963) | 8 / 12 / 14 / 7 / 14 | same |
| any other zone (start, G1, bricks, pipes 1-2, gap 2-3, block group, pit 2, pair, later) | 0 | 0 |
| pit-1 long-jump take-off / ascent rows cut | 0 of 17 / 56 / 57 / 39 / 70 | same |
| step-1 / 2 / 3 pivots kept (rows where removing that step's edits changes the step-3 greedy) | 2367/2367, 299/299, 426/426 | same |
| coverage of braking rows (`p28_coverage.py`) | pipe 4: 94/99; pipe 3: 24/83; other greedy-Left rows: 3/1037 | pipe 4: 94/99; pipe 3: 20/83; other: 3/1037 |

What the changes are:
* **The "other" 3 rows** are landing frames right behind the pipes:
  * c0 e9 s109, x 957: L → R+A. This is the only release → A flip; the recorded game hopped one decision later anyway.
  * c1 e26 s169, x 961: L → R+B.
  * c4 e26 s158, x 774: on the ground behind pipe 3, L+A → R+A+B.
* **The replacement actions** are R+A, R+A+B or A (A kept, speed kept), or U, noop or D (A released).
* **All A releases happen past the pipe or at the apex.** They are at x ≥ 944, at the pipe-3 edge (x 766-768), on the
  pipe top on the ground (c1 e1 s101), or at the apex (c4 e5 s114, feet 43, dy 0).
  * One release falls in a rising phase: c0 e17 s325, x 951, feet 38, a very high jump from the pipe top. It only makes
    that game land earlier, past the pipe.
  * No pipe-crossing jump is cut before Mario has cleared the pipe.

### 7.3 Other areas' tools against step 3 (outputs `ext_*.txt`)

* **`gap23/g20_replay.py cand_nobrake work/try3.npz`**:
  * Pipe-2 apex brakes: the reference brakes on 20 / 20 / 21 / 37 apex rows (calls 0-3), and the candidate keeps
    **all** of them.
  * Changes appear only in the zones "p3-p4" and "pit1".
  * In the call-2 deaths, 23 of 24 greedy Left decisions in the last 10 decisions are unchanged. The exception is e28
    s117 at x 766, on the pipe 3 top.
* **`pairs/r01_replay.py ... --brief`**:
  * Step-1/2 copy pivots changed: 0 (of 109 / 92 / 110 / 81).
  * Post-pit-2 pair arrivals and the gap-3-4 pair games: unchanged.
  * Total over calls 0-3: 88 changes, all Left → non-Left.
* **`late/l30_replay.py ... work/try3.npz`**:
  * 0 changes at G1, in stuck states, after pit 1, at the block group, at pit 2 and beyond.
  * All late pivots are unchanged (mid-block k1/k2/k3, on-block, 1518, 1792, the pit-2 edges).
  * Changes appear only in the "pit1 run-up/take-off 940-1100" rows (the pipe-4 descent) and the "pipe run-ups"
    (pipe 3).
* **`pipezone/p20_replay.py work/try3.npz cand_nobrake`** (both are compared with try1 by design): every named pivot is
  identical for try3 and the candidate, including the pipe-4 standing jumps, the base back-offs and the C1 pivots. The
  candidate differs from try3 only in P3TOP and in the pipe-4 crossing ("BEYOND").
* **G1 tools** (`g1/g10`, `g21`): not needed. No decision at x < 736 changes in any call.

### 7.4 First changed decision of every call-4 game (`replay_cand_nobrake.txt`; nobrake2 identical)

Unchanged games (14): e0, 2, 7, 8, 14, 15, 19, 20, 21, 22, 23, 25, 27, 29. Changed games (16):

| game (recorded max x) | first change | where |
|---|---|---|
| **e1 (1131, pit-1 death)** | s100 x 934 L+A → R+A | on the pipe-4 top (first brake) |
| **e5 (1122, pit-1 death)** | s112 x 915 L+A → R+A | above pipe 4 (first of 5 brakes) |
| **e12 (1116, pit-1 death)** | s239 x 946 L+A → R+A+B | pipe-4 drop-off |
| **e13 (1128, pit-1 death)** | s96 x 928 L+A → R+A+B | above pipe 4 |
| e4 (1674), e9 (1232), e10 (1794), e11 (1435), e17 (1527), e24 (1673) | s134 x 921 / s102 x 936 / s154 x 946 / s351 x 959 / s116 x 961 / s279 x 943 | pipe-4 crossing of games that passed pit 1 |
| e3 (1794), e6 (1234), e16 (1435), e18 (1782), e26 (1433), e28 (807, gap-3-4 death) | s122 x 766 L+A → A / s138 x 766 → A / s144 x 776 → R+A+B / s128 x 766 → noop / s158 x 774 → R+A+B / s117 x 766 → R+A+B | pipe-3 edge / early descent, with the gap-3-4 Goombas ahead (`img/c4e3_pipe3.png`, `img/c4e18_pipe3.png`) |

* All 16 first changes come before the game's recorded end.
* The four pit-1 deaths diverge at their first brake. Their no-brake landing estimates (994 / 999 / 994 / 1012) fall in
  the landing range ≥ 985, where only 2 of 29 recorded approaches hopped.

### 7.5 The pipe-3 side effect (`p26_pipe3.py`)

* Unit 227 cannot tell the pipe-3 top from the pipe-4 top, so the candidate also removes braking at the pipe-3 edge.
  This extends step 3's own mechanism (unit 4: no Left braking in the descent behind a tall pipe).
* Recorded association: over pipe 3, games with a brake the candidate would veto died in the gap 3-4 / at pipe 4 in
  18 of 51 cases (35 %), against 3 of 23 (13 %) without one. Without call 2: 11/32 against 3/23.
* This evidence is weak. The "without" group is mostly calls 3-4, whose networks differ.
* In call 4 the six pipe-3 re-rolls include the two best games (e3 1794, e18 1782) and one gap-3-4 death (e28 807).

## 8. Expected effect, risks, luck vs flaw

### Expected effect

* The candidate removes the pit-1 path that caused all 6 network-made pit-1 deaths in calls 0-4: braking → slow, short
  landing → hop → re-press → F2.
* In call 4 that is 4 of the 15 pit-1 approaches.
* A game that passes pit 1 usually reaches 1230-1530 or more: the block group, pit 2, the pair, then 1673-1794. So each
  fixed death is worth about +100 … +650 px, roughly +250 on average.
* That gives about +20 … +35 on a 30-game mean, minus or plus the re-rolls of 12 passing games, which are neutral in
  expectation.
* On unseen games the gain scales with how many games reach pipe 4 (15 of 30 here) and how often they brake twice
  (about half of the recorded approaches).

### Why it should generalise

* The trigger is a trained unit's response to "Mario on or above a tall pipe", with a threshold set from the full
  recorded distribution. It is not a recorded x position or timing.
* The action is a pure Left veto. It cannot create jumps, releases or Left moves; it can only remove a brake. The
  replacement actions keep the speed.
* Call 3 played the no-brake regime for real and landed at 987-1004 in all 8 crossings.

### Risks

1. **Threshold margins.** The margin is 0.8 above the protected maximum (the x-180 early-hop state, lead 0.11 for L+A
   over U) and 0.9 above the late maximum (block group). An unseen state slightly above 16 would lose its Left choice.
   Before pipe 3 that means an early-hop or G1 air brake, where pre227 can reach 27 in jumps that are now always A.
2. **Pipe-3 re-rolls** (7.5): six call-4 games, including the two best.
3. **Unchanged cases.** The candidate does nothing for:
   * random hops and random cuts (c2 e5, c3 e14, c1/c2 e17: 3 of the 9 unique deaths);
   * F2 after a hop that still happens after a fast landing (c4 e12 hopped after a landing at 986, dx 10, which is close
     to the fast regime).
4. **Not covered**: 5 of the 99 recorded pipe-4 brakes, all early in the crossing (x 914-939) where pre227 is only
   15.4-16.4. The later brakes of those games are covered.
5. **Pipe-4 entry (game-knowledge note, not verified offline).**
   * In SMB 1-1 the fourth pipe (block 57, x 912) should be the enterable bonus-room pipe. Entry needs Down while both
     feet stand on the two pipe-top tiles, which is roughly x 916-924 for small Mario if the feet probes are at x+3 and
     x+12.
   * No recorded game ever pressed Down on pipe 4 (`p24_pipedown.py`).
   * The candidate's only Down replacement on the pipe top is at x 935 (c1 e1 s101), outside that window.
   * An unseen veto could in principle produce Down inside the window. The network has never seen the underground
     room, so the outcome would be unknowable.

### Luck vs flaw

* **Flaw, now with a handle**: braking over pipe 4 that leads to the hop. These are the 6 network deaths.
* **Flaw without a handle**: F2 itself. The network cannot see that A is held, and no unit separates the A-held ground
  run from the A-released run-up. F2 turns every hop, random or not, into a death.
* **Bad luck**:
  * the random k1 cut (c1/c2 e17);
  * random hops or take-offs at the landing (c2 e5, c3 e14);
  * conversely, the two lucky survivals c0 e2 and c2 e26, saved by random releases.

## 9. Notes for the lead

* **Recommended: `cand_nobrake.npz`**: one thresholded copy (unit 12) and a pure Left veto. It changes only braking
  decisions on and over pipes 3/4 and keeps every recorded pivot of steps 1-3, the pipe-2 apex brakes and all late
  pivots.
  * Use `cand_nobrake2.npz` if a veto of the same size as step 3's unit 4 (−2.0) is preferred. In the recorded data it
    is the same on pipe 4 and changes 4 fewer pipe-3 rows.
* It combines with other areas' edits as long as they do not reuse unit 12. Unit 13 is left free.
* **Not recommended**:
  * an R+B "landing" push at x 944-999 (section 4; no handle, and the units that mark the zone also mark pipe-3 jumps);
  * a lower EDGE threshold for the pit-1 edge (section 5);
  * any ground "release window" before pit 1 (it would need a position detector built from labels).

## 10. Scripts and outputs (run as `cd <packet> && <python> work/analysis/pit1/NAME.py ARGS`)

| script | what it does → output |
|---|---|
| `p1lib.py` | helpers: loading, action sets, pit constants, step-3 cache access |
| `p02_cache.py` | exact step-3 Q and 512 pre-activations for every valid row of calls 0-4, plus zone features → `cache3_00N.npz` (call-4 check printed) |
| `p03_dump.py CALL` | per-decision dumps x 880-1180 of every game past pipe 4 → `dumps_00N.txt` |
| `p04_approaches.py` | approach records: landing, brakes, take-offs, holds, re-presses, F2, lefts, randoms → `approaches.txt`, `approaches.json` |
| `p05_zones.py` | per-row pit-1 zones → `zones.npz` |
| `p06_scan.py`, `p11_convscan.py` | unit and conv-feature selectivity for the landing zone → `scan.txt`, `convscan.txt` |
| `p07_decomp.py` | Q[R+A+B] − Q[R+B] decomposition, hop vs non-hop landings → `decomp.txt` |
| `p08_profiles.py CALL EP [UNITS]` | per-row unit profiles along an approach |
| `p09_where.py U T ...` | where a unit exceeds a threshold, by x bin, with greedy-A share |
| `p10_featcache.py` | float16 conv features of all valid rows → `feat_00N.npy` |
| `p12_needed.py` | step-3 decisions and needed R+B push at hop / long-jump / F2 rows → `needed.txt` |
| `p13_u139cells.py`, `p14_u139pit1.py` | unit-139 cell decomposition (MARIO / SCENE / REST) → `u139parts.npz`, `u139_pit1_*.txt` |
| `p15_braking.py` | brakes on/over pipe 4 vs landing and outcome; pre230 at the brakes → `braking.txt` |
| `p16_leftscan.py`, `p17_u227left.py`, `p22_unitleft.py U T` | units marking the pipe-4 brakes vs Left elsewhere; unit-227 sizes → `leftscan.txt`, `u227_left_T16.txt` |
| `p19_deadcheck.py`, `p20_make.py`, `p29_editsize.py` | dead-unit check, candidate files with checks, edit sizes |
| `p21_replay.py CAND` | exact replay against step 3, calls 0-4 (zones, flips, pivots, first change per game, change list) → `replay_<cand>.txt`, `cq_<cand>_00N.npy` |
| `p23_edge.py` | Left at the pit-1 edge, pre37 statistics → `edge.txt` |
| `p24_pipedown.py` | Down on top of pipes 1-4 in the recordings |
| `p25_show.py NAME CALL EP S0 S1` | picture montages → `img/` |
| `p26_pipe3.py` | pipe-3 braking vs gap-3-4 outcome |
| `p27_table.py` | the approach table → `table.md` |
| `p28_coverage.py NAMES` | Fisher tests; candidate coverage of brake rows |
| `ext_g20_nobrake.txt`, `ext_r01_nobrake.txt`, `ext_l30_nobrake.txt`, `ext_p20_try3_vs_nobrake.txt` | outputs of the other areas' replay tools against try3 |

**Pictures checked** (`img/`). Dotted lines mark the pipe-4 and pit-1 edges. The black tick marks Mario's predicted
column. The top bar is white when the action holds A, mid-grey for Left without A, and black otherwise.

| file | what it shows |
|---|---|
| `c4e5_pipe4_to_pit1.png` | 5 L+A brakes over pipe 4 with the camera stalled; slow landing at 962; hop at 973; A-held landing at 1016; F2 run into the gap |
| `c4e12_pipe4_to_pit1.png` | 2 brakes, landing at 986, k1 hop, re-press, A-held landing at 1057, L at 1092, press too late at 1100 |
| `c4e18_pass.png` | 1 brake, continuous scrolling, landing at 993, long jump from 1005 clears pit 1 |
| `c4e3_pipe3.png`, `c4e18_pipe3.png` | the pipe-3 edge brakes (x 749, 766) the candidate partly removes, with the gap-3-4 Goomba pair ahead |
