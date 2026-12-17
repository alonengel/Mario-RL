# Critic: how robust are the step-1 and step-2 edits on unseen games?

Area: `work/analysis/critic/`. Everything here is offline: exact `forward()` replays of the recorded observations of calls
000-003, the state tables, and perturbed copies of recorded observations. `mario_tool.py` was never run. Nothing was
fitted or searched. Candidates are thresholded copies or one threshold change, each sized from the statistics below.
Section 9 lists the scripts.

Edits under review (all in `work/try2.npz`):

| name | unit | rule | push |
|---|---|---|---|
| E1 | 367 (live) | linear, no threshold | R+A +0.20 per unit of h367 |
| C1 | 0 | relu(pre153 - 12) | R+A+B +0.35 |
| T1 | 7 | relu(pre367 - 6) | R+A +0.35 |
| T2 | 1 | relu(pre189 - 20) | R+B +0.5 |
| T3 | 2 | relu(pre37 - 16.5) | L, L+A, L+B, L+A+B -1.0 |
| T4 | 10 | relu(pre139 - 12) | R+B +2.0 |

## 0. Short answer

**Verdict per edit**
* **E1, C1, T1, T2 and T3 are robust.**
  * Under changed HUD digits (score, coins, time) and camera offsets of ±1 picture column (±3 screen px), C1, T1, T2 and
    T3 keep 81-100% of their intended decisions. Without the unit the same variants keep 9-55% (T1: 47-100%, because E1
    already does part of its job).
  * At offsets of 2-3 columns T2 and T3 still keep 64-100%. C1 keeps 96-100% at −2/−3 but drops to 40-62% at +2/+3,
    where the network without C1 keeps 33-55%.
  * Their misfires outside the intended zones are rare and mild.
  * C1 has one known systematic cost from step 1: it holds A through descents and landings in the pipe gaps ("F2").
    There were 6 such decisions in call 2 and 4 in call 3. No threshold removes them (pipezone report).
* **T4 (unit 10, first Goomba) is the fragile one.** Whether it fires is decided mostly by the **flash phase of the `?`
  blocks**, not by Mario.
  * Recorded landings with the same camera were swapped to the other flash phase (section 5.2): pre139 moves by 3.5-7.
    * The fatal call-3 landing of game 12 goes from 9.37 to 12.83, so it would fire.
    * The rescued call-2 landing of game 16 goes from 13.30 to 9.73, so it would not.
  * The HUD digits add about ±0.5.
  * The pattern it targets (a high early hop, then an A-held landing at x 259-265) occurred four times in calls 0-3.
    * T4 fired twice: games 11 and 16 in calls 0-2, both rescued in call 2.
    * It did not fire twice: games 12 and 28 in call 3, pre139 9.37 and 8.78-10.16. Both died at x 312-313.
  * Expect it to work on about half of such landings in unseen games. When it does not fire, the network behaves as
    before.
* **Threshold proximity, the two cases the lead flagged:**
  * **T3 (16.5 against the start-screen maximum 16.33):**
    * It is numerically close.
    * HUD changes (sd 0.50) will sometimes push start-screen rows over 16.5. There T3 only removes Left hops, which is
      harmless.
    * In call 2 it also fired far outside the pit zones once: x 1844, pre37 20.79, L+A became noop in an ascent. No
      visible harm.
  * **T4 (12 against non-targets up to 11.66):** the threshold margin is not the real issue. The flash phase moves the
    same landing by ±3.5-7.
    * T4 cannot fire at the recorded pipes or pits; the largest non-G1 pre139 was 11.80, at x 1509.
    * A camera-offset scan found misfires at the pipe-4 base: pre139 13-20, R+B forced for the whole wait, and the
      standing jump cut.
    * That case needs Mario pushing against pipe 4 at screen x ≥ 127. In 504 recorded base rows, Mario pushing was at
      most at screen x 122. Higher values (up to 126) appear only on arrival frames, where pre139 stayed ≤ 4.5.
    * So this misfire is possible in principle but not observed.

**Calls 2-3 (section 6)**
* No death in calls 2-3 is caused by a misfiring copy unit.
* The bad outcomes after a copy unit acted are re-rolls:
  * game 5: T2 on the `?`-brick row, later a random hop plus an F2 press at pit 1;
  * game 3: T1 at the pipe-4 base, later the mid-block-group Goomba.
* Plus the two T4 non-firings above.
* The pit-1 deaths and the Goomba-pair deaths involve no deciding copy unit, apart from one T2 decision at x 1487.
* Pit 2 was crossed in **12 of 12** approaches in calls 2-3, against 2 of 7 in calls 0-1.

**Candidates** (built on try2; section 7)
* All three keep the 30 recorded test games exactly as in call 2: 0 changed decisions on all non-random recorded rows
  of calls 0-3.
* So a scoring call would only reproduce 950.8. Their value is entirely on unseen games.
* `cand_T4g8.npz`: insurance only.
  * Reserved dead unit 14 := relu(pre367 - 8), which vetoes R+B by -4.0.
  * It removes all 65 pipe-zone T4 misfires of the camera-offset scan. Elsewhere it only vetoes the network's own R+B in
    a few shifted pipe-4 standing jumps, which is T1's purpose.
  * Low priority, because the misfire needs an unobserved camera.
* `cand_T4t11g8.npz`: optional. T4 threshold 11 instead of 12, plus the same gate with its veto sized for threshold 11
  (-4.5).
  * It raises T4's firing on the targets: intended release kept in 63/105 instead of 51/105 perturbed variants, and in
    11/15 instead of 7/15 HUD swaps. It changes nothing recorded.
  * Cost: the closest recorded take-off from a landing frame with a weak A preference (call-3 game 19 at x 255) moves
    to 0.22 of pre139 from being delayed one decision, instead of 1.22.
  * The flash phase dominates either way.
* `cand_noT4.npz`: control with T4 removed. It restores the A-hold at the 3 recorded G1 targets.
* **Recommendation:** keep all current edits. If a step is spent near the first Goomba, use `cand_T4t11g8`. Otherwise
  none of these is worth a step by itself.

## 1. Data, tools, exactness

* `c01_cache.py` → `cache_000..003.npz`.
  * Valid rows: 13,053 / 3,391 / 3,864 / 2,621.
  * Contents: try2 pre-activations of all 512 units, and exact Q of base, try1, try2 and try3a.
  * Check: max |Q − recorded| ≤ 5.3e-5, argmax agreement 100% in all four calls. try2 hidden equals the call-2 recording
    (float16) within 0.031.
* Source rows (153, 367, 189, 37, 139) are unedited, so their pre-activations are the same in every network. Calls 2 and
  3 therefore add about 6,500 new states (call 3 was played by a different policy) on which the step-2 units can be
  checked.
* Zones by x: START <200, G1 200-330, RUN1 330-560, P2 560-640, GAP23 640-714, P3 714-770, GAP34 770-880, P4 880-944,
  PIT1RUN 944-1104, PIT1 1104-1136, MID 1136-1290, PIT2RUN 1290-1376, PIT2 1376-1424, BEYOND ≥1424.
* **"Decides"**: a copy unit d decides a row if argmax Q differs from argmax (Q − h_d · 9.weight[:, d]).
* **Gain headroom**: how far pre_src must rise before d changes the greedy action. **Loss headroom**: how far it may fall
  before an existing change is lost. Both come from the Q gaps (`c03_margins.py`).

## 2. Distributions, margins and firing (calls 0-3; `out_c02_fire.txt`, `out_c03_margins.txt`)

**Where each source pre-activation exceeds the threshold (rows, pooled calls 0-3)**

| unit | T | target zone | rows > T outside the target zone | max outside (zone) |
|---|---|---|---|---|
| C1 (153) | 12 | run-ups to pipes 3 and 4 and pit 1 | G1 317 (ascents, never decides), RUN1 137, P2 182, MID 12 | 25.4 (P2 ascents) |
| T1 (367) | 6 | pipe-3 and pipe-4 bases | P2 8,187 (mostly call-0 stuck rows), GAP34 405, RUN1 87 | 18.9 (gap-3-4 walk-backs) |
| T2 (189) | 20 | outer pit-2 run-up (x 1255-1376) | G1 37, RUN1 20, MID 68 (part of it inside the target range), GAP34 9, BEYOND 10 | 30.18 (G1 `?`-brick row) |
| T3 (37) | 16.5 | pit-2 edge, pit-1 apex | BEYOND 1 (x 1844, 20.79) | START 16.33, RUN1 16.15, G1 16.06 |
| T4 (139) | 12 | G1 landings at x 246-262 | none | BEYOND 11.80 (x 1509), MID 11.31 |

**Decisions decided, by call**

| unit | call 2: rows active (%) | call 2: decides (A added / A removed / L removed) | call 3: active (%) | call 3: decides |
|---|---|---|---|---|
| C1 | 405 (10.5) | 43 (19 / 0 / 3) | 300 (11.4) | 29 (15 / 0 / 0) |
| T1 | 1,049 (27.1) | 37 (1 / 0 / 33), 24 of them at the pipe-2 base | 385 (14.7) | 7 (5 / 0 / 0), pipe-4 jumps |
| T2 | 81 (2.1) | 15 (0 / 12 / 2): PIT2RUN 8, MID 3, G1 2, RUN1 1, BEYOND 1 | 74 (2.8) | 21 (0 / 15 / 0): PIT2RUN 13, MID 6, G1 1, RUN1 1 |
| T3 | 30 (0.8) | 11 (1 / 3 / 11): pit-2 edge 9, pit-1 apex 1, x 1844 1 | 22 (0.8) | 0 |
| T4 | 5 rows | 3 (0 / 3 / 0), all G1 | 3 rows | 2, G1 |
| E1 | 1,239 (32.1) | 76 (2 / 0 / 68) | 461 (17.6) | 18 |

**Smallest margins** (non-random rows)

* **T4.** The decided target rows have loss headroom 0.38 (game 11 s34, falling), 0.49 (game 16 s46, landing) and
  1.26 (game 11 s35).
  * Outside G1 the smallest gain headroom is 1.29 (G1 x 306, a final decision before death) and 1.35 (x 1509).
* **T3.** Loss headroom ≥ 1.14 at all 23 decided pit rows (median 3.7), so the target side is robust.
  * The only near-flips outside are 4 copies of the same start-screen row (x 180, L+A hop, gain 0.46).
* **T2.** Loss headroom q10 0.44, median 3.36. The thinnest rows are outside the target zone (G1 apex, game 28 s33,
  noop→R+B: physically the same action).
  * Only 4 outside rows sit within 1.0 of a flip.
* **T1.** Loss headroom median 3.0. Outside, 35 rows sit within 1.0 of a flip: RUN1 27 and the P2 base 7, which are
  R+A+B→R+A or L+A+B→R+A.
  * One is a press while descending at x 951 after pipe 4 (call 0, game 12, gain 0.42).
* **C1.** Loss headroom median 4.1, but 10% of decided rows are within 0.6. Outside, 15 rows sit within 1.0 of a flip;
  all add R and/or B to an A-holding action.

## 3. Which perturbations are realistic, and what they do (`c05_probe.py`, `c06_probe_eval.py`, `c10`, `c12`)

What differs in an unseen game at the same place:
1. **Camera alignment.**
   * Mario's screen x varies by about ±10 px at the same level x (`c04_screenx.py`): q05-q95 is 112-132 beyond pipe 4.
   * The 3rd conv layer has stride 8 columns, so the scene's phase on the grid varies.
   * A whole-column scene shift of k columns (rows ≥ 12, HUD fixed) is very nearly a camera offset of 3k px.
   * **In G1 the camera is locked to Mario:** screen x is 114-115 in every recorded G1 row, so camera offsets do not
     occur there.
2. **HUD digits** (score, coins, time), rows 0-11. The random start alone changes the time. These are realistic
   everywhere.
3. **`?`-block flash phase.** A global animation that is independent of Mario (section 5.2). Realistic wherever a `?`
   block is visible.
4. **Not physical** (sensitivity only): vertical scene shifts (1-1 never scrolls vertically), brightness ±3 grey
   levels, and swapping or duplicating the older frames.

**Target decisions kept under the probes**

Intended class: A added for C1 and T1, A released for T2 and T4, no Left for T3. Shown as "with the unit / without it".

| probe | C1 | T1 | T2 | T3 | T4 |
|---|---|---|---|---|---|
| HUD swap (3 donors) | 93% / 20% | 93% / 47% | 100% / 9% | 100% / 9% | **44% / 0%** |
| scene ±1/3 column | 81 / 25 | 90 / 75 | 94 / 12 | 100 / 11 | 67 / 17 |
| scene ±1 column | 84 / 51 | 100 / 100 | 86 / 39 | 94 / 33 | 50 / 33 |
| whole picture ±1 column | 86 / 55 | 100 / 100 | 91 / 44 | 94 / 54 | 50 / 33 |
| swap of the two oldest frames | 92 / 40 | 100 / 60 | 91 / 21 | 96 / 26 | **0 / 0** |
| sd of Δpre, HUD swap | 0.56 | 0.25 | 0.55 | 0.50 | 0.48 |
| sd of Δpre, scene ±1 column | 3.9-4.5 | 1.3-1.8 | 2.1-3.5 | 3.9-4.6 | 3.6-4.1 |

**Camera-offset scan** (`c10_camscan.py`, `c12_camscan_eval.py`)
* Coverage: 12,403 non-stuck rows; k = -3..+3 columns; only plausible offsets (camera ≥ 0, new screen x within the
  zone's recorded 1-99% range).
* Target decisions kept, with / without the unit:
  * C1: 51/65 / 35 (k+1) and 32/36 / 15 (k-1);
  * T2: 25/25 / 8 and 25/30 / 16;
  * T3: 15/16 / 3 and 16/17 / 5;
  * T1: 11/11 (E1 alone already suffices in most shifted variants).
* New outside decisions:
  * C1: 6-37 per k, all R+A→R+A+B or A→R+A+B (A unchanged);
  * T1: 4-106, at the pipe-2 base (L+A+B or R+A+B → R+A, the E1 mechanism);
  * T2: 0-6 (G1, MID, GAP34);
  * T3: 0-1 (L+A→noop, BEYOND/RUN1);
  * **T4: 31 at k = +2 and 25 at k = +3, all at the pipe-4 base and walk-back (x 812-909)**; section 5.3.

## 4. Edit by edit

* **E1.** Linear, so there is no threshold to cross. It decides 76 / 18 decisions in calls 2 / 3, mostly L→R+A at
  bases. Robust.
* **C1 (unit 0).** The target effect is robust: 80-93% kept under the probes against 20-70% without it.
  * Its collateral is the documented F2 pattern (`c28_c1_ledger.py`):
    * call 2: 43 decisions = 8 ascent holds, 3 take-offs, **6 holds through a descent or landing** (games 4, 6, 16, 23,
      25 in the gaps), 24 B/direction-only, 2 other;
    * call 3: 29 decisions = 5 ascent holds, 1 take-off, **4 F2-risk** (games 5, 15, 21, 27), 14 B/direction-only.
  * The pre153 values of the F2 rows (3.5-13 above T) overlap the good rows, as the pipezone report found. There is no
    safer threshold.
* **T1 (unit 7).**
  * At its targets: no A→non-A flip anywhere. Its target rows are robust: R+A is kept even without it in most shifted
    variants.
  * It also acts at the **pipe-2 base**. There it was the first divergence of 5 call-2 games (10, 12, 17, 20, 26:
    +283, +124, -4, 0, +88).
  * At the pipe-4 base it was the first divergence of 5 more (3, 4, 21, 23, 24: -188, 0, +761, +11, +518).
  * This is the same "push right holding A" mechanism as E1. Keep it.
* **T2 (unit 1).**
  * Pit 2 was crossed in 12 of 12 approaches in calls 2-3; T2 decided in most of those run-ups.
  * Outside its zone it fires on overhead bricks:
    * the G1 `?`-brick row (37 rows);
    * MID (68 rows). In all 8 games where it decided there (x 1217-1288: call 2 games 6, 21, 26; call 3 games 2, 6, 13,
      15, 23), Mario passed the mid-block group. This agrees with the late report: short hops pass, long holds die;
    * after pit 2, the high bricks at x 1456-1519. It was active in 7 of the 10 approaches to the Goomba pair, but
      decided only once (call 2 game 11 s384, x 1487, L+A→R+B). The network already chose R+B or noop there with
      a_pref -2..-8.6 (`c17_pair.py`).
  * Robust (HUD 100%).
* **T3 (unit 2).**
  * At the pit-2 edge it is robust: loss headroom ≥ 1.14, and it keeps 93-100% under all realistic probes.
  * Near-threshold rows at the start screen (16.33, 16.15) can fire in unseen games. There it only removes a Left hop.
  * It **does not cover pit 1** by design. The deadly Left choices at the pit-1 edge (call 2 game 17: L+B, L at x
    1099-1108) have pre37 of only 11.7-13.9.
  * The x-1844 firing (`img/u2_x1844.png`: Mario jumping under `?` blocks) shows that unit 37 can exceed 16.5 in the
    unrecorded level beyond x 1800. There, because noop is usually second best, a removed L+A becomes an A release.
* **T4 (unit 10).** Section 5.

## 5. T4 in depth (first-Goomba release)

### 5.1 The recorded target pattern and its fate

Rows are from `c16_g1_landings.py`. "Unit-10 flip threshold" is the threshold T below which T4 would flip the row.

| game | landing | pre139 at the A-held landing | unit-10 flip threshold | outcome |
|---|---|---|---|---|
| calls 0-2, game 11 | x 258 | 14.00 (falling row 13.74) | 13.26 (12.38) | released in call 2, jumped at x 270, reached 1526 |
| calls 0-2, game 16 | x 259 | 13.30 | 12.49 | released in call 2, reached 857 |
| call 3, game 12 | x 259 | 9.37 | 8.66 | not released, died at 313 |
| call 3, game 28 | x 265 / 277 | 8.78 / 10.16 | 7.12 / 7.98 | not released, died at 312 |

Non-targets at G1 landing frames:
* call 3 game 19 s37 (x 255): a take-off from a landing frame with weak a_pref (+1.27), pre139 11.42, flips if T < 10.78;
* call 0 game 15 s33 (11.04, a_pref +7.18) and game 23 s33 (9.75, a_pref +7.69), both take-offs of passing games.

### 5.2 The `?`-block flash phase decides it (`c30_flash.py`, `c31_flash_pairs.py`, `img/g1_landings.png`)

* The method: pair two recorded G1 landings that have **identical cameras in all 4 frames**, find the static pixels that
  differ (outside the HUD, Mario and the Goomba), and swap them. Those pixels lie exactly on the four `?` blocks: the
  high one, the lone one and the two in the brick row (white in `img/flash_mask.png`).
* Results:
  * game 16 s46: 13.30 → 9.73;
  * call-3 game 12 s44: 9.37 → **12.83**, which would fire;
  * game 12 s43: 6.95 → 13.61;
  * call-3 game 19 s37: 11.42 → 14.19, so this passing take-off would be delayed;
  * call-0 game 23 s33: 9.75 → 2.54;
  * call-0 game 16 s45: 13.68 → 6.83.
* Swapping the HUD rows changes pre139 by only ±0.5-0.6.
* The picture sheet `img/g1_landings.png` shows it directly: the two rescued landings have dark `?` blocks in the newer
  frames, the two fatal call-3 landings have light ones.
* So T4 releases A at a G1 landing frame mainly when the `?` blocks happen to be in a dark phase. That is a global
  animation clock: in unseen games it is effectively random.
* Consequence:
  * In a dark phase it releases at A-held landings (the rescue) and at take-offs from landing frames with a weak A
    preference. The latter is a one-decision delay; the delayed take-offs at x 270-271 in call 2 survived.
  * In a light phase it does nothing.
* No threshold can remove this. Lowering T only widens the set of phases that fire. Making unit 10 ignore the `?`
  blocks would need a direction estimated from data, which is too close to fitting, so I did not build it.

### 5.3 The camera-offset misfire at pipe 4 (`c13_u10_p4.py`, `c26_base_camera.py`, `c27_real_vs_shift.py`)

* With the scene shifted by +2 or +3 columns (camera 6-9 px further left), pre139 reaches 13-20 at the pipe-4 base and
  on the walk-back from it. T4 then forces R+B at every decision. Examples:
  * call 3 game 27 s184-204 (a whole base wait);
  * call 1 games 4 and 23 (walk-backs);
  * call 3 games 0 and 2 (standing-jump ascents cut).
* The cell decomposition (`c08_u139_cells.py`) puts the jump in Mario's own grid cell (row 5, col 3) plus the top rows,
  i.e. Mario at screen x ≈ 127-130 next to pipe 4.
* **Plausibility.** In the 504 recorded base rows (x ≥ 890, on the ground) the camera settled so that Mario pushing was
  at screen x ≤ 122. Screen x 123-126 appears only on arrival frames, and those had pre139 ≤ 4.52. Even call-3 game
  27's arrival at camera 768 gave -2.56.
* So the configuration seems unreachable with SMB's scrolling, but this is not proven. Section 7 gives a gate that
  removes it at no recorded cost.

## 6. Calls 2-3: when a new unit acted, was the outcome bad? (`c11_divergence.py`, `c15_dump.py`)

**Call 2 against call 1**

Same starts and same random schedule. A game is identical in both calls up to its first changed decision.
* By first divergence:
  * T1 in 10 games;
  * T2 in 3 games: 5 (1518→1126), 6 (1434→1527), 28 (=);
  * T4 in 2 games: 11 (310→1526), 16 (310→857);
  * no divergence in 15.
* Summed change in max x: T4 +1,763, T1 +1,593, T2 -299; total +3,057 = 30 × (950.8 − 848.9).
* These are single re-rolls, so the per-unit split is noisy.
* Case checks:
  * **Game 5** (`out_dump_c2_ep5.txt`). T2 changed L→R+B on the `?`-brick row (x 322). The game then crossed pipes 2-4.
    It died at pit 1 after a random L+A+B hop at x 982 and an A press while falling at x 1020 (F2). That is chance, not
    T2.
  * **Game 3** (`out_dump_c2_ep3.txt`). T1 kept R+A at the pipe-4 base until a random L released A; the standing jump
    cleared, and so did pit 1. It died at 1247: a take-off at x 1183, held 2 decisions, landed on the group with the
    Goomba. That is the late report's coin flip.
  * **Game 24 s358** (x 1844): T3 misfire, L+A→noop in an ascent; the game continued to 1953.
  * **Game 11 s384** (x 1487): T2, L+A→R+B; then the network's own noop/R+B into the Goomba pair, as in the other pair
    deaths.
* Pit-1 deaths in call 2 (`c15_dump.py 2 1`, `2 17`):
  * game 1: F2 (the press at x 1019 was not decided by C1);
  * game 5: F2;
  * game 17: a random L at k1, then L+B and L at the edge with pre37 11.7-13.9, below T3.
  * No copy unit decided in any of them.

**Call 3 (try3a = try2 with Left removed by bias)**
* It is a source of unseen states for the step-2 units:
  * the T4 non-firings of games 12 and 28;
  * T2 on the high brick row (games 6 and 23 at feet row 28);
  * call-3 game 11 landing at x 252 with pre139 16.24 (above the call 0-2 maximum of 14.89; A was not held, noop→R+B).
* Pit 2: 6 of 6 crossed.

## 7. Candidates (`c20_make.py`; replay `c21_replay.py`; probes `c12`, `c22`, `c24`, `c25`)

All files are built on `work/try2.npz`: float32, all arrays, protected arrays bit-identical to base.npz (asserted).

| file | edit | entries changed vs try2 | changed decisions on non-random recorded rows, calls 0 / 1 / 2 / 3 |
|---|---|---|---|
| `cand_T4g8.npz` | dead unit 14: 7.weight[14] = 7.weight[367]; 7.bias[14] = 7.bias[367] − 8; 9.weight[:,14] = 0, then 9.weight[R+B,14] = −4.0 | 7.weight 3136, 7.bias 1, 9.weight 12 | 0 / 0 / 0 / 0 |
| `cand_T4t11g8.npz` | the same gate with veto R+B −4.5, plus 7.bias[10] = 7.bias[139] − 11 (T4 threshold 11) | 7.weight 3136, 7.bias 2, 9.weight 12 | 0 / 0 / 0 / 0 |
| `cand_noT4.npz` | 9.weight[:,10] = 0 (control) | 9.weight 1 | 3 / 3 / 3 / 2, all G1 (R+B→R+A+B at game 11 s34/s35, game 16 s46) |

* **Both robustness candidates change nothing in the recorded games.**
  * There are no A-hold→release flips, no Left flips and no first changed decision in any game.
  * So they would score 950.8 on the 30 test games. Only the first 3 decisions per game cannot be replayed, and there
    pre139 and pre367 are far below threshold.
  * `g1/g10_replay.py` (vs try1, calls 0-1) gives the same changes for try2 and T4t11g8. Only the margins grow, for
    example game 16 s46 a_pref −0.98 → −2.98, and one random row changes (`xcheck_g10_*.txt`).

**Why the gate (unit 14) is sized this way** (`c19_gate_unit.py`)
* In all 65 scan rows where T4 misfires at x 840-950, pre367 ≥ 10.82, i.e. Mario is blocked by a tall pipe.
* pre367 ≤ −3.27 in every recorded G1 row. So any 367-based gate is exactly 0 where T4 is meant to act.
* Gate threshold 8, not 6: a veto through unit 7 (threshold 6) would also turn 2 recorded descents at x 949-951 into A
  presses. Threshold 8 changes 0 recorded decisions.
* Veto per unit needed: max 3.25, q90 2.48. −4.0 covers the maximum by ×1.2.
* For threshold 11 there are 80 misfire rows at x 840-950 (`c19_gate_unit.py 11`). 78 of them can be gated, needing up
  to 3.67 per unit, so −4.5 is used in `cand_T4t11g8`.
* After the gate, the scan shows **0 T4 decisions outside G1 at every k for `cand_T4g8`** (try2: 31 at k+2, 25 at k+3).
* For `cand_T4t11g8`, 6 rows remain (`out_c25_u10_outside_T4t11g8.txt`):
  * the x-873 ascent at k = −3, one game state recorded in calls 1 and 2 (2 rows); pre367 there is 7.05, below the gate;
  * 3 rows where Mario is already falling into pit 1;
  * 1 random row at the pipe-4 base where the gate and T4 cancel and the network's own R+B remains.
* Where the gate decides by itself (`c24_gate_rows.py`): 2-3 rows at k = ±1, mostly R+B→R+A at take-off+1..+3 of
  shifted pipe-4 standing jumps (T1's own purpose), and one ground row at x 950 (R+B→R+A+B).

**Why threshold 11 for T4** (`c16`, `c22`)
* Lowering T from 12 to 11 flips no additional non-random recorded row.
* It raises the margin of the recorded targets from 0.38 / 0.49 to 1.38 / 1.49. The intended release is kept in 63/105
  instead of 51/105 perturbed target variants, and in 11/15 instead of 7/15 HUD swaps.
* Its cost:
  * the closest non-target (call 3 game 19 s37, a weak-a_pref take-off) moves to 0.22 of a one-decision delay, instead
    of 1.22;
  * one extra camera-offset misfire, the x-873 gap-3-4 ascent at k = −3, which the gate cannot reach.
* Threshold 10 would flip game 19's take-off in the recorded data, so 11 is the lowest threshold with no recorded
  collateral.
* The flash phase still dominates.

**Recommendation**
* Keep E1, C1, T1, T2, T3 and T4 as they are.
* If a step touches the first Goomba anyway, use `cand_T4t11g8.npz`, or combine its two changes (unit 14 and the unit-10
  bias) with other edits; they are independent of other units.
* Do not spend a scoring call on these alone: the test games would be identical.

## 8. Luck versus flaw, and residual risks

* **Luck:**
  * whether T4 fires (flash phase);
  * the re-rolls of games 3 and 5;
  * random L at k1 at pit 1 (game 17);
  * the mid-block coin flip.
* **Flaws the edits cannot reach:**
  * F2 at pit 1 and in the gaps (C1 contributes in the gaps);
  * no jump reflex at the Goomba pair after pit 2 (the network itself chooses R+B or noop with a_pref −2..−8);
  * Left steering at the pit-1 edge, where pre37 is only 11.7-13.9.
* **Unrecorded level beyond x 1953:** T3 (unit 37 fired at x 1844) and T2 (overhead bricks) will meet new brick and `?`
  rows and pit 3.
  * When they misfire they remove Left (sometimes releasing A in the air) or push R+B.
  * Few games get that far (1 of 30 in call 2), so the expected cost is small.
* **Sensitivity in general:**
  * A 1-column camera offset moves source pre-activations by sd 1.3-4.6.
  * A 1/3-row vertical scene shift changes 86% of greedy actions, but the scene never shifts vertically in 1-1.
  * Thresholds that sit within ~1 of the recorded targets (T4) or non-targets (T3 at the start screen) should be read
    as coin flips in unseen games. Only the consequences decide whether that matters: harmless for T3, an occasional
    rescue or one-decision delay for T4.

## 9. Scripts and outputs

All in `work/analysis/critic/`. Run as `cd <packet> && <python> work/analysis/critic/NAME.py ARGS`.

**Library and caches**

| script | what it does | output |
|---|---|---|
| `crlib.py` | helpers: zones, copy-unit table, shifts | |
| `c01_cache.py` | caches for calls 0-3, with the exactness check | `cache_00N.npz` |

**Statistics and calls 2-3**

| script | what it does | output |
|---|---|---|
| `c02_fire.py --list` | where each copy unit is active and what it decides, calls 0-3 | `out_c02_fire.txt` |
| `c03_margins.py` | distributions by zone, gain and loss headrooms | `out_c03_margins.txt` |
| `c04_screenx.py` | Mario's screen-x spread per zone | |
| `c11_divergence.py` | first divergence per game: call 2 vs 1 and call 3 vs 2, unit attribution | `out_c11_divergence.txt` |
| `c15_dump.py CALL EP [FROM TO]` | per-decision dump with copy-unit activity | `out_dump_c2_ep{3,5,24}.txt` |
| `c17_pair.py` | the Goomba pair after pit 2 | `out_c17_pair.txt` |
| `c28_c1_ledger.py` | C1 decisions in calls 2 and 3 by class | `out_c28_c1_ledger.txt` |

**Probes**

| script | what it does | output |
|---|---|---|
| `c05_probe.py`, `c06_probe_eval.py` | HUD, shift, brightness and frame probes on about 6,400 unique observations near the thresholds | `probe_results.npz`, `out_c05_probe.txt`, `out_c06_probe_eval.txt` |
| `c10_camscan.py`, `c12_camscan_eval.py [CAND]` | whole-column camera-offset scan of 12,403 rows, plausibility-filtered evaluation | `camscan_*.npz`, `out_c12_camscan_*.txt` |

**T4 analysis**

| script | what it does | output |
|---|---|---|
| `c07_u10_shift.py`, `c08_u139_cells.py` | unit 139 under shifts, edge-fill control, cell decomposition | `out_c07*`, `out_c08*` |
| `c09_base_cam.py`, `c13_u10_p4.py`, `c14_p4_waits.py`, `c26_base_camera.py`, `c27_real_vs_shift.py` | pipe-base cameras, misfire rows, real far-left cameras | matching `out_*.txt` files |
| `c16_g1_landings.py` | every G1 row with pre139 ≥ 6 and its flip threshold | `out_c16_g1_landings.txt` |
| `c30_flash.py`, `c31_flash_pairs.py`, `c33_flash_mask.py` | `?`-block flash transplant tests and the mask picture | `out_c30_flash.txt`, `out_c31_flash_pairs.txt`, `img/flash_mask.png` |
| `c22_probe_t4.py` | T4 target robustness at T 12 / 11 / 10 | `out_c22_probe_t4.txt` |

**Candidates and replay**

| script | what it does | output |
|---|---|---|
| `c18_gate_need.py`, `c19_gate_unit.py [T10]`, `c23_dead_check.py`, `c32_debug_row.py` | gate sizing for T4 thresholds 12 and 11; units 14 and 16 are dead (pre max −1.37 / −4.6); one-row gate arithmetic check | `out_c18*`, `out_c19_gate_unit.txt`, `out_c19_gate_unit_T11.txt` |
| `c20_make.py` | builds the candidates | `cand_*.npz` |
| `c21_replay.py CAND [REF]` | replay vs try2 on calls 0-3 | `replay_cand_*.txt` |
| `c24_gate_rows.py`, `c25_u10_outside.py` | gate and T4 decisions in the camera-offset scan | `out_c24*`, `out_c25*` |
| `c29_pictures.py` | picture sheets | `img/` |

**Pictures checked** (`img/`)

| file | what it shows |
|---|---|
| `g1_landings.png` | the 4 target landings: dark `?` blocks in the rescued ones, light in the fatal call-3 ones |
| `flash_mask.png` | per frame: call-2 game 16 s46, call-3 game 12 s44, and the transplanted pixels (exactly the `?` blocks) |
| `u139_shift_examples.png`, `u10_p4_examples.png` | pipe-4 base rows, original and +2 / +3 column offsets |
| `u2_x1844.png` | T3 firing at x 1844 under `?` blocks, next to a pit-2 edge row |
| `hud_examples.png` | differing HUD digits |
