# Landing: can a general "just landed" detector release A once at a landing?

Area: `work/analysis/landing/`. Data: calls 000-004 (traces, results), the state tables `state_000-004.npz`, and exact
replays of the step-3 network (`work/try3.npz`) on every recorded observation of calls 0-4 that has 4 recorded pictures
(13 053 / 3 391 / 3 864 / 2 621 / 4 024 rows). Everything is offline: `mario_tool.py` was never run, nothing was fitted or
searched. The candidates are thresholded or hand-restricted copies of trained units in the reserved dead units 3, 5 and
6, built on `work/try3.npz`. Scripts are listed in section 8; pictures are in `img/`.

Notation:
* LAND = touchdown row; PRE = the last airborne decision before it; POST1 = the next decision, on the ground;
  K1/K2/K3 = 1-3 decisions after a jump start; RUN = on the ground, 3 or more decisions after a touchdown.
* AH / AR landing = A held / released in the decision before the touchdown.
* F2w = AH landing where try3 holds A at the landing and wants A at the next decision as well.
  LFT = AR landing where try3 presses A at the landing, i.e. a take-off from the landing frame.
* a_pref = best A-action Q − best non-A Q (try3). RB_need = Q[greedy] − Q[R+B]: the push on R+B that turns the decision
  into an R+B release.
* "Ground level" = feet row 69-74 at the touchdown or take-off.

## 0. Short answer

**No.** A general landing detector cannot be built from the trained units. Even a perfect one would not work with a
single push size.

1. **There is no landing signal in the network.**
   * Whole units: no live unit separates LAND from POST1 (best AUC 0.58) or PRE from K1 (best 0.59). The share of
     landings above the maximum over the "forbidden" rows (K1-K3, RUN, POST1, POST2, apex, stuck) is 0.00 for every unit.
   * Cells and blocks: on the ground the best block d' is 0.40 for LAND vs POST1 and 1.04 for PRE vs K1 (`la06`).
   * Paired within one landing (same scene): the transient is at most 0.65 sd of the scene variation that a fixed
     threshold has to cope with (`la09`).
   * Even single conv features carry almost nothing: best AUC 0.68 for LAND vs POST1 and 0.74 for PRE vs K1. No feature
     reaches 0.70 for LAND vs POST1 (`la08`).
2. **Unit 139's landing transient is local to the first Goomba, not general.**
   * Its Mario cells (grid rows 5-6, cols 1-4) have pooled medians of −5.5 at A-held landings, −5.8 at A-released
     landings, −6.2 at POST1, −7.6 at K1, −4.0 at K2 and −4.7 at RUN.
   * In the gap 2-3 the order is reversed: −8.8 at the landing against −4.6 one decision later.
   * The restricted copy covers 0% of landings above the maximum (or q99.9) of the forbidden rows, and 1.8% above their
     q99 (`la11`). A ±1-column camera offset moves it by sd 1.8 (`la14`).
3. **Even a perfect landing-frame detector would not work with one push size.** The observation never shows whether A is
   held, so the only lever is the A-preference, and that is inverted where it matters most (oracle, `la10`, call 4):
   * the fatal first-Goomba A-held landings need RB_need 6.3 / 8.4 / 10.4 (eps 27 / 8 / 0);
   * every first-Goomba take-off from a landing frame has RB_need 2.5-3.2 (eps 1, 2, 10, 18, 20).
   * Any push that releases one of the A-held landings delays all five take-offs.
4. **A perfect "last falling decision" (PRE) detector would have no take-off cost**, because A is already released at PRE
   in every LFT. It would rescue about 9 of the 17 fatal call-4 F2 landings with a push of 5. But:
   * the network does not encode falling vs rising (point 1);
   * the falling presses are about as strong as the ascent holds: RB_need median 3.0 at PRE_F2 against 4.3 / 4.6 at
     K1 / K2. A push of 3 would release 49% of the falling presses and cut 38% of the K1 holds (`la20`).
5. **F2 is the dominant cause of death in call 4.** 17 deaths follow an A-held landing within 15 decisions with no jump
   in between (`la21`):
   * first Goomba 4 (eps 0, 7, 8, 27), pit-1 run-up 4 (eps 1, 5, 12, 13), pit-2 run-up 2 (11, 16), late 2 (4, 24),
     pipe-3 base 1 (19), gap 2-3 1 (20), pipe-2 top 1 (22);
   * plus 4 A-held touchdowns one decision before death (eps 2, 22, 25, 28), too late for any release.

**Candidates** (full float32 files built on try3; protected arrays bit-identical to base.npz; replayed on calls 0-4
against step 3):

| file | what | recorded effect (calls 0-4) | verdict |
|---|---|---|---|
| `cand_L139M.npz` | the requested design: unit 139 restricted to Mario's cells (rows 5-6, cols 1-4), relu(pre + 1.0), R+B +1.5 | 258 non-random decisions change: 124 A→release, 36 Left removed. Only 2 F2 landings released (0 of 67 in call 4). Loses 4-9 of 20-37 pipe-2 apex brakes per call; 6 take-offs delayed, 6 K1-K3 holds cut. Changes 22 of 30 call-4 games, mostly at the start screen and on the pipe-2 top | **do not use** (documents point 2) |
| `cand_G1R.npz` | **not a landing detector**: a first-Goomba-only F2 release from the Goomba-ahead unit 122. Units 5 and 6 form a capped ramp: R+B push = 5.75 · clip(pre122 − 18.5, 0, 2), i.e. 0 below 18.5 and 11.5 from 20.5 up | 32 decisions change, all at the first Goomba, all A-held ground holds → R+B. 0 take-offs delayed, 0 K1-K3 cuts, 0 Left flips, all apex brakes and step-1/2/3 pivots kept (except the intended P1 rows). Call 4: the fatal landings of eps 0, 8, 27 (x 271-275) are released, and on the recorded next observation try3 then presses A (RB_need 13.3 / 13.7 / 15.7 > 11.5) | **moderate**: small, mechanism-based, zero recorded collateral. The jump at x ≈ 280 with the Goomba 35-45 px ahead is untested, and ep 0's release depends on the `?`-block flash phase |

## 1. Data, tools and checks

* **Caches** (`la01_cache.py`).
  * Conv features (`feat_00N.npy`), try3 pre-activations and Q, and the Q of the network that played each call.
  * Exactness against the recorded q: max |dQ| 4.3e-5 / 5.3e-5 / 5.0e-5 / 3.8e-5 / 4.6e-5, argmax agreement 100% in all
    five calls. try3 hidden values equal the call-4 recording within 0.031 (float16).
  * Reserved units 3 / 5 / 6 are dead in every recorded observation: max pre −0.31 / −0.80 / −1.87.
* **Events** (`la02_landings.py` → `events.npz`, `out_la02_landings.txt`).
  * A touchdown is the state table's `landing` flag, or `on_ground` after an airborne row with a descent in one of the
    two rows before. 1 682 touchdowns in calls 0-4.
  * Sets (`la03_sets.py` → `sets.npz`): LAND, PRE, POST1, POST2, K1-K3, RUN, FALL, APEXR, STUCK.
* **Replay tool** (`la_replay.py CAND [REF]`).
  * Exact `forward()` via `util.qh` on all 26 953 valid rows; checked: try3 against itself gives 0 changes.
  * It reports:
    * decisions changed by zone and vertical state;
    * A-hold→release and release→A flips, Left flips;
    * F2w landings released, F2 released at PRE, LFTs delayed, any take-off delayed, K1-K3 holds cut;
    * the step-1/2/3 pivots (rows where C1, T1, T2, T3, T4, P2, E1 or P1 decides try3's greedy action);
    * the pipe-2 apex brakes (gap23 definition, extended to call 4: 45 apex rows, 21 brakes);
    * the first changed decision of every game.
* `gap23/g20_replay.py` (apex brakes, calls 0-3) and `pairs/r01_replay.py --brief` (pair arrivals, calls 0-3) were run with
  REF = `work/try3.npz`. Outputs: `g20_cand_*_vs_try3.txt`, `r01_cand_G1R_vs_try3.txt`.

## 2. Every landing in calls 0-4 (`la02`, `out_la02_landings.txt`; `la10`, `la21`)

**Counts by class** (try3 decisions on the recorded observations):

| call | touchdowns | F2w | F2n | AH- (try3 releases) | LFT | AR- |
|---|---|---|---|---|---|---|
| 0 | 709 | 486 | 7 | 22 | 128 | 59 |
| 1 | 235 | 68 | 12 | 23 | 58 | 67 |
| 2 | 270 | 76 | 16 | 25 | 65 | 80 |
| 3 | 190 | 40 | 6 | 31 | 47 | 58 |
| 4 | 278 | 79 | 17 | 28 | 62 | 79 |

The 364 pipe-2 F2w rows (pooled over the calls, mostly call 0) are the base network's stuck hop loops on the pipe-2 top.

**A-preference at the landing** (pooled): F2w median +2.36 (q25 +1.77, q75 +3.25) against LFT +1.99 (q25 +0.62, q75
+2.77). RB_need: F2w median 2.93, LFT 2.54. **The two classes overlap almost completely.**

**Call 4, ground level (oracle listing in `out_la10_oracle.txt`):**

| place | A-held landings that need a release (RB_need) | take-offs from a landing frame that must not be delayed (RB_need) |
|---|---|---|
| first Goomba | eps 0 / 8 / 27 at x 271-275: 10.36 / 8.42 / 6.31 (all F2-fatal); ep 7 x 246 (random L+A+B at the landing) | eps 1, 2, 10, 18, 20 at x 244-254: 2.54-3.24 |
| gap 2-3 touchdown | ep 20 x 685: 3.25 (fatal); eps 3, 4, 11, 12, 16, 18, 23 at x 690-713: 2.4-12.2 | braked route eps 1, 5, 9, 13, 15, 23, 24 at x 660-670: 5.33-8.84; others: ep 12 2.02, ep 21 4.08, eps 11 / 26 (feet 67) 1.84 / 1.03 |
| pit-1 run-up | eps 1, 5, 12, 13 at x 1016-1057: 3.45 / 4.82 / 3.85 / 4.77 (all fatal) | eps 1, 12 at x 974-986: 0.63 / 0.37 (the hops that cause the later F2) |
| pit-2 run-up | eps 11, 16 at x 1364 / 1351: 3.96 / 5.67 (fatal; ep 16 after a random L+A) | ep 18 x 1339: 0.51 |
| late (Koopa) | eps 4, 24 at x 1615 / 1643: 3.77 / 7.92 (fatal) | — |
| pipe-3 / pipe-4 base | 13 / 4 landings at x 722 / 898: 2.8-11.4 (ep 19 fatal) | none |

**Which A-held landings cost the game** (`la21`: death within 15 decisions, no jump in between, A held at the landing and
the next decision):

| call | F2-fatal landings by zone |
|---|---|
| 0 | first Goomba 6, pipe 3 4, gap 3-4 2, pipe 2 1, pit-1 run-up 1, late 1 |
| 1 | first Goomba 6, gap 3-4 2, pipe 2 1, gap 2-3 1, pipe 3 1, mid 1, pit-2 run-up 1 |
| 2 | first Goomba 4, gap 3-4 2, pit-1 run-up 2, late 2, pipe 2 1, gap 2-3 1, pipe 3 1, mid 1 |
| 3 | first Goomba 3, gap 2-3 2, pipe 3 2, pipe 2 1, pit-1 run-up 1 |
| 4 | **first Goomba 4, pit-1 run-up 4, pit-2 run-up 2, late 2, pipe 2 1, gap 2-3 1, pipe 3 1** (17 of 30 deaths) |

**Call-4 deaths by hand** (`la04_deaths.py 4 18` → `out_la04_c4_deaths.txt`):

| deaths | ep | what happened | could a release fix it? |
|---|---|---|---|
| first Goomba | 0, 8, 27 | Hop at x 182-202; presses while falling at x 248-266 (a_pref up to +16); A-held landing at 271-275; then "A" (no direction, step 3's 122→A vote) until the Goomba arrives | yes, at the landing: cand_G1R |
| | 7 | Random A while falling plus random L+A+B at the landing | only by a release after the landing (s29-s31); not covered |
| | 29 | Random R at k1 of a correct take-off | bad luck |
| pit 1 | 1, 5, 12, 13 | A hop at the pipe-4 landing (x 974-990), cut early, re-pressed while falling, A-held landing at x 1016-1057 (d 43-84), held to the edge | yes, at the landing or PRE. Ep 12 also brakes with L at the edge. **No handle** (the pits report found none either) |
| pit 2 | 11 | Random L+A+B hop; presses while falling; A-held landing at d 8 | only at PRE (too late at the landing) |
| | 16 | Random L+A while falling; A-held landing at d 21 | yes, at the landing or PRE; no handle |
| | 26 | Random D and L near the edge | bad luck |
| late | 4, 24 | A-held landing at x 1615 / 1643 before the Koopa at ~1690 | yes in principle; no handle |
| gap 2-3 | 2, 22, 25 | Random-driven or early press, A-held touchdown one decision before death | no (too late) |
| | 20 | Base route, falling presses, A-held touchdown at x 685 (a_pref +0.31), dies 2 decisions later | marginal |
| | 14 | Random U cut the take-off hold | bad luck |
| | 19 | Corner jump from pipe 2, A held to the pipe-3 base (x 722), Goomba from behind | maybe (a standing jump at once) |
| pipe-4 base | 21, 23 | E1/T1 wait with R+A for 18+ decisions | no landing involved |
| gap 3-4 | 15, 28 | A-released landing then a jump into the Goomba (ep 15); A-held touchdown at x 804 one decision before death (ep 28) | no / too late |
| floating blocks | 6, 9 | The late-report coin flip (ep 9 lost 2 decisions to an F2 hold at x 1157) | no |
| pair | 17 | No jump at the pair (A released, a_pref < 0) | no landing involved |
| x 1782-1794 | 3, 10, 18 | A-released landings or air | no landing involved |

## 3. Is there a landing signal? (question 2)

### 3.1 Whole units (`la05_unit_scan.py`, `out_la05_unit_scan.txt`)

Ground level, not stuck, pooled calls 0-4: LAND_AH 366, LAND_AR 472, PRE 819, POST1 540, POST2 391, K1 682, K2 678,
K3 662, RUN 1 961 rows.

* LAND vs POST1: the best AUC is 0.58 (units 258, 429), then 0.57 (129) and 0.56 (170).
* PRE vs K1: the best AUC is 0.59 (463), then 0.58 (230) and 0.57 (159).
* Share of landings above the forbidden-row maximum: **0.00 for all 67 units**.
* The R/Ra units (429, 280, 447, ...) are higher at PRE/LAND than at RUN (AUC 0.68-0.82), but equally high at K1-K3.
  They mark "in the air or just down", not "landing".

### 3.2 Cells and blocks (`la06_cell_scan.py`, `out_la06_cell_scan.txt`; `la09_paired_scan.py`, `out_la09_paired_scan.txt`)

* **Mario's position.** In LAND, PRE and K1 his picture column has q25-q75 = 38.5-40.1 (q05 12-28 at the start screen,
  q95 43). So "Mario's cells" are fixed: grid rows 5-6 (feet at rows 71-73) × cols 1-4, with cols 2-3 central.
* **Best block d' over all 67 units and 5 hand blocks:**
  * LAND−POST1 ≤ 0.40 (139, rows 5-6 × cols 2-3);
  * LAND−K1 ≤ 1.00 (122, rows 5-6 × cols 1-4);
  * PRE−K1 ≤ 1.04 (139, rows 5-6 × cols 2-3);
  * PRE−K2 ≤ 0.96.
* **Best single cell:** LAND−POST1 0.47 (181 at cell (1,0)); LAND−K1 0.81; PRE−K1 0.82.
* **Paired, within the same landing (removes the scene):**
  * a few cells keep a consistent sign (e.g. 189 at cell (5,3): LAND < POST1 in 87% of 488 landings), but the median
    paired difference is only 0.29 sd of that cell's spread over ground rows;
  * the best block transients are ≤ 0.65 sd;
  * so a fixed threshold cannot see them through the scene variation.

### 3.3 Conv features (`la08_feature_auc.py`, `out_la08_feature_auc.txt`)

Over all 3 136 features:
* LAND vs POST1: best AUC 0.676 (c54 cell (3,1)); 0 features ≥ 0.70.
* PRE vs K1: best AUC 0.742; 8 features ≥ 0.70, none ≥ 0.80.
* PRE+LAND vs K1+K2+K3+POST1+RUN: best AUC 0.727.

The information is missing already at the input of Linear 7, so no copy of any row can recover it. In the pictures
(`img/zoom_land_post1.png`, `img/zoom_g1_f2_vs_lft.png`), a landing and the decision after it differ by one older frame of
Mario's 5×6-pixel falling trail. In front of the hills Mario is grey on grey.

### 3.4 Unit 139 decomposed (`la07_u139_zones.py 139`, `out_la07_units_139.txt`; `la11_restricted.py`, `out_la11_*.txt`)

Ground level, pooled; median (q90) of the block sums:

| set | total pre139 | Mario cells r5-6 c1-4 | r5-6 c2-3 | top rows 0-4 (scene: `?` blocks, bricks, pipe tops) |
|---|---|---|---|---|
| LAND_AH | −18.95 (−2.12) | −5.40 (−1.57) | −1.55 (0.84) | −12.12 (3.54) |
| LAND_AR | −18.47 (−3.15) | −5.69 (−0.68) | −1.84 (−0.14) | −9.98 (−0.36) |
| PRE | −18.64 (−3.03) | −5.08 (−1.00) | −0.98 (0.90) | −12.17 (−0.59) |
| POST1 | −15.06 (−3.92) | −6.08 (−0.90) | −2.74 (−0.81) | −9.73 (0.02) |
| K1 | −16.52 (−1.67) | −7.44 (−3.94) | −3.01 (−0.98) | −11.35 (9.69) |
| K2 | −12.12 (2.90) | −3.83 (−0.19) | −0.82 (1.03) | −9.63 (10.82) |
| RUN | −10.60 (−2.96) | −4.55 (−0.74) | −1.61 (−0.81) | −10.13 (−5.92) |

**Mario-cell medians by zone** (LAND | POST1 | K1 | RUN):
* first Goomba −6.2 | −9.3 | −10.0 | −6.9 (the local transient of the g1 / critic reports);
* gap 2-3 −8.8 | −4.6 | −10.6 | −6.2 (reversed);
* pit-1 run-up −8.4 | −6.3 | −6.5 | −4.9 (reversed);
* paired LAND − POST1: median +0.24, q10 −2.66, q90 +4.16, positive in only 57% of landings.

**Restricted copies against the forbidden rows** (`la11`):

| copy | forbidden max / q99.9 / q99 | landings above q99 |
|---|---|---|
| 139 whole | 15.82 / 8.43 / 3.71 | 4.4% |
| 139 r5-6 c1-4 | 4.31 / 2.89 / 0.38 | 1.8% (A-held 1.4%, A-released 2.1%) |
| 139 r5-6 c2-3 | 7.73 / 6.10 / 3.53 | 0.8% |
| 139 r4-6 c1-4 | 5.28 / 3.72 / 1.39 | 1.2% |
| 122 r4-6 c1-4 | 19.22 / 11.21 / 3.82 | 7.0% |
| 159 r4-6 c1-4 | 16.49 / 12.94 / 7.58 | 2.7% |

* Every copy covers 0% of landings above the forbidden maximum, and every one is as likely to fire at an A-released
  landing as at an A-held one.
* 122 restricted to rows 4-6 is a decent ground-vs-rising marker (K1 median −13.7 against −6.5..−7.9 at LAND/POST1), but
  it is not a landing marker: LAND ≈ POST1 ≈ RUN.

### 3.5 Robustness probes (`la14_probes.py`, `out_la14_probes.txt`; 838 landings + 1 500 forbidden rows)

| copy | HUD swap: sd Δpre | ±1/3 column: sd Δpre | ±1 column: sd Δpre | ±1 column: forbidden rows above the unperturbed q99 |
|---|---|---|---|---|
| 139 whole | 0.51-0.55 | 1.2-2.1 | 3.3-4.9 | 0.9-1.3% |
| 139 r5-6 c1-4 | **0.00** | 0.75-0.94 | 1.8-2.3 | **12-14%** (landings 7-11%) |
| 139 r5-6 c2-3 | 0.00 | 0.43-0.50 | 1.0-1.3 | 0.7-0.8% |
| 122 r4-6 c1-4 | 0.00 | 1.1-1.3 | 2.8-3.3 | 1.1-1.2% |

* Copies restricted to grid rows ≥ 4 are exactly immune to HUD digits: their receptive field (picture rows ≥ 32) never
  reaches the HUD (rows 0-11).
* A 1-column camera offset moves the Mario-cell copy by sd 1.8. That is comparable to its whole landing-vs-forbidden
  range, so the (already absent) separation would be scrambled.

## 4. What would a perfect detector buy? (`la10_oracle.py`, `out_la10_oracle.txt`; `la20_air_apref.py`)

**Oracle LAND(P):** push P on R+B at exactly every ground-level landing. Entries are F2w released / LFTs delayed, all calls
(call 4 in brackets):

| zone | P = 3 | P = 5 | P = 8 | P = 11 |
|---|---|---|---|---|
| first Goomba | 2/20 (0/4) | 7/25 (1/5) | 12/26 (2/5) | 21/26 (4/5) |
| gap 2-3 | 7/5 (1/1) | 17/11 (2/2) | 39/28 (6/6) | 42/40 (7/9) |
| pit-1 run-up | 2/11 (1/2) | 9/12 (5/2) | 10/14 (5/2) | 11/14 (5/2) |
| mid | 4/19 (0/6) | 7/23 (2/7) | 9/31 (3/9) | 13/31 (3/9) |
| pipe-3 / pipe-4 base | 8/0 | 31/0 | 65/0 | 83/0 |

* At the first Goomba every push that releases an A-held landing first delays all the take-offs from a landing frame.
  This is the A-preference inversion: an F2 landing at x 271-275 is closer to the Goomba, so the network wants A more.
* At the gap-2-3 touchdown the braked-route take-offs (RB_need 5.3-8.8) survive only P < 5. The other routes' take-offs
  (1.0-4.1) do not survive even P = 3, and the gap23 report shows that a delay there costs the room to the Goomba.

**Oracle PRE(P):** a push only at the last falling decision. LFTs cost nothing, because A is already released there.
* Call 4, P = 5: pit-1 run-up 5, gap 2-3 6, pipe-3 base 9, pit-2 run-up 2, late 2, ... but first Goomba 0 (falling
  presses there have RB_need 10-23).
* The fatal call-4 landings that P = 5 would release at PRE: eps 1, 12, 13 (pit 1), 11 and 16 (pit 2), 4 and 24 (late),
  19 (pipe-3 base), 20 (gap 2-3): 9 of 17.
* Such a detector would have to separate falling from rising, and the network cannot (section 3). The A-preference does
  not separate them either:

  | set | RB_need median | share < 3 |
  |---|---|---|
  | PRE before an F2 landing | 3.03 | 49% |
  | other A-holding descents | 3.43 | 47% |
  | K1 | 4.32 | 38% |
  | K2 | 4.63 | 37% |
  | K3 | 7.46 | 34% |

## 5. Candidates (`la16_make.py`; replays `replay_cand_*.txt`, `g20_cand_*_vs_try3.txt`, `r01_cand_G1R_vs_try3.txt`)

Both files are full float32 sets with all arrays, built on `work/try3.npz`, and the protected arrays are bit-identical to
base.npz (asserted).

### 5.1 `cand_L139M.npz`: the requested landing unit (do not use)

**Edit:**
* `7.weight[3] = 7.weight[139]` with only the 8 cells rows 5-6 × cols 1-4 kept (all 64 channels) and the other 41 cells
  zeroed;
* `7.bias[3] = 7.bias[139] + 1.0`, so h3 = relu(pre139_M + 1.0);
* `9.weight[:,3] = 0`, then `9.weight[R+B,3] = 1.5`.

**Sizing:**
* T = −1.0 is the upper decile of the copy at landings (q90 −1.69 / −0.80 at A-held / A-released landings). No value can
  separate them (section 3.4).
* w = 1.5 makes the largest recorded landing activation push 5.0. That releases weak-to-moderate holds and keeps take-offs
  with a_pref above about 5.

**Replay against step 3, calls 0-4** (`replay_cand_L139M.txt`):

| | call 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| changed (non-random) | 72 | 39 | 45 | 47 | 55 |
| A-hold → release | 44 | 13 | 18 | 23 | 26 |
| Left → non-Left | 8 | 4 | 7 | 11 | 6 |
| F2w landings released | 2/180 | 0/57 | 0/63 | 0/31 | **0/67** |
| LFTs delayed / take-offs delayed / K1-K3 cuts | 0/1/3 | 0/0/0 | 0/0/1 | 1/4/0 | 0/1/2 |
| pipe-2 apex brakes kept | 16/20 | 16/20 | 16/21 | 28/37 | 16/21 |

* Where it acts:
  * the start screen (noop→R+B, x 0-41, re-rolling 10 call-4 games);
  * the pipe-2 top (R+A+B→R+B releases that cause the fatal top hops; apex L+A→R+B removes the brakes);
  * a few pipe-4 / pit-1 / mid air rows.
* Pivots lost: 12 E1 rows (call 0 ep 10), T1 + E1 at the pipe-4 base (call 3 ep 0, call 4 ep 26), P1 (call 0 ep 17,
  call 3 ep 19).
* Where the delays and cuts fall:
  * the one delayed take-off from a landing frame is call 3 ep 19 s37 (x 255, first Goomba, a_pref +1.31; the critic's
    closest T4 non-target);
  * other delayed take-offs: call 3 eps 12 (x 307, next to the Goomba), 14 and 22 (pipe-2 top), call 0 ep 10 (x 531),
    call 4 ep 26 (x 890);
  * K1-K3 cuts: a standing jump at the pipe-2 base (call 0 ep 2 s271-273: the escape is lost), call 4 ep 24 s287 (x 1030,
    a pit-1 run-up jump), call 4 ep 24 s328 and call 2 ep 21 s180 (L+A in the air);
  * none at the gap-2-3 touchdown. The 4-9 lost pipe-2 apex brakes per call would bring back the call-3 gap deaths.
* First changed decision in call 4: 22 of 30 games, at x 0-41 (start) or x 605-630 (pipe-2 top), plus ep 3 x 882 and
  ep 10 x 1254.
* **Do not use.** This is the requested design taken to its best threshold, and it releases no fatal F2 landing.

### 5.2 `cand_G1R.npz`: first-Goomba F2 release from the Goomba-ahead unit (moderate)

This is not a landing detector. It uses a signal that does separate the fatal first-Goomba A-held landings from the
take-offs there: **the Goomba's distance**.

**Why unit 122.** In calls 0-4, pre122 ("Goomba 6-22 columns ahead while Mario is on the ground") is:

| state at the first Goomba | pre122 |
|---|---|
| fatal A-held landings at x 271-275 | 20.58-24.25 |
| the decisions after them | 23.7-33.6 |
| take-offs from a landing frame at x 244-254 | −5.7..+7.8 |
| every recorded take-off (can_jump and try3 presses A), all calls | ≤ 18.36 |
| K1-K3 holds | up to 24.2, but RB_need there is 31-38 |

Outside the first Goomba, pre122 > 15 occurs in 5 rows (the gap 3-4 and the pair), never above 16.3.

**Why a capped ramp.**
* 122 keeps rising as the Goomba approaches, so a plain copy would push harder one decision later and block the jump it
  wants.
* Step 3's P1 vote (+0.6·h122 on A) makes try3's A-preference rise by about 3-5 per decision after the landing:
  * RB_need ep 0: 10.36 → 13.34 → 17.78;
  * ep 8: 8.42 → 13.69 → 19.51;
  * ep 27: 6.31 → 15.68 → 20.21.
* A push that saturates at P with 10.36 < P < 13.34 therefore releases once at the landing and then loses to the
  network's own press. P = 11.5 has margins of 1.1 (release) and 1.8 (press).

**Edit:**
* units 5 and 6: `7.weight[u] = 7.weight[122]`; `7.bias[5] = 7.bias[122] − 18.5`; `7.bias[6] = 7.bias[122] − 20.5`;
* `9.weight[:,5] = 9.weight[:,6] = 0`, then `9.weight[R+B,5] = +5.75` and `9.weight[R+B,6] = −5.75`;
* so the R+B push is 0 below 18.5, ramps to 11.5 at 20.5 and stays at 11.5 above.
* T1 = 18.5 is above every recorded take-off (18.36). T2 = 20.5 is below the lowest fatal landing (20.58).
* Edit size against try3:
  * 7.weight 6 272 entries (L2 12.0);
  * 7.bias 2 entries (L2 27.7);
  * 9.weight 24 entries (L2 8.1).
* As with every copy, (s·row, s·bias, w/s) is the same function, if a smaller 7.bias / 9.weight footprint is preferred.

**Replay against step 3** (`replay_cand_G1R.txt`, `g20_cand_G1R_vs_try3.txt`, `r01_cand_G1R_vs_try3.txt`):

| | call 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| changed (non-random) | 8 | 8 | 5 | 7 | 4 |
| all at x 271-306, on the ground, A held, A or R+A+B → R+B | yes | yes | yes | yes | yes |
| release → A / Left flips / take-offs delayed / K1-K3 cuts / LFTs delayed | 0 | 0 | 0 | 0 | 0 |
| pipe-2 apex brakes kept | 20/20 | 20/20 | 21/21 | 37/37 | 21/21 |
| step-1/2/3 pivots changed | only P1 rows (the intended F2 holds where P1 made A greedy) | same | same | same | same |
| pair arrivals (x 1440-1530) | unchanged | unchanged | unchanged | unchanged | unchanged |

**First changed decision in call 4:**
* ep 0: s44 x 271, A → R+B (the A-held landing; Goomba ~54 px ahead);
* ep 8: s41 x 275, A → R+B (~50 px);
* ep 27: s41 x 274, A → R+B (~45 px);
* ep 7: s35 x 300 (its last decision, no effect).
* The other 26 games are identical to call 4.
* On the recorded next observation try3 keeps A (RB_need 13.34 / 13.69 / 15.68 > 11.5), so in these three games A is
  released at the landing and **a jump starts one decision later at x ≈ 279-283**, with the Goomba about 35-45 px ahead.
* The pairs report's geometry (any hold clears a Goomba from 31-48 px) and the call-2 rescues by T4 (jumps at x 270-271
  passed the first Goomba) make a pass likely. But the jump is about 10 px later than those, and it may meet the brick row
  (x 320-400) at about k4. **It is untested.**
* The three games die at x ≈ 300 today, so the recorded downside is nil.
* Calls 0-3:
  * the same three games plus calls 0-1 eps 11 / 16 (later rows of the pre-T4 holds);
  * call 3 eps 8, 12, 28 (A-held holds at x 272-301).

**Probes** (`la18_g1r_probes.py`, `out_la18_g1r_probes.txt`; 137 unique first-Goomba rows; HUD swaps, `?`-flash
transplants from games with identical cameras, ±1/3-column shifts):

| rows | released under the probes |
|---|---|
| take-offs | 0/25 rows, 0/145 variants |
| K1-K3 holds | 0/69 rows, 0/419 variants |
| A-held targets | 47/221 variants |
| ep 8's landing | 5/5 |
| ep 27's landing | 4/5 (a −1/3-column shift drops the push to 0-9.5) |
| ep 0's landing | 4/6; **the one flash transplant gives push 0**, so like T4 it depends on the `?`-block flash phase |
| the "next decision" rows (where the jump must start) | 0 releases in all variants |

**Expected effect.**
* It covers the "hop at x 182-202, A-held landing at x 271-275" pattern: 3 of 30 call-4 games (0, 8, 27; eps 8 and 27 in
  every call).
* It does not cover the early A-held landings at x 259-265 (call-3 eps 8, 12, 28; ep 7), where pre122 is only 10-16.
  Recorded take-offs reach 11.9-18.4 there, so no threshold reaches them.
* If the late jumps pass the Goomba: about +700 x each, i.e. up to +70 on the 30-game mean for call-4-like play.
  Discounted for the flash phase and the jump risk: perhaps +20..+40.
* Risk: in unseen games a take-off with A released and pre122 > 18.5 (Goomba very close) would be delayed by a decision.
  None is recorded.
* It depends on step 3's P1 vote (122→A +0.6). If P1 is changed, P must be re-derived.

## 6. Luck versus flaw

* **The flaw that cannot be fixed with these units:** the network presses A while falling (position-triggered) and cannot
  see A. Neither a landing nor a falling feature exists in the trained units, their cells, or the conv features.
  * This covers the pit-1 run-up (4 fatal in call 4), the pit-2 run-up (2), late (2), the pipe-3 base (1) and the gap
    2-3 (1). Together that is 10 of the 17 fatal A-held landings of call 4, out of reach of any edit built from trained
    units.
* **Fixable narrowly:** the first-Goomba "x-182 hop" F2 (3 per 30 games), via the Goomba distance and step 3's rising A
  vote (cand_G1R).
* **Bad luck:** eps 2, 14, 22, 26, 29 and partly 7, 11, 16 of call 4: random actions cut a hold, start a hop or hold A
  at a landing.
* **Not landing-related:** the pipe-4 base waits (21, 23), the pair (17), the floating blocks (6, 9) and the late x
  1782-1794 deaths (3, 10, 18).

## 7. Notes for the lead

* Do not spend a call on a generic landing / falling release: no unit or cell block carries the signal, and the
  A-preference sizing is inverted at the first Goomba.
* `cand_G1R` uses dead units 5 and 6 and leaves unit 3 free. It is independent of other areas' edits as long as unit
  122's row, P1 (`9.weight[5,122]`) and the R+B row stay as in try3.
* Re-check any combined file with `la_replay.py FILE` (calls 0-4) and `gap23/g20_replay.py FILE work/try3.npz`.
* If it is scored, watch call-4 eps 0, 8, 27:
  * they should release at x 271-275 and jump at x ≈ 280;
  * every other game should be identical to call 4 up to its own random schedule (0 other recorded changes).
* If they still die at ≈ 300-320, the late jump is the reason (brick row or Goomba), and the first-Goomba F2 is exhausted.

## 8. Scripts and files

All scripts are in `work/analysis/landing/`. Run them as
`cd <packet> && <python> work/analysis/landing/NAME.py ARGS`.

**Library, caches, labels**

| script | purpose | output |
|---|---|---|
| `lalib.py` | loaders, zones, cells, shifts | |
| `la01_cache.py` | features and try3 / recorded-network caches for calls 0-4; exactness and dead-unit check | `feat_00N.npy` (338 MB together; may be deleted, about 1 minute to rebuild), `cache_00N.npz` |
| `la02_landings.py` | every touchdown with classes, try3 decisions, RB_need, outcome | `events.npz`, `out_la02_landings.txt` |
| `la03_sets.py` | situation sets for all valid rows | `sets.npz` |
| `la04_deaths.py CALL N [EP..]` | last N decisions of each death | `out_la04_c4_deaths.txt` |
| `la21_f2_fatal.py` | F2-fatal landings per call and zone | `out_la21_f2_fatal.txt` |

**Signal search**

| script | purpose | output |
|---|---|---|
| `la05_unit_scan.py` | whole units: means, AUCs, coverage | `out_la05_unit_scan.txt`, `live_units.npy` |
| `la06_cell_scan.py` | cell and block d' of all live units | `out_la06_cell_scan.txt`, `cellmeans.npz`, `cell_dprime.npz` |
| `la07_u139_zones.py U..` | block decomposition per set and zone, paired differences | `out_la07_units_139.txt` |
| `la08_feature_auc.py` | conv-feature AUCs | `out_la08_feature_auc.txt` |
| `la09_paired_scan.py` | within-landing transients | `out_la09_paired_scan.txt` |
| `la11_restricted.py U:R0-R1:C0-C1..` | restricted copies on all states | `out_la11_*.txt` |
| `la14_probes.py` | HUD / camera probes of restricted copies | `out_la14_probes.txt` |
| `la12_zone_targets.py XLO XHI` | zone-specific F2 handles (pit 1: best unit 370 covers 19%; first Goomba: 122 covers 44% above the protected max) | stdout |
| `la13_rows.py`, `la15_u122_high.py`, `la17_u122_check.py` | unit values at chosen rows; where 122 is high; non-F2 rows above the ramp threshold | stdout |
| `la10_oracle.py`, `la20_air_apref.py` | perfect-detector trade-offs; falling presses vs ascent holds | `out_la10_oracle.txt`, stdout |

**Candidates and replay**

| script | purpose | output |
|---|---|---|
| `la16_make.py` | builds the candidates | `cand_L139M.npz`, `cand_G1R.npz` |
| `la22_verify.py` | explicit value check: new rows / biases / columns as described, everything else = try3, protected = base | stdout (all True) |
| `la_replay.py CAND [REF] [--list N] [--out F]` | replay on calls 0-4 against step 3 | `replay_cand_L139M.txt`, `replay_cand_G1R.txt` |
| `la18_g1r_probes.py` | cand_G1R under HUD / flash / shift probes | `out_la18_g1r_probes.txt` |
| other areas' tools | `gap23/g20_replay.py`, `pairs/r01_replay.py` | `g20_cand_*_vs_try3.txt`, `r01_cand_G1R_vs_try3.txt` |

**Pictures checked** (`la19_pictures.py`, `la19b_zoom.py`; `img/`):

| file | what it shows |
|---|---|
| `g1_f2_vs_lft.png`, `zoom_g1_f2_vs_lft.png` | call-4 ep 8 s41/s42 (A-held landing at x 275, Goomba ~15-18 columns ahead, Mario in front of the small hill) against ep 10 s54/s55 (take-off from the landing frame at x 254, Goomba ~25+ columns ahead). The landing itself looks the same; the Goomba distance differs. The `?` blocks change shade between frames (flash phase) |
| `land_vs_post1.png`, `zoom_land_post1.png` | landing vs next decision for ep 1 s113/114 (pit-1 run-up, on the hill), ep 13 s74/75 (gap-2-3 touchdown take-off next to the bush and Goomba) and ep 24 s342/343 (x 1643): they differ only in one older frame of the falling trail |
