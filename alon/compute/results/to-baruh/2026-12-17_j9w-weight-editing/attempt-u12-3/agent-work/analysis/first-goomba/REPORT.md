# First Goomba (x 305-313): why 7 of 30 baseline games die, and the smallest fix

Analyst: first-goomba. Data: `log/calls/000` (baseline trace) + `base.npz`, offline only (no game play, no
scoring calls, no fitting/search). All scripts, text outputs and PNGs are in this folder. "pos" = row index inside
the episode, `*` = random action, `d` = Goomba distance in picture px (Goomba foot column minus Mario's estimated
left column; 1 px ~ 3 screen px; Mario is ~5 px wide).

## TL;DR

1. **The net takes off at a fixed spatial cue.** All 23 survivors press A from standing, with A released on the
   previous decision, at **x 241-254**. The Goomba is then 24.6-34.6 px ahead. They hold A for 3-7 decisions
   (mostly 6), rise above the brick row (picture rows 50-56) and land on top of it while the Goomba walks underneath.
2. **All 7 deaths: Mario is airborne when that cue fires.** The A press is wasted in the air, and A then stays
   held through the landing (4-7 consecutive A decisions). By the jump rule no jump can start, so Mario walks into
   the Goomba. Why he is airborne:
   - eps 8, 11, 16, 27: the net's own earlier hop has not yet landed. Survivors' earlier arcs reach the ground band
     at x ≤ 250; the deaths' arcs only at x 258-266.
   - ep 0: a random `LA*` hop at x202.
   - ep 7: random `A*` and `LAB*` at x234/246.
   - ep 29: a random `R*` cut the real take-off to a 1-decision hop.
   - start_steps does not matter: deaths had 3-24, survivors 4-28.
3. **The net cannot tell these states apart (hidden-layer evidence).**
   - The touchdown frame of a death has a hidden vector with **cosine 0.995** to a survivor's first rising frame
     after take-off. That is where holding A is correct, so the net holds RA with Q 109.
   - A death's first standing frame (A still held) has **cosine 0.95-0.99** to a survivor's take-off frame (A
     released). The only real difference is the button state, which the net cannot see.
   - On that first ground frame Q collapses from 82-110 to 41-60, but RAB still beats RB by only 1.3-4.1.
4. **Smallest robust decision change: release A for one decision at the last airborne decision before
   touchdown.** A has no physical effect while descending, so this costs nothing. The net's own recorded A on the
   next, standing decision would then start a real jump. This would save eps 0, 8, 11, 16 and 27. Ep 7 needs the
   release on its first net decision after the random actions. Ep 29 cannot be saved by one decision: it lands
   with the Goomba about 10 px away.
5. **Implementable proxy: a one-weight edit E2, `W9[R+A+B, 122] -= 0.18`.** Unit 122 is a "Goomba close ahead"
   unit whose W9 column is a flat ≈-0.6 for every action. With the edit, the death's first ground row releases
   (RAB→RB) and the next row presses (RA, or RAB once its margin outgrows the penalty).
   - Offline: argmax changes on 16/13053 rows (LOW 0%, MID 1.1%, HIGH 0.51%).
   - Counterfactually exact take-offs in eps 7, 8, 11 and 27 at x270-282, d 13.6-24.6; ep 16 probably; ep 0 jumps
     leftwards. All 23 survivors are unchanged through x345.
   - Side effects: 7 rows in the zone of the Goombas between pipes 3 and 4 (x763-804).

## 1. Sequences (step 1)

- `s1_seq.txt`: compact `pos:x:action:Qmax` from x≈150 to x>340 or death, all 30 episodes.
- `s2_table.txt`: the same rows plus the A-held run, Mario's height and the Goomba column.

Detectors (`detect.py`), validated by eye on montages:
- Goomba: dark foot (<72) at rows 71-72, bright eye (≥160), brown body, sky above. 25/25 random detections
  across the level were real Goombas (`s4_validate.png`).
- Mario: a blob in the clean sky band, rows 34-62. Feet ≈ blob top + 5; ground line = row 72. "low" means within
  about 1.5 tiles of the ground or standing.
- Critical frames were checked with pixel dumps (`pix.py`) because the blob can be cut off near the `?` block.

Survivor pattern, identical in all 23 (`s2_takeoff.txt`):
- `RB … RB` on the ground, or the descent of an earlier hop ending at feet≈66 with RB.
- `RAB` at x241-254 (one of them random: ep 17 `RAB*`), then `RA` for about 5 decisions.
- Then `no`/`RB` while landing on the bricks around x350.

Montages looked at:
- Survivors: `v_e2.png`, `c_e2_surv.png`, `v_e9.png`, `v_e22.png`, and eps 10 and 19 in `fig_contrast.png`.
- Deaths: `v_e0`, `v_e7`, `v_e8` (+`c_e8_death`), `v_e11`, `v_e16`, `v_e27`, `v_e29.png`.

| survivors (23) | deaths (7) |
|---|---|
| earlier arc back in the ground band at x ≤ 250 (latest: ep 2 at 250, ep 20 at 245, ep 1 at 244); 4 never hopped | earlier arc ends at x 258, 259, 260, 266, 266 (eps 11, 16, 0, 8, 27); ep 7: random A* while landing; ep 29: random R* after the take-off |
| A-edge at x241-254 **while standing** → high arc in every case (rows 61 → 55 → … 43) | A-edge at x242-248 **while airborne** (feet rows 55-66) → no arc |

## 2. Death mechanisms (step 2)

"Ground from" is the first decision that starts with Mario standing, hand-labelled from montages and pixel dumps.
Under the jump rule, a jump at decision k needs a no-A decision at k-1 and Mario standing at the start of k.

| ep | start | random | wasted press (Mario airborne) | A held | ground from (x, d) | net actions on the ground | death |
|---|---|---|---|---|---|---|---|
| 0 | 23 | LA* p15 x202 (hop) | p19 x248 RAB, feet≈55 | p19-p25 | p21 (x271, d22.6) | RAB, LA, LA, RAB, RAB, then RB at p26 (d4.6) | 305 |
| 7 | 3 | A* p24 x234 (feet≈67, landing), LAB* p25 | p24 (random) | p24-p30 | p25 (x246); net from p26 (x256, d26.6) | RAB ×5 | 312 |
| 8 | 20 | – | p18 x242 RA, feet≈56 (hop from x182) | p18-p23 | p21 (x275, d18.6) | RAB, RA, RAB, then RB at p24 (d9.6) | 309 |
| 11 | 10 | – | p24 x246 RAB, feet≈66 (hop from x132, A held 5) | p24-p28 | p25 (x258, d28.6) | RAB, RA, RAB, LA, then no at p29 (d9.6) | 310 |
| 16 | 22 | RA* p17 inside the early hop; A* p28 | p23 x247 RAB, feet≈66 | p23-p28 | p24 (x259, d25.6) | RAB, RAB, RAB, LA | 310 |
| 27 | 24 | – | p14 x242 RA, feet≈56 (hop from x183) | p14-p19 | p17 (x274, d16.6) | RAB, RA, RAB, then RB at p20 (d8.6) | 308 |
| 29 | 19 | R* p17 x255 | real take-off p16 x243 (standing) cut to 1 decision; re-press p18 x267 in the air | p18-p21 | ≈p22 (x≈313) | lands at the Goomba (d11.6 at p21) | 313 |

Notes:
- Ep 8 pos 20 and ep 27 pos 16 are **the same frame** except for the Goomba (46 pixels in rows 67-73 differ;
  it is ~2 px further left). It is the same trajectory.
- Ep 11 p24, ep 16 p23 and survivor ep 2 p43 contain the **same Mario sprite at the same height** (feet≈66).
  Only the scenery is shifted by 8-9 px. Ep 2 chose RB there (then took off standing); eps 11/16 chose RAB.
- Q collapses on the first standing frame: ep 8 109→41, ep 27 110→42, ep 0 84→47, ep 16 96→52, ep 11 82→60.

**Would a jump at decision k have saved him?** Evidence for which Goomba distances are still in time:
- Of the 23 recorded ground take-offs with the Goomba at d 24.6-34.6, 22 survived. The exception is ep 29,
  whose jump a random `R*` cut to one decision.
- The only other close take-offs in the trace, at d 12.6 (ep 20 x689, `c_e20_close.png`: clears the Goomba and
  pipe 3) and d 16.6 (ep 2 x1499), both survived.
- Physics estimate: horizontal overlap begins 1-2 decisions after take-off when d ≥ 13, and Mario is about 20-30
  screen px up by then.

So a jump with d ≥ ~13 very likely saves him, d ≈ 10 is marginal, and d < 9 is too late. Per death, the
release→press pairs that would work: ep 0 p20→21…p22→23; ep 7 p26→27…p28→29; ep 8 p20→21…p22→23;
ep 11 p24→25…p26→27; ep 16 p23→24…p25→26; ep 27 p16→17…p17→18. Ep 29 has none: it is first standing at d<10.

## 3. The network at the critical decisions (step 3)

Full outputs:
- `s3_critical.txt`: Q relative to max for all critical rows and all 23 survivor twins (T-1, T).
- `s3_units.txt`: top per-unit contributions, h_u·(W9[a]-W9[b]).
- `s3_pairs.txt`: death minus survivor-twin attributions.

| row (type) | chosen | Q[chosen] - Q[life-saving] | biggest unit terms (vs RB unless noted) |
|---|---|---|---|
| ep11 p24 (in-air press, feet 66) | RAB | +2.74 vs RB | 447 -10.7, 148 +9.9, 15 +8.6, 339 -7.5, 102 -6.7, 79 +4.2 |
| ep16 p23 (in-air press, feet 66) | RAB | +9.28 vs RB | 148 +11.3, 447 -8.4, 15 +7.7, 339 -6.7, 102 -6.6, 137 +4.1 |
| ep8 p20 / ep27 p16 (touchdown, feet 69) | RA | +17.3 vs R, +22.8 vs RB | 429 +11.0, 227 +7.9, 132 +5.8, 446 -5.7, 267 -5.5, 448 +4.3, 70 +4.1 |
| ep0 p20 (touchdown, feet 65) | RA | +7.95 vs R, +10.3 vs RB | 429 +12.4, 446 -5.5, 267 -5.0, 339 -5.0, 227 +4.9 |
| first standing row c: ep0 p21, ep7 p27, ep8 p21, ep11 p25, ep16 p24, ep27 p17 | RAB | +2.84, +1.30, +3.83, +1.49, +1.63 (+0.80 vs no), +3.09 | 447 ≈-8, 148 ≈+7, 15 +4…+10, 102 ≈-5, 432 ≈-3.5 |

Survivor twins (`s3_units.txt`, means over 23):

| twin | chosen | margin |
|---|---|---|
| T-1 | RB | RAB-RB = -5.95 |
| T (take-off) | RAB | RAB-RB = +4.87, min **0.19 (ep 19)**; also 2.21 (ep 22), 2.54 (ep 1) |
| T+1 | RA | RA-RB = +13.5 |
| T+2 | RA | RA-RB = +26.4 |

The thin T margins mean any extra RB preference around x241-254 can delay real take-offs.

What decides each case (`s3_pairs.txt`):
- **Type I (wasted press at feet 66).** Ep11 p24 vs ep2 p43 (same sprite): the RAB-RB gap swings by +9.19.
  - Unit 15 contributes **+6.0** (h 24.6 vs 7.4; W9 RAB-RB +0.35).
  - "Free running" units fade: 230 +2.6, 20 +2.2, 37 +1.6. Unit 137 adds +2.0.
  - So the take-off trigger is mainly unit 15 rising as the scene and Goomba come closer. It ignores whether
    Mario is standing.
- **Type II (touchdown).** Ep8 p20 has hidden cosine **0.995** to survivor ep2 p45 (T+1, rising). RA-R is 17.3
  there vs 13.0 / 21.0 / 6.7 at three T+1 rows. No single unit term in the difference exceeds 2.6, and the
  leading terms change sign from one twin to the next.
  - To flip it with W9 you would need ≥ ~2 per unit, which would also cut the survivors' rises.
  - **Not fixable by W9 at that row.**
- **First standing row.** Cosine 0.95-0.99 to a survivor take-off row (e.g. ep11 p25 vs ep10 p26: 0.991). The
  differences that do exist come from the Goomba being closer: unit 432 (11.9 vs 1.2 in ep 8), unit 122, and the
  fading units 339, 20 and 230.

## 4. "Goomba approaching on the ground ahead" units (step 4)

Sources: `s4_units.txt`, `s4_detail.txt`, `s4_phase.txt`, `fig_contrast.png` (labels show d, h122, h139 per frame).

In x150-420 with Mario low, mean activation by Goomba distance:

| unit | none | >40 | 30-40 | 20-30 | 10-20 | 0-10 | corr low / air | W9 (centered) | elsewhere in the level |
|---|---|---|---|---|---|---|---|---|---|
| **122** | 0.0 | 0.0 | 0.2 | 4.3 | 23.6 | 21.0 | +0.71 / -0.08 | flat: raw ≈-0.6 for all 12 actions, centered spread ≤ 0.11 (a pure "danger" value term) | active only 0-6% outside x150-345 |
| 432 | 0.2 | 0.0 | 0.2 | 1.6 | 12.9 | 15.7 | +0.75 / -0.02 | RAB -0.38 | stuck-regime unit: 96% active at x600-760, not Goomba-specific |
| 129 | 2.2 | 0 | 0.04 | 0.2 | 3.9 | 10.7 | +0.70 / +0.82 | RAB -0.13 | generalizes (near other Goombas 7.0 vs 2.0) but fires only when the Goomba is adjacent: too late |
| 15 | 6.0 | 8.1 | 7.0 | 18.2 | 15.4 | 19.0 | +0.54 / +0.52 | **RAB +0.48** | main "jump now" trigger; 97% active in x150-345 |
| 139 | 0 | 0 | 1.1 | 2.0 | 2.4 | 8.7 | +0.45 / -0.19 | RA -0.18, RAB -0.12 | sparse (1.2% of rows): x150-345 and x1000-1300 only. "Coming down in front of a hazard" (Goomba or pit, `u139_top.png`); peaks at 13-14 on the type-I rows and the next standing row |

- Unit 228 rises with closeness in the air too (+0.74/+0.68) but does not generalize to other Goombas.
- Units that fade as the Goomba nears: 446 (68 → 55), 230 (19 → 0.2), 20, 37, 92, 181, 267.
- No existing unit separates "descending near the ground" from "rising near the ground" (`s4_phase.txt`,
  `s5_scan.txt`).

## 5. Proposed hand edits and offline effects (step 5)

Tools:
- `s5_eval.py`: Q from cached features for all 13053 reconstructible rows. Regimes use baseline Qmax: LOW ≤ 5,
  MID 5-50, HIGH > 50.
- `s5_thresholds.py`: analytic flip thresholds. A penalty d·h_u flips a row when d > margin / h_u.

The counterfactual walk is exact until the first real take-off, for two reasons:
- The random actions recur at the same decisions; the env RNG does not depend on the policy.
- While Mario is descending, or standing with A already held, an A action and its no-A twin are physically
  identical.

### E2 (recommended): `9.weight[4, 122]`: -0.5955 → -0.7755 (R+A+B only, -0.18; one weight)

Why: unit 122 is ~0 at survivor take-offs (max 7.8) and 14.5-24 on the deaths' first standing row. Only RAB is
penalized, so a later RA, or a RAB whose margin has grown, still presses.

Thresholds:
- Release rows: ep0 p21 0.12, ep7 p27 0.08, ep8 p21 0.16, ep11 p25 0.10, ep16 p24 0.05, ep27 p17 0.15.
- Press rows that must survive: ep7 p28 0.21, ep16 p26 0.30.
- Survivor take-offs: min **0.41** (ep 2), 0.47 (ep 10), all others ≥ 1.04. 0.18 sits mid-window.

Argmax changes: 16/13053 = 0.12%.
- LOW 0/10526.
- MID 6/553 = 1.1%: the four release rows of eps 0, 7, 8, 27, plus two rows after their counterfactual take-off.
- HIGH 10/1974 = 0.51%.

Changed rows with Qmax>50 (old margin in brackets):

| where | rows |
|---|---|
| first Goomba | e11p25 RAB→RB (1.49), e16p24 RAB→no (0.80), e16p25 RAB→RA (2.47) |
| pipes 3-4 zone | e10p283 x797 RAB→RB (0.08), e17p212 x763 RAB→dn (0.50), e17p217 x770 RAB→RB (0.03), e17p219 x776 RAB→RB (0.67), e18p108 x766 RAB→LA (2.37), e20p91 x799 RAB→L (0.16), e24p203 x804 RAB→RB (0.53) |

Counterfactual walks (`s5_eval_e122.txt`):

| death | outcome |
|---|---|
| ep 7 | jump p28 x276 d21.6 |
| ep 8 | jump p22 x282 d14.6 (RA) |
| ep 11 | jump p26 x270 d24.6 |
| ep 27 | jump p18 x282 d13.6 |
| ep 16 | releases with `no` at p24 (walk diverges), then RA at p25 (x≈271, d≈24) |
| ep 0 | release p21, then the recorded LA at p22: a **leftward** jump at d15.6, outcome unclear |
| ep 29 | unchanged |

All 23 survivors are unchanged through x345.

Risks:
- Effect in the pipes 3-4 zone is unknown. Ep 17 is the only one of those episodes that got past it (max x1410).
  The other four died there anyway.
- On unseen games, a survivor take-off with margin/h122 < 0.18 would be delayed one decision. None of the 23 is
  near that; the closest is 0.41.
- A death whose RAB margin never outgrows the penalty would keep releasing and still die (no worse than baseline).

### E1 (alternative): `9.weight[{2,4,5,7,9}, 139] -= 0.35` (all A-actions, via the sparse landing unit 139)

Argmax changes: 24/13053 = 0.18%: LOW 7 (0.07%), MID 5 (0.9%), HIGH 12 (0.61%).

Changed HIGH rows:
- e2 p318-320 x1009-1020 RAB→RB (0.37, 1.19, 0.91)
- e8p19 RA→up (2.05)
- e11 p24-25 (2.74, 1.49)
- e12p247 x1226 (0.67)
- e16p24 RAB→no (0.80)
- e17p316 x1021 (0.30)
- **e19p23 x241 RAB→RB (0.19): delays a survivor's take-off**
- e26 p198-199 x1007-1014 (0.33, 1.21)

Walks:
- Saves ep 11 (jump p26 x270) and ep 7 (p28 x276); ep 16 probably.
- Does not help eps 0, 8 or 27. Their 139 values on the first standing row are only 3.6-6.3, and d* = 0.61-0.79
  would also flip ep 10's take-off (d* 0.43).

Pit region:
- Ep 26 died at the pit (x1122) through **the same trap**: in-air `RAB^` at p198 x1007, then RAB held until
  x1110. E1 releases there, which is a possible gain.
- It also alters the pit approach of eps 2 and 17, who crossed the pit, which is a risk.

### Combination E1+E2

39 changes (0.30%). It flips **both** ep 10's and ep 19's take-offs. Not recommended.

### Not feasible by small W9 edits

Releasing A on the touchdown frame itself (eps 0, 8, 27) would need an input-side "descending vs rising"
detector, i.e. a W7 change recruiting a dead unit. The existing hidden code does not separate the two
(cosine 0.995). I did not design or evaluate such an edit.

## Caveats

- Offline only. Every "save" means that a real take-off starts with the Goomba d ≥ 13.6 px ahead. Whether Mario
  then lands on the bricks, stomps the Goomba or hits the brick row's side cannot be checked without playing.
  Recorded evidence: 22 of 23 take-offs at d ≥ 24.6 survived (the exception, ep 29, was cut by a random R*), and
  2 of 2 at d 12.6-16.6 survived.
- "Ground from" labels and feet rows are hand and visual estimates (±1 decision near the `?` block).
- E2's 0.18 was hand-picked inside a window computed from these 30 games (0.158-0.21 for all five deaths).
  Reading the threshold table, not new evaluations:
  - at 0.11 only eps 7, 11 and 16 release-then-press;
  - at 0.4, eps 8, 11, 16 and 27 do, but ep 7 loses its press, and survivor ep 2 (0.41) is at its limit.

  The exact count is fragile; the mechanism (release when the Goomba is close and Mario is standing, keep RA)
  is general.
- Hidden values in `s5_eval` are recomputed from the float16 feature cache. Q matches the trace to < 0.05,
  argmax 100%.

## Files

| category | files |
|---|---|
| scripts | `fg.py`, `detect.py`, `mont.py`, `s1_*.py`, `s2_*.py`, `s3_*.py`, `s4_*.py`, `s5_*.py`, `s6_*.py` |
| tables | `s1_seq.txt`, `s2_table.txt`, `s2_takeoff.txt`, `s3_critical.txt`, `s3_units.txt`, `s3_pairs.txt`, `s4_units.txt`, `s4_detail.txt`, `s4_phase.txt`, `s5_margins.txt`, `s5_scan.txt`, `s5_early.txt`, `s5_thresholds.txt`, `s5_eval_e139.txt`, `s5_eval_e122.txt`, `s5_eval_both.txt`, `s5_u139.txt`, `s5_close_jumps.txt`, `s6_facts.txt` |
| images (all viewed) | `fig_contrast.png`, `v_e{0,2,7,8,9,11,16,22,27,29}.png`, `c_e8_death.png`, `c_e2_surv.png`, `m_e8_death.png`, `s4_validate.png`, `u139_top.png`, `m_e26_x1000.png`, `m_e12_x1220.png`, `c_e20_close.png` |
