# SYNTHESIS2: round 2 (after step 1 / call 001): detector verdict, failure clusters, step-2 edits

Analyst: synthesis, round 2. Inputs: `work/BRIEF.md` (UPDATE section), `work/analysis/SYNTHESIS.md` (round 1), the five
round-2 reports (descent-detector = DD, landing-detector = LD, pipe3-zone-v2 = P3, pit1 = PIT, late-zones = LZ), plus
my own re-checks on calls 000/001. Scripts, text outputs, PNGs and two candidate networks are in
`work/analysis/synthesis2/`. Everything is offline: no `baseline/score/step/tokens`, no game play, no fitting, no weight
search. Every edit below was hand-specified by an analyst; I re-evaluated the edits singly and in combination.
`forward()` was used only to verify the candidate files.

**Conventions**
- **Reference policy.** The try1 argmax on recorded states, computed from exact float32 hidden values. Linear 7 is
  unchanged since base. `work/try1.npz` equals `log/calls/001/weights.npz`, and recomputing Q reproduces the call-001
  record to 4e-5 with 100% argmax agreement (`s1_checks.txt`).
- **Regimes.** LOW / MID / HIGH = try1 Qmax <= 5 / 5-50 / > 50.
- **A consequences.** The A state is the recorded previous action.
- **First change.** The first non-random decision of a call-001 game whose argmax changes. Random rows are skipped,
  because the forced random action is played whatever the argmax. Up to the first change a game replays call 001
  exactly (determinism verified by P3).
- **Phases.** Call 000 uses the jump-phase labels. Call 001 uses LD's port, which agrees with P3's labels on 99.0% of
  rows and with LZ's on 99.9%.

## 0. Bottom line

1. **No usable hand-built descent or landing detector exists.** I recomputed both proposed units from their saved
   arrays and reproduced the published numbers exactly. The decisive rows are the ones where a release column acts
   (try1 picks an A-action while A is held). There, on call 001:
   - U116 fires on 18 landing rows but on 56 rows of ascent decisions 1-4 (each of those becomes a jump cut);
   - U3 fires on 14 landing rows, 39 ascent rows and 242 settled ground rows. 237 of those 242 are pipe-face stalls,
     where its column produces 224 R+A+B -> L retreats.
   - Both units are blind at the five pipe-3 base landings: z116 is -1.66 / +0.02 / -4.38 / -4.30 / -4.36.
2. **My own candidate lever also fails: a one-step L release at a tall-pipe base.** In call 001, 7 base stalls (in 6
   games) were broken by a random L or L+B, and the policy pressed on the very next decision each time (6 R+A+B, 1
   L+A+B; `s14_detail.txt`). But the row after an L step looks like a settled base row to every pipe unit (u349 23.0 vs
   22.1, u463 22.5 vs 20.8). An L bonus that fires at the base would therefore fire again after the step.
3. **Where call 001 loses (score 979.7).**
   - 11 games die between pipes 2 and 3, 5 at pit 1, 4 in the pipe-4 zone, 4 at the bricks, 3 at pit 2, 2 at the
     Goomba pair and 1 at the first Goomba.
   - In most of them the cause is the A-held trap. Either a jump is cut at decision 2 and A is pressed again in the air,
     or A is held into the landing. Then no new jump can start.
   - No available W9 lever addresses the trap in general (section 2).
4. **Each candidate changes the first policy decision in 17-30 of the 30 games, usually in the pipe-1/pipe-2 approach
   rather than at its target.**
   - A pure re-roll null model gives a 30-game score SD of about **±40-55** for every candidate.
   - So the step-2 score will mostly be noise. Judge the step by the trace checks in section 4.
5. **Ranking** (every edit is on top of try1):
   1. **P1pit**: `9.weight[4,382]` +1.00, `9.weight[7,432]` -0.15.
   2. **E137**: `9.weight[4,137]` +0.10.
   3. **E349**: `9.weight[4,349]` +0.25 (about neutral).
   4. **E322**: `9.weight[4,322]` +0.17 (net about 0; not as a step).
   - **Reject P2pit** (`9.weight[3,432]` +0.20). It removes the first-Goomba take-offs of eps 7 and 16, two of step 1's
     six rescues, which no round-2 report flagged. It also conflicts with P1pit at ep 8 x 1091.
   - **Reject both detector units.**
6. **P1pit's main side effect.** Unit u382 is also what makes try1 release A on the ground just before the pipe-2
   take-off: its R+A+B weight of -1.33 is the most negative in its column.
   - At any size that produces the pit presses, 35 HIGH and 44 MID call-001 rows flip, 37 of them in the pipe-2
     approach. Even at half that size, 21 HIGH and 27 MID rows still flip.
   - Example (`m_P1_pipe2_collateral.png`, viewed): ep 9 at x 520 goes from R+B to R+A+B, so A stays held through its
     x 531 take-off.
7. **Recommended step 2: P1pit alone**, file `work/analysis/synthesis2/cand_step2_P1pit.npz`.
   - It is identical to `pit1/cand_P1_edgepress.npz` and was verified with `forward()`: max |dQ| 1.9e-5 against the
     offline values, argmax 100%.
   - It makes two exact in-trace predictions: ep 16 presses at x 1093 over pit 1, and ep 15 holds its x 820 running
     jump at x 831.

## 1. Detector verdict (task 1)

**Recomputation** (`s2_detectors.py/.txt`). I loaded `det_w7row.npy`, `det_b7.npy` and `det_w9col.npy` (U3, DD) and
`ld_w7_row.npy`, `ld_b7.npy` and `ld_w9_col.npy` (U116, LD), and computed the pre-activations from the conv caches.

| | U3 (DD): 12 features, bias -2.70, column ±3.86 | U116 (LD): c24(4,2) +1.28, c63(4,2) -1.05, bias -1.71, column ±1.16 |
|---|---|---|
| call 000, recorded Qmax > 20, fire rate G / U / D / LAND | 0.4 / 2.7 / 7.8 / 14.0% (identical to DD) | 9.0 / 11.1 / 17.2 / 24.4% |
| call 000, scroll column, HIGH: LAND / UP1-4 / G3+ | 11 / 3 / 1% | 16 / 10 / 9% |
| call 001, Qmax > 20: LAND / UP1-4 / G | 19.4 / 5.0 / 1.3% | 27.3 / 12.3 / 6.5% |
| **call 001, rows with try1 A-choice and A held**: LAND (77) / UP1-4 (638) / G3+ (1416) | 18 / 6 / 17% = **14 / 39 / 242 rows** | 23 / 9 / 2% = **18 / 56 / 31 rows** |
| W9 column on try1, call 001 | 297 argmax changes (MID 263); 258 at pipe bases; 224 R+A+B -> L | 97 changes; 21 cuts of ascent decisions 1-4 (k1 12, k2 5, k3 4) |
| A-held LAND rows released / next row presses | 11 / 7 | 9 / 5 |
| pipe-3 base landings, eps 0 / 1 / 13 / 19 / 23 | z3 -2.40 / **+0.65** / -3.44 / -3.22 / -3.40 | z116 -1.66 / +0.02 / -4.38 / -4.30 / -4.36 (A-advantage 3.8-6.0) |

**How these compare with the reports.**
- All DD and LD headline numbers reproduce: U3 fires in 102 call-000 rows and 398 call-001 rows; U3 fires on 18.2% of
  pipe-base rows against 3.9% elsewhere; U116's ascent cuts are k1 12, k2 5, k3 4; U116's base-landing pre-activations
  match.
- LD's "16 of 109 A-held landings released" counts every A-held landing. My "9 of 77" counts only landings where try1
  picks an A-action. The conclusion is the same.

**Visual checks** (all viewed).
- `m_det_U3_base.png`: every U3-firing row whose column flips R+A+B to L shows Mario standing at the face of pipe 4
  (x 898) or pipe 2 (x 594) during an A-held stall. U3 is a pipe-face scene detector in call 001.
- `m_det_U116_cut.png`: U116 fires on ascent decisions 1-2 right after take-offs. These include the hill at x 795-830
  and the area next to pipe 3: the newest picture shows Mario just above the ground, exactly as at a landing.
- `m_det_U116_land.png`: in six randomly drawn landing rows where U116 fires, try1 already picks a non-A action
  (noop or up) in all six.

**Why it cannot be fixed by tuning** (DD and LD agree, from independent methods).
- Mario is a faint 5x5 sprite. 67% of his effect on the conv output comes from the newest picture.
- A DOWN versus UP difference on the same background is at most about 0.2-0.5 of a feature's p95.
- The direction-coding features found by LD's time-reversal probe (ch 15/26/54) are swamped by scenery across
  scenes.
- The best hand rule reaches AUC of about 0.75-0.8. At 2.5% early-ascent leakage it catches about 10% of landings.
- LD's oracle shows what a working detector would be worth: a perfect landing unit would release 90 of 109 A-held
  call-001 landings and give 63 immediate presses. But nothing hand-buildable comes near that.

**Base release by an L step** (`s4_base.py/.txt`, call 001, ground rows within 8 px of the pipe-3/pipe-4 faces).

| state | n | u349 | u367 | u432 | u463 | Q[R+A+B] - Q[L] |
|---|---|---|---|---|---|---|
| first ground row, A held | 24 | 18.8 | 10.1 | 12.8 | 11.8 | 4.65 |
| settled, A held | 916 | 22.1 | 14.0 | 16.0 | 20.8 | 6.12 |
| after a random release (A free) | 25 | 23.0 | 14.8 | 16.9 | 22.1 | 5.40 |
| after a random L / L+B step | 7 | 23.0 | 14.7 | 17.4 | 22.5 | 4.68 |
| rising, ascent decisions 1-4 | 118 | 13.8 | 9.0 | 9.9 | 11.6 | 9.78 |

The post-L state cannot be told apart from the settled state, so a base L-release cannot alternate. This also
confirms P3 and LZ: in call 001, 24 of 24 base stalls ended only through a random non-A action.

**Verdict.** Stop building W7 phase detectors from a few conv features. The remaining A-trap failures need the A latch
or the vertical direction, and the frozen layers carry them too weakly for a hand readout.

## 2. Call-001 failures by cluster, and what addresses them (task 2)

| cluster (games, max x) | cause (sources: P3, PIT, LZ) | addressed by |
|---|---|---|
| Pipe 2 -> 3, base deaths: 0 (724), 1, 13, 19, 23 (722-723) | A held into the pipe-3 base. The cause is either a cut at press+1 at x 675-678 (eps 1, 13, 23: noop by 0.99-1.73, driven by u447) or a cut hop off the top of pipe 2 (eps 0, 19). A Goomba then walks in from behind and kills 1-5 decisions after the landing | E322 holds the 3 cuts, but it also removes the last-descent releases of survivors 10, 20, 21, 26 (net about 0). Nothing else |
| Pipe 2 -> 3, open ground: 2 (690), 14, 17, 22, 25, 27 (675-699) | Mario lands 7-32 px in front of the Goomba between the pipes. Causes: an air press in the last descent (2, 17, 22), a cut (17, 27), L+A braking (25), or a late release on top of pipe 2 (14). Eps 2 and 17 are step-1 regressions through W9[4,367] at x 587/594 | none |
| Pipe-4 zone: 15 (898), 20 (881), 21 (899), 28 (813) | 15: an `up` cut of the x 820 running press, then an air press, a stomp landing at the base and an L+A / L+A+B retreat. 20: cut, air presses, retreat into a Goomba. 21: a 45-decision base wait with A held, Goomba from behind. 28: A held on top of pipe 3, walked off into the Goomba pair | **15: P1pit holds A at x 831** (pos 118; the game's first change; margin +2.34). E137 / E349 turn the pos 124-127 retreat into R+A+B, but ep 15 most likely still dies (LZ) |
| Pit 1: 16 (1118), 18 (1115), 6 (1111), 7 (1127), 5 (1132) | 16, 18, 6: trapped, then braking; the first L releases A and the second L does not press. 7: run-in with A held. 5: a random L* cut the jump | **P1pit**: 16 (press at x 1093, +0.96; the game's first change) and 18 (x 1096, +0.33; but ep 18's first change is earlier, at x 555). 6 stays L (-0.55). 7 only with P2pit (rejected). 5 cannot be fixed |
| Bricks: 9, 11, 24 (1241-1244), 12 (1232) | An R+A hold at decision 2 after the x 1155-1193 press puts Mario at brick height just as the Goomba drops; survivors cut there. 12: no press on the bricks | none (a timing coincidence; opposite to the pit and pipe cases) |
| Pit 2: 4 (1430), 8 (1405), 26 (1408) | 4, 8: a cut at decision 2 (u447), then an air press, landing with A held. 26: an air press; at landing `A` beats noop by only 0.25 / 0.49 | none |
| Goomba pair: 3 (1527), 10 (1513) | 3: the step-1 entry W9[4,122] removed the press at x 1491. 10: cut and air press | **3: E137** (press, +0.67; but ep 3's first change is at x 721). 10: none |
| First Goomba: 29 (313) | a random cut | not fixable |

So the candidates directly reach 7 of the 28 deaths that a random action did not cause: 15, 16, 18 (P1pit), 3 (E137),
and 1, 13, 23 (E322, which does about equal damage elsewhere). Under P1pit, only ep 16 (x 1082) and ep 15 (x 831) have
their first change at the target; all the other targets are re-rolled earlier.

## 3. Candidate step-2 edits, ranked (task 3)

Sources: `s3_eval.py` → `s3_eval_all.txt`; `s5_summary.txt`; `s7_thresholds.txt`; `s8_goomba1.txt`. All my change counts
reproduce the analysts' published counts.

The heuristic column uses the A-trap evidence of rounds 1-2:
- good: a release on the ground or while descending, or a longer hold while rising;
- bad: a release removed on the ground or while descending, a cut while rising, or an air press.

| candidate | call 001 changed L / M / H | call 000 changed L / M / H | call 001 HIGH A-consequences | MID+HIGH good / bad / unclear (c001) | call-001 games re-rolled | null model Δscore |
|---|---|---|---|---|---|---|
| **P1pit** [4,382] +1.00, [7,432] -0.15 | 7 / 54 / 40 | 31 / 57 / 25 | press added 14, release removed 11, same A 12, release added 2, press removed 1 | 8 / 20 / 66 (2 of the "bad" are the intended pit presses) | 28 | +19 ± 50 |
| **E137** [4,137] +0.10 | 35 / 10 / 12 | 21 / 16 / 5 | press added 5, release removed 3, same A 4 | 1 / 4 / 17 | 17 | -57 ± 39 * |
| **E349** [4,349] +0.25 | 66 / 43 / 11 | 46 / 43 / 7 | release removed 4, press added 4, same A 3 | 2 / 5 / 47 | 26 | +11 ± 47 |
| **E322** [4,322] +0.17 | 54 / 55 / 14 | 37 / 64 / 12 | release removed 5, press added 5, same A 4 | 4 / 19 / 46 | 28 | +16 ± 50 |
| **P2pit** [3,432] +0.20 | 14 / 33 / 72 | 6 / 37 / 60 | press removed 25, release added 22, same A 25 | 51 / 4 / 50 | 30 | +29 ± 54 |

\* The null model treats every re-roll as a fresh draw from the outcomes of games past that x. Many of E137's first
changes are mild (L+A+B -> R+A+B inside a pipe-3 base stall, which still ends at the next random release), so -57 is
pessimistic. The model's real use is to show the size of the luck term: ±40-55 for every candidate.

**1. P1pit (recommended).**
- **Mechanism.**
  - At the pit-1 edge, trapped games brake with L. P1pit makes the first braking row a release (L or L+B instead of
    L+A; u432 is 4.5-7.3 there and about 0 in the air).
  - The next row becomes a press: u382, the rare "edge just ahead" unit, is 1.3-2.9 at those rows.
- **Evidence.**
  - Ep 16: L+B at x 1082 (+0.20), then R+A+B at x 1093 (+0.96).
  - Ep 18: R+A+B at x 1096 (+0.33).
  - Ep 8: L at x 1081 (+0.08 over the best A-action), then R+A+B at x 1091 (+0.54).
  - Bonus: ep 15 at pos 118, x 831 changes from `up` to R+A+B (+2.34), which holds the running jump that LZ
    identified as the decision that lost ep 15. In call 000, presses at x 819-860 held 11-13 decisions cleared pipe 4.
  - Unchanged: every pit-1 crosser take-off, ascent-decision-2 hold and landing release (margins +0.36 to +4.31), every
    first-Goomba row, and every pit-2 row. Ep 6 at x 1096 stays L (-0.55); ep 7's run-in is not fixed.
- **Cost.**
  - u382 also fires 60-80 px before pipe 2. There it gives the pre-take-off release (eps 0 x 516, 8 x 538, 9 x 520,
    27 x 539 on the ground; ep 18 x 555 while descending), and P1pit removes that release.
  - P1pit also adds air presses at pipe 1 (eps 3, 14) and at the start (eps 10 x 138, 26 x 57).
  - No size avoids this. The target thresholds are 0.58 / 0.58 / 0.89, and 35 HIGH rows flip at or below 0.89 (20 of
    them in the pipe-2 approach); at half that size 21 HIGH rows still flip.
  - Expect 3-5 more pipe-2 stalls. In call 001, 11 of 29 games stalled at pipe 2, and of P3's 10 stallers, 7 passed
    pipe 3, about the same rate as the other games.
- **Expected gain on unseen games.**
  - Pit-1 braking deaths were 3 of the 18 distinct games that reached pit 1 (eps 6, 16, 18). P1pit fixes 2 of the 3,
    on thin margins.
  - Each save is worth about +240 (call-001 pit-1 crossers average 1360).
  - That is roughly +5 to +15 points per 30 games, plus the ep-15-type pipe-4 hold, minus the pipe-2 stalls.
  - Overall about +5 to +20, uncertain.
- **Generalization risk.**
  - The braking pattern was seen only at screen x m 122-129. At m 115 trapped games run in with A held instead, and
    P1pit does not fix that.
  - The margins of 0.33-0.96 come from 3 rows.

**2. E137.**
- **Mechanism.** u137 reads "obstacle or Goomba just ahead at Mario's level". Like step 1's u367 entry, E137 adds to
  R+A+B there.
- **Evidence.**
  - Ep 3: R+A+B at x 1491, in front of the Goomba pair (+0.67). Without step 1's E2 entry the net pressed there.
  - Ep 15 pos 126-127: R+A+B instead of L+A+B.
  - 34 LOW rows go L+A+B -> R+A+B inside pipe-base stalls.
  - All six first-Goomba E2 releases survive; the smallest remaining margin is 0.34.
- **Cost.** It removes 2 pipe-2-approach releases (ep 8 x 538, ep 28 x 514) and adds an air press (ep 8 x 1349).
- **Gain.** About 0 to +10. It has the smallest footprint of all candidates (57 rows; 17 games re-rolled).

**3. E349.**
- **Mechanism.** It continues step 1 on u349.
- **Effect.** Mostly "same A" changes at pipe faces: 65 LOW rows go L+A+B -> R+A+B, and MID `A` -> R+A+B in the
  pipe-2/3/4 approaches.
- **Targets.** Ep 15 pos 124-127, and ep 16 at x 1101, which is at the about-1098 take-off limit.
- **Net.** About neutral; heuristic 2 good / 5 bad / 47 unclear.

**4. E322.**
- **Effect.** It holds A at the three pipe-3 take-off cuts (eps 1, 13, 23).
- **Cost.** It removes the last-descent releases that survivors 10, 20, 21 and 26 use, plus 14 MID releases.
- **Net.** About 0 (P3's ledger agrees). Use it only as an explicit experiment.

**Reject: P2pit.**
- `s8_goomba1.txt`: it turns ep 7's take-off at x 276 (R+A+B -> R+B) and ep 16's at x 270 (R+A -> R+B) into
  non-presses. These are step-1 rescues worth about +586 each.
- 11 games are re-rolled at the very start (9 of them by noop -> R+B).
- In combination with P1pit, R+B beats ep 8's x 1091 press by 0.21.
- It is the most release-friendly edit (51 good by the heuristic), but its own target (ep 7's run-in) is not worth the
  first-Goomba risk.

**Combinations** (re-run offline on both calls):

| combination | changed rows, call 001 / call 000 | conflicts on critical rows |
|---|---|---|
| P1pit + E137 (`cand_alt_P1pit_E137.npz`, verified) | 149 / 139 | none: every P1pit and E137 target keeps its margin (ep 18 +0.33, ep 3 +0.67, smallest first-Goomba release margin 0.34). But ep 16's first change moves to x 580 and ep 15's to x 722, so both clean tests are lost |
| P1pit + E349 | 203 / 166 | none; ep 18 margin +0.59; ep 15 pos 124-127 R+A+B by 2.5-10 |
| P1pit + E137 + E349 | 218 / 178 | none |
| P1pit + E137 + E322 | 227 / 198 | none at targets; 22 MID releases removed |
| P1pit + P2pit, and all five | 187 / 184; 315 / 272 | **ep 8 x 1091: R+B beats the press by 0.21** |

**Evaluated by the analysts and not recommended:**
- the detector units U3 and U116;
- W9 entries on u153, u189, u447 (noop and R+A+B rows), u227, u20 and u37;
- the u367 / u463 swap;
- a ReLU(z349 - z463 - θ) unit;
- u335 and u370 pit levers;
- `up` / `A` / bias penalties and an E2 retune.

My `A`-action table (`s10_aonly.txt`) agrees with LZ. try1 picks `A` in only 93 call-001 rows. Demoting it would
release 33 ground rows but cut about 23 rising ones.

## 4. Recommended step 2 and what to watch (task 4)

**Step 2 = `work/analysis/synthesis2/cand_step2_P1pit.npz`.**
- **Content.** try1 plus 2 entries of 9.weight: [4,382] -1.3300 -> -0.3300 and [7,432] -0.1635 -> -0.3135. Measured
  against base, that is 4 entries with L2 1.366. Everything is float32 and the protected layers equal base.
- **Why P1pit alone rather than together with E137.**
  - It addresses the most frequent late death type (braking at the pit-1 edge) with a verified mechanism.
  - It is the only candidate that leaves two exact predictions testable in the trace.
  - E137's expected gain is small, and adding it destroys both clean tests. Keep E137 for a later step:
    `cand_alt_P1pit_E137.npz` is ready and conflict-free.
- **Budget.** If the lead prefers to keep steps for committed changes, score this file as a trial. The trace checks are
  the same.
- **Expected score.** The 30-game null model gives +19 ± 50 from re-rolls alone. So a score anywhere in about 930-1050
  says nothing by itself; the mechanism checks below decide.

**Trace checks** (`compare.py 1 N`, `qrows.py`, and `s12_health.py 1 N` from my folder, which needs no labels):
1. **Determinism.**
   - Ep 29 must replay call 001 exactly. Ep 7 must replay it up to pos 262 (x 1122, already falling into pit 1).
   - Every other game must match call 001 up to its first change listed in `s3_eval_all.txt` (P1pit block). For
     example: ep 0 at pos 47, ep 9 at pos 50, ep 16 at pos 134, ep 15 at pos 118.
2. **Ep 16.**
   - Expected: pos 134 x 1082 L+B (release), pos 135 at about x 1093 R+A+B, UP rows, and a landing at about x 1150-1170.
   - If ep 16 does not press, the "L+B moves like L+A on the ground" replay assumption failed.
3. **Ep 15.**
   - Expected: pos 118 x 831 R+A+B, the hold continues over the two Goombas, and Mario clears pipe 4 or lands on its top.
4. **Pit 1, in every game that reaches it.**
   - Look for L / L+B on the ground at x 1075-1105 followed within 1-2 decisions by R+A+B; no ground L+A; and take-offs
     at x <= 1098 clearing the pit.
   - `s12_health` baseline for call 001: 18 L-family decisions there and 1 edge press.
5. **Pipe-2 approach.**
   - Call-001 baseline: 11 of 29 games stalled at pipe 2. Expect 13-16.
   - Check that each new stall ends with a random release followed by a held base jump, and how those games then fare
     against the Goomba between pipes 2 and 3.
   - Totals: 51 stalls, 1472 decisions, 6 deaths during a stall in call 001.
6. **Start, pipe 1 and first Goomba.**
   - Eps 10 and 26 now diverge at x 138 / x 57 with an air press. Check that they still pass x 345.
   - No first-Goomba row changes otherwise (`s8_goomba1.txt`).
7. **Decision rules.**
   - If ep 16 and ep 15 behave as predicted and the pipe-2 stalls do not add deaths, keep P1pit and consider E137 next.
   - If the new pipe-2 stalls lead to deaths, or the pit presses do not happen, revert W9[4,382]. The W9[7,432] part
     alone does not rescue braking games.

**For round 3.**
- The 11 pipe 2 -> 3 deaths (37% of games, about +480 each if saved) have no lever. They need the A latch or a
  landing signal.
- P3 found that the zone's outcome follows the Goomba between pipes 2 and 3 exactly. The extra pipe-2 stalls that P1pit
  creates will show whether a stall's timing changes that Goomba's fate (in call 001, 7 of 10 stallers passed pipe 3).

## 5. Caveats

- **Offline only.** All effects are argmax changes on recorded states. A game diverges after its first change.
- **Heuristic and null model.** The good/bad heuristic and the re-roll null model are bookkeeping devices, not
  predictions. The null model assumes exchangeable outcomes after a re-roll, and it overstates the effect of mild
  re-rolls (changes inside base stalls).
- **Thin margins.** The P1pit margins (0.06-0.96) come from 3 pit rows. The braking pattern appears only at m 122-129.
  The pit-1 save value (+240) assumes saved games behave like the 9 call-001 crossers.
- **Labels.** Call-001 phases come from LD's port: 91% of fresh ground presses are followed by a rising picture, against
  97.4% in call 000. The A state is taken from the recorded previous action, so in multi-row interventions (ep 8 x 1091,
  ep 16 x 1093) some "release removed" tags are really presses.
- **Detector precision.** I used float16 conv caches for U3 and U116. DD measured a maximum error of 0.0018 in z against
  exact features. My pipe-base counts differ from DD's by a few rows: 258 vs 249 changed rows, 224 vs 225 R+A+B -> L.
- **Small samples.** 30 fixed games, 18 distinct pit-1 arrivals, 2 games at the Goomba pair.

## 6. Files (`work/analysis/synthesis2/`, run from the packet folder with `python -B`)

- **Helpers:** `syn2.py` (loaders, try1 reference, edit application), `font.py` (copied), `mont2.py` (labelled
  montages; yellow = the edit changes the argmax).
- **Scripts and outputs:**

  | script | output | content |
  |---|---|---|
  | `s1_checks.py` | `s1_checks.txt` | input consistency |
  | `s2_detectors.py` | `s2_detectors.txt`, `s2_U*_c*.npz` | detector re-check |
  | `s3_eval.py` | `s3_eval_all.txt` | edits, combinations, first changes, critical rows |
  | `s4_base.py` | `s4_base.txt` | base L-release feasibility |
  | `s5_summary.py` | `s5_summary.txt` | heuristic tallies, null model |
  | `s6_rows.py` | `s6_rows.txt` | changed-row lists |
  | `s7_thresholds.py` | `s7_thresholds.txt` | lever selectivity |
  | `s8_goomba1.py` | `s8_goomba1.txt` | first-Goomba regression check |
  | `s9_detpick.py` | | detector montage rows |
  | `s10_aonly.py` | `s10_aonly.txt` | `A`-action table |
  | `s11_make_verify.py` | `s11_make_verify.txt` | candidate files, forward() check |
  | `s12_health.py` | `s12_health_0_1.txt` | label-free trace metrics, reusable on new calls |
  | `s13_means.py` | `s13_means.txt` | conditional outcome means |
  | `s14_detail.py` | `s14_detail.txt` | U3 base share, post-L releases |

- **Candidates:** `cand_step2_P1pit.npz` (recommended), `cand_alt_P1pit_E137.npz`.
- **PNGs (all viewed):** `m_pit1_P1.png` (eps 16 / 18 / 8 at the pit-1 edge), `m_e15_pipe4_P1.png`,
  `m_P1_pipe2_collateral.png`, `m_det_U3_base.png`, `m_det_U116_cut.png`, `m_det_U116_land.png`.
