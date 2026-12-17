# pipe3-zone-v2: the 11 call-001 deaths at x 600-760 (pipe 2 to pipe 3)

Analyst: pipe3-zone-v2. Data: call 001 (step 1 = `work/try1.npz`) and call 000. Offline only: no game play, no
`baseline/score/step/tokens`, no fitting and no weight search. Every number comes from the scripts in this folder (section 8).
Regimes are LOW / MID / HIGH = Qmax <= 5 / 5-50 / > 50. "pos" is the decision index in the episode. Phases are G (ground),
U (up), D (down) and ? (unsure). "A3" means the 3rd consecutive decision with A; "^" marks a fresh press.

## 0. Bottom line

1. **One Goomba decides the zone.** All 11 deaths are caused by the Goomba that walks between pipes 2 and 3
   (`s27_goomba23.txt`). In call 001 the pipe-3 outcome follows its fate exactly:
   - stomped in 11 games (3, 4, 5, 6, 8, 11, 12, 15, 18, 24, 28): each lands at the pipe-3 base with A held and stalls
     11-102 decisions. Every base stall of call 001 (24 of 24, pipes 3 and 4) ends only through a *random* non-A action
     (`s31_base_release.txt`). Then a standing jump, held 14-18, clears the pipe (11 of 11);
   - left behind in 7 games (7, 9, 10, 16, 20, 21, 26): a fresh *ground* press at x 670-698, held 7-15, clears pipe 3
     (0 base rows; ep 7's press was a random action);
   - alive next to Mario in 11 games: 11 deaths.
2. **Base deaths (0, 1, 13, 19, 23).** In every one, an air press at x 654-689 is held into the landing at x 722
   (A5-A7 at landing). The net then picks R+A+B on every base decision, with a lead over R+B of 4.3-7.5 on settled rows
   (11.3 on ep 0's landing row); the step-1 term +0.9·h367 is part of that lead. The Goomba Mario has just hopped over
   walks in from behind; death comes 1-5 decisions after the landing.
   - Root cause in 1, 13 and 23: a jump cut one decision after a ground press at x 667/668. Noop beats R+A+B by
     0.99 / 1.73 / 1.63 at x 675-678.
   - Root cause in 0 and 19: a hop off the top of pipe 2 (L+A press) cut by noop at x 644-660.
   - A release on the landing row followed by a press would have saved 0 and 1, probably 13 and 19, but not 23.
3. **Open-ground deaths (2, 14, 17, 22, 25, 27).** In every one, Mario lands 7-32 px in front of the Goomba after a
   short jump over or off pipe 2.
   - A is still held at the landing in 2, 17 and 22: an air press during the last descent, or onto the top of pipe 2.
   - The jump is cut in 17 (R+B at press+1) and 27 (L+B at A4).
   - Ep 25 brakes with L+A in the air.
   - Ep 14 lands on the top of pipe 2 with A held. It releases A only at the last step on the top (up at 635), then
     picks noop at the edge, where R+A is only 0.01 behind.
   - Eps 14 and 25 are identical to call 000. Ep 27 is a first-Goomba save.
4. **Eps 2 and 17 (regressions).** Both diverge from call 000 at pipe 2 through **W9[4,367]**, not W9[4,122].
   - Ep 17, x 587: R+B (a release one step before the pipe face) becomes R+A+B.
   - Ep 2, x 594: an L+A+B retreat becomes an R+A+B stall.
   - After 8-15 stalled decisions and a slow standing jump onto pipe 2, the old weaknesses (air press, cut at
     press+1) put Mario next to the Goomba.
   - Pipe-2 stalls are not worse on average: 7 of 10 games that stalled there passed pipe 3 in call 001, against 6 of 8 in
     call 000.
5. **No lever exists in the hidden layer for these deaths.**
   - No unit or single conv feature detects "Goomba close behind" at a base (best AUC 0.62 / 0.84).
   - u122, the step-1 Goomba unit, is silent in this zone: it fires in 3% of standing rows with a Goomba 5-45 px ahead,
     against 77% at the first Goomba.
   - No unit separates late descent from early rise (best AUC 0.71).
   - At press+1 the hold (needed after a ground press) and the release (needed after an air press) depend on the same
     units at the same x.
6. **Edits.**
   - The best single lever, **W9[4,322] += 0.17**, fixes the three take-off cuts. Offline it also removes the
     descending release that 4 pipe-3 survivors of call 001 (eps 10, 20, 21, 26) need for their ground take-off. On
     balance it is about neutral, so **I do not recommend it as a step.**
   - No base-release or Goomba edit passed my checks (section 7).

## 1. Method and checks

- **Locator.** `s1_locate.py` is an adapted copy of jump-phase `pano.py` / `locate.py` and pipe-zone `goombas.py`.
  - On call 000 it reproduces the round-1 scroll and feet rows exactly (100%) and the phase labels exactly (100%,
    `s2_labels.py`).
  - Goomba x agrees with pipe-zone's to a median of 0.05 px (p90 2.1, p99 3.1).
  - Goomba offset = Goomba x minus Mario x, with jitter of about 6 px. Contact is at about +8..+14 (ahead) and
    -7..-15 (behind).
- **Determinism** (`s1c_validate.py`). In all 30 games, call 001 equals call 000 (pictures, x, actions) up to the first
  changed decision. Eps 9, 14, 25 and 29 are identical throughout.
- **Exact hidden values** (`hid_00X.npz`, forward with float32) reproduce the recorded Q to 4.6e-5 with 100% argmax
  agreement.
- **Montages** (`img/`, all viewed; tiles cropped around Mario).
  - Band text: pos, x, action, fresh (cyan) / held (magenta) A, Qmax, A-run, phase, feet row, nearest Goomba offset.
  - Strip under each tile: cyan = Mario's column, yellow = detected Goombas.

## 2. Passages from pipe 2 to the death (question 1; full tables in `s3_passage_base.txt`, `s3_passage_open.txt`)

| ep | call 000 -> 001 (first change) | passage (x: action) | death |
|---|---|---|---|
| 0 | 305 -> 724 (pos 21, first-Goomba save) | jump from 528 (R+A+B x6). L+B release in the air at 600, random A* at 611, R+B 622. On top of pipe 2: L+A^ at 632, noop at 644 (cut; R+A 0.34 behind). Air press R+A+B^ at 654 (U f44), held to the base: lands at 724 (pos 65, A7) | R+A+B x5 at 722, Goomba -29 -> -7, dies at pos 70 |
| 1 | 722 -> 722 (pos 66) | jump from 526 held 9 (L+A braking at 610-622). Lands on the right edge of pipe 2 at 640: R+A+B^ hop, then L (cut). Ground press R+A+B^ at 667 (Goomba +23), noop at 675 (cut, 0.99). Air press at 684, held -> lands at 722 (pos 66, A5) | R+A+B x5, Goomba -26 -> -15, pos 70 |
| 13 | 723 -> 723 (pos 62) | as ep 1: edge hop at 639 with a noop cut at 648. Ground press 668 (Goomba +23), noop at 678 (cut, 1.73). Air press 689 -> lands at 722 (pos 64, A6) | Goomba -14..-29 -> -15, pos 67 |
| 19 | 722 -> 722 (pos 66) | jump from 528 held 6, L+B at 600. On top of pipe 2: L+A^ 631, R+A+B 640. Noop at 649 and 660 (cut at press+2). Air press at 670 (f36), held -> 722 (pos 67, A7) | Goomba -23 -> -16, pos 70 |
| 23 | 723 -> 723 (pos 74) | as ep 1: ground press 668 (Goomba +17), noop at 678 (cut, 1.63). Air press 689 -> 722 (pos 76, A6) | Goomba -18 -> -15, pos 77 |
| 2 | 1792 -> 690 (pos 75) | pipe-2 base stall: R+A+B x14 with A held until random L+B* (pos 89), then a standing jump. Air press at 621 while coming down onto the top of pipe 2 -> lands with A held (628). R+B, then R+A^ at 637 = edge, so no jump: walks off. Air press 672 | lands at 684 with A held, Goomba +7 |
| 14 | 683 -> 683 (none) | jump from 539 cut by random U*. Air press at 575, held: lands on top of pipe 2 at 599 with A held (A3-A5). Up at 635 (R+A -0.26), noop at 647 (R+A -0.01, edge). Walks off; air press at 671 | Goomba +13 while descending |
| 17 | 1410 -> 697 (pos 51) | R+A+B instead of R+B at 587, stall x7, random L+B*, standing jump onto top. R+A+B^ at 622, R+B at 629 (cut, 1.84). Low hop at 7 px/decision. Air press at 671 (Goomba +38) held -> lands at 685 with A held (Goomba +28). L+A+B at 693 | Goomba +9 |
| 22 | 722 -> 699 (pos 64) | pipe-2 base stall x9 until random U*, standing jump. Random A* in the air at 614 -> A held on the top (R+A+B x2; R+B 5.35 / 3.49 behind). R+B at 635, R+A+B^ at 645 = edge. Air press at 669 (Goomba +48). The random R+A* on landing (681, +32) is a hold, not a jump | R+A+B at 693, Goomba +10 |
| 25 | 681 -> 681 (none) | ground press at 548, held 8 incl. L+A at 620 and 632 (braking 12 -> 9 px/decision). Noop x3, air press at 667 (Goomba +14) | lands at 676, Goomba +7 |
| 27 | 308 -> 675 (pos 17, first-Goomba save) | ground press at 550. L+B at 598 cuts the rise at A4 (R+A+B 0.79 behind). Air press 609, up, random L+A*, up | lands at 666 with A released, Goomba +11: too close |

Montages: `img/m_base_deaths.png` (rows eps 0, 1, 13, 19, 23) and `img/m_open_deaths.png` (rows 2, 22, 17, 14, 25, 27).
Close-ups are in `img/base_e1c.png` and `img/open_e*c.png`.

**Eps 2 and 17: the first decision that differs from call 000** (`s4_diverge.txt`, `img/m_e17_divergence.png`).
- Step 1 changed only Q[R+A+B]: ΔQ = 0.90·h367 − 0.18·h122. At both divergences h122 = 0.
- **Ep 17, pos 51, x 587** (standing, 7 px before the pipe-2 face).
  - Call 000 chose R+B, a release (R+A+B was 3.75 behind). 0.9 × h367 = 0.9 × 5.95 = +5.36 makes R+A+B win.
  - Call 000 then pressed L+A+B fresh at 594 and was over pipe 2 in 10 decisions; it went on to x 1410.
  - Call 001 reaches the face with A held and stalls.
  - The same flip occurs in ep 20 at 587 (call 001 still reached 881).
- **Ep 2, pos 75, x 594** (pipe-2 base).
  - Call 000 chose L+A+B and retreated for 189 decisions before passing.
  - h367 = 12.0 gives +10.8, against a 6.32 deficit, so call 001 stalls with R+A+B instead.
- In call 000 both games later stomped this Goomba. In call 001 they reach it at a different time, at 7 px/decision,
  with a short hop.

## 3. Base deaths (question 2)

| ep | landing (pos, x) | A at landing | decisions landing -> death | Goomba behind: at landing -> last | release on landing row, press next? |
|---|---|---|---|---|---|
| 0 | 65, 724 | held (A7) | 5 | -29 -> -7 | yes |
| 1 | 66, 722 | held (A5) | 4 | -26 -> -15 | yes |
| 13 | 64, 722 | held (A6) | 3 | -14 (-29 two rows earlier) -> -15 | marginal: clear of the Goomba exactly on the death row |
| 19 | 67, 722 | held (A7) | 3 | -23 -> -16 | marginal |
| 23 | 76, 722 | held (A6) | 1 | -18 -> -15 | no |

**Timing basis** (`s22_basejump.txt`).
- All 34 fresh standing presses at a base in call 001 rise identically: feet row 72 -> 69 -> 63 -> 58 -> 54 at
  press +0..+4.
- A Goomba is about 5.6 picture rows tall, so Mario clears it only from press+2.
- Release at landing row L and press at L+1 makes Mario safe from L+3.
- A release during the descent and a press at L would be one decision faster, and would also catch 13 and 19.
- The Goomba closes at about 3-6 px per decision, and contact comes at about -10 ± 5.

## 4. Open-ground deaths (question 2): the decision error and what would have saved him

- **Air press in the last descent, so A is held at the landing.**
  - Ep 2 at 621, coming down onto the top of pipe 2. R+B would have allowed a press on the top at 628, the
    long-jump route.
  - Ep 17 at 671 / 678: a press on landing at 685 (Goomba +28).
  - Ep 22 at 669: the random R+A* on landing at 681 (+32) would then have been a real jump.
  - The gaps of R+A+B over R+B on those rows are only 1.6-3.5.
- **Jump cut while the jump should still rise.**
  - Ep 17, R+B at press+1 on the top of pipe 2.
  - Ep 27, L+B at A4 while rising at 598.
  - In both, a longer hold would have carried Mario past or onto the Goomba (likely, not certain).
- **Braking in the air.** Ep 25: L+A at 620 and 632 lowers the speed from 12 to 9 px/decision. He lands 7 px short of
  the Goomba; without braking he would probably have landed on it. The gap is large (5.4-6.7), so this is not a small fix.
- **No press while standing on the top of pipe 2.**
  - Ep 14 lands on the top with A held and has only about 3 decisions on the top (crossing at 12 px/decision).
  - The release came at 635 (up), and the press at 647 would already be at the edge. A press at 637 or later does
    nothing (ep 2: feet 55 -> 56 -> 60, no rise).
  - Saving him needed a non-A action at 611 or 623 (L+B 1.05 behind, R+B 0.56 behind) and a press on the next
    decision.

## 5. Hidden units at the critical decisions (question 3)

### 5.1 Contributions to the gap between the chosen and the life-saving action

Source: `s8_contrib.txt`, call-001 weights. A positive value favours the chosen action.

| group (rows) | gap | largest mean unit contributions |
|---|---|---|
| T1 base landing/settled, R+A+B vs R+B (10) | 4.3-11.3 | u349 **-15.7**, u148 +12.2, u137 +5.5, u463 +4.1, u432 -3.9, u367 +3.1 (the step-1 edit), u446 +2.3, u322 -2.2; bias +0.20 |
| T2 descending into the base, R+A+B vs R+B (13) | 3.8-13.2 | u148 +11.3, u349 -9.7, u137 +3.3, u446 +2.7, u432 -1.9, u322 -1.5 |
| T3 air press near the Goomba, R+A+B vs R+B (10) | 0.5-4.9 | u447 **-9.5**, u148 +7.8, u102 -4.1, u446 +2.75, u15 +2.2 (first-Goomba "bush" place cell), u471 +2.0 |
| T4 cut at press+1, noop/R+B vs R+A+B (4) | 0.99-1.84 | u447 **+11.5**, u148 -8.6, u446 -6.4, u322 +3.7, u429 +2.9, u102 +2.4; bias -0.39 (favours R+A+B) |
| T5 top of pipe 2 with A released, up/noop vs R+A (2) | 0.26 / 0.01 | u230 +5.9, u227 -4.4, u89 +3.9, u20 -3.4, u15 -2.7 |
| T6 L+B / L+A while rising vs R+A+B (3) | 0.79-6.73 | u447 +14.0, u148 -9.7, u446 -9.3, u429 +6.1, u20 +6.0, u15 -6.1, u329 +4.4 |

- **From the press to press+1 at 667 -> 675** (`s17_press_vs_next.txt`). R+A+B minus noop swings from +11..+13.5 to
  -1..-1.7, for three reasons:
  - u447 rises from 8-9 to 18-20 (-5.3..-7.8);
  - u463 switches off, from 6-9 to 0 (-2.6..-3.9);
  - u429 rises from 2-5 to 13-15.
- **The survivor at the same place is a knife edge.** Ep 9 (call 000) kept R+A+B at press+1 (x 678) with a 0.00 tie,
  then A by 0.07 (`img/m_cut_vs_hold.png`).

### 5.2 Goomba-specific units (`s7*_goomba_units.txt`, `s13_conv_goomba.txt`, `s25_u122_zone.txt`)

- **"Goomba close behind": none.**
  - At pipe bases (73 rows with a Goomba 5-40 px behind vs 904 without), the best unit is u379 (10.7 vs 9.5,
    AUC 0.62).
  - In conv features, the best are AUC 0.83-0.84 in cells far from the Goomba, such as f337 ch6 (6,1) and f2760 ch56
    (2,2), so they are confounds.
  - A Goomba-triggered base jump cannot be built from existing units or hand-picked single features.
- **"Goomba ahead on open ground".**
  - The step-1 unit u122 fires in 77% of standing rows with a Goomba 5-45 px ahead at x 150-350, but in only 3%
    (mean 0.1) at x 560-760. So the step-1 release-then-press mechanism does not act here.
  - With the regime held fixed (Qmax > 20), the units more active when a Goomba is ahead or below an airborne Mario in
    the zone are the general running/jump units u170, u447, u429, u102 and u89 (AUC 0.85-0.89). They also fire
    without Goombas, and they are the same units that drive the cuts (T4, T6).
  - u93 and u129 rise when a Goomba is near on either side, but they are equal at the cut rows and at the survivors'
    rows (u129 12-14 in both).
- **Phase.** In the zone, the best unit separating late descent (feet row >= 58) from early rise is u230 (AUC 0.71).
  Elsewhere the best is 0.60 (`s9_descent.txt`). This confirms round 1: there is no "coming down" unit.
- **Making the settled base itself alternate** (`s16_base_gap.txt`).
  - The R+A+B lead over the best non-A action has a median of 4.97 across 54 stalls (p5-p95 0.9-7.5).
  - Within a stall it changes by a median of 0.58 per decision.
  - So any constant shift releases forever in some stalls and never in others. No single shift makes release ->
    press fast in most stalls; for the 5 deaths it would rescue at most 1-2.

## 6. Why the take-off cut cannot be fixed alone (key finding for question 4)

`s29_cut_vs_descent.txt` and `s30_classify.txt` show that the same place needs opposite actions:
- **Failures 1, 13, 23** pressed on the ground at 667/668 and needed A held at press+1 (675-678).
- **Survivors 10, 20, 21, 26** made a 1-decision air press (or none) at 645-674. They *released* in the last descent or
  on the landing at 666-686, then pressed fresh on the ground at 676-698.

No unit separates these rows. The candidates that differ (u153, u189) are equal or higher on some survivor rows, and the
running units u79 / u234 / u480 overlap. So every "hold" lever that fixes the cuts also turns survivor releases into
holds.

## 7. Edits (question 4)

Offline effects on top of try1, recorded states, exact hidden values (`evalc.py`, `s20_final.txt`, `s21_p1_list.txt`,
`s28_risk.txt`, `s30_classify.txt`). The A state is the recorded previous action.

**P1 (best lever found; not recommended as a step): `9.weight[4,322]` -0.696 -> -0.526 (+0.17).**
- **Reasoning.**
  - u322 is "tall pipe 0-80 px ahead". It is 11.4-12.0 at the three cut rows, where it gives noop +4.8..+5.0 over
    R+A+B. It is 0 at x 200-400 (pre-activation p90 -10).
  - The sizes needed at the cut rows are 0.083, 0.152 and 0.139. With 0.17 the new margins are +1.04 / +0.22 / +0.36.
  - 0.20 also changes survivor ep 9's pipe-2 approach (x 509-520); 0.15 misses ep 13 (`s24_p1_size.txt`).
- **Effects by call.**

  | | changed rows | LOW | MID | HIGH |
  |---|---|---|---|---|
  | call 000 | 113 | 37 | 64 | 12 |
  | call 001 | 123 | 54 | 55 | 14 |

- **Kinds of change.**
  - No press and no release is removed. Everything is X -> R+A+B.
  - Presses added: 14 in call 000 (6 on the ground, 8 in the air) and 11 in call 001 (6 / 5).
  - Releases removed: 19 / 20, of which 8 / 7 while descending.
  - Same-A: 80 / 92, mostly L+A+B -> R+A+B at pipe 2 and pipe 4 first contacts, and A -> R+A+B.
- **Changed rows with Qmax > 50.**
  - Call 001 (14):
    - presses moved 1-3 decisions earlier before pipe 2 at x 512-527 (eps 14, 15, 19, 25), and at 1101 (ep 16);
    - descents kept with A held at 416 (ep 5), 514 (ep 28) and 1122 (ep 7, pit);
    - releases removed at 538 / 539 (eps 8, 27);
    - same-A at 549, 551, 560 and 527.
  - Call 000 (12): the same kinds, plus 848 (ep 12), 1084 (ep 17) and 1694 (ep 2).
  - No row at x < 400 changes, so the first Goomba is untouched.
- **Zone ledger** (x 560-920, call 001).
  - Good: 5 (keeps A at press+1 of a ground press in eps 1, 13, 23, 8, 24).
  - Bad, air press added: 3 (eps 4, 10, 21).
  - Bad, A kept after an air press: 8 (eps 4, 11, 15, 20 x2, 24, 25, 26).
- **Pivotal games in call 001.**
  - Likely saved: **1, 13, 23**. The cut row is each game's first changed decision, and the recorded next rows already
    choose A-actions.
  - Likely lost: **21**. Its first change is the release at 668, which removes the 688 take-off.
  - Endangered: **10, 20, 26**. The same kind of change happens at 666 / 685 / 686, though these games also change
    earlier at pipe 2.
  - Net about 0. Do not use it unless the lead wants an explicit experiment. If tried, the check is eps 1/13/23 vs
    10/20/21/26.

**Evaluated and rejected** (`s14_cands*.txt`).

| edit | cut rows fixed | why rejected |
|---|---|---|
| W9[4,153] +0.10 | 3/3 | same survivor damage (zone: 4 air presses added, 8 A held after an air press). Adds an air press at the first Goomba (ep 10, x 242 D) and a press at x 200 (ep 13). HIGH 31 / 38 rows |
| W9[4,153] +0.05, W9[4,189] +0.10 | 2/3 | same damage, fewer fixes |
| W9[4,189] +0.20 | 1/3 | 192 changes in call 001; also hits eps 20 and 26 |
| W9[0,447] -0.10 / W9[4,447] +0.08 | 0/3 / 1/3 | 309-367 changes, mostly HIGH, all over the level. The noop edit turns the cuts into R+B / up, still cuts |
| W9[2,227] +0.05 (R+A on the pipe-2 top) | 0/3 (ep 0's cut at 644 only) | removes ep 14's useful release at 635; 60 / 84 HIGH changes |
| W9[7,20] -0.10 (less L+A braking) | n/a | 127 / 200 HIGH changes; adds 36-38 releases while rising |
| W9[4,367] -0.40, W9[4,463] +0.25 (restore the pipe-2 approach release) | n/a | restores ep 20's release by only 0.16 and not ep 17's; turns 16-21 base rows into L+A+B (retreat) |
| new W7 unit ReLU(z349 - z463 - θ) ("coming down at a pipe face") | n/a | above 5 in 91% of descents next to the face, but also in 19-28% of running rows elsewhere, because one ReLU cannot express AND. u463 also switches on while eps 13/23 are still airborne, so it would press in the air (`s26_newunit.txt`) |

**Recommendation.** Do not spend a step on these 11 deaths with W9 edits on existing units. What is missing is the A or
phase state. If a future edit touches the pipe-2 to pipe-3 zone, check it offline against both groups:
- the take-off cuts (1, 13, 23; `s30_classify.py` "GOOD");
- the survivor releases (10, 20, 21, 26; "BAD-trap"/"BAD-air").

## 8. Caveats and files

**Caveats.**
- The counterfactuals ("would have saved") rest on the recorded rise timing and the Goomba speeds, not on simulation.
- Goomba offsets jitter by about 6 px.
- Offline argmax changes hold only until a replayed game diverges. In eps 10, 20 and 26, P1 changes earlier rows at
  pipe 2 too.
- All conclusions come from 30 fixed games, and the 4-vs-3 balance in section 7 is small-sample.

**Files** (this folder; run from the packet folder).
- Helpers: `p3c.py`, `evalc.py`.
- Locator and labels: `s1_locate.py` -> `loc_00X.npz`; `s1b_scrollcal.py`, `s1c_validate.py`; `s2_labels.py` ->
  `lab_00X.npz`.
- Passages and divergence: `s3_passage.py`, `s4_diverge.py`, `s5_qrows.py`.
- Units: `s6_arrivals.py`, `s7_goomba_units.py` / `s7b_goomba_units.py` (-> `goomba_rel.npz`), `s8_contrib.py`,
  `s9_descent.py`, `s10_press1.py`, `s11_units_rows.py`, `s13_conv_goomba.py`, `s15_press1_zone.py`,
  `s17_press_vs_next.py`, `s18_rows_units.py`, `s19_brake.py`, `s23_preact.py`, `s25_u122_zone.py`, `s26_newunit.py`,
  `s29_cut_vs_descent.py`.
- Situation statistics: `s12_pipe3_jumps.py`, `s16_base_gap.py`, `s22_basejump.py`, `s27_goomba23.py`,
  `s31_base_release.py`.
- Edits: `s14_cands.py`, `s20_final.py`, `s21_p1_list.py`, `s24_p1_size.py`, `s28_risk.py`, `s30_classify.py`.
- Outputs are the matching `*.txt` files. `hid_00X.npz` holds the exact hidden values.
- Montage tools: `mont.py`, `mrows.py`. Images in `img/`: `m_base_deaths`, `m_open_deaths`, `m_cut_vs_hold`,
  `m_e17_divergence`, `base_e1(c)`, `open_e{2,14,17,22,25,27}c`.
- No candidate `.npz` was written. P1 is a single entry: `w["9.weight"][4,322] += np.float32(0.17)` on top of
  `work/try1.npz`.
