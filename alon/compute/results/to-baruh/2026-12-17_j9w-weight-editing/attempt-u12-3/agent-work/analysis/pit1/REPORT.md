# pit1: the first pit (level x 1104-1135) in calls 000 and 001

Analyst: pit1. Data: call 001 (weights `work/try1.npz`, trace, `work/cache/feat_001.npz`) and call 000. Everything is
offline: no `mario_tool.py` scoring, no game play, no fitting or weight search. Scripts, text outputs, PNGs and
candidate networks are in `work/analysis/pit1/`, and every number below can be traced to one of those files.

## 0. Bottom line

1. **Who crosses.** 19 games reach x 1000: 14 in call 001 and 5 in call 000. Call-000 ep 9 is the same game as
   call-001 ep 9 (identical decisions), so there are 18 distinct games. 12 of them cross and 6 die at the pit.
   - **Crossers.** Nine "normal" crossings follow one recipe:
     - land from the pipe-4 jump at x 987-1003 with A released, either in the descent or on the first ground row;
     - press from the ground at x 1000-1026, at 10-12 px/decision;
     - hold A for 6-7 decisions, reaching the apex (feet row 42) at x ~1084-1101 above the pit;
     - land at x ~1155-1170.
     Three more games are "rescued" crossings: a late take-off from the ground at x 1091-1098.
   - **Deaths.** Five of the 6 deaths are the A-held trap. Mario stands on the ground in x 1029-1110 with A still held,
     so no take-off is possible. The sixth death (call-001 ep 5) comes from a random L* that cut a normal take-off.
2. **How the trap forms (4 of 5 trap deaths, and 2 of the 3 rescued games).**
   - At the pipe-4 landing (x 973-992) the net presses at once. R+A+B beats R+B there by only 0.12-0.69.
   - At ascent decision 2-3 (x 980-1002) the net's place-coded R+B wins by 2.5-6.4 and cuts the jump.
   - During the short hop's descent (x 1007-1035) the place-coded take-off cue presses A again in the air.
   - A is then held into the landing at x 1029-1073.
   Ep 18 gets trapped the same way after a very high jump.
3. **Two outcomes once trapped.** In these 5 games, which one happens tracked Mario's screen position m (section 2).
   - **Run-in** (call-001 ep 7, call-000 ep 26; m 115). R+A+B is held on every ground row to the edge, leading R+B by
     1.6-12.0.
   - **Braking** (call-001 eps 6, 16, 18; m 122-129). The first L / L+A row (x 1081-1093) does release A, but the net
     then picks L again instead of pressing. Ep 8 (same pattern) survived only because it pressed at x 1098.
   - Presses from the ground at x 1091-1098 cleared the pit 3 of 3 times. The L+A press at x 1105 (ep 18) gave no jump.
4. **Is the braking learned from the pit?** Partly (section 2).
   - The L preference comes from units that ramp up as the pit approaches:
     - u37 is the main driver (L over R+A+B +8.8 on average). It ramps toward both pits and is also active at the level
       start.
     - Others: u447/u230/u20, u370, and the edge units u382/u322/u349.
   - The same units, more strongly, produce the airborne "apex routine" (L+A / noop / L) of the successful jumps at the
     same x. The ground braking is that routine firing while Mario is still standing.
   - Q(L) is still 95-100 at x 1085-1096.
5. **Pit units (section 3).**
   - Pit-1 specific: u370 (AUC 0.87 against the other HIGH rows; silent at pit 2).
   - Both pits: u37 (ramp to 15-20).
   - Edge, on the ground only: u382, u322, u349 (0 until x ~1085, then 3-9).
   - Ground vs air: in the pit-1 approach only u432 separates them (≤ 0.5 in 94% of airborne crosser rows, max 3.8;
     7-13 on the ground), and its level is strongly m-dependent.
   - No hidden unit and no single conv feature isolates "standing at the pit edge".
6. **Proposed edits (section 4).**
   - **P1 (recommended), edge press after a release:** `W9[4,382]` += 1.00 and `W9[7,432]` -= 0.15. On recorded states
     it turns the braking sequence into "brake without A, then press" for eps 16 and 18 (deaths become take-offs at
     x 1093 / 1096) and keeps ep 8's rescue (take-off at x 1091). It changes 40/2569 HIGH rows in call 001 (11 of
     them at the pit) and does not touch any crossing take-off, hold or apex row.
   - **P2 (optional), run-in release:** `W9[3,432]` += 0.20 turns the run-ins (ep 7, call-000 ep 26) into R+B then
     R+A+B, a take-off at x 1050. It has a larger footprint: 72 HIGH rows, of which 22 add a release and 25 remove a
     press, mostly near pipes and at the start. Its margins are thin (0.07 / 0.38), and it conflicts with P1 at ep 8
     x 1091.
   - A third edit is not proposed. The best other levers (u37, u335, u370) reached the same pit rows but changed 91-338
     HIGH rows, including 32-124 at the level start.

## 1. Approach x 950-1150, all games reaching x 1000

**Locator.** `locpit.py` reuses the jump-phase method: registration against the call-000 panorama, then background
subtraction and a Viterbi feet track.
- Pits in the panorama (`p0_pits.py`): sky in rows 74-82 at x 1106-1133 (pit 1) and 1378-1421 (pit 2).
- Validation on the 303 call-000 rows: the scroll S equals jump-phase's `pano.npz` in 303/303 rows, and the feet row
  is within ±1 of `loc.npz` in 303/303. Registration gap to the second-best scroll is ≥ 2.0 everywhere.

**Labels** (`pitcommon.py`):
- G = feet 71-73, or 68.5-73 when static. The feet read 1-3 rows high in front of the hill at x 1030-1075.
- U/D/A = airborne rising / falling / apex. P = feet ≥ 76, i.e. in the pit.

**Montages** (all viewed; red ticks = feet row, yellow = pit edges):
- `m_c1_e6.png`
- `m_c1_deaths.png` (eps 7, 16, 18, 5)
- `m_c1_cross.png` (eps 3, 8, 24)
- `m_c0_pit.png` (call-000 eps 26, 2, 17)

Full per-row tables (pos, x, dx, action, A, press, feet, phase, Q gaps): `p2_table_c1.txt`, `p2_table_c0.txt`.
Events: `p4_mech.txt`.

| game | pipe-4 landing (1st ground decision) | take-off(s): x, speed, A-hold length, apex feet | after | outcome / mechanism |
|---|---|---|---|---|
| c1 e3 | 987 (air press at 978; RB releases) | 1010, v12, 7, 42 | land ~1162 | CROSS (normal) |
| c1 e4 | 993 RB | 1017, v12, 7 (one LA* inside), 42 | | CROSS (normal) |
| c1 e9 = c0 e9 | hop at 957, air press 971, land 982 with A held, RB at 990 | 1000, v10, 7, 42 | land 1156 | CROSS (normal) |
| c1 e10 | 1003 UP* (RB at 991) | 1015, v12, 7, 42 | | CROSS (normal) |
| c1 e11 | 987: RAB argmax replaced by L*; then RB x3 | 1026, v11, 6, 42 | | CROSS (normal; a random action prevented the early press) |
| c1 e12 | 993 RB | 1017, v12, 7, 42 | | CROSS (normal) |
| c1 e24 | 1000 RA (press at once) | 1000, v12, 7, 42 | land 1155 | CROSS (normal) |
| c1 e26 | 1002 RB | 1026, v12, 6, 42 | | CROSS (normal) |
| c0 e12 | 956 L, RB x5 | 1008, v12, 7, 42 | land 1152 | CROSS (normal) |
| c1 e8 | 988 RAB (beats RB by 0.27) | 988, v10, 1 (RB at 999), 58 | air press 1035; lands 1064 with A held; RAB, RAB, LA; L at 1091 releases (v10 → 7); press 1098, v7 | CROSS (rescued; LA in the air at 1110/1116 cut v to 2-3, apex 51, lands 1155) |
| c0 e2 | 975 RAB (0.12) | 975, v7, 2 (RB at 988), 56 | LAB* 1009 in the air; lands 1028 with A held; RAB x4; R* at 1084 releases; press 1096, v12 | CROSS (rescued by a random release; UP* cut the hold to 1 and it still cleared at v12) |
| c0 e17 | high jump (feet 21); air press 1021; R* at 1028 | 1035, v7, 2 (RB*), 49 | lands 1091 with A released (RB at 1077 / 1084); press at once, v7 | CROSS (rescued) |
| c1 e5 | 992 RB | 1004, v12, 3 (cut by L* at 1040), 49 | RA air press 1051; LB, LB in the air 1086/1097 | DIES 1132 (random cut; the jump ends at x ~1107) |
| c1 e6 | 992 RAB (0.69) | 992, v11, 1 (RB at 1002), 58 | air press 1025; lands 1073 with A held; L x3 at 1085/1096/1104 (v 11 → 8 → 5 → 2); LA 1109 too late | DIES 1111 (trap + braking) |
| c1 e7 | 973 RAB (0.45), v7 | 973, v7, 2 (RB at 987), 56 | air press 1008; lands 1029 with A held; RAB on all 7 ground rows 1039-1110 | DIES 1127 (trap, run-in) |
| c1 e16 | 989 A* (random press) | 989, v10, 1 (RB at 999), 57 | air press 1034; lands 1058 with A held; RA, RA, LA; L 1093, L 1101; RB 1106 | DIES 1118 (trap + braking) |
| c1 e18 | very high jump (feet 21 at 977) | none | air press 1017; lands 1031 with A held; RAB/RA x5; L 1085, L 1096; fresh LA at 1105 gives no jump | DIES 1115 (trap + braking) |
| c0 e26 | 973 RAB (0.49), v7 | 973, v7, 2 (RB at 986), 56 | air press 1007; lands 1029 with A held; RAB on all 7 ground rows 1039-1110 | DIES 1122 (trap, run-in) |

**Mechanism counts** (18 distinct games).

| outcome | games | what decides it |
|---|---|---|
| normal crossing | 9 | A released at or after the pipe-4 landing; a full jump from x 1000-1026 |
| rescued crossing | 3 | A trapped or the jump cut; then a release (policy L at 1091; random R* at 1084 / 1028) and a take-off at 1091-1098 |
| death, run-in | 2 | A held from the landing until the edge |
| death, braking | 3 | the first L releases A, the following L does not press |
| death, random cut | 1 | random L* at ascent decision 4 |

**Observations.**
- No death involves a mistimed take-off, apart from ep 18's L+A press at x 1105, which was past the limit. The trapped
  games had no possible take-off in x 1028-1100 (A held, or L chosen after the release), and ep 5's normal take-off
  was cut by a random action.
- Successful ground presses: x 1000-1026 (normal) and x 1091-1098 (late, 3/3). A press at x 1105 failed, and at pit 2
  a press 4 px before the edge (x 1372) also failed. The safe limit is therefore about 6 px before the edge
  (x ≈ 1098).
- At pit 2 (`p11_pit2.txt`) the deaths have the same ingredients:
  - call-001 ep 26: A held on the ground at x 1342-1370;
  - call-001 ep 4: release at 1363, press at 1372 gave no jump;
  - call-001 ep 8: cut hop followed by an air press;
  - call-000 ep 17: air braking L / L+A at 1359-1379 after a take-off at 1323, speed 12 → 7.
  Neither proposed edit changes any pit-2 row.

## 2. Ep 6 (call 001): L at x 1085 / 1096 / 1104

Ep 6 lands at x 1073 with A held (RA), then picks L at 1085 (A released), L at 1096 and L at 1104. Q(L) is 94.6, 95.1
and 69.4. Exact per-unit contributions (`p5_contrib.txt`, call-001 weights; bias L - R+A+B = -0.47):

| x | L - R+A+B | main positive units (for L) | main negative units (for R+A+B) |
|---|---|---|---|
| 1085 | +2.21 | u37 +8.8, u447 +6.6, u230 +4.5, u20 +4.2, u432 +3.6 | u148 -9.4, u446 -8.6, u166 -2.7, u234 -2.6, u471 -2.5 |
| 1096 | +3.84 | u37 +11.5, u447 +5.8, u230 +5.6, u20 +4.1, u382 +3.0 | u446 -8.9, u148 -8.8, u166 -2.9, u471 -2.7 |
| 1104 | +1.43 | u37 +5.1, u382 +5.0, u230 +3.6, u447 +3.4, u349 +3.1, u322 +2.9 | u446 -8.7, u148 -8.4, u471 -2.3, u244 -2.3 |

| x | L - R+B | for L | for R+B |
|---|---|---|---|
| 1085 | +2.50 | u37 +3.7, u305 +2.3, u132 +2.2, u370 +2.0, u79 +1.7 | u446 -6.0, u213 -2.4, u102 -2.1, u148 -2.0 |
| 1096 | +2.38 | u37 +4.9, u370 +3.1, u132 +1.9, u382 +1.9 | u446 -6.2, u102 -2.5, u213 -2.1, u166 -2.1 |
| 1104 | +0.38 | u382 +3.3, u370 +3.0, u37 +2.1, u322 +2.1 | u446 -6.1, u102 -2.2, u148 -1.8 |

Relevant W9 entries (call 001):

| unit | R+A+B | R+B | L | L+A | noop | note |
|---|---|---|---|---|---|---|
| u37 | -0.503 | -0.081 | +0.228 | +0.255 | +0.242 | |
| u382 | -1.330 | -1.017 | -0.429 | -0.296 | | column mean -0.600 |
| u370 | +0.359 | +0.263 | +0.468 | +0.528 | | |

**Answer: yes, it is a response to the pit ahead, but not a "stop before the pit" response.**
- **The drivers are pit features.**
  - u37 ramps with proximity to both pits:
    - pit 1, on the ground, mean per x bin (980-1020 / 1020-1050 / 1050-1075 / 1075-1090): 4.1 / 5.3 / 5.0 / 10.7;
    - pit 2, ground: 1.7 → 17.3; pit 2, air: 0.8 → 20.5.
  - u370 ramps toward pit 1 (ground 3.2 → 14.5).
  - u382 and u322 switch on only within ~15 px of the edge.
  - In ep 6, L - R+A+B climbs from -0.25 (x 1073, RA chosen) to +3.84 at 1096, mainly through u37 (7.9 → 15.7).
- **The same drivers make the successful jumps release at the apex.** In the 21 airborne crosser rows at x 1076-1106,
  L - R+A+B averages +8.46 (u447 +14.8, u37 +11.3, u230 +6.2, u20 +5.3). The 11 ground braking rows average +3.17,
  with the same units (u37 +8.8, u447 +5.6, u230 +4.8, u20 +3.5, u432 +3.0, u382 +2.2) against u148 -9.0 and u446 -8.7.
  The net has no reliable on-the-ground signal here, so the apex routine (release A, ease off) fires while Mario
  stands.
- **The net does not value braking as safety.** Q(L) is 95-100 at x 1085-1096, only ~15 below the airborne crossers
  (110-115). It drops to 69-70 only at x 1101-1104. L leads R+B by just 0.1-3.6.
- **In these games, Mario's screen position separated braking from run-in; the level x did not.**
  - Braking games had m = 122-129; run-in games had m = 115-116.
  - At the same x, u37 is ~5 higher in the braking games: x ~1073: 7.3-9.1 vs 0.8-2.6; x ~1085: 12.1-13.3 vs 6.8-8.4
    (`p7b_m.py`, `p7_rows.txt`).
  - That difference alone (about 0.73 L-vs-R+A+B per unit) separates ep 6 x 1096 (L) from call-000 ep 2 x 1096
    (R+A+B press, u37 5.2).
- **The first L is useful.** It is the only release these trapped games get. Ep 8 (L+A at 1081, L at 1091, R+A+B at
  1098) shows that "brake, then press" works. The failure is the second L.

## 3. Units that fire as the pit approaches; contributions at the critical decisions

**Pit specificity** (`p6_units.txt`). HIGH rows (Qmax > 50), both calls, call-000 ep 9 dropped. "Ahead" means
0 ≤ d ≤ 100 px; 169 pit-1 rows and 72 pit-2 rows, against 4115 other HIGH rows.

| unit | mean: pit 1 ahead / pit 2 ahead / rest | AUC vs rest (pit 1 / pit 2) | profile and meaning |
|---|---|---|---|
| u370 | 7.0 / 0.0 / 1.8 | 0.87 / 0.35 | pit-1 "drop ahead". Ground 0.1 → 3.2 → 6.5 → 7.3 → 11.3 → 14.5 → 13.4 (940-1110); air 3.9 → 10.5. Also pipe-3/4 tops and x 0-100 |
| u213 | 11.0 / 3.9 / 5.3 | 0.83 / 0.41 | pit-1 only |
| u181 | 17.4 / 12.9 / 8.3 | 0.82 / 0.70 | |
| u153 | 8.9 / 4.0 / 3.0 | 0.76 / 0.63 | take-off zone 980-1075 (~9-13), 0 at x ≥ 1090 |
| u37 | 8.4 / 8.2 / 5.2 | 0.68 / 0.61 | ramps to 15-20 at d ≈ 10-30 for both pits; also 6-13 at x 0-200 |
| u382, u322, u349 | ground at 1075-1090 / 1090-1100 / 1100-1110 | | u382 0.8 / 3.1 / 5.3; u322 0.8 / 4.1 / 6.5; u349 0.6 / 2.5 / 2.5. About 0 in airborne crosser rows; LOW/MID pipe units (u322, u349 on in 100% of LOW rows) |
| u397 | | | on while falling in (1.4-6.4 at x ≥ 1090) |
| off ahead of pit 1 | u273 0.0 vs 5.5, u162 7.0 vs 13.5, also u129, u93, u228 | 0.22-0.32 | |

**Ground vs air** (`p8_sep.txt`).
- u432 is 0.0-1.8 on the crossers' ground take-off rows (x 990-1026). On airborne crosser rows at 1029-1110 it is
  ≤ 0.5 in 94% (max 3.8), and in the pipe-4 descent ≤ 2.1 (`p18_check.py`). On the ground at x ≥ 1028 it is 7-13 when
  m = 115 but only 2-7 when m = 123-129.
- u137 and u335 are ground-leaning but weaker.
- Conv features (`p15_feat.txt`): the best single feature for "standing ≤ 14 px from the edge" is f2643 (channel 53,
  grid row 6 col 4, the gap position). It exceeds the other groups' 99th percentile on only 45% of the 11 edge rows.
  A hand-made W7 "ground at the edge" unit is therefore not available from a single feature.

**Per-unit contributions, crossings vs deaths** (group means, `p5_contrib.txt`). Every decision is a balance of the
same large terms:
- for R+A+B: the tonic u148 / u446 plus the running units u132, u305, u79;
- against A: the running units u447, u230, u20, u102, and u37.

| decision | rows | chosen vs alternative (range) | largest terms |
|---|---|---|---|
| crossers' ground take-off, x 1000-1026 | 9 | R+A+B over R+B +0.41..+4.31 | u148 +7.1, u132 +4.8, u305 +2.8, u79 +2.6 vs u102 -4.4, u230 -3.4, u447 -3.3 |
| deaths' early press at the pipe-4 landing, x 973-992 | 6 | R+A+B over R+B +0.12..+0.69 | u148 +8.4, u132 +5.2, u305 +4.8, u446 +3.1, u15 +2.7 vs u447 -8.0, u230 -6.3, u20 -4.9 |
| crossers' release at landing, x 987-1002 | 6 | R+B over R+A+B +0.77..+5.41 | the same terms with the opposite balance: u447 +8.3, u230 +6.0, u20 +4.9 vs u148 -7.8 |
| deaths' cut at ascent 2-3, x 980-1002 | 6 | R+B over R+A+B +2.55..+6.39 | u447 +8.3, u230 +5.9, u102 +4.6, u20 +4.5 vs u148 -7.8, u132 -4.7 |
| crossers' hold at ascent 2, x 1012-1038 | 8 | A action over R+B +2.06..+3.88 | u132 +6.1, u148 +4.8, u79 +3.3, u153 +3.2 vs u267 -3.9, u102 -3.6 |
| deaths' air press in the hop descent, x 1007-1035 | 6 | R+A+B over R+B +0.33..+2.37 | u148 +8.1, u132 +4.7 vs u447 -5.0, u102 -4.5, u339 -3.5, u70 -3.0 |
| ground run-in with A held, x 1030-1110 | 28 | R+A+B over R+B +1.50..+12.03 | u148 +7.4, u132 +3.8, u446 +2.7 vs u447 -3.3, u102 -2.7, u432 -2.4, u37 -2.0 |
| ground braking, x 1081-1105 | 11 | L over R+A+B +0.34..+7.77 | see section 2 |
| edge presses (c1 e8 1098, c0 e2 1096, c0 e17 1091) | 3 | R+A+B over L +2.8..+12.3 | u446 +8.6, u148 +8.5, u244 +2.8, u463 +2.8 vs u349 -5.3, u432 -3.4, u322 -3.2, u37 -2.9; u37 is only 0-6.6 here |

**Conclusion.** Crossings and deaths are not separated by different units. They differ in where Mario is vertically
(and in m) when the place-coded sequence runs: release ~990 → press ~1000-1026 → hold → apex release ~1085-1100.
Deaths are Mario being in the air or on the ground at the wrong point of that script, combined with the invisible
A latch.

## 4. Proposed hand edits (on top of try1) and their offline effect

**Evaluator** (`evalpit.py`).
- Exact float32 hidden for all 13053 + 4452 rebuilt rows. The reference is the try1 argmax on the same rows; the
  empty edit gives 0 changes.
- Regimes use the try1 Qmax: LOW ≤ 5, MID 5-50, HIGH > 50. Call-000 LOW is therefore 6870 rows, not the 10526 of the
  base net.
- A-consequences use the recorded previous action as the A state.
- **Exact replay.** On the ground, R+B vs R+A+B, and L vs L+A, produce the same motion. They differ only in the A
  latch. So for the trap and braking sequences the recorded next state stays valid after such a change, up to the
  first take-off.
- Candidate files from `make_cands.py` are float32, only the listed 9.weight entries differ, and the protected layers
  equal base. `verify_cands.py` re-checks the key rows with `forward()`.

### P1 (recommended): "brake without A, then press at the edge" (2 entries)

| entry | before | after | change |
|---|---|---|---|
| `9.weight[4,382]` (R+A+B, u382) | -1.3300 | -0.3300 | +1.00 |
| `9.weight[7,432]` (L+A, u432) | -0.1635 | -0.3135 | -0.15 |

File: `cand_P1_edgepress.npz`.

**Reasoning.**
- The braking games need the first braking row to be a release (L, not L+A) and the next row to press.
- **L+A part.** u432 is on in all braking rows (4.5-7.3). It is about 0 in the air (pipe-4 descent ≤ 2.1, crossers
  94% ≤ 0.5) and 0 at pit 2. Lowering L+A can only change rows where L+A was the argmax. Sizes needed: ep 16 x 1082
  needs L+A below L+B (0.37 at u432 4.5, so > 0.08); ep 8 x 1081 needs 0.07 at 7.3.
- **u382 part.** u382 is the rare "obstacle edge just ahead" unit (HIGH: 10% on, mean 0.27). At the A-held first
  braking rows it is 0 (ep 6 x 1085) or 0.6 (ep 18 x 1085); at the rows that should press it is 1.3-3.3.
  - Its R+A+B entry is the most negative in its column (it is the pipe-2 retreat unit). +1.00 leaves it slightly
    pro-R+A+B: centred +0.19.
  - Windows from the margins: ep 18 x 1096 needs > 0.90 (2.60 at 2.9); ep 16 x 1093 needs > 0.57; ep 8 x 1091 needs
    > 0.58.
  - The A-held rows that must stay L tolerate up to 6.0 (ep 18 x 1085; ep 6 x 1085 has u382 = 0).

**Pit-1 replay** (`e3_cand_D.txt`, `p17_margins.py`).

| game | new sequence | margin | outcome on recorded states |
|---|---|---|---|
| c1 ep 8 | L at 1081 (release, same motion as L+A) → R+A+B at 1091 | press wins by 0.54 | take-off at 1091 instead of 1098; it crossed before too |
| c1 ep 16 | L+B at 1082 → R+A+B at 1093 | press wins by 0.96 | death → take-off at 1093, v ~8, like ep 8's 1098 / v7 |
| c1 ep 18 | L at 1085 (unchanged) → R+A+B at 1096 | press wins by 0.33 | death → take-off at 1096, v 9-11, like call-000 ep 2's 1096 / v12 |

- The L+B for L+A swap in ep 16 is near-exact: B is held during the skid instead of A.
- At the release rows a non-A action wins by 0.08 (ep 8 x 1081, against A) and by 0.20 (ep 16 x 1082).
- **Not fixed.**
  - Ep 6: L at 1096 is still ahead by 0.55; its press comes only at 1104, too late.
  - Ep 7 and call-000 ep 26 (run-ins) and ep 5 (random cut).
- **Untouched.** No crosser's take-off, ascent, apex or descent row at pit 1 changes (`pit-1 critical rows` in
  `e3_cand_D.txt`). No pit-2 row changes.

**Offline effect**, changed rows (try1 → P1):

| call | LOW | MID | HIGH | all |
|---|---|---|---|---|
| 001 | 7/458 (L+A+B → R+A+B) | 54/1425 (A → R+A+B 19, L+A+B → R+A+B 12, R+B → R+A+B 6) | 40/2569 | 101/4452 |
| 000 | 31/6870 (L+A+B / L+A → R+A+B 28) | 57/4203 | 25/1980 | 113/13053 |

- **A-button consequences.**
  - HIGH, call 001: press added 14, release removed 11, same A state 12, release added 2, press removed 1. Two of the
    "release removed" rows (e8 x 1091, e16 x 1093) are really presses: the A state is taken from the recorded previous
    action, but under P1 the previous row already releases.
  - HIGH, call 000: press added 9, release removed 8, same A state 8.
  - MID: mostly the same A state (A / L+A+B gain right+B).
- **Changed call-001 HIGH rows (Qmax > 50)**, as old → new action, with [A consequence] where it changes; full list
  with gaps in `e3_cand_D.txt`.
  - Pit 1 (11 rows):
    - e8: x 1081 LA→L [release], x 1091 L→RAB [press];
    - e16: x 1082 LA→LB [release], x 1093 L→RAB [press], x 1101 L→RAB;
    - e18: x 1096 L→RAB [press], x 1105 LA→L;
    - e6: x 1104 L→RAB (late);
    - already falling: e5 x 1097 / 1107 (LB/LA → RAB), e7 x 1122 (RB → RAB).
  - Pipe-2 approach, x 516-560 (20 rows):
    - A/RA → RAB, 11 rows: e1 526, e6 525, e12 540/551, e13 526, e14 551, e22 549, e23 525, e25 560, e27 527/550;
    - RB → RAB press added on the ground, 5 rows: e14 527, e15 527, e19 517, e25 524/536 (inside the usual 509-560
      press range);
    - RB → RAB release removed, 4 rows: e0 516, e8 538, e9 520, e27 539. Call-000 labels: e9 520 is on the ground,
      a possible new trap.
  - Pipe 1, x 414-422: e3 414 and e5 416 (LB → RAB, release removed), e5 422 (LB → RAB, press added).
  - Pipe 4: e5 830, e9 834, e15 831 (UP/LB → RAB).
  - Start: e26 x 57 / 67 and e10 x 138 (RB → RAB, press added).
  - Call 000: 25 rows, same zones (`e3_cand_D.txt`).
- **Risks.**
  - Thin margins: 0.33 for ep 18; the release at ep 8 x 1081 depends on L beating A by 0.08.
  - 8 new A-holds outside the pit: 4 at the pipe-2 approach, 2 at pipe 1, 2 at pipe 4.
  - The braking pattern appears only in m ≈ 122-129 states.
  - After a take-off at x 1091-1096 the hold behaviour is not replayed. The 3 recorded edge take-offs all cleared.

### P2 (optional): "release before the edge" for the run-in (1 entry)

| entry | before | after | change |
|---|---|---|---|
| `9.weight[3,432]` (R+B, u432) | -0.3453 | -0.1453 | +0.20 |

File: `cand_P2_runin.npz`.

**Reasoning.**
- u432 is the only unit that is on for the trapped ground rows (7-13 in the m ≈ 115 run-ins) while staying low for
  the crossers: ≤ 1.8 on their take-off rows, and on airborne rows 94% ≤ 0.5 (max 3.8).
- Raising R+B by 0.2 × u432 makes the first trapped ground row a release. The net's own large R+A+B lead at the next
  row (+0.80 / +1.34 after the edit) then gives the press.
- Size: the release needs > 0.16 (ep 7 x 1039: 1.64 at 10.1) and > 0.19 (call-000 ep 26: 2.04 at 10.5). LOW
  stability allows less than about 0.22: in call 001 the LOW flips to R+B are 3% at 0.20 and 35% at 0.30.

**Pit-1 replay** (exact). Ep 7 and call-000 ep 26: R+B at 1039, then R+A+B at 1050, i.e. a take-off at x 1050 at
12 px/decision, 54 px before the edge. The margins are 0.38 and 0.07. Nothing else at the pit changes except ep 8
x 1091 (L → R+B) and ep 6 x 1104 / ep 16 x 1101 (L → R+B, too late anyway).

**Offline effect**, changed rows (try1 → P2):

| call | LOW | MID | HIGH | all |
|---|---|---|---|---|
| 001 | 14/458 (13 release added: RAB / LAB → RB at pipe-4 / pipe-3 / pit stalls) | 33/1425 (22 release added) | 72/2569 | 119/4452 |
| 000 | 6/6870 | 37/4203 | 60/1980 | 103/13053 |

- **A-button consequences**, HIGH: call 001 press removed 25, release added 22, same A state 25; call 000 press
  removed 22, release added 17, same 21.
- **Changed HIGH rows by zone** (`e2_cand_A.txt`; per-row list in the file):
  - Start, 23 rows: noop → R+B 16 (same A state) and R+A+B → R+B 6 (press removed).
  - Pipes, x 465-551 and 801-843, 43 rows in call 001. With call-000 labels: descending releases and air presses
    removed (helpful against the trap) and A-held ground releases. Over start and pipes together, call-000 HIGH also
    has 12 delayed ground presses: 5 at the start (x 82-139) and 7 at x 465-531 / 823. Two rising rows are cut
    (call-000 e12 x 836, e22 x 137).
  - Pit 1: 5 rows.
- **Interaction with P1.** At ep 8 x 1091 R+B beats P1's press by 0.21 (`cand_P1P2.npz`). Ep 8 would then release
  without braking and press about one row later (x ~1101, at the take-off limit). P1+P2 together: call 001 HIGH
  93/2569, MID 73, LOW 21 (`e3_cand_AD.txt`).

### Evaluated and not proposed

| candidate | effect at the pit | why not |
|---|---|---|
| u37: R+A+B +0.23, L+A -0.08 (`e1_u37.txt`) | presses at the same braking rows as P1 | changes 338/2569 (call 001) and 257/1980 (call 000) HIGH rows; 124 of them at the level start, where u37 = 6-13 |
| u335: R+A+B +0.40 with the L+A fix | same | 106 HIGH, with 29-32 releases removed near pipes |
| u370: R+A+B +0.19 with the L+A fix | same | 91 HIGH, 41 at the start |
| any edit that only removes braking (L) | | the first L is the only release these games get. Without a release the next best action is RA / A (A held) or R / R+B (no press), so braking deaths turn into run-ins. Ep 8 would lose its rescue |
| a ground-at-the-edge W7 unit | | no single conv feature separates such rows (best 45%); a multi-feature unit would need fitting |

## 5. Caveats

- **Offline only.** These are argmax changes on recorded states. Replays are exact only until the first take-off or
  the first change of motion, so none of this is a score prediction.
- **Small samples.** 18 distinct games reach x 1000; 6 die at pit 1; the take-off limit (~1100) rests on 4 presses.
- **Thin margins.** The windows for P1 / P2 come from 2-4 rows each, and the margins after the edit are 0.07-0.96.
  Unseen games will vary.
- **Screen position.** m (Mario's screen x) strongly changes u37 / u432 at a given level x, and with it which failure
  pattern a trapped game follows.
- **Labels.** Feet can read 1-3 rows high in front of the hill (x 1030-1075); a static-feet tolerance handles this.
  Call-001 phases exist only for x 880-1460.
- **Duplicate rows.** Many call-000 changed rows duplicate call-001 rows, because the two calls share game prefixes
  (the start and the pipe-2 approach).

## 6. Files (`work/analysis/pit1/`)

- **Locator and labels:** `locpit.py` → `loc_pit.npz`; `pitcommon.py`, `pitcommon2.py`; `p0_pits.py`.
- **Tables:** `p2_table.py` (`p2_table_c1/c0.txt`), `p4_mech.py` (`p4_mech.txt`), `p11_pit2.py` (`p11_pit2.txt`),
  `p10_qrows.py` (`p10_qrows.txt`), `p7_rows.py` (`p7_rows.txt`), `p7b_m.py`, `p8_sep.py` (`p8_sep.txt`).
- **Units:** `p3_hidden.py` (`hid_c1.npz`: exact call-001 hidden), `p5_groups.py`, `p5_contrib.py`
  (`p5_contrib.txt`), `p6_units.py` (`p6_units.txt`), `p9_cols.py` (`p9_cols.txt`), `p12_room.py` (call-000 numbers
  there use base W9), `p13_xprof.py` (`p13_xprof.txt`), `p15_feat.py` (`p15_feat.txt`).
- **Edits:** `evalpit.py`, `e0_null.py`, `e1_u37.py` / `.txt`, `e2_cands.py` (`e2_cand_A/B/C.txt`), `e3_cands.py`
  (`e3_cand_D.txt`, `e3_cand_AD.txt`), `p14_zones.py`, `p16_mid.py` (`p16_mid.txt`), `p17_margins.py`,
  `p18_check.py`, `make_cands.py`, `verify_cands.py`.
- **Candidates:** `cand_P1_edgepress.npz`, `cand_P2_runin.npz`, `cand_P1P2.npz`.
- **Montages:** `m_c1_e6.png`, `m_c1_deaths.png`, `m_c1_cross.png`, `m_c0_pit.png`, built with `mont.py` and
  `font.py` (copy of synthesis').
