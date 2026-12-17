# Goomba pairs on open ground: why Mario never jumps, when a jump would work, and what an edit can do

Area: `work/analysis/pairs/`. Data: `log/calls/000`-`003` (traces, results), the state tables `state_000`-`003.npz`, and exact
offline forward passes of the step-2 network (`work/try2.npz`) on every recorded observation with 4 recorded pictures
(calls 0-3: 13 053 + 3 391 + 3 864 + 2 621 rows; `a05_cache.py`).
- Exactness check, call 2 (played by step 2): max |Q - recorded| 5.0e-5, argmax agreement 100 %.
- Call 3 was played by try3a (step 2 with Left -5). Its recorded Q differ from step 2 by exactly 5.0 on the Left
  actions; argmax agreement with step 2 is 90.5 %.

Constraints followed:
- `mario_tool.py` was never run.
- Nothing was fitted or searched.
- All files are in this folder.
- Every candidate is built on `work/try2.npz` and replayed against it.

Scripts are listed in section 9.

Notation:
- dc1 / dc2: centre distance from Mario (x_before + 8) to the first / second Goomba ahead, in level px, measured in the
  picture of the decision.
- "window": the take-off window derived in section 3.
- a_pref: best A action minus best non-A action.
- gapX: Q[greedy] - Q[X].

## 0. Short answer

1. **The post-pit-2 pair is a systematic "no enemy reflex" death, not bad luck.**
   - 14 games crossed pit 2 in calls 0-3. 11 died at the pair (x 1518-1528) and 3 passed.
   - All 3 passes were luck:
     - c0 e2: a random R+A+B at x 1499.
     - c2 e21: a greedy L+A at x 1498 with a_pref +0.95. The other ground arrivals had a_pref -1.5 … -3.4 at x
       1494-1504.
     - c2 e24: a 1-decision hop at x 1471 bonked the mid brick, fell onto Goomba 1 and stomped both Goombas.
   - 8 of the 11 deaths ran on the ground at full speed (12 px/decision) with A **released** (can jump) through the whole
     approach and chose R+B (a_pref -1.5 … -8.6), then noop at dc1 13-30.
   - The other 3 were in the air at the window after an earlier hop (two hops were started by random actions; one was c1
     e5's own L-steered jump).
   - So these are not F2 deaths. The network simply does not jump.
2. **Geometry** (section 3; model checked against all 3 recorded passes).
   - The pair walks left at 2.5 px/decision. The Goombas spawn with the camera, so their position is a fixed function of
     Mario's x: dc1 = 38 - 1.21·(x - 1498). Over 90 rows of the 14 arrivals the residual has median +1.4 px, 90 % are
     within ±4.4 px and all within ±6.6 px (`a26_dc_vs_x.py`).
   - The mid-height brick at x 1504-1519 cuts the possible take-off points:

     | take-off x0 (dc1) | outcome |
     |---|---|
     | ≤ 1446, with A held ≥ 5 decisions | flies over the brick and both Goombas (marginal: 0-4 px above the brick's corner) |
     | 1450-1466 (dc1 77-96) | runs into the brick's left face |
     | 1470-1485 (dc1 55-72) | bonks the brick from below and falls onto Goomba 1 (stomp likely; c2 e24) |
     | **1490-1504 (dc1 31-48)** | **clean window: any hold clears both** (hold 1 lands on Goomba 2 = stomp, hold ≥ 2 flies over) |
     | ≥ 1506 (dc1 ≤ 28) | rises into Goomba 1 |

   - The clean window is 15 px wide, about 1.25 decisions. Every ground arrival had at least one ground decision inside
     it with A released.
3. **What the network sees** (section 4).
   - **Unit 122**, the network's own "Goomba ahead on the ground" unit:
     - It responds only from dc1 ≈ 40 down (pre-activation +5 at dc1 28-40, -4.5 at 40-52).
     - At the first Goomba it is 2.5-6 times stronger: 21-29 at the same distances.
   - **Unit 26**, the other Goomba unit, does not respond to this pair at all. A plausible reason, not tested: the pair
     walks in front of the big hill, while the first Goomba is seen against open background.
   - **What does respond is the running family.** 429, 447, 79, 339 and 166 double as the pair approaches (e.g. 447: 16 → 44).
     The effect:
     - 447's R+A+B veto grows from about -9 to -19, so R+A+B ends 3.3-15.9 below the greedy action in the window;
     - L+A (a left jump) rises to about 0 (a_pref -0.44 on average at dc1 20-45).
     - So the only "reflex" is a late left jump. It came early enough only once (c2 e21).
   - **No thresholded copy gives a clean trigger.**
     - Best units: 486 has 13 % of the window rows above its maximum elsewhere. 421 has 16 % above its maximum on
       can-jump ground rows elsewhere, but 0 % above its maximum in the air.
     - Every Goomba-proximity unit is stronger at the first Goomba and fires in the air in the gap-3-4 descents.
     - Every scenery unit that peaks here also peaks in the pit-2 run-up, the mid-block area or after pipe 4.
4. **F2 risk** (section 5).
   - No unit separates ground from air in this zone.
   - A jump vote in the window therefore also presses A in the air near the pair.
   - Within the zone this is mostly harmless, because a Mario who is in the air at x 1490-1505 already lands too late
     (dc1 13-27). It is a real cost in the gap-3-4 descents.
5. **Gap-3-4 pair (games 15 and 28, calls 1-2) and x ≈ 1800 (c0 e2).** No jump trigger can fix these.
   - Games 15/28: Mario leaves the pipe-3 top steering **left** (L+A ×3-4, speed 12 → 4-6). He lands with A released
     at dc1 30 (e15) and 19 (e28), right in front of the pair. A jump is then too late or marginal.
   - Without the braking, the pipe-3 descent passes over the pair. In call 3 (no Left at all), 8 of 9 games that entered
     the gap crossed it. In call 2, 12 of 19 did.
   - x ≈ 1800 (c0 e2) is F2: A was pressed while falling at 1713 and Mario landed holding A. c2 e24 passed that pair with
     a hop at dc1 ≈ 48 and a stomp.
6. **Candidates** (section 7; all on try2, all replayed on calls 0-3 against step 2).

   | candidate | edit | in-window jumps at the 11 recorded pair deaths | changes per call (non-random) | verdict |
   |---|---|---|---|---|
   | **`cand_pair122a.npz`** | `9.weight[A,122] += 0.6` (unit 122 votes "jump" with A = jump without direction, which keeps 12 px/decision); `9.weight[R+B,10] += 8.0` (protects step 2's first-Goomba release) | c2 e10, c2 e26, c3 e6, c3 e23, plus c2 e6 borderline at dc1 30; c2 e21's own jump kept (now without braking) | 77 / 76 / 95 / 46, mostly gap-3-4 descents (L+A → A) and first-Goomba death games | **moderate** (low end): the best available, worth a trial call; not a narrow edit. |
   | `cand_pair122a_copy.npz` | the same function in dead units 8 and 9 (copies of 122 at threshold 0 and of 139 at threshold 12); units 10 and 122 untouched | identical (max \|dQ\| 1.5e-5, 0 argmax differences) | identical | use instead of the compact form if unit 10's column must stay as in step 2 |
   | `cand_pair122j.npz` | unit 8 = copy of 122 → R+A+B +1.0; unit 9 protection | c2 e26, c3 e6, c3 e23 | 54 / 63 / 81 / 28 | weak; dominated by 122a |
   | `cand_pair122.npz` | as 122j plus Left −1.0 | the same 3 | 61 / 69 / 89 / 33 | **do not use**: removes c2 e21's successful L+A jump |

   - `cand_pair122a` keeps every step-1/2 pivot except one EDGE-unit row at x 1844 (c2 e24, in the air past the 1800 pair).
   - It cuts no early ascent anywhere, and the mid-block and pit-2 pivots are unchanged.
   - Its largest side effect is in the gap-3-4 descents: where a Goomba is near (122 > 0), L+A braking becomes A (no
     braking), and in 3-11 rows per call A is pressed late in the descent. The first is what call 3
     suggests helps; the second is F2 (landing with A held, then a pipe-4 base wait).
   - Expected effect: about 3-4 of every 10 pair arrivals survive, each worth about +130 … +430 px. The gap-3-4 effect
     is probably positive but unverified, and almost every game that reaches the gap is re-rolled there.

## 1. Data, tools and checks

**Caches.**
- `a05_cache.py` stores the exact step-2 Q, hidden activations and Linear-7 pre-activations for every valid row of calls
  0-3 (`cache_CALL.npz`).
- Live units have identical rows in base, try1 and try2, so their activations are the same function in every call.

**Goomba detector** (`goomba.py`). The Goombas walk in front of the big hill (x 1545-1606). The sky-map detector of the
late area cannot see them there (late report, section 1). Two features find them instead:
- in the 84×84 picture a walking Goomba shows a bright body (grey ≥ 150) in rows 69-72 and dark feet (≤ 60) in rows
  71-73, a few columns apart;
- hill spots are dark but sit at rows ≤ 69, and bushes are bright but have no dark feet.

Checks:
- Raw pixel dumps (`a03_pix.py`): c2 e6 s212 and s214, c2 e21 s219.
- Picture sheets with the detected centres ticked (`img/takeoff_window.png`): all 15 window frames line up.
- Per-decision tracks: dc1 shrinks by 14.5 ± 2 px per decision at full speed (12 + 2.5), and Goomba 2 stays 22-25 px
  behind Goomba 1.
- Detection is off by up to one column (3 px), and occasionally one Goomba is missed when Mario overlaps it.
- `dc_all.npz` holds dc1/dc2 for every valid row of calls 0-3 (used by the replay tools).

**State table caveat.** Beyond x 1300 `on_ground` is less reliable (state README). Following the pits analyst, "ground"
here means `on_ground` or feet row 70-74 while not rising.

**Jump trajectories** (`a08_jump_traj.py`, all calls). Median feet row per decision after recorded full-speed ground
take-offs:

| hold | decisions to landing | feet rows from k = 0 |
|---|---|---|
| 1 | 6 | 72, 68, 61, **58**, 59, 65, 72 |
| 3 | 9 | 73, 68, 61, 55, 50, **49**, 53, 60, 67, 73 |
| full (8+) | 13 | 72, 68, 61, 55, 50, 46, 44, **43**, 43, 47, 54, 61, 68, 72 |

These match the pits report.

**Take-off with A alone** (`a23_a_takeoffs.py`): 46 recorded ground take-offs at full speed used action A (no
direction). Median dx is 12, 12, 12, 12 and the feet rows are 72, 68, 61, 55, 50, the same as R+A+B (n 307). A jump
without direction keeps the running speed.

## 2. Every arrival at the post-pit-2 pair (calls 0-3)

Sources:
- `out_a04_arrivals.txt` (every decision x 1424-1600: speed, feet row, A held in the previous decision, action,
  greedy, a_pref, gaps, Goomba distances);
- `out_a25_arrivals.txt` (the window decisions with the step-2 gaps of R+A+B, R+A and A, and pre122);
- `out_a07_unit_rows.txt` (14 candidate units along every arrival).

Pictures:
- `img/c2e6_end.png` and `img/c2e6_endz.png`: a typical death;
- `img/takeoff_window.png`: the window decision of 15 arrivals;
- `img/c0e2_pass.png`, `img/c2e21_pass.png`, `img/c2e24_pass.png`: the 3 passes.

**What all arrivals share.**
- Mario lands from the pit-2 jump at x 1426-1456 (c3 e15: 1474) at full speed and runs at 12 px/decision.
- The pair is first detected at dc1 103-122 (x 1438-1450).
- dc1 at a given x is nearly the same in every game: 1474 → 65-71, 1486 → 50-56, 1498 → 36-41, 1510 → 24-27. Against
  dc1 = 38 − 1.21·(x − 1498), 90 % of the rows are within ±4.4 px (`out_a26_dc_vs_x.txt`).

Window decisions per arrival. "Gap" is how far R+A+B / A lies below the step-2 greedy action. Every ground row listed
had A released in the previous decision.

| game | window decisions (x, dc1: greedy, a_pref, gap RAB / gap A, pre122) | what happened | end |
|---|---|---|---|
| c2 e6 | 1494, 45: RB −1.96, 14.8 / 2.9, −4.1 · 1506, 30: N −0.42, 15.9 / 2.8, +8.0 | ran on, random `up` at 1518 | died 1527 |
| c2 e10 | 1492, 49: RB −4.99, 9.5 / 5.3, −12.9 · 1504, 34: N −1.51, 9.9 / 1.8, +3.5 | ran on | died 1525 |
| c2 e26 | 1486, 51: RB −4.19 · 1498, 41: RB −2.48, 6.3 / 2.8, +7.2 | ran on | died 1522 |
| c3 e2 | 1491, 53: RB −2.17 · 1503, 38: RB −2.26, 6.8 / 2.3, −3.4 | step 2 would pick L+A at 1515 (dc1 21, too late) | died 1527 |
| c3 e6 | 1491, 50: RB −3.25, 3.3 / 4.1, +3.8 · 1503, 35: RB −1.89, 6.0 / 3.1, +7.1 | L+A at 1515 (dc1 19) | died 1527 |
| c3 e13 | 1487, 50: RB −3.36 · 1499, 37: RB −2.46, 7.3 / 2.5, +1.3 | noop | died 1523 |
| c3 e15 | 1486, 56: RB −4.72 · 1497, 43: RB −1.69, 7.4 / 1.7, −4.4 | L+A at 1509 (dc1 26) | died 1526 |
| c3 e23 | 1486, 50: RB −2.76 · 1498, 38: RB −3.37, 3.4 / 4.3, +8.7 | L+A at 1510 (dc1 24) | died 1521 |
| c2 e11 | in the air: random L+A hop at 1465, falling at 1487-1498 | landed at 1510 (dc1 24) with A released, noop | died 1526 |
| c3 e0 | in the air: random R+A hop at 1450, falling at 1486-1510 | landed at 1522 (dc1 13) | died 1528 |
| c1 e5 | in the air: own jump at the landing frame (1442), then L, L+A, random R+A, L+A, L+A (speed 12 → 8) | came down at dc1 19 | died 1518 |
| **c0 e2** | ground 1475-1487 RB (a_pref −4); **random R+A+B at 1499 (dc1 37)**, then L+A, L+A | flew over both, landed ≈ 1575 | passed (died 1792, F2) |
| **c2 e21** | ground 1474-1486 RB; **greedy L+A at 1498 (dc1 36, a_pref +0.95)**, held 3 (speed 12 → 9 → 8 → 7) | flew over both, landed ≈ 1569 | passed (died 1659) |
| **c2 e24** | **greedy R+A+B at 1471 (dc1 70, a_pref +0.15)**, released at k1 | head hit the mid brick at x ≈ 1500 (coin out at s329), fell onto Goomba 1 (stomp at ≈ 1530), bounced, stomped Goomba 2 | passed (died 1953) |

- qmax falls from about 94-105 at the landing to 77-93 in the window and 69-87 at the last decision. The network
  registers something, but its response is RB/noop and a late L+A preference.
- In call 3, step 2 would have chosen L+A at dc1 19-26 in 5 of 6 arrivals (a_pref +0.17 … +2.40). try3a's Left −5
  blocked it. By the geometry that jump was too late anyway, so the no-Left trial did not cause those deaths.

## 3. Geometry: when does a running jump clear both Goombas?

`a21_geometry.py` (output `out_a21_geometry.txt`).

**Inputs** (all measured):
- the median feet-row trajectories by hold (section 1), interpolated per frame;
- 12 px per decision;
- dc1(x0) from section 2; Goomba 2 23 px behind; both Goombas at −2.5 px per decision;
- level geometry from the late report: mid brick x [1504, 1520), y [144, 160); ground top y 208; Goomba 16 px tall.

**Assumptions:**
- feet y = (row + 1)·240/84 and head = feet − 16;
- head-collision probe at x + 8;
- Goomba contact when the centres are < 12 px apart and the feet are below the Goomba top: moving down = stomp,
  otherwise death.

The probe position and the 12 px contact width come from the data:
- deaths happen during the decision after the last recorded dc1 of 13-25;
- c2 e24 bonks and c2 e21 does not at almost the same x.

**Model check:**
- c2 e24 (x0 1471, hold 1) → BONK at x 1498. Recorded: coin out at s329, x 1495-1507.
- c2 e21 (x0 1498, L+A with dx 12, 9, 8, 7, …) → CLEAR. Recorded: passed.
- c0 e2 (x0 1499, dx 12, 11, 9, 9, …) → CLEAR. Recorded: passed.

Results (full speed):

| take-off x0 | dc1 | hold 1 | hold 2-5 | full hold |
|---|---|---|---|---|
| 1430-1446 | 101-120 | lands in front of the pair | runs into the brick's side (hold 2), lands on the brick (hold 3-4), clears (hold 5) | **clears** (passes 0-4 px above the brick's top-left corner, so marginal) |
| 1450-1466 | 77-96 | runs into the brick's left face | same | same |
| 1470-1485 | 55-72 | bonks the brick at x ≈ 1498 | bonks | bonks |
| 1486-1489 | 50-53 | brick corner (marginal) | | |
| **1490-1504** | **31-48** | **clears G1, lands on G2 = stomp** | **clears both** | **clears both** |
| ≥ 1506 | ≤ 28 | rises into Goomba 1 | rises into Goomba 1 | rises into Goomba 1 |

- **The clean window is x0 1490-1504, dc1 31-48. Any hold works there.**
  - With hold 1 Mario comes down on Goomba 2; that is a stomp, not a death.
  - With a full hold he lands about 150 px later, past both Goombas.
- **A bonk (x0 1470-1485) is not necessarily fatal.** After the bonk Mario falls about 2.5 decisions while the pair walks
  under him, so he lands on Goomba 1 (stomp). c2 e24 survived exactly this way, but it is a single case and depends on
  the bounce meeting Goomba 2.
- **Slower Mario** (Left in the air, dx 7-9): the window moves to smaller dc1, because the closing speed drops from 14.5
  to 9.5-11.5. c2 e21 cleared from dc1 36 with braking.
- **Which window decisions exist.** At full speed one decision covers 14.5 px of dc1, so each arrival has 1-2 ground
  decisions in the window: x ≈ 1491-1504 in all 9 ground arrivals (table in section 2).

## 4. What the network sees as the pair approaches (question 2)

`a12_dc_units.py`, `a14_unit_vs_dc.py`, `a19_decomp.py`, `a09_cover.py`, `a16_window_units.py`, `a13_shared.py`,
`a11_profile.py` (outputs `out_a*.txt`).

### 4.1 Units by distance, compared with the first Goomba and the gap 3-4

Mean pre-activation on the ground, by detected dc1. Below 0 means the unit is inactive. Sample sizes and the other zones
(including the pipe run-ups, under OTHER) are in `out_a14_unit_vs_dc.txt`.

| unit | PAIR dc1 28-40 / 40-52 / 52-70 | first Goomba (G1) 28-40 / 40-52 / 52-70 | gap 3-4 ground 28-40 | notes |
|---|---|---|---|---|
| 122 (Goomba ahead) | **+5.1** / −4.5 / −14.0 | **+28.8 / +26.2 / +17.0** | −15.3 | G1 air 7-11; gap-3-4 air 0-16 (active in the descents) |
| 26 (Goomba 6-15 cols) | −4.3 / −1.4 / −0.1 | +6.2 / +2.4 / −10.0 | −17.8 | no response to the pair |
| 89 (open space) | +8.1 / −1.9 / −9.4 | −35.5 / −28.9 / −10.6 | +0.5 | gap-3-4 air 15-18 |
| 447 (R+A+B veto −0.47) | 39.8 / 31.1 / 25.5 | 13.3 / 15.9 / 17.3 | 3.5 | grows with the pair's approach |
| 421 | 9.0 / 9.3 / 6.5 | −13.7 / −16.8 / −13.4 | −47.7 | also mid-block air and pit-2 falls (up to 32.9) |
| 486 | 8.5 / 13.1 / 12.7 | 0.4 / −0.2 / 1.4 | −1.8 | scenery: also x 950-1050, 1150-1350 |
| 228 | 23.1 / 16.3 / 13.0 | 8.2 / 9.8 / 10.5 | −28.7 | overhead bricks (x 250-400, 1200-1550) |

**What moves Q.** Decomposition of Q[L+A] − Q[R+B] and Q[R+A+B] − Q[R+B] between far rows (dc1 ≥ 60, 29 rows) and
near rows (dc1 20-45, 16 rows), ground with A released:

| | far | near | main contributors to the change |
|---|---|---|---|
| L+A − R+B | −8.61 | −0.44 | 429 (13.6 → 37.9) +7.2; 79 +2.6; 447 +2.3; 132, 427 and 421 about +1.5 each; against: 339 −3.2, 166 −2.4 |
| R+A+B − R+B | −4.52 | −9.10 | 447 −10.0 (20 → 41.5); 339 −5.1; 137 −2.9; for: 343 +2.5, 37 +2.4 (falls off), 148 +1.7 |

So the network does register the pair, through the running family more than through its Goomba units.
- Its learned answer is a left jump (L+A rises to a coin flip at dc1 20-45) and a stronger R+A+B veto.
- In the recorded data the left jump crossed zero early enough only once (c2 e21).

### 4.2 Is there a clean trigger for "pair N-M px ahead, Mario on the ground"?

No. Two scans:
- `a09_cover.py`, target dc1 28-52 on the ground with A released, 15 rows: no unit has more than 13 % of the target rows
  above its maximum over all rows outside x 1424-1545 (486: 2 of 15). The Goomba unit 122 has 0 %.
- `a16_window_units.py`, target = ground decisions at x 1486-1506, 19 rows: the best is 421, with 16 % above its maximum
  on can-jump ground rows elsewhere and 0 % above its air maximum; then 486 at 11 %.

Why each family fails:
- **Goomba units (122, 26, 139).** They are much stronger at the first Goomba than here, so any threshold that admits
  the pair also admits every first-Goomba ground state. That includes step 2's L139a release rows,
  where unit 122 is 14.5-17.2 and the release margin is only 0.98-2.51 (`out_a20_l139a.txt`). An unprotected 122 jump vote
  undoes step 2's first-Goomba fix in games 11 and 16 (`a17_whatif.py`).
- **Scenery units (486, 421, 189, 228).** They peak here because of the overhead bricks. They peak just as much in the
  pit-2 run-up (where step 2's P2OUT deliberately suppresses jumps), around the mid-block group (where a long hold is
  fatal) and after pipe 4 (where hops cause the pit-1 F2 deaths).
- **"Shared with the first-Goomba take-off"** (`a13_shared.py`): no unit is high at both take-offs and low elsewhere
  (best 13 %).
- **A position cue is equivalent to a pair cue here** (the pair's position is a fixed function of x), but no unit
  isolates x 1490-1505 either.

### 4.3 Step-2 units in this zone

`a18_copy_pivots.py`:
- P2OUT (unit 1 = relu(pre189 − 20) → R+B) is active in only 9 pair-zone rows (calls 2-3) and decides 1 (c2 e11 s384, in
  the air: L+A → R+B).
- No other step-1/2 copy acts here. Step 2 neither causes nor prevents these deaths.

## 5. The F2 risk (question 3)

**No ground/air separation.**
- In the pair zone every candidate unit is as active in the air as on the ground.
- Example: 122 at c2 e21 s202-s205, rising over the pair, is 4.6-11.9; at c0 e2 s385-s388 it is 6.0-10.4.
- The network itself has no rising/falling or A-held signal (units report).
- So any jump vote here also presses or holds A in the air near the pair.

**Inside the zone this costs little:**
- **Rising over the pair:** holding longer only helps.
- **Falling onto the pair after a bonk (c2 e24 s330-s331):** A held at the stomp gives a higher bounce.
- **Falling into the window from an earlier hop (c2 e11, c3 e0, c1 e5):** Mario lands at dc1 13-27 whether or not A is
  pressed. A jump from there rises into Goomba 1, so those games are lost either way.
- **The real F2 case would be:** Mario falling into x 1460-1490 and landing with A held at dc1 35-60. No recorded arrival
  did that.

**Outside the zone this is a real cost** (section 7). Unit 122 is active in the gap-3-4 descents, where the vote presses
A late in the descent (feet row ≥ 60, A held at the landing) in 3-11 rows per call: 5, 9, 11 and 3 in calls 0-3.

## 6. Gap-3-4 pair and the pair at x ≈ 1800

### 6.1 Gap 3-4 (games 15 and 28; identical in calls 1 and 2)

Dumps: `out_a10_g34_call2.txt`, `out_a10_g34_call3.txt`. Picture sheets of these deaths: pipezone report
`img/deaths_p34_c1.png`.

**e15.** Leaves the pipe-3 top at x 764 with L+A, L+A, L+A, R+B (dx 10 → 8 → 7 → 6).
- Lands at 805 with A released, Goombas at dc1 30 and 55.
- Then R+B, R+B, up; dies at 838.
- A jump at the landing (dc1 30, speed 8) might just clear. That is the only window decision.

**e28.** L+A ×3 and noop in the descent (dx 9 → 4).
- Lands at 796 with dc1 19: no possible jump.

**What call 3 shows.** Without Left, the descent from pipe 3 keeps 12 px/decision and passes over the pair while still
high:
- c3 e15 s133-s138: feet 43 → 73, Goombas pass under at feet 47-61, landing at 833 with both Goombas behind;
- in all, 8 of 9 games crossed the gap (call 2: 12 of 19).

**So the gap-3-4 pair is a Left-braking problem, not a missing jump.** The fix is "no Left braking in the pipe-3 descent
when Goombas are ahead". A jump trigger at the landing comes too late (dc1 19-30).

### 6.2 x ≈ 1800 (c0 e2)

**F2.** A was pressed while falling at x 1713 (feet 62, a_pref +2.63) and Mario landed at 1727 holding it.
- He then ran R+A+B ×4 into the pair at 1803-1828 (late report section 6.1).

**c2 e24 passed the same pair:**
- a hop at x 1772 (dc1 ≈ 48, A released, R+A+B);
- an A press in the descent and a stomp at ≈ 1810-1820.

No change is proposed here. The candidates leave c0 e2's F2 decisions (s410-s415) unchanged (`out_l30_cand_pair122a.txt`).

## 7. Candidate edits (question 4)

All files are full float32 weight sets built on `work/try2.npz`.
- Protected arrays (0.*, 2.*, 4.*) are bit-identical to `base.npz`; `make_cands.py` asserts this.
- Replays use exact `forward()` on every recorded observation of calls 0-3 against step 2 (`r01_replay.py`; outputs
  `replay_cand_*.txt`).
- Random rows are excluded from the change counts.
- `r02_chain.py` follows each recorded game until the candidate makes the first physical difference
  (`chain_cand_pair122a.txt`). It is exact for call 2 and valid up to the first step-2/recording difference for the
  other calls.

### 7.1 Design and sizes

**Trigger.** The only Goomba-specific signal in this zone is unit 122, at threshold 0: its pre-activation crosses 0 at
dc1 ≈ 40. Its activation in the window rows (`out_a15_need_*.txt`):

| row | dc1 | h122 |
|---|---|---|
| c2 e10 s238 | 34 | 3.5 |
| c2 e21 s201 | 36 | 10.3 |
| c2 e26 s227 | 41 | 7.2 |
| c3 e6 s171 | 50 | 3.8 |
| c3 e6 s172 | 35 | 7.1 |
| c3 e13 s170 | 37 | 1.3 |
| c3 e23 s243 | 38 | 8.7 |
| c2 e6 s213, c2 e10 s237, c3 e2 s188, c3 e15 s224 | 43-49 | 0 |

**Action.**
- R+A+B lies 3.3-15.9 below the greedy action in the window, because of 447's veto. The needed weight per unit of h122
  is 0.39-5.6.
- **A (jump, no direction) lies only 1.7-5.3 below.** The needed weight at the 6 covered rows is 0.34-0.52 (1.07 at
  c3 e6 s171, 1.89 at c3 e13 s170).
- A keeps the running speed (section 1).
- **w = 0.6** flips the 6 rows with margins of +0.28 … +2.7. The thinnest is c2 e10 s238.

**Protection of step 2's first-Goomba release (unit 10 = relu(pre139 − 12) → R+B 2.0).**
- At its pivot rows h122 = 14.5-17.2 and the release margins are 0.98-7.76.
- Needed extra push on R+B per unit of h10:
  - ep 16 s46: (0.6·15.08 − 0.98)/1.30 = 6.2;
  - ep 11 s35: 3.1;
  - ep 0 s49: 0.9.
- **+8.0** covers all of them with a margin of 2.3 at ep 16 s46.
- Unit 10 is active only in those rows, so this changes nothing else in the recorded data. The one other replayed change
  is ep 16 s45 (falling, R+A+B → R+B), which is physically a no-op.

**Files:**
- `cand_pair122a.npz`: exactly 2 entries change, `9.weight[5,122]` −0.6724 → −0.0724 and `9.weight[3,10]` 2.0 → 10.0.
- `cand_pair122a_copy.npz`: the same function in dead units 8 (copy of 122, threshold 0, A +0.6) and 9 (copy of 139,
  threshold 12, R+B +8.0); 6 272 + 2 + 24 entries. Equivalent within max |dQ| 1.5e-5, 0 argmax differences
  (`a22_equiv.py`).
- `cand_pair122j.npz` (R+A+B +1.0) and `cand_pair122.npz` (R+A+B +1.0, Left −1.0): the R+A+B versions, with protection
  +13.5 (needed ≥ 10.9).

### 7.2 Replay against step 2 (non-random decisions changed)

| | call 0 | call 1 | call 2 | call 3 |
|---|---|---|---|---|
| **cand_pair122a**: all changes | 77 | 76 | 95 | 46 |
| A → no A | 1 | 1 | 1 | 1 |
| no A → A | 24 | 22 | 33 | 14 |
| Left → no Left | 30 | 34 | 44 | 14 |
| no Left → Left | 0 | 0 | 0 | 0 |
| by zone | G1 24, G34 49, PIT1 1, PAIR 3 | G1 24, G34 50, PIT1 1, PAIR 1 | G1 19, G34 61, PAIR 12, LATE 3 | G1 22, G34 15, PAIR 9 |
| step-1/2 copy pivots kept | 107/107 | 90/90 | 108/109 (EDGE row c2 e24 s358, x 1844: noop → A, in the air past the 1800 pair) | 80/80 |
| cand_pair122j: all changes | 54 | 63 | 81 | 28 |
| cand_pair122: all changes | 61 | 69 | 89 | 33 |

The A → no-A flip per call is ep 16 s45 (protection, falling). There are no changes at START, the brick row, pipes 1-3
(x 430-740), the mid-block group or the pit-2 run-up.

Late-area tool (`late/l30_replay.py cand_pair122a.npz work/try2.npz`, calls 0-1):
- every mid-block k1/k2/k3 and on-block pivot is unchanged;
- pit-2 run-up: 0 changes;
- early-ascent cuts: 0 in every take-off region; 2 new holds in pipe-4 ascents.

**Pair zone, cand_pair122a vs step 2** (window rows marked ✓):

| game | change | expected by the geometry |
|---|---|---|
| c2 e10 | s238 x 1504 dc1 34: N → **A** ✓; s239 dc1 22: N → A | clean, at the edge of the window |
| c2 e26 | s227 x 1498 dc1 41: RB → **A** ✓ | clean |
| c3 e6 | s172 x 1503 dc1 35: RB → **A** ✓ | clean |
| c3 e23 | s243 x 1498 dc1 38: RB → **A** ✓ | clean |
| c2 e6 | s214 x 1506 dc1 30: N → A | borderline late: the model gives a hit while rising at full speed, and a clean pass only with Left braking (`out_a27_window_cases.txt`) |
| c2 e21 | s201 x 1498 dc1 36: L+A → **A** (same jump, no braking) | clean (pass kept) |
| c2 e11, c3 e13, c3 e15, c3 e0 | A only at dc1 13-27 (late) | still lost |
| c3 e2 | no change (h122 = 0 at dc1 38) | still lost |
| c2 e24 | s330-s331 in the air after the bonk: noop → A (A held at the stomp) | pass kept |
| c0 e2 | s386-s388 in the air: L+A → A (no braking) | model: clears (pass kept) |
| c1 e5 | s327 in the air: noop → A | still lost |

`a27_window_cases.py` runs the section-3 model on these take-offs with the measured dc1. The four ✓ take-offs and
c2 e21 clear both Goombas with hold 1, hold 3 or a full hold, at full speed or with Left braking in the air.

R+A+B versions:
- `cand_pair122j` jumps in the window only in c2 e26, c3 e6 and c3 e23, and keeps c2 e21's L+A.
- `cand_pair122` also vetoes Left, which turns c2 e21's successful L+A at dc1 36 into R+B (no jump), so it likely kills a
  recorded pass.

### 7.3 Collateral and first changed decisions (cand_pair122a)

**First physical divergence per game** (`r02_chain.py`, call 2 = step 2's own play):
- G1 (6 games): 0, 7, 8, 27 are first-Goomba F2 deaths (R+A+B → A on the ground with A held; still lost); 11 (s36) and
  16 (s47) are the step-2 L139a take-offs (R+A / R+A+B → A: the same jump at the same x, no Right held).
- Gap 3-4 (17 games: 1, 3, 4, 5, 6, 9, 10, 12, 13, 15, 17, 18, 21, 23, 24, 26, 28): L+A → A in the pipe-3 descent with
  the gap-3-4 Goombas 11-85 px ahead. That removes the Left braking. Every one of these games is re-rolled from there.
- Calls 0/1: the same two groups.
- Call 3: the chain stops early in most games, because try3a's recording differs from step 2 wherever step 2 would steer
  left. The replay's first changed decisions are the first-Goomba F2 games plus noop → A presses in the no-Left
  gap-3-4 descents (games 6, 13, 14, 23). There A would be held at the landing, so a pipe-4 base wait would follow
  instead of the immediate pipe-4 jump.

**First Goomba (19-24 changes per call):**
- all in the first-Goomba death games (0, 7, 8, 12, 27, 28 depending on the call), on the ground with A held (no
  physical jump either way; A without Right brakes instead of running);
- plus the L139a take-offs (11, 16) and two take-off rows in call 3 (ep 11 s35, ep 19 s37: R+A+B → A, the same jump);
- the L139a releases are kept.

**Gap 3-4 (15-61 changes per call):**
- about 2/3 are L+A → A (the braking removed; A unchanged);
- the rest are noop/R+B → A in the descent, including 3-11 rows per call late in the descent (feet row ≥ 60; F2: A
  held at the landing);
- plus a few ground rows: A kept after an A-held landing, and two jumps on the ground (c1/c2 e15 s127 at dc1 30; c1 e3
  s128).
- Call 3 is the evidence that no braking here helps (8/9 vs 12/19 crossings). The F2 presses cost a pipe-4 base wait.
- Net sign: probably positive, not verifiable offline.

**Elsewhere:** 1 change at pit 1 (x 953-956, A on the ground); 3 at x > 1545 in call 2 (c2 e24, past the 1800 pair).

### 7.4 Verdicts

**`cand_pair122a`: moderate (low end).** It is the only design I can justify by mechanism: the network's own
"Goomba ahead" unit votes for the jump action the network vetoes least, sized from the window gaps, with an explicit
protection of step 2's first-Goomba release.
- Pair zone: in-window take-offs at 4 of the 11 recorded deaths (5 with the borderline c2 e6), none at the other 6;
  all 3 passes kept.
- It is **not narrow**: unit 122 fires at every nearby Goomba, so it also acts at the first Goomba (neutral) and in the
  gap-3-4 descents (likely helpful, partly F2).
- If the lead wants the gap-3-4 Left-braking fix from a dedicated "no Left" edit instead, this candidate overlaps with it.

**`cand_pair122j`: weak.** Fewer pair jumps (R+A+B fights 447's veto), the same gap-3-4 side effects.

**`cand_pair122`: do not use.**

## 8. Luck versus flaw, expected effect, recommendations

**Post-pit-2 pair: systematic flaw.**
- 11 of 14 arrivals died, and all 3 passes depended on a random action, a coin-flip left jump or a lucky bonk-stomp.
- The pair's timing is deterministic, so with the current policy roughly 80 % of arrivals will die here in unseen games
  too.
- Calls 2-3 brought 6 games per call to the pair. Each survivor would gain about +130 to +430 px. The next deaths
  recorded beyond the pair were 1659 (c2 e21, A held on the ground at x 1612-1648, i.e. F2), 1792 (c0 e2, F2) and
  1953 (c2 e24).

**Expected gain of `cand_pair122a`.** About 0.35 × 6 × 250 / 30 ≈ **+15 … +20 per call** from the pair if 6 games keep
arriving, ±10 for the re-rolls. Add the gap-3-4 effect: unknown sign, probably positive per call 3.

**Gap-3-4 pair (15, 28): systematic, Left braking.** Recommendation: treat it together with the lead's Left-steering
evidence. A jump trigger cannot fix it.

**x ≈ 1800: F2, partly luck.** No proposal.

**Recommendations:**
1. Do not expect a clean, narrow fix for the post-pit-2 pair. The network has no selective representation of it.
2. If a trial call is available, `cand_pair122a.npz` is the candidate to try. It stacks with step 2 and uses no dead unit;
   use `_copy` if units 10/122 must stay untouched.
   - Pair games reaching x 1490-1505 on the ground should take off at dc1 31-48 (the first decision with dc1 ≤ 41)
     and land beyond x 1560.
   - Gap-3-4 descents should keep their speed.
   - First-Goomba games 11 and 16 should still survive.
3. Any future "jump at Goombas" edit built on unit 122 must protect the L139a release (margin only 0.98 at ep 16 s46).
   It should vote for A rather than R+A+B: 447 vetoes R+A+B by about 19 near the pair, but not A.

## 9. Scripts and outputs (run as `cd <packet> && <python> work/analysis/pairs/NAME.py ARGS`)

**Helpers and data**

| script | purpose / output |
|---|---|
| `pairlib.py`, `pairrows.py`, `goomba.py` | helpers; row sets and zones; ground-Goomba detector |
| `a05_cache.py` | exact step-2 Q, hidden and pre-activations for calls 0-3 → `cache_00N.npz` |
| `a14_unit_vs_dc.py` | also writes `dc_all.npz` (dc1/dc2 per valid row, used by the replay tools) |

**Arrivals, pictures and geometry**

| script | purpose / output |
|---|---|
| `a00_overview.py` | games beyond pit 2 per call |
| `a01_frames.py CALL EP FROM TO NAME [COLS SCALE C0 C1 R0]`, `a24_window_sheet.py` | picture sheets → `img/` |
| `a02_dump.py`, `a03_pix.py` | per-decision dumps; raw pixel values |
| `a04_arrivals.py`, `a25_arrival_table.py`, `a26_dc_vs_x.py` | every arrival → `out_a04_arrivals.txt`, `out_a25_arrivals.txt`; Goomba distance vs x → `out_a26_dc_vs_x.txt` |
| `a08_jump_traj.py`, `a21_geometry.py`, `a27_window_cases.py`, `a23_a_takeoffs.py` | jump trajectories; window model → `out_a21_geometry.txt`; the candidate's recorded take-offs in the model → `out_a27_window_cases.txt`; A take-offs → `out_a23_a_takeoffs.txt` |
| `a10_g34.py CALL EP… [--x XLO XHI]` | gap-3-4 dumps → `out_a10_g34_call2.txt`, `out_a10_g34_call3.txt` |

**Units and triggers**

| script | purpose / output |
|---|---|
| `a06_unit_scan.py`, `a09_cover.py`, `a16_window_units.py`, `a13_shared.py` | trigger selectivity scans → `out_a09_cover.txt`, `out_a16_window.txt`, `out_a13_shared.txt` |
| `a07_unit_rows.py`, `a11_profile.py`, `a12_dc_units.py`, `a14_unit_vs_dc.py`, `a19_decomp.py` | unit activity → `out_a07_unit_rows.txt`, `out_a12_dc_units.txt`, `out_a14_unit_vs_dc.txt`, `out_a19_decomp.txt` |
| `a15_need.py U T ACTION`, `a17_whatif.py`, `a18_copy_pivots.py`, `a20_l139a_rows.py` | needed push sizes; linear what-if of a few hand-designed variants; step-2 copy units in these zones; L139a rows → `out_a15_need_A.txt`, `out_a15_need_RAB.txt`, `out_a18_copy_pivots.txt`, `out_a20_l139a.txt` |

**Candidates**

| script | purpose / output |
|---|---|
| `make_cands.py`, `check_cands.py` | writes the 4 candidate files; independent check (array names, float32, finite, protected arrays bit-identical to base, entries changed vs try2: `cand_pair122a` = 2 entries of 9.weight, L2 8.02) |
| `r01_replay.py CAND.npz [REF] [--brief]` | replay on calls 0-3 against step 2 (zones, flips, pair arrivals, copy pivots, first change per game) → `replay_cand_pair122a.txt`, `replay_cand_pair122j.txt`, `replay_cand_pair122.txt` |
| `r02_chain.py CAND.npz` | first physical divergence per game → `chain_cand_pair122a.txt` |
| `a22_equiv.py A.npz B.npz` | equivalence of two candidate files |
| `late/l30_replay.py work/analysis/pairs/cand_pair122a.npz work/try2.npz` (late area) | late pivots → `out_l30_cand_pair122a.txt` |

**Pictures checked** (`img/`):

| file | content |
|---|---|
| `c2e6_end.png`, `c2e6_endz.png` | a typical death: R+B on the ground, the pair in front of the hill |
| `takeoff_window.png` | the window decision of 15 arrivals with the detected Goomba centres ticked; labels give step-2 greedy, candidate greedy and recorded action |
| `c0e2_pass.png`, `c2e21_pass.png` | the two clean passes from x 1498-1499 |
| `c2e24_pass.png` | the bonk (coin above the brick), the stomp score pop-ups and the double stomp |
