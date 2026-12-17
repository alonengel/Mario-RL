# Gap between pipes 2 and 3 (x 640-736): what decides survival, what Left does, and a principled edit

Area: `work/analysis/gap23/`. Data: `log/calls/000-003` (traces, results), the state tables `state_000-003.npz`, my own
moving-object table for the pipe zone (calls 0-3), and exact `forward()` replays of try2 (= step 2 = call 2's network) on
every recorded observation of calls 0-3 that has 4 recorded pictures (13 053 / 3 391 / 3 864 / 2 621 rows). Nothing was
played, `mario_tool.py` was never run, and nothing was fitted or searched. Scripts are listed in section 9. Pictures are in
`img/`.

Geometry used throughout (pipes report): pipe 2 occupies x 608-640 and is 48 px (3 blocks) high; Mario stands on its top
for x ~596-636 (feet row 55-56). Pipe 3 starts at x 736 (Mario is blocked at x 722) and is 64 px high (feet row 49-50 on
its top). The gap floor between them is x 640-736. "t" = decisions since the Goomba trigger (section 2).

## 0. Short answer

* **The Goomba is not random in the main route. It is locked to Mario's run.**
  * It becomes visible at the right screen edge when the camera reaches x ≈ 404, i.e. when Mario reaches x ≈ 520 at
    full speed. It is already walking right then: it spawned earlier, off screen, and bounced off pipe 2.
  * From then on it walks a fixed path: left edge 655 at t = 0, about 2.4 px per decision to the right, turns at pipe 3
    (≈ 720, t ≈ 27), back at pipe 2 (≈ 643, t ≈ 59). The period is ≈ 64 decisions.
  * Its left edge at Mario's first x ≥ 520 was 654-663 in 67 of the 74 game-calls where it was detected then. The
    exceptions are slow or dithering approaches: ep 6, which wandered at pipe 1 for 20 decisions, and ep 28, which ran at
    7 px per decision. So the phase is fixed whenever Mario runs the last 100-200 px before pipe 2 at full speed.
* **Survival depends on the route and, in the main route, on two Left decisions at the apex.**
  * Mario mostly crosses pipe 2 with a full-speed long jump from the ground (12 px per decision, A held 6-9 decisions).
  * *Early take-off (x 510-537, 18 of 30 recorded long jumps).*
    * Without braking, the flight lands at x 668-682 at t 12-14. The Goomba is then only 7-19 px ahead, walking the
      same way, and Mario closes 9.6 px per decision.
    * The network's position-triggered A press at x ≈ 665-673 then comes either while Mario is still in the air
      (feet row 61-68: an A-held landing) or at a touchdown that is too close.
    * **Call 3 (no Left): 0 of 10 survived.**
  * *Early take-off with try2's own brake.* try2 picks **L+A / L+B on 2 consecutive decisions at the apex over pipe 2**
    (x 600-634, feet row 43-47).
    * Horizontal speed drops from 12 to 8-10 and stays there. The landing moves 10-14 px back (x 660-670) at the same t.
    * The Goomba is now 20-27 px ahead, and the position-triggered press coincides with the touchdown.
    * The landing jump clears the Goomba, and C1 holds it 13-14 decisions over pipe 3.
    * **Call 2: 6 of 7 survived.** The one loss is ep 19, by a different mechanism (section 3.2).
  * *Mid take-off (x 542-558)* stomps the Goomba without braking (4 of 5 in call 3). With braking it is killed: call-2
    ep 25 is the only example.
  * *Late take-off (x 567-582)* stomps it or clears it either way (6 of 6).
* **Left steering in this zone is protective, not harmful. That is the whole call-2 vs call-3 difference here.**
  * Call 2: 19 of 25 traversals passed pipe 3. Call 3: 9 of 25.
  * In all 16 of call 3's long jumps that crossed pipe 2 without touching its top, try2 itself would have braked at the
    apex (exact counterfactual: try2's Q = call-3 Q + 5 on the Left actions). It would also have braked in 1 of the 4
    that landed on the top.
  * None of call 2's 6 gap deaths was caused by an apex brake, but one was caused by a third brake decision, which was
    not at the apex (ep 19).
* **Base waits are what is mostly a lottery.**
  * After a pipe-2 base wait (random-release time, mean ≈ 19 decisions), the Goomba's phase at Mario's arrival is random.
  * Survival on that route was 6 of 9 (call 2), 4 of 8 (call 1) and 1 of 5 (call 3).
  * Deaths there come from an A-held landing (5 of 8) or a phase where the Goomba is just ahead.
  * A phase-independent route exists: a jump from the right edge of the pipe-2 top with A held ≥ 5 decisions at speed
    ≥ 10 lands on pipe 3's top. But it needs a release one decision before the edge and a press at the edge, which is
    the opposite of what the network does there (it releases at the edge). No unit gates that, so it is not proposed.
* **Hidden units.**
  * No unit separates rising from falling, early-take-off apexes from mid ones, or "Goomba ahead".
  * One trained unit, **329** (a pipe-2-scene unit), is a clean *zone* marker:
    * ≥ 9.05 at all 98 recorded apex-brake decisions (median 13.7);
    * ≤ 5.83 at every recorded decision beyond x 736;
    * ≤ 8.58 at every decision before x 420.
  * No unit gives a clean gate for try2's other useful Left decisions in this zone (Left at the take-off of late jumps,
    Left in the descent after walking off the pipe-2 top).
* **Edit.** For try2 as it is, no edit is needed or advisable in this zone: the brake already happens in every early long
  jump, and the remaining deaths are base-wait phase, random cuts and F2. For the lead's "no Left" direction, I built
  **`cand_g23_zoneveto.npz`**:
  * the try3a veto (9.bias of L, L+A, L+B, L+A+B −5);
  * plus an exemption gated by unit 329: Left actions get −5 + 5·clip(h329 − 8, 0, 1), with dead units 11 and 12.
  * It equals try3a wherever h329 ≤ 8, which covers every recorded row beyond pipe 3. Before x 420 a few rows reach
    8.58, where the partial exemption (≤ 2.9) changes no decision.
  * It equals try2 wherever h329 ≥ 9, which covers every apex brake.
  * Replay:
    * all 98 apex brakes kept;
    * 0 new Left anywhere;
    * against try3a it differs only at x 483-641;
    * in call 3's own games it leaves try3a's recorded play first **at the pipe-2 apex**, in 19 games: the apex brake
      in 17 of them (L+A in 16, L+B in ep 27), plus two pipe-2-top decisions (eps 14 and 16).
  * Expected gain on call-3-like play: about 8 of the 10 early-take-off deaths become crossings. The mid-take-off ep 2 (and
    possibly ep 21) would now brake, like call 2's fatal ep 25. The base-route brakes stay vetoed.
  * Rough mean estimate: **≈ 890-965**, against 834 for try3a and 951 for try2. It is ≈ 950 if call 3's better play
    beyond pipe 4 holds, and ≈ 900 if it reverts to call 2's level. So it is not a clear gain over try2 unless the
    no-Left advantage beyond pipe 4 is real.

## 1. Method and checks

* **Objects.** `g01_objects.py` uses the enemy-table method of the enemies and pipezone reports: an exact-camera
  panorama background, residual > 22, Mario's box masked. Here the panorama is built from the pipe-zone pictures of all
  four calls. `g04_goomba.py` picks the gap Goomba in every row: the largest merged ground object (≥ 5 px, bottom row
  ≥ 69) with its left edge in 628-745. Detection is good in front of the white bush (5-23 px per frame). After a stomp
  the "100" pop-up appears at rows 61-63 and the Goomba disappears from the table.
* **Exact try2 cache.** `g12_cache.py` stores try2's pre-activations and Q on every valid row:
  * call 2 against the recorded Q: max |dQ| 5e-5, argmax agreement 100%;
  * call 3 against the recorded Q + 5 on Left: 4e-5, 100%;
  * forward() check on 300 rows: ≤ 3e-5.
* **Traversals.** `g06_traversals.py` extracts every traversal automatically: route, take-off, Left actions in the air,
  first gap touchdown with A state, Goomba offset and direction, next jump and outcome. I checked them by hand against
  the per-decision dumps `dumps_00N.txt` (`g03_dump_all.py`) and the picture strips below.

## 2. The Goomba: trigger, path, phase lock (`g04_goomba.py`, `g05_spawn.py`, `g14_phase.py` → `phase_table.txt`)

| t (decisions since camera ≥ 404) | 0 | 4 | 8 | 12 | 14 | 16 | 20 | 24 | 27 | 32 | 40 | 48 | 58 | 64 | 72 | 80 | 90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| median left edge (pooled, unique games) | 656 | 667 | 675 | 687 | 690 | 695 | 703 | 716 | 718 | 707 | 688 | 669 | 644 | 657 | 676 | 696 | 719 |

* **Trigger.** The Goomba is first seen at the right screen edge when the camera reaches 404-410, i.e. a camera right
  edge of 660-666. It is then walking right from x ≈ 655: it has already bounced off pipe 2, so it was alive off screen
  before it became visible. I did not locate the spawn point itself.
* **Path.** It turns at pipe 3 (left edge ≈ 720) and at pipe 2 (≈ 643). Speed ≈ 2.4 px per decision (0.6 px per frame,
  like the first Goomba). Period ≈ 64 decisions.
* **Phase lock.** Mario normally runs to x ≈ 520 at 12 px per decision and takes off for pipe 2 within 0-3 decisions,
  so the Goomba's position at his landing is the same in every game.
  * At Mario's first x ≥ 520, its left edge was 654-663 in 67 of the 74 game-calls where it was detected then.
  * The exceptions are ep 6 (684; it had wandered at pipe 1, x 404-435, for about 20 decisions) and ep 28 (672; it ran
    at 7 px per decision), each in calls 0-2, plus call-3 ep 5 (666, detected one decision late).
* Only a pipe-2 base wait, or dithering before pipe 2, shifts the phase. The wait ends at the first random non-A action,
  so it is random (mean ≈ 19 decisions).

## 3. Every traversal, calls 1-3 (`trav_001.txt`, `trav_002.txt`, `trav_003.txt`; `trav_000.txt` for reference)

Routes:
* **LJ**: long running jump from the ground, take-off x 510-585, that crosses pipe 2 without touching its top. Split by
  take-off: early ≤ 537, mid 542-558, late ≥ 567.
* **LJ→top**: a lower long jump that lands on the pipe-2 top. Mario then walks off or jumps from it.
* **BASE→top**: a standing jump from the pipe-2 base after a wait, landing on the top. Then walk-off (TOPwalk) or a hop
  from the top (TOPjump).

Other notation:
* "brakes": greedy Left decisions in the air over pipe 2 (L+A / L+B).
* "land": the first gap touchdown — x, dx, A held (A!) or released (A-), and the Goomba's left edge relative to Mario's
  x (> walking right, < walking left).
* X3: got past x 740.

### 3.1 Outcome by route

| route | call 1 (try1) | call 2 (try2) | call 3 (try3a, no Left) |
|---|---|---|---|
| LJ early (510-537) | 5/6 with brakes (1, 9, 13, 15, 23 pass; 19 dies) | **6/7 with brakes** (1, 5, 9, 13, 15, 23 pass; 19 dies) | **0/10 without brakes** (1, 4, 5, 9, 10, 11, 17, 18, 19, 25) + ep 24 (hold cut to 3) dies |
| LJ mid (542-558) | 0/1 (25, braked) | 0/1 (25, braked) | 4/5 without brakes (2, 21, 23, 27 pass by stomp or flying past; 3 at 558 lands at the pipe-3 base and is hit from behind) |
| LJ late (567-582) | 5/5 (3, 4, 5, 18 stomp; 24 slow, jumps over) | 5/5 (3, 4, 16, 18 stomp; 24) | none |
| LJ→top | 2/3 (14 dies after a random cut) | 2/3 (same) | 4/4 (0, 6, 13, 14; two of them stomp) |
| BASE→top | 4/8 (2, 12, 20, 22 die) | 6/9 (2, 20, 22 die) | 1/5 (16, 20, 22, 26 die) |
| **total passed** | 16/23 | **19/25** | **9/25** |

Calls 1 and 2 play the same trajectory through this zone in 16 of 25 games (`g07_diverge.py 1 2`): 1, 2, 3, 4, 6, 9,
13, 14, 15, 18, 19, 21, 22, 23, 24 and 25. So there are fewer independent examples than the table suggests.

### 3.2 Call 2 (try2), all 25 traversals

| ep | route | take-off / air | land: x dx A, Goomba | then | out |
|---|---|---|---|---|---|
| 1 | LJ early | 526 h9; LA 610, LA 622, L 649 | 667 dx8 A-, +23 > | jump at touchdown, hold 13 | X3 |
| 5 | LJ early | 532 h6; LB 604, LA 616 | 665 dx10 A-, +23 > | jump at touchdown, hold 13 | X3 |
| 9 | LJ early | 531 h6; LB 603, LA 614, L 652 | 670 dx8 A-, +20 > | jump at touchdown, hold 13 | X3 |
| 13 | LJ early | 526 h9; LA 610, LA 621 | 668 dx10 A-, +20 > | jump at touchdown, hold 14 | X3 |
| 15 | LJ early | 527 h12; LA 611, 622, 632 | 660 dx6 A-, +27 > | jump at touchdown | X3 |
| 23 | LJ early | 525 h9; LA 609, LA 621 | 668 dx10 A-, +23 > | jump at touchdown | X3 |
| 19 | LJ early | 528 h6; LB 600, LA 612, **LA 631 (feet 52, touching the pipe-2 top corner)** | the third brake presses A at that touchdown → jump from the corner held 2 → base 722, A held | Goomba from behind 4 decisions later | died 722 |
| 25 | LJ mid | **548** h8; LA 620, LA 632 | **A pressed at x 667, feet 61** (2 decisions early) → touchdown ≈ 685 A held, Goomba +13 | — | died 681 |
| 3, 4, 18 | LJ late | 567-570 h5; LAB at the take-off (eps 3, 18), LA at 615-617 (eps 3, 4) | 690-699, on the Goomba (stomp, A held) | base wait, Goomba dead | X3 |
| 16 | LJ late | 572 h5, no brake | 690, stomp | base wait | X3 |
| 24 | LJ slow | 582 dx6; LAB at take-off | 660 dx6 A-, +35 > | jump | X3 |
| 14 | LJ→top | 539, **random U at take-off+1** → top 611, A held | walk-off at 12 px/dec → 671 A-, +19 > | jump too close | died 683 |
| 21 | LJ→top | 529 h4 → top 619 | walk-off → 678 dx10 A-, +24 > | jump | X3 |
| 28 | LJ→top | 521 h7 → top 630 → hop | base 722 | base wait | X3 |
| 2 | BASE→top | top 621 A-, hop held 1 | random LA at feet 61 → 677 A!, +17 < | — | died 679 |
| 20 | BASE→top | top 622 A-, hop held 1 | R+A+B pressed at feet 61, 68 → 685 A!, +29 < | — | died 697 |
| 22 | BASE→top | top 614 A!, LB at the edge, random D | random R+A + R+A+B → 690 A!, +16 < | — | died 695 |
| 6, 11, 26 | BASE→top | walk-off 628-629 | ≈676-688 A-, Goomba behind or far | jump | X3 |
| 10, 12, 17 | BASE→top | walk-off with LB at the edge and L in the descent | 665-668 dx6-8 A- (Goomba +43 > or behind) | jump | X3 |

**Call-2 deaths (6).**
* Base-route phase plus A-held landings: 2, 20, 22.
* A random cut of the long-jump hold: 14.
* The third brake decision touching the pipe-2 corner: 19.
* A mid take-off plus braking, followed by an early press: 25.

Pictures: `img/c2_ep9_brake.png`, `img/c2_ep9_zoom.png` (brake, touchdown at 670, jump over the Goomba);
`img/c2_ep19_topcorner.png` (corner jump to the base, Goomba from behind); `img/c2_ep25_mid_brake.png`;
`img/c2_ep20_base_F2.png`; `img/c2_ep17_base_ok.png`.

### 3.3 Call 3 (try3a), all 25 traversals

| group | games | what happened |
|---|---|---|
| LJ early, no brake | 1 (519), 4, 9, 10, 17, 18, 25 (525-526), 11 (521, dx 8), 19 (529), 5 (537) | Full speed to the touchdown at x 668-682, t 12-14. The Goomba is 7-19 px ahead, walking right. A was pressed at x 669-672 while Mario was still at feet row 61-68 in 7 games (4, 5, 9, 11, 17, 18, 25), so the touchdown had A held. In eps 1, 10 and 19 Mario jumped at the touchdown with only +13..+19 px of room and dx 12, and touched the Goomba while rising. Eps 4, 9, 11, 17, 18 and 25 died before a touchdown was even recorded (x 675-678). |
| LJ early, short hold | 24 (528, random-free hold 3) | Landed at the pipe-3 base with A held. Hit from behind. |
| LJ mid, no brake | 2 (548), 21 (542), 23 (544), 27 (544) | Came down **on** the Goomba at x 688-700: "100" pop-up, bounce. Ep 27 flew past it. All four passed. `img/c3_ep2_mid_stomp.png` |
| LJ mid | 3 (558, hold 7) | Flew past the Goomba to the pipe-3 base (714) with A held. Hit from behind. |
| LJ→top | 0, 6, 13, 14 | Walk-off from the top at 12 px per decision. Eps 6 and 14 stomped; eps 0 and 13 jumped or were carried over. All passed. |
| BASE→top | 15 pass; 16, 20, 22, 26 die | 16 and 22: A held at the touchdown. 20: the touchdown press came one frame early. 26: jumped at the touchdown with the Goomba 37 px ahead walking right, but the jump was held only 3 decisions. In call 2 the same situation had LB at the edge and L in the descent (dx 6-8 at the touchdown). |

Picture: `img/c3_ep9_nobrake.png`, `img/c3_ep9_zoom.png`. Mario comes down onto the bush at s76, right behind the Goomba.

## 4. Why the full-speed long jump dies and what the brake changes (timing and geometry)

* **Flight.** A full-hold running jump lasts 12-13 decisions. That is set by the vertical motion and does not depend on
  the horizontal speed. At 12 px per decision it covers 143-156 px: take-off 519-537 → touchdown 668-682 at t 12-14.
* **Goomba then.** Its left edge is at 687-692 (t 12-14), walking right at 2.4 px per decision. Mario is 7-19 px behind
  it and closes at 9.6 px per decision.
* **Room needed for the touchdown jump.** In one decision a ground jump rises ≈ 11 px, in two ≈ 31 px. The Goomba is
  16 px tall. Recorded jumps at touchdown:
  * +19 to +23 px of room at dx 12: died twice (c3 e1, e10), survived once (c3 e0, room +23, dx 11);
  * +20 to +27 px at dx 6-10: survived 6 of 6 (call 2).
  * The closing speed matters as much as the room.
* **What two apex brakes do.**
  * Only Left changes horizontal speed in the air (pits report: L+A −1.08, L −0.69, L+B −0.18 px/dec per decision;
    noop and A keep the speed).
  * Two brakes at x 600-634 bring dx from 12 to 9-10 for the rest of the flight. The touchdown comes 10-14 px earlier at
    the same t. Example with the same hold and flight time:
    * c2 e1, take-off 526 → touchdown 667 (+141);
    * c3 e1, take-off 519 → touchdown 674 (+155).
  * Result: room +20..+27 and closing speed 6-7.6 px per decision.
* **Why the brake also fixes the A press.**
  * In the gap the network presses A at x ≈ 660-673 regardless of height. This is the same position-triggered habit as
    at the first Goomba.
  * With the brake, Mario reaches x 665 at the touchdown frame (feet row 71-73 in all 6 call-2 cases), so the press is
    a jump.
  * Without it, Mario reaches x 665-673 one or two decisions before the touchdown (feet row 61-68), so the press gives an
    A-held landing (7 of 10 call-3 deaths).
  * In all 6 call-2 cases the decision before the touchdown (x 654-662, feet row 64-68) was a release (noop, a_pref −0.3
    to −2.3), followed by the jump press at the touchdown (feet row 71-73, a_pref +5.3 to +8.8). In call 3 the same
    release comes at x 657-658 too, but Mario is still at feet row 61 there.
* **Take-off dependence.** The brake moves the touchdown about 13 px towards the Goomba's back. That is good or bad
  depending on where the take-off was:
  * *early* (≤ 537): from "just behind the Goomba" (death) to "20+ px behind it" (jump over);
  * *mid* (542-558): from "on top of it" (stomp, 4/4 in call 3) to "just behind it" (death, c2 e25);
  * *late* (≥ 567): from "past it" to "on it" (stomp, 5/5 with brakes; the one unbraked late jump, c2 e16, also
    stomped).
  * The network cannot tell early from mid at the apex. h329 is 11-18 at both (`apex_x.txt`), and the other units do not
    separate them either.
  * Early take-offs are the most common: 18 of 30 recorded long jumps (including ep 24 of call 3, whose hold was cut),
    against 6 mid and 6 late. So braking always is the better policy, and it is what try2 does.

## 5. Base waits, the phase lottery, and the safe route

* **Base-route touchdowns.**
  * A base-route traversal touches down at t 21-68. That is any phase of the 64-decision cycle.
  * The fatal base-route traversals of calls 0-3 (8 unique in calls 1-3, plus c0 e6):
    * an A-held touchdown with the Goomba 16-29 px ahead (c2 e2, e20, e22, the same games in call 1; c3 e16, e22);
    * the Goomba approaching at +19 at a touchdown with A released (c0 e6);
    * the Goomba 37-43 px ahead walking away, with no brake and a short or failed jump (c3 e20, e26);
    * the Goomba arriving from behind at the pipe-3 base (c1 e12).
  * Survivals had the Goomba behind Mario, far ahead, or a slow (braked) touchdown.
  * This route is 20-36% of traversals. Nothing in the network sees the Goomba (enemies report), so on this route the
    zone is a lottery of about 1/3 to 1/2 death.
* **Safe route for any phase: a full jump from the right edge of the pipe-2 top.**
  * The top is 48 px high and the Goomba 16 px tall. From x 628-636 at dx ≥ 10, a hold of 5 or more stays above pipe 3's
    top (64 px) until x ≥ 723 and lands on pipe 3.
  * Recorded evidence that a hold of 2 is not enough: c2 e19 jumped from x 631 with hold 2. Its apex was at feet row 36
    at x 670; it was below the pipe-3 top level by x 705 and blocked at 722.
  * On the top, the network holds A from the landing (R+A+B) and releases at the edge decision (x 628-636, R+B / U /
    noop / L+B). The edge release is position-triggered and does not depend on whether A is held.
  * So a jump from the edge needs the release one decision earlier **and** a press at the edge: two opposite flips one
    decision apart, keyed to x. The pipezone report reached the same verdict.
  * No unit marks "left half of the top" against "edge of the top" reliably across speeds 6-12. A release at the top
    landing alone gives the fatal hold-1 hops of c2 e2 and e20.
  * Not proposed.
* **F2 in the descent** (A pressed in the last 1-2 decisions before the gap touchdown) remains the common factor in 8 of
  the 13 call-1/2 gap deaths (eps 2, 20, 22, 25 in both calls). Counting the A-held arrivals at the pipe-3 base (ep 19,
  call-1 ep 12), it is 11 of 13. Without a rising/falling feature there is no clean release edit here: in the gap, the
  rising states of the pipe-3 run-up jump (where C1 must hold A) look the same as the descent.

## 6. Hidden units (`g09_apex_units.py`, `g10_unit_where.py`, `g11_profile.py`, `g13_gate.py`, `g16-18`, `g21_apex_x.py`)

* **What drives the brake.** At the 21 call-2 apex brakes, the mean contribution to Q[Left] − Q[best non-Left] is:
  * for: 79 +2.25, 248 +1.55, 170 +1.47, 20 +1.20, 480 +1.19, 429 +1.10, 329 +0.69;
  * against: 446 −1.82, 313 −1.32, 166 −0.95.
  * The units for the brake are mostly "high in the air" units, active everywhere Mario is high (beyond x 736 their
    median is 19-23). The brake lead is small: +0.06 to +1.39, median 0.69, over the 98 brake rows of calls 0-3.
* **Unit 329, the pipe-2-scene unit.** Recorded activations, calls 0-3:

  | situation | median | p95 | max |
  |---|---|---|---|
  | apex of the long jump over pipe 2 | 12.6 | 16.1 | 18.2 |
  | apex rows where try2 brakes (98) | 13.7 | — | min **9.05** |
  | long-jump ascent x < 596 | 6.2 | 10.7 | 14.1 |
  | pipe-2 base | 5.2 | 7.7 | 10.8 |
  | pipe-2 top (on it) | 0 | 0 | 16.2 |
  | gap descent | 0.3 | 6.6 | 8.7 |
  | x < 420 (start, first Goomba) | 0 | 2.0 | **8.58** |
  | x ≥ 736, air / ground | 0 / 0 | 0 / 0 | **5.83 / 2.01** |

  * It is the only unit whose values above its own maximum beyond x 736 cover the apex brakes (100%) (`g17_zone_units.py`).
  * It covers 0% of the take-off brakes of late jumps and 11.5% of the top-edge and descent brakes.
  * As a *brake* gate on try2 it is not clean: at T 10 it also fires at 192 other rows in the pipe-1/2 zone. Some of
    these are near-ties where any push flips the action, e.g. c0-2 e21 s97, x 610, feet 52: R+A vs L+A by 0.03 (`g13_gate.py`).
  * As a *zone* gate for a Left veto it is clean.
* **No unit separates the useful from the harmful Left by lead size either** (`g18_left_leads.py`). Brake leads are
  ≤ 1.39. Left leads beyond pipe 3 reach 3.7, median 0.86. A partial global veto of size 1 would remove 81% of the brakes
  but only 57% of the late Left choices.

## 7. Candidates (`g19_make.py`, verified by `g23_check.py`)

Both files are full float32 sets built on `work/try2.npz`: all arrays present, protected arrays bit-identical to
`base.npz`. Dead units 11 and 12 have pre-activation < 0 in every recorded observation of calls 0-3 under try2.

### 7.1 `cand_g23_zoneveto.npz`: veto Left everywhere except at the pipe-2 apex

```
9.bias[6,7,8,9] -= 5.0                       (= try3a; the largest recorded Left lead is 3.89)
unit 11 = relu(pre329 - 8.0):  7.weight[11] = 7.weight[329], 7.bias[11] = 7.bias[329] - 8.0
unit 12 = relu(pre329 - 9.0):  7.weight[12] = 7.weight[329], 7.bias[12] = 7.bias[329] - 9.0
9.weight[:,11] = 0, 9.weight[6..9,11] = +5.0;   9.weight[:,12] = 0, 9.weight[6..9,12] = -5.0
=> Left actions: -5 + 5*clip(h329 - 8, 0, 1)
```

* **Thresholds.**
  * T1 = 8.0 is above every recorded h329 beyond x 736 (5.83) and before x 420 (8.58 lies just above T1: an exemption of
    at most 2.9, which flips nothing in the replay).
  * T2 = 9.0 is just below the smallest recorded brake value, 9.05. The ramp height equals the veto, so above 9 the
    network equals try2 exactly.
* **Edit size against try2:**
  * 7.weight: 6272 entries, L2 9.41;
  * 7.bias: 2 entries, L2 12.1;
  * 9.weight: 24 entries, L2 14.1 (columns 11 and 12 zeroed, then ±5);
  * 9.bias: 4 entries, L2 10.
  * If a smaller 9.weight change is preferred, scaling the two copies by s (row, bias) and the weights by 1/s gives the
    same function.

**Replay against try2** (`g20_replay.py`, exact forward() on all valid rows; output `replay_zoneveto.txt`):

| | call 0 | call 1 | call 2 | call 3 |
|---|---|---|---|---|
| greedy changed (non-random) | 247 | 234 | 269 | 197 |
| Left → non-Left / non-Left → Left | 247 / 0 | 234 / 0 | 269 / 0 | 197 / 0 |
| A-hold → release / release → A | 55 / 32 | 73 / 17 | 99 / 15 | 64 / 13 |
| apex brakes kept | 20/20 | 20/20 | 21/21 | 37/37 |
| by zone: start / G1 / p1-p2 / p2 / gap / p3-p4 / pit 1 / blocks / pit 2 / late | 10/63/83/6/10/43/23/4/2/3 | 10/63/26/5/8/66/41/10/1/4 | 10/66/25/9/9/82/43/16/0/9 | 10/72/14/7/15/30/27/11/1/10 |

* **Changes inside x 420-736.** These are exactly the try2 Left choices that h329 does not cover:
  * Left at the take-off of late jumps (LAB → A at 567-582; A alone also brakes on the ground);
  * L+A+B back-offs near the pipe-2 base (→ R+A);
  * L+B at the top edge and L in the gap descent (→ noop / U);
  * L+A in the pipe-1 area (→ A).
* **Against try3a** (`replay_zoneveto_vs_try3a.txt`): changes only at x 483-641, all non-Left → Left (88 / 22 / 24 / 40
  rows in calls 0-3). These are the apex brakes plus the try2 Left choices on the pipe-2 top and around the pipe-1/2
  area where h329 ≥ 9. Nothing changes at x < 420 or x ≥ 736.
* **Pivots.**
  * Call-2 deaths with a greedy Left in their last 10 decisions: 34 such decisions, 32 become non-Left. The 2 kept are
    ep 25's apex brakes.
  * Late pivots (`l30_zoneveto_vs_try2.txt`, late/l30_replay.py with the try2 baseline): the mid-block jump decisions
    and the pit-2 edge decisions are unchanged. Only the Left choices change: c1 e13 s131, c1 e5 s322-326 and the
    L+A apex brakes over pipe 4 at x 942-968.
* **First changed decision per game.**
  * *Against try2, calls 0-3:* all at x 127-416, the try3a effect. Examples: e0 s45 x279 LA→RAB; e1 s48 x340 LA→A;
    e10 s40 x127 LB→A; e28 s18 x145 LB→A. Eps 7 and 29: none.
  * *Against the recorded call-3 play (try3a), i.e. where the candidate's own game would first differ:*
    * at the pipe-2 apex, an L+A brake (x 606-620): e1 s72, e2 s92, e3 s58, e4 s82, e5 s88, e9 s71, e10 s84 (RAB→LA),
      e11 s66, e13 s68, e17 s71, e18 s60, e19 s67, e21 s84, e23 s65, e24 s66, e25 s61; an L+B brake: e27 s71 (x 604);
    * pipe-2-top decisions: e14 s63 (L+A at the touchdown on the top corner, x 630), e16 s91 (L+B on the top, x 619);
    * none: eps 0, 6, 7, 8, 12, 15, 20, 22, 26, 28, 29.
    * So in call 3's games every G1 and late outcome stays as recorded up to the pipe-2 apex.
* **Expected effect.**
  * *Call-3 games.*
    * The 10 early-take-off gap deaths (1, 4, 5, 9, 10, 11, 17, 18, 19, 25) get try2's brake. If they behave like call 2's
      braked early jumps (6/7), about 8 cross pipe 3.
    * Mid take-offs at risk: ep 2 (548, two brakes, like c2 e25) and possibly ep 21 (three brakes). Eps 23 and 27 brake
      once or twice and probably still land on or past the Goomba.
    * Ep 3 (558, died at the base) may be saved: its three brakes put the touchdown near the Goomba's top.
    * Base-route games keep try3a's behaviour there: their top-edge and descent brakes stay vetoed.
  * *Rough mean, very uncertain:*
    * Starting from call 3's 834: about 8 saved games gain ~520-620 each, and 1-2 mid take-offs lose ~720. This gives
      834 + (8 × 520..620 − 1.5 × 720) / 30 ≈ 940-965.
    * If beyond-pipe-4 play reverts to call 2's level, the 9 crossers of call 3 lose about 180 each: −54. That gives
      ≈ 885-910. (Call-2 games past pipe 3 averaged 1201, call 3's 1380.)
  * Against try2 (951), it is a bet that call 3's beyond-pipe-4 gain is real.
* **Risks.**
  * Mid take-offs now brake (as in try2).
  * The base route loses try2's top-edge and descent brakes (as in try3a).
  * The first-Goomba zone behaves as in try3a: call 3 had 0 and 27 surviving there, 12 and 28 newly dying.
  * The exemption relies on h329 ≥ 9 at the apex. 6 of 98 recorded brake rows are below 10, so an unseen apex can drop
    below the threshold. Each flight has 2-3 brake decisions, so one lost decision weakens the brake but rarely
    removes it.

### 7.2 `cand_g23_zoneveto_LA.npz` (variant)

* The same edit, but the exemption is given only to L+A and L+B, the two brake actions (9.weight[[7,8],11] = +5,
  9.weight[[7,8],12] = −5). L and L+A+B stay vetoed even in the pipe-2 zone.
* Replay against the main candidate: 10 / 0 / 1 / 0 decisions differ in calls 0-3, all in base-network wandering states
  between pipes 1 and 2 in call 0, plus one call-2 row. Against try2 the numbers are the same as 7.1 (all apex brakes
  kept, 0 new Left) (`replay_zoneveto_LA.txt`).
* Use it if the lead wants the smallest Left footprint. On recorded data the two are equivalent.

### 7.3 Edits checked and rejected

* **A brake reinforcement on try2** (a 329 copy pushing L+A). try2 already brakes in every early long jump. Any push also
  flips near-ties in the pipe-1/2 zone, e.g. the R+A landing on the pipe-2 top in ep 21, call 2's 1659 game, with a margin
  of 0.03.
* **Brake only for early take-offs.** No unit separates early from mid apexes.
* **Make the top-edge jump; release after a base-route A-held touchdown; delay the take-off to x ≥ 542 to stomp.** Each
  needs x-keyed opposite flips, or a falling/landing feature that does not exist (sections 5 and 6).

## 8. Recommendations for the lead

1. **Do not veto Left at the pipe-2 apex.**
   * The two L+A / L+B decisions there are what makes the main route survive the phase-locked Goomba.
   * A global veto converts about 10 of 30 games into gap deaths (call 3).
   * Targeted vetoes that use other gate units are safe here if their gates are silent at the apex. Check any veto
     candidate with `g20_replay.py`: the "apex brakes kept" line must be complete.
2. If a step with a global Left veto is wanted, use **`cand_g23_zoneveto.npz`**. It keeps try3a everywhere except the
   pipe-1/2 zone, where it is try2. It uses dead units 11 and 12; unit 13 is unused. To combine it with other areas' edits,
   apply the same 4 bias entries and the two unit rows and columns.
3. **For try2 as it is: no edit in this zone.**
   * Of the 6 call-2 gap deaths, 3 are base-wait phase plus F2, 1 is a random cut, 1 is a rare corner-touch brake, and 1
     is a mid take-off.
   * The base route (~1/3 of traversals) is a lottery of about 1/3 death that the network cannot see.
4. In the next call, check:
   * the gap-2-3 touchdown x of early long jumps (should be 660-670 with dx 8-10);
   * the number of call-3-type deaths at x 669-682 (should drop from 10 to about 2);
   * the mid take-offs (542-558).

## 9. Scripts and files (run as `cd <packet> && <python> work/analysis/gap23/<script> ARGS`)

**Library and data tables**

| script | purpose | output |
|---|---|---|
| `g23lib.py` | shared helpers (loads, weights, geometry) | |
| `g01_objects.py` | moving-object table, panorama from calls 0-3, pipe-zone cameras | `objs_000-003.npz` |
| `g02_dump.py CALL EP [XLO XHI]` / `g03_dump_all.py CALL` | per-decision dumps with Goomba offsets | `dumps_000-003.txt` |
| `g04_goomba.py` | gap-Goomba track per row; phase check | `goomba_000-003.npz` |
| `g05_spawn.py CALL` / `g14_phase.py` | trigger and path | `phase_table.txt` |
| `g12_cache.py` | exact try2 pre-activations and Q, calls 0-3 | `cache_000-003.npz` |

**Traversals and counterfactuals**

| script | purpose | output |
|---|---|---|
| `g06_traversals.py CALL` | every traversal | `trav_00N.txt` |
| `g07_diverge.py A B` | first divergence between calls | |
| `g08_c3_counterfactual.py` | try2's choices in call 3's flights | `c3_counterfactual.txt` |

**Units**

| script | purpose | output |
|---|---|---|
| `g09_apex_units.py` | apex sets, unit ranking, brake contributions | `apex_sets.npz` |
| `g10_unit_where.py U..` / `g11_profile.py U..` | where units fire | |
| `g13_gate.py U T [V]` | gate statistics | |
| `g16_left_rows.py` / `g17_zone_units.py` / `g18_left_leads.py` | try2 Left choices, zone gates, lead distributions | |
| `g21_apex_x.py` | apex rows by take-off | `apex_x.txt` |

**Candidates and replay**

| script | purpose | output |
|---|---|---|
| `g19_make.py` | builds the candidates | `cand_g23_zoneveto.npz`, `cand_g23_zoneveto_LA.npz` |
| `g20_replay.py CAND [REF] [--list N]` | replay on calls 0-3 | `replay_zoneveto.txt`, `replay_zoneveto_vs_try3a.txt`, `replay_zoneveto_LA.txt`, `replay_zonevetoLA_vs_zoneveto.txt` |
| `g23_check.py FILE..` | file checks and edit size | |
| `../late/l30_replay.py` | late pivots against the try2 baseline | `l30_zoneveto_vs_try2.txt` |

**Pictures** (`g22_show.py CALL EP S0 S1 NAME [COLS SCALE R0 C0 C1]`, all in `img/`):
* `c3_ep9_nobrake.png` and `c3_ep9_zoom.png`: no brake, touchdown behind the Goomba.
* `c2_ep9_brake.png` and `c2_ep9_zoom.png`: two brakes, touchdown at 670, jump over.
* `c3_ep2_mid_stomp.png`: mid take-off without brake, stomp ("100" pop-up at s99).
* `c2_ep25_mid_brake.png`: mid take-off with brakes, touchdown behind the Goomba.
* `c2_ep19_topcorner.png`: the third brake touches the pipe-2 corner, short jump to the base, Goomba from behind.
* `c2_ep20_base_F2.png` and `c2_ep17_base_ok.png`.
