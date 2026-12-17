# Gap between pipes 2 and 3, re-examined with calls 4 and 5: routes, decisive decisions, upstream levers

Area: `work/analysis/gap23b/`. Data: `log/calls/000-005` (traces and results), the state tables `state_000-005.npz`, my
Goomba tracks for calls 4-5 (the gap23 method), and exact step-4 (`work/try4.npz`) pre-activations and Q on every
recorded observation of calls 0-5 that has 4 recorded pictures (31 413 rows). Everything is offline: `mario_tool.py` was
never run, and nothing was fitted or searched. Scripts are listed in section 8, and the pictures are in `img/`.

Geometry (gap23): pipe 2 is at x 608-640 and 48 px high; Mario is blocked at x 594 and stands on its top at x ~596-639
(feet row 55-56). Pipe 3 starts at x 736; Mario is blocked at 722. Pipe 1 is at x 448-480, 32 px high, with its top at
feet row 60-62.

Notation:
* PRE = the last airborne decision before a touchdown.
* HIGH = feet row <= 60.
* F2 = A held at a touchdown, so no jump is possible.
* a_pref = best A-action Q − best non-A Q.
* "step 4" = the decisions of `try4.npz` on the recorded observation. For call 5 these are exactly the recorded
  decisions.

## 0. Short answer

* **The call-5 gap deaths are six games that have repeated unchanged since call 1 or 2, plus two new arrivals.**
  * Games 2, 14, 19, 20, 22 and 25 are identical, decision for decision, in calls 2, 4 and 5 up to their deaths
    (`gb16_diverge.py`). In call 1, games 2, 14, 19, 22 and 25 are the same as in call 2; game 20 joins from call 2.
  * No edit of steps 2-4 has touched a single decision of these games before x 740.
  * Games 0 and 8 are new: the step-4 first-Goomba fix (G1R) delivered them, and both died in the gap. Game 27, the third
    rescued game, crossed by the base route.
* **Network-caused deaths (4): e0, e19, e20, e25.** In each, the route is set by a near-tie (|margin| ≤ 0.22):
  * e0: a hop from the pipe-1 top at x 471 (+0.22);
  * e19: L+A rather than L+B onto the pipe-2 corner (+0.04);
  * e20: A released at the apex of the base jump (−0.08);
  * e25: three hesitating R+B decisions at x 512-536 (−0.37 / −0.12 / −0.05).

  Then, except in e19, an A press at PRE (a_pref +0.55 / +4.20 / +1.18) gives an A-held touchdown.
* **Bad luck (3½): e8, e14, e22, and half of e2.**
  * e8: three random actions in seven decisions (R cut the take-off hold; L and L+B on the pipe-2 top).
  * e14: a random U cut the take-off hold.
  * e22: a random R+A at PRE, where the network would have released.
  * e2: a random L+A at PRE, where the network was at +0.09 for R+A+B anyway.
* **(a) Upstream route levers: no handle, and the routes would not pay anyway.**
  * Survival by route over calls 1-5 (run-up landing class, `gb10`):
    * late take-off from an A-released landing at x 561-582: 14 of 15 (the one loss is c5 e0 at 579, which hit the
      wall);
    * the braked early long jump: about 75%;
    * the base route: about 70%;
    * mid take-offs with apex brakes: 0 of 2 unique (c2/c5 e25).
  * So turning slow approaches into early long jumps is not a gain in itself.
  * The slow/left approaches have two upstream causes:
    1. **A hop from the pipe-1 top.** It lands at x ≈ hop x + 108. Hops at 459-466 give the excellent late take-off.
       Hops at 468-473 land at 569-579: either with A held (the base route) or too close to the pipe-2 wall. The L+A+B
       take-off of e0 at 579 hits the wall and crosses at dx 7. This is a position lottery on the pipe-1 top, with
       a_pref +0.15..+1.53.
    2. **An A-held run-up landing** at x 514-576 that the network keeps holding to the pipe-2 base. That is F2 again,
       with no landing signal (round 4). A release would only help in a window of about 10 px: take-off at about
       562-571 (observed good at 567-570, bad at 576-582). Earlier gives a mid take-off (fatal with brakes); later hits
       the pipe-2 wall.
  * Unit scans for each lever find no clean gate (`gb12` a1/a3/a4/a5); best clean coverage:
    * a1, run-up A-holds against take-offs and early holds: 9%, with 1 153 other rows above the threshold;
    * a3, mid-take-off apex brakes against early-take-off apex brakes: 48%, with 5 168 other rows above the threshold;
    * a4, the corner L+A: 0%;
    * a5, the release at the base-jump apex: 0%.
* **(b) A high-only descent release: no handle, and even a perfect one would rescue none of the call-5 deaths.**
  * The premise does not hold in the fatal descents. The network presses again at PRE (ft 61-68), so a release while
    high does not reach the touchdown:
    * call-5 touchdowns where step 4 holds A in the descent: 15 "LO" (A at a low row or PRE) against 1 "HI_ONLY";
    * the one HI_ONLY case is e19's descent to the pipe-3 base, inside the C1 run-up zone;
    * calls 1-4: 2-3 HI_ONLY per call (`gb09`).
  * High presses are common and harmless in the braked route: R+A+B at x 639-640, ft 54, in 4 of 6 braked flights.
    The network releases at PRE (a_pref −0.3..−2.3) and presses at the touchdown.
  * No trained unit tracks height in this scene apart from its vertical direction:
    * 0 of 76 live units has a single high-descent press above its maximum over the rows that must keep A (`gb08`);
    * restricted to the scene, the best is unit 170 with 19.5%, and it reaches 54.8 elsewhere.
  * Even a perfect PRE detector (no such detector exists) would rescue at most 1-3 of the 8: e0 likely; e8 and e20
    marginal; e25 not, since the Goomba is 13 px away.
* **Other checks.**
  * Unit 122 is exactly 0 on every recorded row at x 560-735. Step 3's P1 vote and step 4's G1R ramp do nothing in the
    gap.
  * The step-4 network keeps every pipe-2 apex brake of calls 4-5 (the trajectories are identical).
  * C1 decides the A status of about 7 gap rows per call (`gb13`). In call 5 that includes the useful touchdown take-off
    of e21 and the stomp presses of e4 and e16. C1 causes none of the call-5 deaths.
* **No candidate is built.** No edit tested here is clean. Each rescue would hinge on one game's near-tie and would carry
  collateral that the scans show.

## 1. Data, tools and checks

* **Step-4 cache** (`gb02_cache.py` → `cache4_000-005.npz`).
  * Exact pre-activations of all 512 units and Q under `work/try4.npz`, on every valid row of calls 0-5.
  * Call 5 against the recorded Q of the same network: max |dQ| 5.3e-5, argmax agreement 100%, hidden within 0.031
    (float16).
  * forward() check on 300 rows per call: ≤ 3.8e-5.
  * The reserved units 14 and 16 are dead in every recorded observation: max pre −1.37 and −4.54.
* **Goomba tracks for calls 4-5** (`gb03_objects.py`).
  * Same rule as gap23 `g01`/`g04`; the panorama is built from the pipe-zone pictures of calls 0-5.
  * Phase lock re-checked: at Mario's first x ≥ 520 the Goomba's left edge is 654-663 in every detected game. The
    exceptions are e6 (684) and e28 (672), as in calls 0-3.
* **Per-decision dumps** (`gb04_dump.py` → `dumps_004.txt`, `dumps_005.txt`, x 480-760). Each row has the state, the
  recorded and step-4 decisions with a_pref, and the Goomba offset and direction.
* **Traversals** (`gb05_traversals.py`, the gap23 `g06` extended with the run-up landing and the descent presses →
  `trav_001-005.txt`), **approaches** (`gb06_approach.py` → `approach_00N.txt`) and **situation sets** (`gb07_sets.py` →
  `sets_gb.npz`). The sets are:
  * GD, the gap descent;
  * GA, the gap-floor take-off ascents (the C1 zone);
  * TH, the ascents of hops from the pipe-2 top;
  * APEX (gap23 definition);
  * TD, the gap touchdowns;
  * LJA, the long-jump ascents.

## 2. The eight call-5 gap deaths: route and decisive decision

Calls 4 and 5 play the same trajectory through x 740 in every game except 0, 8 and 27 (`out_gb16_diverge_4v5.txt`).

| game (max x) | route | decisive decision(s) | then | class |
|---|---|---|---|---|
| **e0** (699), new | It lands on the pipe-1 top at 459 (random R, A-neutral). It **hops from the top at x 471** (R+A+B, a_pref +0.22) with hold 2 and lands at 579, A released. The L+A+B take-off at 579 (+1.24; L+A+B against A: 0.33) hits the pipe-2 wall (dx 4, 1, 3), so it crosses at dx 7. | **PRE press**: s83 x649 ft59 R+A+B (+3.89), then **s84 x656 ft66 R+A+B (+0.55)** | A-held touchdown at 663; R+A+B held 4 decisions; the Goomba is 36 → 23 px ahead, walking right; dies at 699 | network: pipe-1 hop near-tie + F2 at PRE |
| **e2** (679) | A high jump (apex ft 21 at x ~450). Presses while falling at 518-542 give an A-held landing at 554. A is held to the pipe-2 base (A, A, R+A+B, A), then R+A for 15 decisions. A random L+B releases it. The base jump from 593 is released at its apex over the top (R+B at 607, −1.14). The top landing at 621 has A released, so the next decision is a hop with hold 1 (R+A+B +4.37, R+B −1.21). | **random L+A at PRE** (x670 ft61); step 4 wanted R+A+B (+0.09) anyway | A-held touchdown at 677; the Goomba is 17 px ahead, walking left | half luck, half network (base route + F2) |
| **e8** (681), new | **Take-off at 501**, the earliest recorded (+3.10). A **random R** at take-off+6 cuts the hold, and Mario lands on the pipe-2 top at 621 holding A. **Random L, random L+B**, then a greedy L+B at 641 give a slow walk-off (dx 4-5). | descent presses at 645 ft58 (+0.33) and PRE 650 ft65 (**+4.16**) | A-held touchdown at 656. A random R+B releases A, but at s88 the network does not press (noop −0.49). The Goomba is 17 px ahead; dies at 681 | bad luck (3 random actions) + F2 |
| **e14** (683) | Take-off at 539 (A, +0.21, after R+B −1.13 and R+B −0.01). A **random U at take-off+2** cuts the hold to 2, so Mario lands on the pipe-2 top (611) and walks off at 12 px per decision. | none: an A-released touchdown at 671 and a jump at once (+0.40) | the Goomba is 19 px ahead at dx 12; Mario touches it while rising (the gap23 "room +19 at dx 12" pattern) | bad luck |
| **e19** (722) | Early take-off at 528, hold 6. Brakes: L+B 600 (this releases A), L+A 612, R+B 621. | **s70 x631 ft52 L+A (+0.04; L+A against L+B: 0.04)** while landing on the pipe-2 corner. It starts a corner jump with hold 2 and apex ft 36 at x 670 | the pipe-3 run-up holds (+1.5..+15.4) carry A into the pipe-3 base at 722; R+A with A held for 4 decisions; the Goomba arrives from behind | network: corner near-tie (the same as c2 e19) |
| **e20** (697) | A pipe-1-top hop at 468 (hold 2). Falling presses at 540-564 give an A-held landing at 576, then L+A+B (A held), R+B, base 594. The base jump is cut by a random R at take-off+1 and Mario falls back. A random L+B, then a base jump from 592 with a run-up: **released at the apex over the top** (s94 x608 R+B **−0.08**, s95 −0.56). The top landing at 622 has A released, so a hop with hold 1 follows (+4.87, then R+B −1.41). | descent presses: s103 x671 ft61 (+2.79), **PRE s104 x678 ft68 (+4.20)** | A-held touchdown at 685, then A, A. The Goomba is 29 px ahead, walking left | network: base-jump apex near-tie + F2 at PRE |
| **e22** (695) | A high jump. Falling presses at 525-549 give an A-held landing at 561, and A is held to the base: R+A for 9 decisions, then a random U. The base jump has hold 9, lands on the top holding A, and walks to the edge (L+B at 636). | s99 x654 ft59 R+A+B (+0.42). **At PRE, s100 x663 ft65, step 4 releases (noop −2.16) but a random R+A presses** | A-held touchdown at 672; the Goomba is 33 → 26 px ahead, walking left | bad luck (the network would have released at PRE) |
| **e25** (681) | Walk-off from the pipe-1 edge (a press at 476 that does not rise). Landing at 512 with A released, then **R+B, R+B, R+B at 512 / 524 / 536 (−0.37 / −0.12 / −0.05; R+B against A)**. **Mid take-off at 548** (+0.98). The apex brakes L+A at 620 and 632 put the touchdown behind the Goomba (gap23 section 4). | **PRE s67 x667 ft61 R+A+B (+1.18)** | A-held touchdown at 676; the Goomba is 13 px ahead; dies at 681 | network: hesitation near-tie + brakes after a mid take-off |

* **e19** was confirmed in the pictures (`img/c5_e19_corner_LA.png`). At s70 Mario is 3 rows above the pipe-2 top over its
  right part; at s71 he rises again; at s79-s83 he stands at the pipe-3 base with the Goomba behind.
* **The third Left decision at x 630-634** in the braked route is a coin flip in 5 of 7 call-5 flights:
  * noop against L+A within 0.01-0.13 in e1, e13, e23 and e15;
  * L+A against L+B by 0.04 in e19.

  It is harmless at ft 47, where e15 passed with L+A. It is fatal at ft 52 only because e19's first brake was an L+B,
  which released A at take-off+6 and kept the jump low.
* **e0 against e24.** Both are L+A+B take-offs at 579/582 that hit the pipe-2 wall and cross at dx 6-7.
  * e24 passed because its PRE was 3 rows lower (ft 69 at 654): there the network releases (−0.62).
  * e0's PRE is ft 66 at 656, where it presses (+0.55). See `img/c5_e0_descent_F2.png`.

## 3. Routes and outcomes, calls 1-5 (`gb10_route_table.py` → `out_gb10_route_table.txt`, `gb06`, `gb14`)

Class = x and A state at the last touchdown before the pipe-2 crossing jump (the "run-up landing").

| run-up landing | passed, calls 1-5 | call 5 | what follows |
|---|---|---|---|
| x ≤ 530, A released | 15/29 (call 3 without brakes: 3/8) | 3/6 (e8, e14, e25 die) | early take-off, braked; or hesitation to a mid take-off (e25) |
| x ≤ 530, A held | 34/47 | 9/10 (e19 dies) | release then press, take-off at 525-532 (e1, e5, e9, e19, e23); or A held to the base (e6, e12, e27), or until a random release (e16, take-off at 572) |
| x 531-560, A held | 0/4 (e2 ×4) | 0/1 | A held to the base, then the base route |
| **x 561-582, A released** | **14/15** | 3/4 (e0 dies) | take-off from the landing frame. **At 567-570 the speed stays 11-12** and the jump lands on the Goomba (stomp, A held) at 690-702. At 579-582 it hits the pipe-2 wall |
| x 561-582, A held | 16/22 | 4/5 (e22 dies) | the base route, or a random release (e24) |
| at the base (x ≥ 583), A held | 4/8 | 1/2 (e20 dies) | the base route |

* **Where these routes come from.**
  * The pipe-1 top decides most of them. Mario lands on it at x 443-466 and presses A on his first or second decision
    there (a_pref +0.15..+1.53).
  * **The landing x is about the hop x + 108:**
    * a hop at 459/464/466 lands at 567/570/569 and is followed by a late take-off (e18, e4, e3: X3 in every call);
    * a hop at 468/471 lands at 576/579 and leads to the base route (e17, e20), a wall hit (e0) or a random release
      (e24);
    * a press at 474-479 is a walk-off (no rise) that lands at 510-514, giving the early route (e5) or hesitation (e25).
  * Hold-1 hops at dx 7 land at 521 (e21, e28).
* **Base jumps** (`out_gb14_basejumps.txt`).
  * TOPWALK (A held into the top landing, then a walk-off): 7/8 in call 5. e22 died by a random action.
  * TOPJUMP (A released at the base-jump apex, then a hop with hold 1): 0/2 in calls 1, 2, 4 and 5 (e2, e20), and c3 e22
    died too.
  * In both TOPJUMP games the base jump started right after a random L+B. Mario took off at x 592-594, with leftward
    momentum, and then had a 1-2 px run-up. So at take-off+5/+6 he was already over the top (x 601-608), where a_pref
    is only +3.5, then −0.1..−1.1. In the TOPWALK games he was still at x 596-600 there (+8..+24).
  * See `img/c5_e20_basejump_tophop_F2.png`.

## 4. Lever (a): upstream levers that change the route (`gb12_scan.py`)

The scans use step-4 pre-activations on all valid rows of calls 0-5. A thresholded copy fires wherever its
pre-activation exceeds T, so "clean" means: targets above the maximum over the protected rows. The last column counts
the other rows that would fire as well.

| lever | targets | protected | best unit: clean coverage | rows outside the targets above the threshold |
|---|---|---|---|---|
| a1: release the A-held run-up holds (x 530-592, A held, step 4 wants A) so that the network jumps late instead of reaching the base | 348 | take-offs at x 480-600 and the first 3 rising decisions of the long jumps (595) | unit 26: 9.2% | 1 153 |
| a3: no apex brake after a mid take-off (take-off 541-560) | 21 | apex brakes after early take-offs (108) | unit 339: 47.6% | 5 168 |
| a4: no A when landing on the pipe-2 corner (descending, x 626-640, ft 50-55) | 27 | apex brakes, top hops, take-offs from the top (2 725) | 0% (all units) | — |
| a5: hold A at the base-jump apex over the top (x 600-618, ft 48-53) | 99 | apex brakes, every descent and ground decision where step 4 releases (2 404) | 0% (all units) | — |

**Why the routes would not pay even with a perfect gate.**
* **Base route to late take-off (a1).** The late take-off survives only at x 562-571:
  * at 567-570 it keeps dx 11-12 and lands on the Goomba;
  * at 576-582 it hits the pipe-2 wall (e0, e24: dx 4-7);
  * a release earlier in the run-up gives a mid take-off. For e6, e12 and e27 (landing at 516-517, A held) a release at
    their 3rd ground decision would take off at about 552. Mid take-offs with brakes are 0/2, while these three games
    pass by the base route today.
  * So a run-up release would need to hit a 10-px window, and the A-held runs are indistinguishable from the take-off
    states (round 4: no landing signal).
* **Pipe-1 top.** The hop-x lottery (section 3) is a position effect: a few px decide between the best route (late take-off,
  14/15) and the base route. Making the network walk off instead (landing at about 510) would trade 14/15 for the early
  route's about 75%.
* **Early long jump instead.** After a pipe-1-top hop Mario is airborne from x 470 to 570, so no early long jump is
  possible on those approaches. Where the network hesitates on the ground (e25 at 512-536; c3 e2 the same), the push
  needed (+0.05..+0.12 on A) is smaller than the margins of the releases that the main route needs one decision before
  its take-off:
  * e5 at 521: −0.15; e19 at 517: −0.27; e9 at 520: −0.32; e1 at 514: −0.34;
  * pushing A there would hold A instead and send those games to the base route.
  * Any such size would be fitted to one game.
* **e19's corner L+A** (+0.04 over L+B) is a single recurring game. No unit marks "about to land on the corner" (a4).
* **e20's base-jump apex release** (−0.08 after a random L+B run-up) has no unit either (a5). Both TOPJUMP games
  (e2, e20) start with a random L+B.

## 5. Lever (b): release the descent press only while Mario is high (`gb09_descent.py`, `gb08_unit_scan.py`)

**Upper bound with a perfect rule** (`out_gb09_descent.txt`).
* For every gap touchdown, the step-4 decisions on the recorded descent observations. After the apex A does not change
  the path, so these observations stay valid when only A changes.
* Classes:
  * CLEAN: step 4 never holds A in the descent;
  * HI_ONLY: A only while high, so a perfect high-only release gives an A-released touchdown;
  * LO: A also at a low row or at PRE, where the high-only release does not help.

| call | CLEAN | HI_ONLY | LO |
|---|---|---|---|
| 1 | 10 | 2 | 11 |
| 2 | 10 | 2 | 10 |
| 3 | 6 | 3 | 10 |
| 4 | 10 | 2 | 11 |
| 5 | 10 | 1 | 15 |

**The fatal call-5 descents, decision by decision:**
* e0: ft 59 +3.89, then **PRE ft 66 +0.55**;
* e8: ft 58 +0.33, then **PRE ft 65 +4.16**;
* e20: ft 61 +2.79, then **PRE ft 68 +4.20**;
* e25: **PRE ft 61 +1.18**;
* e2: PRE ft 61, a random L+A (step 4 +0.09);
* e22: ft 59 +0.42, then PRE ft 65, where step 4 releases (−2.16) but a random R+A presses;
* e19: its only HI_ONLY descent (presses at 681/693, ft 39/45) runs into the pipe-3 base and continues inside the C1
  run-up zone (705/717, a_pref +15.4/+8.9);
* e14: CLEAN.

**So a perfect high-only release would rescue none of the eight.** The premise that the network presses again at the
touchdown holds; but in the fatal descents it also presses at PRE.

**A perfect PRE release** (a landing-frame oracle, which the network cannot build: PRE against K1 has best AUC 0.59 over
units and 0.74 over conv features, from the landing report):
* it would make the touchdown A-released in e0, e8, e20 and e25;
* the Goomba room is then +36 walking right (e0, likely saved), +33 (e8, but a random R+B follows), +29 walking left
  (e20, marginal) and +13 (e25, not saved);
* so it would rescue at most 1-3 of the 8.

**No unit or copy tracks "high in the gap descent"** (`out_gb08_unit_scan.txt`).
* Targets: 87 high descent rows where step 4 holds A (calls 0-5).
* Protected, where A must stay:
  * gap-floor take-off ascents (the C1 zone, 741);
  * top-hop ascents (1 930);
  * long-jump ascents (749);
  * all rising rows with A held (7 245);
  * all take-offs (1 968);
  * apex rows (296).
* **0 of 76 live units** has a single target above its protected maximum, or above its 99.9% quantile.
* With protection restricted to x 560-760, the best is unit 170: 19.5% of the targets lie above the scene maximum
  (31.2), but the unit reaches 54.8 elsewhere.
* Height and vertical direction are not separable here, as found in rounds 3-4. In the same x band, the descent rows
  and the pipe-3 run-up ascents (K1-K3 at ft 61-68 and 55-61) look alike.

**High presses are not the harm.**
* In the braked route the network presses R+A+B at x 639-640, ft 54 (e1, e13, e15, e23: +0.38..+0.77).
* It then releases at PRE (ft 68-69, a_pref −0.30..−2.28) and jumps at the touchdown (+7.2..+8.8); see
  `img/c5_e13_braked_ok.png`.
* The difference between life and death is the PRE decision. That is the old F2 dilemma (PRE looks like K1), which has
  no handle.

## 6. Other checks

* **P1 and G1R** (`out_gb11_p1_gap.txt`). Unit 122 is exactly 0 on all 14 316 recorded rows at x 560-735 in calls 0-5. The
  gap Goomba is invisible to it. Step 3's P1 vote (122 → A) and step 4's G1R ramp change nothing in this zone.
* **C1** (unit 0 = relu(pre153 − 12) → R+A+B +0.35; `out_gb13_c1_descent.txt`).
  * It decides the A status of 7 gap descent or touchdown rows in call 5.
  * Useful: the touchdown take-off of e21 (s104 x678, +2.31; without C1 there is no take-off), and the presses before
    the stomps of e4 and e16.
  * Harmless: e2 s122 (PRE, but the random L+A happened anyway) and e25 s68 (the touchdown, with A already held).
  * Removing or gating C1 in the gap would cost e21's take-off and would not rescue any call-5 death.
* **Apex brakes.** The step-4 network brakes at the pipe-2 apex exactly as try2 did: the trajectories through x 740 are
  identical. The N1 veto (unit 12, pre227 > 16) does not touch them.

## 7. Luck versus flaw, and what to expect

* **Bad luck (no edit can help):**
  * e14: a random U at take-off+2;
  * e22: a random R+A at PRE;
  * e8: random R, L and L+B within 7 decisions;
  * e2: a random L+A at PRE, after a base route that itself came from an F2 run-up landing.
* **Network flaws without a handle:**
  * the PRE press (F2) in e0, e20 and e25;
  * the near-tie route choices: the pipe-1-top hop x (e0), the corner L+A (e19), the base-jump apex release (e20), the
    run-up hesitation (e25).
  * Each is a single recurring game whose deciding margin is 0.04-0.22. Every unit scan in sections 4-5 finds no
    separation.
* **For unseen games.** The gap kills about 6-8 of 30 games for step-4-like play: calls 4 and 5, with 2 of the 3 newly
  arriving games dying.
  * About half of these are random-driven.
  * The other half is F2 at PRE plus near-ties, and they need a rising/falling feature that the trained units, their
    cells and the conv features do not carry (rounds 3-4).
  * The phase-locked main route is already about 75% safe. The late take-off is about 93% safe but is reached only by a
    position lottery on the pipe-1 top.
* **Recommendation.**
  * Spend no step on the gap 2-3. No candidate is offered.
  * If an edit elsewhere changes the approach to pipe 2 (pipe 1, the first Goomba, the brick row), check the run-up
    landing x with `gb10`. Landings at 567-570 with A released are the best case; 576-582 and A-held landings at
    531-560 are the worst.
  * Re-check that `g20_replay.py` keeps all apex brakes.

## 8. Scripts and files

Run as `cd <packet> && <python> work/analysis/gap23b/<script> ARGS`.

**Library and tables**

| script | purpose | output |
|---|---|---|
| `gblib.py` | loaders, step-4 weights, cache access, zones, `copy_unit` | |
| `gb02_cache.py` | exact step-4 pre-activations and Q, calls 0-5; exactness and dead-unit check | `cache4_000-005.npz` |
| `gb03_objects.py` | objects and gap-Goomba tracks, calls 4-5 (gap23 method); phase check | `objs_004/005.npz`, `goomba_004/005.npz` |
| `gb04_dump.py CALL EP[,EP..] [XLO XHI]` or `CALL all` | per-decision dumps: state, recorded and step-4 decision, a_pref, Goomba | `dumps_004.txt`, `dumps_005.txt` |
| `gb05_traversals.py CALL..` | traversals with run-up landing and descent presses | `trav_001-005.txt/.npy`, `out_gb05_c123.txt` |
| `gb06_approach.py` | approach: pipe-1 passage, run-up landing, ground decisions | `approach_001-005.txt`, `approach_all.npy` |
| `gb07_sets.py` | situation sets GD / GA / TH / APEX / TD / LJA | `sets_gb.npz` |

**Questions and scans**

| script | purpose | output |
|---|---|---|
| `gb08_unit_scan.py` | lever (b): high-descent gate scan | `out_gb08_unit_scan.txt` |
| `gb09_descent.py` | lever (b): upper bound per touchdown (CLEAN / HI_ONLY / LO) | `out_gb09_descent.txt` |
| `gb10_route_table.py` | route outcome by run-up landing; pipe-1-top hops | `out_gb10_route_table.txt` |
| `gb11_p1_gap.py` | unit 122, P1 and G1R in x 560-735 | `out_gb11_p1_gap.txt` |
| `gb12_scan.py a1/a3/a4/a5` | lever (a) scans | `out_gb12_a1/a3/a4/a5.txt` |
| `gb13_c1_descent.py` | which earlier edit decides gap-descent A decisions | `out_gb13_c1_descent.txt` |
| `gb14_basejumps.py` | pipe-2 base jumps: apex decisions, TOPWALK / TOPJUMP | `out_gb14_basejumps.txt` |
| `gb16_diverge.py A B` | first divergence between two calls per game | `out_gb16_diverge_4v5/2v4/1v2.txt` |

**Pictures checked** (`gb15_show.py CALL EP S0 S1 NAME [COLS SCALE R0 C0 C1]`, all made by `gb15b_all.py`; each frame is
labelled with step, x, action and step-4 a_pref):

| file | what it shows |
|---|---|
| `img/c5_e0_p1hop_wallhit.png` | the hop from the pipe-1 top at 471; the landing at 579; the L+A+B take-off against the pipe-2 wall |
| `img/c5_e0_descent_F2.png` | the presses at 649 (mid-height) and 656 (PRE); the touchdown at 663 with A held; the Goomba ahead next to the bush |
| `img/c5_e19_corner_LA.png` | the brakes; the L+A at s70 just above the top's right part; the corner jump at s71; the pipe-3 base with A held and the Goomba behind |
| `img/c5_e20_basejump_tophop_F2.png` | the release at the base-jump apex over the top (s94 −0.1); the hop with hold 1 (s96-97); the presses at 671/678; the touchdown at 685 with A held |
| `img/c5_e25_mid_brakes_PRE.png` | the brakes at 620/632 after a mid take-off; the PRE press at 667; the Goomba right ahead at 676 |
| `img/c5_e8_random_walkoff_F2.png` | the random cut, the random L / L+B on the top, the slow walk-off, the PRE press |
| `img/c5_e2_tophop_randomLA.png` | the hop from the top with hold 1; the random L+A at PRE |
| `img/c5_e22_topwalk_randomRA.png` | the walk-off from the top; the random R+A at PRE |
| `img/c5_e13_braked_ok.png` | for comparison: the braked route with a high press at 639, the release at 648/658 and the jump at the touchdown at 668 |
