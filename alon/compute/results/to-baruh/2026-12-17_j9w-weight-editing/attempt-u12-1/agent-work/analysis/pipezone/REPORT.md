# Pipe zone (x 430-950) after step 1: what E1 and C1 did, what still kills Mario, and one more fix

Area: `work/analysis/pipezone/`. Data: `log/calls/000` (base network, 13 143 decisions) and `log/calls/001` (step 1 =
`work/try1.npz`, 3 481 decisions). I also used the state tables `state_000/001.npz`, my own object (enemy) tables, and
exact `forward()` replays on every recorded observation whose 4 frames are all recorded (13 053 + 3 391 rows). No game
was played and `mario_tool.py` was never run. Nothing was fitted or searched. The scripts are listed in section 8.

How games are compared: each game has the same random start and the same random-action schedule per decision index
in every call (`play()` makes one draw per decision, plus one more when the decision is random). So call 0 and call 1
are identical up to the first decision whose greedy action differs. That decision always lies on a non-random row, and
I attribute it to E1 or C1 by recomputing it with base+E1 only and base+C1 only (`p01_cache.py`, `p02_dump.py`).

## 0. Short answer

* **E1 worked as intended.**
  * Stuck rows (max Q < 5) fell from 10 526 to 719, and time-limit games from 5 to 0.
  * At every base Mario now pushes R+A. A random non-A action releases A, and the next R+A starts a standing jump
    that the network holds. Mean wait until that release: 19 decisions at the pipe-2 base, 34 at pipe 3, 20 at pipe 4.
  * Standing jumps cleared 7/9 at pipe 2, 8/10 at pipe 3 and only 4/7 at pipe 4. All 4 failures at pipes 2 and 3 were
    random cuts. All **3 failures at pipe 4 were the network's own R+B release** at take-off+1 or +3, with gaps of
    only 0.22-0.31.
  * Back-offs to the left are now short: 33 left decisions at the three bases, against 111 in call 0. One was fatal:
    ep 23 walked left from the pipe-4 base for 9 decisions, into a Goomba.
  * Pipe 3 was crossed in 16 games (call 0: 11) and pipe 4 in 10 (call 0: 5).
* **C1 worked as intended in the pipe-3 run-up.**
  * All 5 call-0 pivotal releases that recur identically in call 1 (ep 1 s78, 13 s75, 23 s81, 17 s89, 24 s80) now
    hold A.
  * 4 of those 5 jumps cleared pipe 3 directly (eps 1, 13, 17, 23). The ep 24 jump was too early and slow to clear
    even with a 17-decision hold.
  * In call 1, C1 decided 44 decisions: 21 non-A → A and 0 A → non-A.
  * The cost is that it also presses or holds A in descents and landings in the two gaps (10 of those 21 flips).
    This is the F2 pattern, and it is visible in eps 4, 23 and 25 and in the call-0 ep 20 landing release.
* **What still fails (13 games end at x 600-950):**
  * **The gap-2-3 Goomba, 7 games.**
    * 4 died in the gap: 3 F2 landings (eps 2, 20, 22) and 1 walk-off from the pipe-2 top followed by a jump that was
      too late (ep 14).
    * 1 came down onto the Goomba (ep 25).
    * 2 landed at the pipe-3 base holding A and were hit from behind while waiting (eps 12, 19).
  * **Between pipes 3 and 4, 6 games.**
    * Goomba from behind during a pipe-4 base wait: eps 4 and 21. Ep 21's wait came after its own R+B cut its
      standing jump.
    * Back-off from the pipe-4 base into a Goomba: ep 23.
    * Landed with A released but never jumped at the two Goombas (enemy blindness): eps 15 and 28.
    * F2 after a random cut: ep 18.
  * 4 of these 6 games (4, 15, 23, 28) had ended earlier in call 0, at x 722-723.
* **The four losing games are chance, not a systematic harm.**
  * Games 2, 12 and 20 first diverged at the pipe-2 base, where E1's push and wait replaced call 0's back-off. That
    re-rolled the phase of the gap-2-3 Goomba.
  * Game 17 first diverged where C1 held A, and it then cleared pipe 3 about 130 decisions earlier than in call 0.
    It later died in pit 1 after a random L cut its jump.
  * The only systematic element is C1's press-while-falling bias in the gaps. The call-0 success of ep 20 needed a
    release at the landing frame (s103) that C1 now overrides.
  * Each re-rolled game had only about a 43% chance of getting past pipe 4 (see 4.3).
* **Fix (new): `cand_E1t6_35.npz`.**
  * Dead unit 7 := relu(pre367 − 6) and votes R+A with +0.35. It is a thresholded copy of the stuck unit 367.
  * Offline on both calls it fixes all 3 pipe-4 standing-jump cuts (new A margin +0.45..+0.79). It also turns ep 23's
    fatal walk-back and ep 4's back-off into R+A.
  * No A → non-A flip, no first-Goomba (G1) change, and every C1 pivot is kept.
  * It changes 38 call-0 and 35 call-1 decisions. The only non-A → A flips are the pipe-4 jump holds plus 3 call-0
    rows: a longer hold in an ascent at x 855, and two call-0 back-off states that try1 no longer visits.
  * The gain is modest: I expect about +5..+15 on the mean score.
  * The big remaining killers (F2 into the gaps, the gap-2-3 Goomba, Goombas from behind during random-release
    waits) have no clean hand edit with the existing features. Section 6 gives the checks behind that.

## 1. E1 in call 1: pushing right at the bases

`p04_bases.py 1`, `p30_summary.py`, `p09_jumps.py 1`, `p12_need.py`.

| base | games with a base wait | decisions on the ground at the base | waits until the first release | standing jumps / cleared | why the failures failed | left decisions at the base | died while waiting |
|---|---|---|---|---|---|---|---|
| pipe 2 (x 586-594) | 2, 6, 10, 12, 17, 20, 22, 26 | 150 (call 0: 102) | 7 random: mean 18.9, median 15; 2 policy R+B releases (ep 17 s70, ep 20 s80) | 9 / 7 | random noop at take-off+4 (ep 6 s115); random R at take-off+1 (ep 20 s81) | 14 (call 0: 42) | none |
| pipe 3 (714-723) | 3, 4, 5, 10, 12, 15, 18, 19, 24, 28 | 378 (call 0: 193) | 10 random: mean 33.7, median 28 (5 to 78) | 10 / 8 | random D at take-off+2 and random noop at take-off+3 (both ep 24) | 6 (call 0: 47) | ep 19 after 4 decisions; ep 12 after 16 (Goomba from behind) |
| pipe 4 (890-899) | 3, 4, 5, 17, 21, 24 | 199 (call 0: 52) | 7 random: mean 19.9, median 23 | 7 / 4 | **policy R+B** at take-off+1 (ep 5 s215, a_pref −0.28; ep 5 s236, −0.22) and at take-off+3 (ep 21 s139, −0.31) | 13 (call 0: 22) | ep 4 after 13; ep 21 after 29 more (Goomba from behind) |

* **Mechanism confirmed.**
  * Mario almost always arrives at the base holding A (a_run 1-24) and pushes R+A. The exception is ep 3 at pipe 4:
    a random L+B, then a random A, at the arrival.
  * The first release then comes from the 5% random actions; the per-decision release rate is 0.05 × 7/12 = 0.029,
    so the mean wait is 34.
  * The next R+A is a take-off, and the network holds R+A+B or R+A for 13-17 decisions. Pipe 3 and pipe 4 base jumps
    reach feet row 49-50, the pipe-top row.
* **The base network's own releases are gone.** In call 0 it sometimes released at a base with R+B (ep 5 s156,
  ep 18 s105, ep 17 s311, ep 22 s118, ep 26 s142). Under E1 the policy never releases at a standing base, so every
  wait depends on the random schedule.
* **Pipe-4 standing jumps are fragile.**
  * At take-off+1..+3 the gap between R+B and R+A is only 0.28 / 0.35 / 0.31 (ep 5 s215, s236; ep 21 s139).
  * The stuck unit 367 is still 8-10 there, so E1 already helps. It flipped ep 17 s138-140 (R+A+B/R+B → R+A), and
    that jump cleared.
  * The need for the three failures is +0.031..+0.039 on top of E1's 0.20.
  * Pipe-3 base jumps do not have this problem. In call 1, take-off+1..+4 always kept A there: R+A in 73% of those
    rows (E1), R+A+B otherwise.
  * Picture: `img/ep5_p4jump_cut.png` (ep 5 s213-220: random R+B, R+A take-off, own R+B at take-off+1, Mario back at
    the base 6 decisions later).
* **Back-offs.**
  * E1 does not cover left choices made on arrival with low h367: ep 17 s111, ep 21 s125-126 (need +0.19..+0.60).
  * It also misses long A-held walk-backs: ep 23 s100-101 (need +0.14..+0.17) and ep 4 s135-138.
  * Most back-offs end after 1-4 decisions because E1 turns Mario around (R+A wins once h367 rises).
  * Ep 23 walked back for 9 decisions (x 887 → 835) into the second Goomba.
  * Ep 4 walked back from 894 to 862 and returned.
* **No one entered a left-edge trap.** In call 1 there are no time-limit games and only 719 stuck rows.
* **Picture of the waiting state** (`img/poses_c1_x722.png`, `p13_static.py`, `p14_pose.py`). The base observation is
  not static: Mario's walking animation keeps cycling while he pushes against the pipe, through 3 poses. The stuck
  units differ by about 1-2.5 between poses (for example 463: 21.4 / 18.6 / 19.2), but by more between backgrounds and
  episodes. So no pose-gated "release, then press" can be built from existing units without fitting to frames
  (section 6).

## 2. C1 in call 1: holding A in the run-up jumps

`p05_c1.py 1`, `p09_jumps.py 1`, `work/analysis/pipes/replay.py 0 …`.

* **Where it fires.** Unit 0 (relu(pre153 − 12)) is > 0 in 361 of 3 391 call-1 rows.
  * It changes the greedy action in 44 rows: 21 non-A → A, 0 A → non-A, the rest B or direction only.
  * By x: < 430: 0; 430-600: 8 (B or direction only, on the ground or early in the air before the pipe-2 base);
    600-722: 20; 722-820: 0; 820-900: 13; > 900: 3.
* **Pivots.** The call-0 pivotal releases that recur identically in call 1:

  | game | decision (take-off+k) | call 0 | call 1 | outcome in call 1 |
  |---|---|---|---|---|
  | 1 | s78 k1 | noop (a_pref −0.99) | R+A+B (+0.97) | held 13, cleared pipe 3, then pipe 4, died in pit 1 at 1125 |
  | 13 | s75 k1 | noop (−1.31) | R+A+B (+0.60) | held 14, cleared pipes 3 and 4, died at 1242 (Goomba on the brick group) |
  | 23 | s81 k1 | noop (−1.25) | R+A+B (+0.80) | cleared pipe 3, died at 887 (back-off at pipe 4) |
  | 17 | s87 k1 / s89 k3 | R+A / noop (−0.25) | R+A+B / R+A+B (+0.34) | cleared pipe 3 at s96 (call 0: s224 after a 130-decision base wait) |
  | 24 | s80 k3 | noop (−0.51) | R+A+B (+1.53) | held 17 but blocked: take-off at x 660 with dx 6 is too early and slow (F3) |
  | 5 | s175 (pipe 4) | — | — | did not recur (ep 5 diverged at s103) |

* **Extra gains in call 1.**
  * ep 21 s104: noop → R+A+B take-off on the landing frame at x 678, cleared pipe 3.
  * ep 10 s132: hold at take-off+1.
  * ep 6 s168: a hold beyond pipe 4.
  * Take-offs that are neutral for the zone: ep 5 s203, ep 24 s219 and ep 26 s176.
* **Collateral (the F2 pattern).** 10 of the 21 non-A → A flips press A while falling or keep A held at or after a
  landing:
  * Gap 2-3: ep 4 s90-91 (landed at 699 holding A, base wait, crossed); ep 25 s68 (came down onto the Goomba anyway);
    ep 2 s122 (a random L+A was taken anyway).
  * Gap 3-4: ep 6 s147; ep 17 s108 (U → R+A+B on the ground); **ep 23 s95-96** (L+B → R+A+B after a stomp, so Mario
    reached the pipe-4 base holding A and then backed off into the second Goomba); ep 26 s150; ep 13 s89 (random row).
  * In call 0, C1 also overrides the productive landing-frame release of ep 20 s103 (section 4).
* **Net.**
  * Clearly positive: 5 direct pipe-3 crossings (1, 13, 17, 21, 23) against one death it contributed to (23).
  * The descent presses are the price of the known limit: no unit separates "take-off+1" from "1 decision before
    landing" (pipes report, section 4.3).
  * No threshold of C1 separates them either: h0 is 5.6-10.1 at the good pivots and 2.0-13.1 at the collateral rows.

## 3. Every call-1 game that ended at x 600-950

`p08_deaths.py 1 600 760 …` and `… 761 950 …`. Picture sheets: `img/deaths_p23_c1.png` (rows = eps 2, 12, 14, 19, 20,
22, 25) and `img/deaths_p34_c1.png` (eps 4, 15, 18, 21, 23, 28), with the last 8 newest frames per game cropped around
Mario. A white bar marks a random action and a black bar an A-holding action. Object positions are from
`p03_objects.py` (the enemy-table method, with a background built from both calls).

| game | max x (call 0 → 1) | what happened (call 1) | class | randomness | E1/C1 role |
|---|---|---|---|---|---|
| 2 | 1792 → 679 | Standing jump from the pipe-2 base (E1), landed on the top with A released and hopped at once (released at take-off+1). Random L+A at s122 in the descent; try1's greedy was R+A+B too (C1 h0 4.9). Landed at 677 holding A with the Goomba at +14, walked into it. | F2 into the gap Goomba | random L+A decisive | E1 changed the timing; C1 would have pressed too |
| 12 | 1231 → 722 | Pipe-2 base wait of 45 (random U), walked off the pipe-2 top holding A. The landing-frame R+A+B at s143 came one frame early (no jump; the state table shows no rise), so Mario ran to the pipe-3 base holding A. No random release in 16 decisions; the Goomba came from behind (−50 → −19 px) at s163. `img/ep12_c1_end.png` | F2 → Goomba from behind during the base wait | no release in time | E1 timing |
| 14 | 683 → 683 | Pipe-2 top holding A, released at the edge (U), noop beat R+A by 0.01, walked off. Landed at 671 with the Goomba at +19, jumped too late. | walk-off into the Goomba | — | none (same as call 0) |
| 19 | 722 → 722 | Jump from the pipe-2 top over the Goomba, A re-pressed at the apex and held through the landing at the pipe-3 base. Goomba from behind 4 decisions later. | F2 → Goomba from behind | — | none (E1 only replaced L+A+B by R+A at the base) |
| 20 | 890 → 697 | Standing jump (E1 R+A instead of the call-0 L+A+B), top at x 621 with A released, hop released at take-off+1, R+A+B pressed while falling at x 670-677 (base network too). Landed at 685 holding A with the Goomba at +29. `img/ep20_c1_gap.png` | F2 into the gap Goomba | — | E1 timing; C1 enlarged the press margin |
| 22 | 722 → 695 | Walked off the pipe-2 top (L+B at the edge, random D), policy R+A+B and random R+A in the descent. Landed at 690 holding A in front of the Goomba. | F2 into the gap Goomba | random R+A replaced a noop release | E1 timing |
| 25 | 681 → 681 | Long jump over pipe 2 from the ground, came down onto the Goomba at 676-681. | landing on the Goomba | — | none (C1 press at s68 irrelevant) |
| 4 | 722 → 898 | Pipe-3 base wait 13, crossed. Walked off the pipe-3 top, stomped a Goomba (pop-up visible, `img/ep4_p34z.png`), ran to the pipe-4 base holding A, backed off 3 decisions, came back. Waited 13 with no release (the next random release is at s187). The second Goomba came from behind. | Goomba from behind during the pipe-4 wait | no release in time | E1 made the progress; E1t would not save it |
| 15 | 722 → 838 | Pipe-3 base wait 26, crossed. Walked off the pipe-3 top, landed at 805 with A released, ran right (R+B, R+B, U) into the 2 Goombas (+34/+59). The jump at 833 came too late. | no jump at the gap-3-4 Goombas | — | E1 made the progress |
| 18 | 864 → 861 | Pipe-3 base wait 45, crossed. Hop at 795 cut by a random R, R+A+B pressed while falling, landed at 829 holding A, R+A+B into the Goombas. | F2 (random cut) | random R | same death as call 0 |
| 21 | 898 → 898 | C1 take-off at 678, crossed pipe 3. Pipe-4 base: random noop at s135, take-off at 136, **own R+B at take-off+3** cut it. Waited 29 more, Goomba from behind. | pipe-4 standing jump cut by the policy → Goomba from behind | — | fixable (E1t) |
| 23 | 723 → 887 | C1 cleared pipe 3. Stomped a Goomba, C1 held A on the ground (s95-96). At the pipe-4 base with A held for 20 decisions, then L+A+B ×9 (E1 too weak) into the second Goomba. | back-off into a Goomba | — | C1 collateral + E1 gap; fixable (E1t) |
| 28 | 721 → 811 | Pipe-3 base wait 20, crossed. Walked off the pipe-3 top holding A (L+A ×3), released at the apex, landed at 796 with A released, R+B, R+B into the Goombas at +21/+46. | no jump at the gap-3-4 Goombas | — | E1 made the progress |

**Pattern counts in the zone (call 1).**
* The gap-2-3 Goomba killed 7 of the 23 games that entered the gap: 5 in the gap, 2 at the pipe-3 base. In 5 of the 7
  Mario was holding A when he touched down (F2).
* Gap 2-3 landings (`p11_landings.py 1`):
  * A released the decision before landing: 12 landings, 7 cleared pipe 3 directly, 1 died.
  * A held: 10 landings, 1 cleared, 3 died, 6 went to the base.
* Between pipes 3 and 4, 6 of 16 games died: 2 F2 or back-off, 2 Goomba from behind at the base, 2 enemy-blind runs.

## 4. The four losing games: first divergence and verdict

### 4.1 Game 2 (1792 → 679)
* **First divergence: s91, pipe-2 base.** x 594, A held 7 decisions.
  * Call 0: L+A+B. That starts 187 decisions of back-off and wandering between pipes 1 and 2.
  * Call 1: R+A (E1: h367 8.6, R+A 2.59 vs L+A+B 2.43).
* **Call 1 afterwards.** Random L+B at s106, standing jump at s107, then the hop and the F2 landing in section 3.
* **Call 0 afterwards.**
  * Crossed pipe 2 at s278 and landed in the gap at 685 holding A, with no Goomba near.
  * Its later 1792 included surviving pit 1 thanks to a random R at s343 (pipes report).
* **Verdict: chance.**
  * E1 did what it was built to do here: the pipe-2 phase fell from 187 to 23 decisions. That re-rolled the
    Goomba's phase.
  * The death needed the Goomba at the landing spot plus an A press in the descent, which was a random action here.
  * The systematic part is that try1 (C1) would also have pressed at s122, whereas the base network chose noop.

### 4.2 Game 12 (1231 → 722)
* **First divergence: s80.** x 562, on the ground before the pipe-2 base, A held.
  * Call 0: A. Call 1: R+A+B (C1, h0 3.4).
  * The A status did not change; only right and B did, so Mario reached the base 1-2 decisions earlier.
* **The decisive difference is E1 at the pipe-2 base.**
  * Call 1 pushed and waited 45 decisions for a random U.
  * Call 0 backed off for 98 decisions and crossed with a jump from the pipe-2 top at s183.
* **Both runs then reached the pipe-3 base holding A, with the Goomba following.**
  * The game's fixed random schedule has releases at s128 and s133 and then none until s212 (`p18_random.py`).
  * Call 0 at s199: Mario backed off a few px. The random L at s212 released A with the Goomba 34 px behind, the
    take-off came at s213, and pipe 3 was cleared.
  * Call 1 at s148: the next release was 64 decisions away, so the Goomba arrived first (s163).
* **Verdict: chance.**
  * The base network's alternative at the pipe-3 base, walking left holding A, runs into the same Goomba. This is how
    call-0 eps 1, 13, 19, 22 and 23 died.
  * C1's first change has no systematic effect (it does not change A).

### 4.3 Game 17 (1410 → 1119)
* **First divergence: s87.** This is take-off+1 of the pipe-3 run-up from x 665.
  * Call 0: R+A. Call 1: R+A+B (C1).
  * Then at s89 (take-off+3): call 0 noop releases A, so the jump is blocked and a 130-decision base wait follows.
    Call 1 keeps R+A+B (C1, h0 10.1) and Mario clears pipe 3 at s96.
* **This is exactly C1's intended effect.**
* **Afterwards.** Ep 17 then:
  * walked off the pipe-3 top and landed at 822 holding A;
  * waited 25 decisions at the pipe-4 base (E1), crossed at s146;
  * took off for pit 1 at x 1029 (s155);
  * had the jump cut by a **random L at take-off+1** (s156), then steered left in the air itself (L+B, L, L);
  * landed on the near lip at 1096 and walked into the pit at 1119 (`img/ep17_c1_pit1.png`).
* **Call 0.** Survived pit 1 and died at pit 2 (1410) by steering left in the air.
* **Verdict: chance with respect to step 1.**
  * The loss is downstream of the pipe zone and was triggered by a random action.
  * Leftward air steering near pits is a separate systematic flaw, and it killed this game in both calls.

### 4.4 Game 20 (890 → 697)
* **First divergence: s88, pipe-2 base.** A random L+B at s87 had just released A.
  * Call 0: L+A+B (take-off up and left). Call 1: R+A (E1, take-off straight up).
  * Both are standing jumps.
* **Call 1** (`img/ep20_c1_gap.png`).
  * Landed on the pipe-2 top at x 621 with A released (R+B at s94-95) and hopped at once, released at take-off+1.
  * The slow arc came down in the middle of the gap. R+A+B at s103-104 while falling: the base network also chooses it
    (a_pref +0.59 / +1.60) and C1 adds +2.2 / +2.6.
  * F2 landing at 685 with the Goomba at +29.
* **Call 0** (`img/ep20_c0_gap.png`).
  * Landed on the top at 610 holding A, ran across it at speed and walked off at 642.
  * On the landing frame (s103, x 678) the base network **released** A (noop, a_pref −0.88). It then jumped with A at
    s104 over the Goomba (+26) and pipe 3.
* **Verdict: mostly chance.**
  * The direction of the base jump changed the speed and position of the landing on the pipe top.
  * One systematic element exists: call 0's success depended on a landing-frame release that C1 now overrides. try1
    picks R+A+B at that s103 state (h0 9.3). The pipes report flagged this collateral before step 1 was scored.

### 4.5 Summary
None of the four first divergences is harmful as a mechanism. They are the intended E1 push at the pipe-2 base (2,
20), a B-only C1 change before the pipe-2 base (12), and the intended C1 hold (17).

They re-rolled games that had been lucky in call 0:
* 1792 needed a random release at pit 1.
* 1231 and 890 needed the gap Goomba to be away at the right moment.
* 1410 survived pit 1.

In call 1, a game re-rolled at the pipe-2 base had to pass the gap-2-3 Goomba (7 of 23 died there) and then the pipe
3-4 section (6 of 16 died). So reaching beyond pipe 4 had a probability of about 0.70 × 0.62 ≈ 0.43. Three of the four
dying in the zone is well within chance.

## 5. What still fails in the pipe zone, ranked

1. **F2 descents into the gaps (5 of 13 zone deaths, plus 2 indirect).**
   * A is pressed in the last 1-2 decisions of a descent from the pipe-2 or pipe-3 top, so Mario cannot jump when he
     lands in front of a Goomba.
   * The base network's position-triggered press does most of it. In call 1, C1 adds 4 such flips in gap 2-3 (in 3
     games) and 6 in gap 3-4.
   * Not fixable with existing features (pipes and enemies reports, and section 6).
2. **Goomba from behind during the random-release wait (eps 12, 19, 4, 21).**
   * The wait has mean 34, set by the 5% random schedule.
   * No unit tracks a Goomba behind Mario at a base (section 6.2).
   * This is bad luck given the mechanism. It is fixable only by not arriving at the base holding A, which is F2
     again.
3. **Pipe-4 standing jumps cut by the policy (3 of 7) and back-offs from the pipe-4 base.** Fixable: `cand_E1t6_35`.
4. **Gap-3-4 Goombas met with A released and no jump (eps 15, 28).**
   * The network's take-off there is position-triggered at x 819-860. Landing at 796-805 meets the Goombas first.
   * This is enemy blindness (enemies report).
5. **F3 run-ups** (take-off at x 660, dx 6-7; eps 15, 24 at pipe 3) only lead to a base wait. Not fatal by
   themselves.

## 6. Fixes: candidates and the checks behind the no-go answers

All candidate files are full float32 weight sets built on `work/try1.npz`. Protected arrays are bit-identical to
`base.npz` (checked by `p19_make.py` and `p31_check_cand.py`). Replay: `p20_replay.py`, exact `forward()` on 13 053
call-0 and 3 391 call-1 observations, against try1 (output in `replay_out.txt`). Situations: G1 (x 200-330), P2BASE,
P2TOP, GAP23air/gnd, P3BASE, GAP34air/gnd, P4BASE, STUCKoth, BEYOND (x ≥ 900) and others.

### 6.1 Recommended: `cand_E1t6_35.npz`, a thresholded copy of the stuck unit 367 voting R+A
```
7.weight[7,:] = 7.weight[367,:];  7.bias[7] = 7.bias[367] - 6.0   (= -6.107)
9.weight[:,7] = 0;  9.weight[2,7] = +0.35                          (dead unit 7, reserved; 0 in all recorded rows)
```
**Mechanism.** Unit 367 measures "blocked by a tall pipe" (`p22_h367.py`, try1 activations, both calls):

| situation | h367 |
|---|---|
| first 5 decisions of a pipe-4 standing jump | median 9.0, 28 of 30 rows above 6 |
| first 5 decisions of a pipe-3 standing jump | median 7.9 |
| standing or walking back at a base (q < 10) | median 8.1, 81% of rows above 6, max 18.9 |
| normal play away from the pipes | p99 4.3 |
| normal play near the pipes | p99 6.3-10.6, only 64 of about 4 470 play rows above 6 |

relu(h367 − 6) is therefore active almost only in blocked states. In those states R+A is the right action:
* push right holding A at the base;
* keep A in the standing jump along the pipe face;
* turn back towards the base instead of walking left.

**Size.**
* The three pipe-4 cuts need (Q[R+B] − Q[R+A]) / (h367 − 6) = 0.28/3.1 = 0.090 (ep 5 s215), 0.50/3.1 = 0.16 (s217),
  0.35/3.1 = 0.113 (s236) and 0.31/2.2 = 0.14 (ep 21 s139).
* ep 23's first walk-back decision (s100) needs 2.06/6.1 = 0.34.
* +0.35 covers all of these. The smallest margin is ep 23 s100: R+A ahead of L+A+B by 0.35 × 6.1 − 2.06 ≈ 0.07.

**Replay against try1.**

| | call 0 | call 1 |
|---|---|---|
| greedy changed | 38 (0.29%) | 35 (1.03%) |
| non-A → A | 3: ep 21 s144 (hold in an ascent at x 855); ep 20 s132 and ep 2 s207 (in call-0 back-off or wandering states that try1 no longer visits) | 5, all pipe-4 standing-jump holds: ep 5 s215, s217, s236; ep 21 s139, s142 |
| A → non-A | 0 | 0 |
| G1 (x 200-330) | 0 / 322 | 0 / 322 |
| other changes | L+A+B → R+A at bases and walk-backs (25); R+A+B → R+A (B only, 10) | L+A+B → R+A (27); R+A+B → R+A (3) |

**Pivots.**
* Pipe-4 cuts fixed: ep 5 s215 (A margin +0.79), s236 (+0.73), ep 21 s139 (+0.45).
* Back-offs fixed: ep 23 s100-108 and ep 4 s135-138.
* Not fixed: the arrival back-offs ep 17 s111 and ep 21 s125, where h367 is still 7.5-9.5. Both turned around by
  themselves in call 1.
* Kept: all 6 C1 pivots, and the productive pipe-2-base R+B releases (ep 17 s70, ep 20 s80).
* `work/analysis/enemies/replay.py` shows G1: 0 changes; near-enemy rows: 0 A → non-A.

**First changed decision per game (call 1).**
* At the pipe-2 base, as L+A+B → R+A, 1-2 decisions earlier or a take-off straight up instead of up and left: games
  10, 12, 17, 20, 26.
* At the pipe-4 base or in the jump: games 3, 4, 5, 21, 23, 24.

**Expected in a game.**
* ep 21 would hold its s136 jump and leave the pipe-4 base before the Goomba arrives.
* ep 23 would stay at the base instead of walking into the Goomba. That is only a 50/50 survival, because it still
  waits for a random release.
* ep 5 (1518) would cross pipe 4 about 50 decisions earlier: a re-roll.
* ep 4 is not saved: its next random release comes too late.
* On unseen games: about 1 in 5 games reaches the pipe-4 base. About 40% of their standing jumps are cut today, and a
  cut costs another wait of about 20-34 decisions with Goomba-from-behind risk. Estimate: +5..+15 on the mean.
* It combines additively with E1 and C1. It uses dead unit 7, leaving 8 and 9.
* Scale is free: s·row, s·bias and 0.35/s give the same function, if a smaller 7.bias change is preferred.

### 6.2 Other candidates replayed (do not use, or only as variants)

| file | edit (on try1) | call 0 / call 1 changed | non-A → A | A → non-A | pipe-4 cuts fixed | ep 23 s100 | problem |
|---|---|---|---|---|---|---|---|
| `cand_E1t6_25` | as 6.1 with +0.25 | 30 / 34 | 2 / 5 | 0 / 0 | 3/3 (+0.23..+0.48) | no (s101-108 yes) | weaker variant, acceptable |
| `cand_E1t7_35` | threshold 7, +0.35 | 27 / 32 | 2 / 5 | 0 / 0 | 3/3 (ep 21 only +0.10) | no | thinner margins |
| `cand_E1b06` | 9.weight[2,367] += 0.06 | 84 / 24 | 23 / 6 | 0 / 0 | 3/3 (+0.18..+0.26) | no | non-thresholded, so it also presses A while falling where h367 is only 3-4 |
| `cand_E1b10` | += 0.10 | 150 / 35 | 43 / 6 | 0 / 0 | 3/3 | no | the same, larger |
| `cand_L367_10` | 9.weight[6..9,367] −= 0.10 (left veto) | 139 / 26 | 44 / 0 | 2 / 1 | 0/3 | no (s102 yes) | does not fix the jump cuts; A → non-A flip at pipe 1; many L+A/L+B → A |
| `cand_E1b06_L367_10` | both | 188 / 36 | 54 / 6 | 0 / 0 | 3/3 | no (s101 yes) | union of the problems |

The `cand_E1b06` presses are F2-type and would come back as unseen-game risk:
* call-1 ep 1 s105: x 952, descending from the pipe-4 top, R+B → R+A, before pit 1;
* call-0 ep 2 s268: x 581, descending to the pipe-2 base;
* call-0 ep 12 s98: a take-off in the area between pipes 1 and 2.

Thresholding at 6 removes all of them, because h367 is 2.7-4 there.

### 6.3 Ideas checked and rejected
* **"Release, then press" at the base from the walking animation** (`p13_static.py`, `p14_pose.py`). While Mario
  pushes, the newest frame cycles through 3 leg poses. Q[R] − Q[R+A] moves by only about 0.4 between poses (−3.63 /
  −3.25 / −3.32 at pipe 3, eps 3/18/24), while the base-to-base and episode-to-episode spread of the units is larger.
  A pose-gated release would need a pose detector fitted to frames. Not allowed and not robust.
* **Release when a Goomba approaches from behind at a base** (`p16_goomba_base.py`).
  * On 744 base rows (107 with an object behind), the best rank correlation with the Goomba's distance is 0.42 at
    pipe 3 (unit 379; means 11.4 vs 9.9) and 0.59 at pipe 4 (unit 129: 0 → 4.9 on 52 rows).
  * No unit gives a band to gate a one-decision release on.
  * A release alone also repeats on the next, almost identical observation, so it never gives the press that is
    needed.
* **Jump from the pipe-2 top edge instead of walking off** (`p15_p2top.py`, 22 visits in both calls).
  * Mario lands on the top holding A, keeps R+A+B (a_pref +5 → +0.3 towards the edge), releases at x 630-636 and
    walks off. A jump would need the release one decision earlier and the press at the edge.
  * Two opposite flips one decision apart, keyed to the x position, can only be built by fitting.
* **Release on the ground after an F2 landing in gap 2-3.** On the ground at x 670-715 the A-held state (a_pref
  +0.1..+5.6) is visually the same as the A-released landing state where the run-up take-off must happen (a_pref
  +0.4..+7.7). Any release push there kills the C1-held run-up jumps.
* **Restricting C1 to rising states or to gap 2-3.** The collateral and the good rows overlap in h0 (4.9-13.1 vs
  5.6-10.1), in x and in feet row. A weaker C1 (0.30) loses ep 13 (pipes report).
* **Earlier jump in gap 3-4 for eps 15 and 28.** Position-only, enemy-blind. It trades Goomba deaths for pipe-4 base
  waits holding A. Not proposed.

## 7. Recommendations for the lead
1. If a step is spent in this zone, use **`work/analysis/pipezone/cand_E1t6_35.npz`**. It is small and keyed to
   "blocked by a tall pipe", and it has no A → non-A flip in either call. It is built on try1 and uses dead unit 7, so
   it stacks with edits in other areas that use other units.
2. Things to check in the next call:
   * pipe-4 base jumps: how many cleared;
   * left decisions at the pipe-4 base (13 in call 1);
   * ep 21 and ep 23 (should no longer die at 887-898).
3. Do not read the losses of games 2, 12, 17 and 20 as harm from E1 or C1. They are re-rolls of lucky call-0
   trajectories. Comparing scores per game across calls is noisy whenever the first divergence comes before the game's
   max x.
4. The real remaining lever in this zone is the same as elsewhere: an A press late in a descent, so that Mario lands
   holding A (F2). The gap-2-3 Goomba then decides most games. Until a feature for rising versus falling exists, the
   zone is about 30% fatal per traversal, and the pipe-4 base wait remains a random-release lottery.

## 8. Scripts, data and pictures (all in `work/analysis/pipezone/`; run as `cd <packet> && <python> work/analysis/pipezone/<script> ARGS`)

**Shared helpers and caches**

| script | what it does |
|---|---|
| `pzc.py` | shared helpers; `variants()` = base, try1, base+E1 only, base+C1 only |
| `p01_cache.py CALL` → `cache_CALL.npz` | exact Q of the 4 networks and hidden of base/try1 on every valid row (check: max \|Q − recorded\| 5e-5, argmax 100%) |
| `p03_objects.py CALL` → `objs_CALL.npz` | moving-object table; enemy-table method, background built from both calls |

**Per-game listings and pictures**

| script | what it does |
|---|---|
| `p00_overview.py` | first divergence per game |
| `p02_dump.py CALL EP [FROM TO]` | per-decision dump: state, greedy of the 4 networks with the E1/C1 attribution, h0/h367/h153, objects |
| `p06_show.py`, `p07_zoom.py` | pictures |
| `p08_deaths.py CALL XLO XHI N K NAME` | death listings and sheets |
| `p18_random.py CALL EP FROM TO` | fixed random schedule |

**Situation statistics**

| script | what it does |
|---|---|
| `p04_bases.py CALL` | base visits |
| `p30_summary.py` | base headline numbers |
| `p05_c1.py CALL` | C1 activity and decided decisions |
| `p09_jumps.py CALL` | copy of the pipes analyst's `jumps.py` |
| `p10_fates.py` | pipe arrivals and crossings per game in both calls |
| `p11_landings.py CALL` | gap landings |
| `p15_p2top.py CALL` | behaviour on the pipe-2 top |

**Need and representation checks**

| script | what it does |
|---|---|
| `p12_need.py [ACTION UNIT]` | need statistics for E1-type edits |
| `p13_static.py`, `p14_pose.py` | the base observation is animated |
| `p16_goomba_base.py` | no Goomba-behind unit |
| `p17_dead.py` | units 7-9 are dead |
| `p22_h367.py` | h367 by situation |

**Candidates and replay**

| script | what it does |
|---|---|
| `p19_make.py NAME…` | writes `cand_*.npz` |
| `p31_check_cand.py FILE` | verifies a candidate file |
| `p20_replay.py FILE…` | replay against try1 on both calls |
| `p21_changes.py FILE [--aflip] [--nostuck]` | lists the changed decisions |
| `replay_out.txt`, `changes_E1t6_35.txt`, `changes_L367_10_aflip.txt` | saved outputs |

**Pictures** (`img/`): `deaths_p23_c1.png`, `deaths_p34_c1.png`, `ep20_c1_gap.png` vs `ep20_c0_gap.png`,
`ep12_c1_end.png`, `ep17_c1_pit1.png`, `ep5_p4jump_cut.png`, `ep4_p34*.png`, `poses_c1_x{594,722,898}.png`.

Caveats:
* Object detection in front of the hill (x 780-870) is sparse.
* The ep 4 stomp is inferred from the score pop-up and the failed take-off at s127.
* The replay covers only recorded states. After the first changed decision a game visits new states.
