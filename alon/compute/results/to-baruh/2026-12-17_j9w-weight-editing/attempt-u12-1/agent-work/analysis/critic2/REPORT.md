# Critic 2: adversarial review of step 3 (call 4 = its own play, plus calls 0-3)

Area: `work/analysis/critic2/`. Everything is offline:
- exact `forward()` on recorded observations of calls 000-004 (cache check: max |Q - recorded| ≤ 5.3e-5 and argmax
  agreement 100% in every call; call-4 hidden = recording within 0.031);
- the state tables;
- the pair Goomba detector of `pairs/goomba.py`.

`mario_tool.py` was never run. Nothing was fitted or searched. Scripts are listed in section 8.

Step 3 = step 2 + three changes (all in `work/try3.npz`):

| name | change | purpose |
|---|---|---|
| **E122** | `9.weight[5,122] += 0.6` | unit 122 ("Goomba ahead on the ground") votes for A, a jump with no direction |
| **E10** | `9.weight[3,10]` 2.0 → 10.0 | protects unit 10's first-Goomba release (R+B) against E122 |
| **E4** | dead unit 4 = relu(pre230 − 31), Left actions −2.0 per unit | no Left braking in the descent behind a tall pipe |

"Decides" on a row means that removing that edit alone from try3 changes the greedy action. Only non-random rows count.

## 0. Short answer

**Verdict: keep all three edits as they are. Nothing is systematically harmful enough to revert or resize.**

**Totals.** The +69.8 gain of call 4 over call 2 (+2,095 px summed over 30 games) splits into two parts:
- **+2,125 px from 19 games** that physically diverge in the pipe-3 descent into the gap 3-4 (x 776-809). There E122
  turns the network's L+A braking into A.
- **−30 px from 4 first-Goomba games** that were already lost (F2: A held at the landing). There E122 turns
  R+A+B into A.
- Seven games are identical in both calls.

**(a) E122: acted as designed, and is in fact the main step-3 actor.**
- It decided 98 call-4 decisions: first Goomba 20, gap 3-4 60, pipe 4 2, post-pit-2 pair 16. It decided nothing at
  the block group, pit 2 or beyond x 1540.
- **Post-pit-2 pair: 5 of 6 arrivals passed** (call 2: 2/6; calls 0-3: 3/14; one-sided Fisher p = 0.018).
  - E122 produced the take-off in five arrivals:
    - game 10 at x 1503, dc1 35: exactly the jump the pairs report predicted;
    - game 4 at x 1496, dc1 44;
    - game 18 at x 1507, dc1 28;
    - game 3 at x 1516, dc1 20: late, but it passed;
    - game 17 at dc1 14, too late: it died.
  - In game 24, E122 held A while Mario fell onto the pair after his own bonk, and he stomped through.
  - Game 17 is a limitation of unit 122 itself, not a size problem. h122 was 0 at dc1 40 and 0.3 at dc1 28.
- **F2 risk:**
  - It caused 25 A presses while falling (24 in the gap-3-4 descent, 1 after pipe 4). They made 9 landings A-held, all
    in the gap 3-4.
  - 7 of those 9 games released A and jumped 1-3 decisions later and passed pipe 4. The other 2 (games 23 and 28) died
    exactly as they did in call 2.
  - **No call-4 death is attributable to an E122 decision.**
- First Goomba: it decided only in the four F2 death games (0, 7, 8, 27), where it changed R+A+B → A on the ground with
  A already held. These games were lost in both calls; they lost 5-10 px each.
- Robustness:
  - Under 3 HUD swaps and 6 camera shifts (±1/3 .. ±1 column), its gap-3-4 and pair decisions are kept in 95-100% of
    variants, against 42-55% without the edit.
  - Its near-flips at the block group and in the pit-1 run-up are far from flipping (an extra push of at least 2.7
    per unit would be needed).

**(b) E4: correct, harmless, and mostly redundant.**
- **It never fired before pipe 3.** In calls 0-4 it was active only at x 765-1003.
  - The largest pre230 before x 736 is 29.41, on a start-screen row where Left is not greedy.
  - The largest on any greedy-Left row before pipe 3 is 26.12.
- It decided only 8 call-4 decisions. 6 of them are L+A → A in the gap-3-4 descent, on rows where E122 alone would not
  have removed the brake.
- Removal of the braking in the gap-3-4 descent of call 4 (53 airborne rows where step 2 would brake):

  | which edit removes the brake | rows |
  |---|---|
  | E122 alone suffices | 16 |
  | E4 alone suffices | 5 |
  | either alone suffices | 18 |
  | both needed together | 2 |
  | still Left | 12 |

- **Gap-3-4 crossings improved:**
  - deaths at x 736-944 fell from 7 to 4 in the same 19 games: 4 rescued (4, 12, 16, 18), 1 lost (21), 3 died in both
    (15, 23, 28). The paired test is not significant on its own (McNemar p = 0.375);
  - no-braking play in calls 3 + 4 passed 23/28, against 12/19 in call 2 (p = 0.13).
  - **The mechanism is speed.** The median landing moved from x 805 to x 816 at full speed. A-held landings did not
    hurt: 13/17 passed in call 4.
  - **The credit belongs mainly to E122, not E4.**
- At pipe 4, E4 removed only 1 of 28 greedy-Left airborne rows (x 898-1000). The pipe-4-top braking (pre230 21-30)
  still precedes 3 of the 4 call-4 pit-1 deaths.

**(c) E10: no misfire.**
- Unit 10 was active on 5 call-4 rows.
  - Four are the designed first-Goomba releases (games 11 and 16, identical to call 2).
  - One is new: x 1782, game 10 step 241, pre139 15.82, the highest value ever recorded outside the first Goomba. That
    stretch is the 768-px repeat of the first-Goomba background (246 + 2×768) with `?` blocks, and Mario was bouncing
    on the x-1800 Goomba pair. R+B was greedy anyway; the decision did not change.
- **Latent risk:** E10 makes any unit-10 firing 5× stronger (R+B +10 per unit). A firing during a jump's ascent near
  x 1700-1800 would now cut the jump. This is not observed, and it is irrelevant until the x-1800 pair is solved.

**(d) First divergences, call 2 → call 4 (section 5).**
- The first differing action of 22 games is an E122 decision. The other is game 16 (E10: a release while falling at the
  first Goomba).
- The physical divergence (first differing picture) is in the gap-3-4 descent for 19 games and at the first Goomba
  for 4. Games 11 and 16 changed actions at the first Goomba too, but the pictures stayed identical for another 100-280
  decisions.
- Cause of the physical divergence: E122 in 20 games, E122-or-E4 in 2, E4 alone in 1 (game 11).
- **The six losses are chance, not systematic harm.** All are re-rolls from the gap-3-4 descent, and no step-3 unit
  decided anything within 13 decisions of any of these deaths:

  | game | change | where it died in call 4 | why |
  |---|---|---|---|
  | 6 | −293 | block group | take-off held 3 decisions, the known coin flip |
  | 11 | −91 | pit 2 | random L+A+B hop, then a random L+A |
  | 13 | −114 | pit 1 | own pipe-4 braking, landing at 984, hop, F2 |
  | 21 | −760 | pipe-4 base | the standing jump had the **same actions and the same random actions** as in call 2 (random noop at step 135, random L+A at step 141) but fell back by a pixel (x 898 vs 901 at the apex); a Goomba then killed Mario at the base |
  | 24 | −280 | Koopa (x 1673) | own F2 press while falling |
  | 26 | −89 | pit 2 | random down, then a random left near the edge |

**Candidates.**
- No corrected candidate is needed, so none is recommended for a step.
- One optional extension was built and replayed: **`cand_e4t28.npz`** (E4 threshold 31 → 28), rated weak.
  - It is safe before pipe 3: 0 recorded changes, and 0 Left decisions removed among 411 × 9 perturbed observations.
  - It keeps all apex brakes and pivots.
  - It reaches only the later pipe-4 lefts, not the decisive first ones, so its gain at pit 1 is small and uncertain.
- A cap on E122 at the first Goomba was evaluated and is ineffective (section 6).

## 1. Data, tools, exactness

- **Cache** (`k01_cache.py` → `cache_000..004.npz`, valid rows 13,053 / 3,391 / 3,864 / 2,621 / 4,024). It holds the try3
  pre-activations of all 512 units and the exact Q of try2 and try3.
- **Check:** the Q of the network that played each call matches the recording within 5.3e-5, with argmax agreement 1.00000.
  - The try2 Q rebuilt from try3 activations, with unit 4 dead, matches the exact try2 Q within 1.9e-5. Unit 4 was dead
    in try2 on all recorded rows.
- **Zones** (`k00_lib.py`):

  | zone | x |
  |---|---|
  | START | < 200 |
  | G1 | 200-330 |
  | RUN1 | 330-560 |
  | P2 | 560-640 |
  | GAP23 | 640-736 |
  | GAP34 | 736-898 |
  | P4 | 898-990 |
  | PIT1RUN | 990-1104 |
  | PIT1 | 1104-1140 |
  | MID | 1140-1290 |
  | PIT2RUN | 1290-1376 |
  | PIT2 | 1376-1440 |
  | PAIR | 1440-1560 |
  | LATE | ≥ 1560 |

- **Call 4 is on-policy.** Its recorded action equals the try3 greedy action unless the row is random, so "decides" in
  call 4 is what actually happened. In calls 0-3 the same numbers are counterfactual replays.

## 2. (a) The unit-122 A vote (E122)

### 2.1 Where it fired and what it decided (`k03_fire.py`, `out_k03_fire.txt`, `out_k03_list_E122_c4.txt`)

**Call 4: active rows and decided rows by zone**

| zone | active rows | decided | what it decided |
|---|---|---|---|
| G1 | 126 | 20 | R+A+B/R+A → A with A already held (16); L+A → A on the ground (4). All in the F2 death games 0, 7, 8, 27, plus the two invisible take-off rows (game 11 s36, game 16 s47) |
| GAP34 | 85 | 60 | L+A → A (19: braking removed); noA → A in the descent (24), ascent (2) and at the landing (4); A-keeping direction changes (11) |
| P4 | 10 | 2 | game 5 s120: R+B → A on the ground after a random L+A+B, delaying a release by one decision; game 10 s158: up → A while falling |
| PIT1RUN | 5 | 0 | |
| MID | 12 | 0 | |
| PAIR | 25 | 16 | 5 take-offs (games 3, 4, 10, 17, 18); 8 A holds in the ascent or at the apex (L+A → A or noop → A, no braking); 3 A holds while falling onto the pair or standing on it after game 24's bonk |
| LATE | 5 | 0 | |
| **total** | **268** | **98** | |

The off-policy replays of calls 0-3 give 77 / 77 / 98 / 46 decided rows, in the same zones.

### 2.2 F2 accounting (`k06_f2.py`, `out_k06_f2.txt`; `k05_gap34.py`, `out_k05_gap34_c2/c4.txt`; `k26_gap34_dc.py`)

**Presses and landings**
- E122 turned a non-A action into A while Mario was in the air on 31 call-4 rows:
  - 25 while falling: GAP34 24, P4 1. These are the F2 risk;
  - 6 rising: holds in the ascent.
- Only 9 of them were the last decision before a landing. Those 9 landings were A-held because of E122, all in the
  gap 3-4.
- For comparison, 127 call-4 landings were A-held by the network itself (try3 with and without E122 both press A).
- Counterfactual for calls 0-3: 2 / 8 / 10 / 2 landings would be made A-held.

**The 9 E122-caused A-held landings in call 4** (dc = distance to the gap-3-4 Goombas where detected)

| game | landing x | dc | what happened | outcome |
|---|---|---|---|---|
| 3 | 803 | +41 | release at landing+1, jump at +2 | passed (later a base wait after random actions in the pipe-4 jump) |
| 6 | 802 | | release +1, jump +3 | passed |
| 10 | 816 | | release +3, jump +4 | passed |
| 11 | 814 | | release +1, then a base wait of 7 | passed |
| 12 | 816 | +42 | own release at the landing, jump +1 | passed |
| 16 | 813 | +30 | release +1, jump +2 | passed |
| 18 | 803 | +66 | release +1, jump +3 | passed |
| 23 | 809 | | random A-holding actions only, then a base wait of 49 | **died 898; call 2 died there the same way** |
| 28 | 804 | +12 | contact the next decision | **died 807; call 2, landing with A released, also did not jump and died at 811** |

**Gap-3-4 traversals, call 2 → call 4**

| | call 2 | call 4 |
|---|---|---|
| traversals | 19 | 19 |
| passed pipe 4 | 12 | 15 |
| A held at landing | 13 (9 passed) | 17 (13 passed) |
| pipe-4 base waits | 7 | 6 |
| median landing x | 805 | 816 |

So the predicted F2 cost in the gap 3-4 ("3-11 rows per call, then a pipe-4 base wait") did not show up as deaths or as
extra base waits. The landing comes at full speed, the network releases within 1-3 decisions, and it jumps the Goombas.

**Other zones**
- At the first Goomba, E122 never turned a can-jump ground row into a jump start. All 20 decisions keep A held or keep
  the same jump (`out_k03_list` for calls 0-3).
- Near pipe 4 (x 940-1000), unit 122 was active on only 1 of the 38 can-jump ground rows of calls 0-4. Its vote there
  was 3.39 against a gap of 3.95, so there was no flip and no extra coin-flip hop (`k17_p4_landing.py`).

### 2.3 Did any E122 decision lead to a death? (`k13_deaths.py`, `out_k13_deaths.txt`)

Step-3 decisions within the last 20 decisions of a call-4 death:

| games | what the decisions were | verdict |
|---|---|---|
| 0, 7, 8, 27 (first Goomba) | R+A+B → A with A held | lost in both calls; −5 … −10 px each |
| 4, 24 (Koopa) | the pair decisions that passed the pair, 12-13 decisions earlier | the deaths followed the network's own F2 press at x 1604 / 1631 |
| 15, 28 (gap 3-4) | descent votes | both died in call 2 at the same place. Game 15's A-held landing was the network's own R+A+B; game 28 had no jump option at dc 12 |
| 17 (pair) | a late A at dc1 14 | without the vote it would have been noop; dead either way |

Pit 1:
- Pit-1 deaths 1, 5, 12 and 13 had no step-3 decision in their last 20 decisions.
- Game 5's s120 (above) delayed its coin-flip hop by one decision; that game died at pit 1 in call 2 as well.

**Conclusion: no call-4 death is attributable to an E122 decision.**

### 2.4 The intended jumps at the post-pit-2 pair (`k07_pair.py`, `out_k07_pair_c4.txt`, `img/c4_pair_jumps.png`)

| game | take-off (x, dc1) | decided by | without E122 | outcome |
|---|---|---|---|---|
| 4 | 1496, 44 (in the window) | E122, A | R+B | passed, died at the Koopa (1674, own F2) |
| 10 | 1503, 35 (in the window; the pairs report's predicted c2 e10 s238 jump) | E122, A | R+B | passed, died at the x-1800 pair (1794) |
| 18 | 1507, 28 (window edge) | E122, A | noop | passed, died at the x-1800 pair (1782) |
| 3 | 1516, 20 (late) | E122, A | noop | passed (lucky; the geometry model calls this a hit), died at 1794 |
| 24 | own R+A+B at 1470 (bonk zone) | | | E122 held A while falling onto the pair; bonk-and-stomp as in c2 e24; passed, died at the Koopa (1673, own F2) |
| 17 | 1522, 14 | E122, A | noop | too late, died 1527. h122 was 0.0 at dc1 40 and 0.3 at dc1 28, the window decisions |

Notes:
- Game 17 would need a weight of 3.5 per unit at dc1 28 and cannot flip at all at dc1 40. Resizing E122 cannot fix it.
- The sheet `img/c4_pair_jumps.png` shows Mario in the air above both Goombas in games 4, 10 and 18, and running into
  the pair in game 17.

### 2.5 Robustness for unseen games (`k14_probe.py`, `out_k14_probe.txt`)

All 106 call-4 rows decided by E122 or E4 were perturbed: 3 HUD swaps (score, coins and time digits from other
observations) and scene shifts of −1, −2/3, −1/3, +1/3, +2/3 and +1 column.

**Share of variants that keep the intended class** (E122: holds A; E4: no Left), with the edit / without it

| group | rows | HUD swap | scene shift |
|---|---|---|---|
| E122 GAP34 | 60 | 100% / 52% | 96% / 42% |
| E122 PAIR | 16 | 100% / 44% | 95% / 55% |
| E4 GAP34 | 7 | 100% / 19% | 98% / 52% |

- Pair take-offs kept: game 10 9/9, game 4 8/9, game 17 8/9, game 18 7/9. The losses were at +2/3 or +1 column.
- Near-flips outside the target zones (`k16_e122_margins.py`): the extra push E122 would need to flip a row is at least
  2.7 per unit at the block group and at least 2.68 in the pit-1 run-up. So E122 is far from acting there in unseen
  games.

## 3. (b) The unit-4 Left veto (E4)

**Where it fires** (`k10_e4.py`, `out_k10_e4.txt`)
- Active rows in calls 0-4: 21 / 53 / 58 / 52 / 70. They lie at x 765-1003; in call 4: GAP34 42, P4 25, PIT1RUN 3.
- **It was never active before pipe 3.**
  - The largest pre230 at x < 736 is 29.41: call-0-4 game 6 s41, x 118, the same start-screen hop in every call, with a
    non-Left greedy action.
  - Call 4 added no new state above 29 before x 736.

**What it decided in call 4: 8 rows**
- L+A → A in the gap-3-4 descent: game 3 s124, game 4 s122, game 15 s123, game 16 s145, game 18 s130.
- Game 11 s317-318: L+A → R+A+B / R+A. This is game 11's physical divergence.
- Game 6 s156, x 954: L+A → up while falling from pipe 4, a release before the landing.

No non-Left → Left flips, and no release in an ascent in call 4. In the replays of calls 0-3, the E4 releases in an
ascent (x 942-968) were near the apex of a high jump (c0 e17 s326-327: k3-4, feet 32-27) or at the end of a long jump
(c1/c2 e6 s162 and e13 s103: k11-12; c3 e6 s125: k10).

**Who removed the braking** (rows where step 2 would brake, airborne)

| region, call 4 | rows | E122 alone | E4 alone | either | both needed | still Left |
|---|---|---|---|---|---|---|
| gap 3-4 (x 736-898) | 53 | 16 | 5 | 18 | 2 | 12 |
| pipe 4 (x 898-1000) | 28 | 0 | 1 | 0 | 0 | 27 |

**Gap-3-4 outcome** (`k12_stages.py`, `out_k12_stages_2v4.txt`)
- Deaths at x 736-944 fell from 7 to 4 in the same 19 games:
  - rescued: games 4, 12, 16, 18;
  - lost: game 21, the pixel-level fall-back at the pipe-4 base (section 5);
  - died in both: 15, 28 (slow crossings after a pipe-3-base standing jump, braking on the pipe-3 top where pre230 is
    20-27) and 23 (a 49-decision base wait with only A-holding random actions).
- Pooled with call 3 (no Left at all, 8/9): no-braking play passed 23/28, against 12/19 with braking (p = 0.13).
- Pictures (`img/gap34_e18_c2_vs_c4.png`):
  - call 2, game 18: braked, landed slowly in front of the pair, died at 861;
  - call 4, game 18: kept 12 px per decision, jumped over the pair 2 decisions after landing;
  - game 12 behaves the same way.

**At pipe 4, E4 does not reach the braking that matters** (`k21_pre230.py`, `k22_p4_cross.py`)
- The first greedy left of each pipe-4 crossing has pre230 quartiles 23.7 / 27.5 / 30.1. Only 8% are above 31.
- Pit-1 outcome by landing x, calls 0-4 pooled: 12/19 pass after a landing below x 986, 27/31 at or beyond 986
  (p = 0.053).
- In call 4, all pit-1 deaths followed pipe-4-top braking (L+A ×2-6):
  - three of them landed below 986: games 1 (974), 5 (962) and 13 (984);
  - game 12 landed exactly at 986, then hopped and pressed A while falling (F2).
- This is the lateleft report's mechanism. Step 3 neither causes nor fixes it.

## 4. (c) The unit-10 protection (E10) (`k08_u10.py`, `out_k08_u10.txt`, `k11_u139_late.py`, `img/u139_late.png`)

**The four designed rows in call 4**

| row | state | try3 | without unit 10 | with the step-2 size 2.0 |
|---|---|---|---|---|
| game 11 s34 | descent | R+B | | |
| game 11 s35 | landing | R+B 78.4 | A 60.9 | |
| game 16 s45 | descent | R+B | | R+A+B |
| game 16 s46 | landing | R+B 63.8 | A 55.4 | A (E122 would have won) |

- The protection works as designed. The release margins at the two landings are 17.5 and 8.4.
- The only extra decision the larger size causes is game 16 s45, a release in the descent. It is physically invisible:
  the pictures of calls 2 and 4 stay identical until s146.

**The fifth row: x 1782 (game 10 s241)**
- pre139 15.82, h10 3.82, so R+B got +38.
- Without unit 10 the greedy action is still R+B (45.1 against up at 42.4). No decision changed.
- It is the first unit-10 firing outside the first Goomba in five calls. The previous maximum outside it was 11.80.
- The picture shows the late `?`-block group in front of the hill, which is the 768-px background repeat of the
  first-Goomba landing area (x 246 + 2×768). Mario is bouncing off a Goomba of the x-1800 pair.
- Unit 10 is a "landing in the first-Goomba scene" detector, so it can fire on landings or stomps there.
  - A release at a landing is harmless or even helpful against F2.
  - It would hurt only during an A-held ascent, and E10 made such a cut 5× stronger.
- Few games reach x 1780 (3/30 in call 4) and all died at that pair anyway, so the expected cost is about 0 for now.
  **Revisit this if a later step fixes the x-1800 pair.**

## 5. (d) First divergences, call 2 → call 4, and the losses

Scripts: `k02_divergence.py` (first differing action, with the deciding edit evaluated on the identical observation),
`k09_physdiv.py` (first differing picture) and `k13_deaths.py`. Outputs: `out_k02_div_4v2.txt`,
`out_k09_physdiv_4v2.txt`, `out_k13_deaths.txt`.

Column notes: "1st action diff" is the first differing recorded action with the edit that decides it (on the identical
observation); "1st picture diff" is the first differing newest frame. Games 2, 14, 19, 20, 22, 25 and 29 are identical
in both calls.

| game | 1st action diff | 1st picture diff | max x c2 → c4 | call-4 death | class |
|---|---|---|---|---|---|
| 0 | s44 x271 G1 gnd R+A+B→A, E122 | s45 | 305 → 299 (−6) | G1 F2 (both) | small systematic cost |
| 7 | s30 x265 G1 gnd R+A+B→A, E122 | s32 | 312 → 303 (−9) | G1 F2 (both) | small systematic cost |
| 8 | s41 x275 G1 gnd R+A+B→A, E122 | s43 | 309 → 304 (−5) | G1 F2 (both) | small systematic cost |
| 27 | s41 x274 G1 gnd R+A+B→A, E122 | s42 | 308 → 298 (−10) | G1 F2 (both) | small systematic cost |
| 1 | s87 x781 desc L+A→A, E122 | s88 | 1125 → 1131 (+6) | pit 1 (both) | neutral |
| 3 | s123 x774 desc L+A→A, E122 | s125 | 1247 → 1794 (+547) | x-1800 pair | gain: block-group coin flip + E122 pair jump |
| 4 | s121 x773 L+A→A, E122; s122 E4 | s123 | 898 → 1674 (+776) | Koopa (own F2) | **systematic gain**: gap-3-4 rescue + E122 pair jump |
| 5 | s101 x783 desc L+A→A, E122 | s103 | 1126 → 1122 (−4) | pit 1 (both) | neutral |
| 6 | s139 x776 apex L+A→A, E122 | s141 | 1527 → 1234 (−293) | block group, take-off held 3 | **chance** (hold-length coin flip) |
| 9 | s89 x782 desc L+A→A, E122 | s90 | 1244 → 1232 (−12) | block group (both) | neutral |
| 10 | s139 x768 apex L+A→A, E122 | s141 | 1525 → 1794 (+269) | x-1800 pair | **systematic gain** (designed pair jump) |
| 11 | s36 x270 R+A→A, E122 (invisible); s317 x778 L+A→R+A+B, E4 | s318 | 1526 → 1435 (−91) | pit 2 | **chance**: random L+A+B hop at 1264, random L+A, then F2 |
| 12 | s226 x792 desc L+A→A, E122 | s228 | 846 → 1116 (+270) | pit 1 | **systematic gain** (gap-3-4 rescue) |
| 13 | s84 x785 desc L+A→A, E122 | s86 | 1242 → 1128 (−114) | pit 1 | **chance re-roll** into the network's own pipe-4 braking → landing at 984 → hop → F2 |
| 15 | s123 x774 L+A→A, E122 or E4 | s125 | 838 → 831 (−7) | gap 3-4 (both) | neutral (slow crossing) |
| 16 | s45 R+A+B→R+B, E10; s47 R+A+B→A, E122 (both invisible); s145 x786 L+A→A, E122 or E4 | s146 | 857 → 1435 (+578) | pit 2, random L+A while falling | **systematic gain** (gap-3-4 rescue) |
| 17 | s95 x771 apex L+A→A, E122 | s96 | 1115 → 1527 (+412) | pair (h122 silent) | gain (pit-1 random cut avoided by the re-roll) |
| 18 | s129 x774 desc L+A→A, E122 | s131 | 861 → 1782 (+921) | x-1800 pair | **systematic gain**: gap-3-4 rescue + pair jump |
| 21 | s112 x771 apex L+A→A, E122 | s114 | 1659 → 899 (−760) | pipe-4 base | **chance**: see below |
| 23 | s90 x785 desc L+A→A, E122 | s92 | 898 → 898 (0) | pipe-4 base wait (both) | neutral |
| 24 | s213 x786 desc L+A→A, E122 | s215 | 1953 → 1673 (−280) | Koopa, own F2 at 1631 | **chance** |
| 26 | s159 x784 L+A→A, E122 | s160 | 1522 → 1433 (−89) | pit 2 | **chance**: random down at 1325, random left at 1360 |
| 28 | s118 x775 desc L+A→A, E122 | s120 | 811 → 807 (−4) | gap 3-4 (both) | neutral (slow crossing) |

**Totals**
- 19 gap-3-4 games: +2,125 px. 4 first-Goomba games: −30 px. Total +2,095 px = 30 × 69.8.
- The physical divergence was caused by E122 in 20 games, by E122-or-E4 in 2 and by E4 alone in 1. E10 caused none.

**Game 21** (`img/e21_pipe4_base_c2_vs_c4.png`, `img/e21_pipe4_base_zoom.png`)
- Both calls waited at the pipe-4 base. Both got the random noop at s135, made the standing jump at s137, and got the
  random L+A at s141 (k4).
- In call 2 Mario was at x 899 → 901 → 902 at the top of the rise and landed on the pipe.
- In call 4 he stayed at x 898-899 against the corner and fell back. A Goomba then killed him at s172.
- Same actions, same random schedule; only the sub-pixel position differed. This is luck.

**Stage table, call 2 → call 4** (`out_k12_stages_2v4.txt`, `k25_stats.py`)

| stage | died c2 | died c4 | comment |
|---|---|---|---|
| G1 | 5/30 | 5/30 | the same games |
| gap 2-3 | 6/25 | 6/25 | identical games |
| gap 3-4 + pipe 4 | 7/19 | 4/19 | systematic (speed) |
| pit 1 | 3/12 | 4/15 | chance: own pipe-4 braking, short landings |
| block group | 3/9 | 2/11 | coin flip |
| pit 2 | 0/6 | 3/9 | all 3 started by random actions; calls 2-3 had 12/12 (p = 0.063) |
| post-pit-2 pair | 4/6 | 1/6 | systematic, E122 |
| Koopa | | 2/5 | own F2 |
| x-1800 pair | | 3/3 | new frontier |

## 6. Candidates

**No revert or resize is recommended.** Each edit's role:
- E122 carries both systematic gains (the pair and gap 3-4) and has no attributable death.
- E10 is the necessary protection for unit 10's release.
- E4 is harmless; it covers the descents where unit 122 is silent.

The only systematic cost found is −5 to −10 px in first-Goomba F2 games that die anyway, about −1 px on the mean.

**What-ifs evaluated** (exact; computed linearly from the cache, which is equivalent to `forward()` because only one
unit's contribution changes)

| what-if | result | verdict |
|---|---|---|
| Cap the E122 vote at the first Goomba: dead unit = relu(pre122 − C) with A −0.6, so the vote is 0.6·min(h122, C). C = 16 is above every pair and gap-3-4 activation | restores R+A+B on only 2-7 first-Goomba rows per call (`out_k24_cap16.txt`). The R+A+B−A gaps there are far larger than the capped vote | ineffective, not built |
| E122 size 0.6 → larger or smaller | larger: adds the near-flip hop at the pipe-4 landing (c0 e12 s247 needs only 0.10 more per unit) and changes nothing for game 17's window. Smaller: loses game 18's take-off (margin +0.60) | not built |
| E10 10 → 8 | lowers a latent misfire by 20% and reduces the target margin | not built |

**Optional extension (not a correction): `cand_e4t28.npz`** (`k29_make.py`; replays `replay_cand_e4t28.txt`,
`g20_cand_e4t28.txt`, `l30_cand_e4t28.txt`, `r01_cand_e4t28.txt`)

*Change.* Only `7.bias[4]`: −30.798 → −27.798, so unit 4 = relu(pre230 − 28). Row and column are unchanged. float32,
all arrays; the protected arrays are bit-identical to base.npz (asserted).

*Why 28.* A Left veto can only change rows whose greedy action is Left.
- On those rows the largest pre230 before pipe 3 is 26.12 (start screen); the pipe-2 apex brakes reach at most 25.99.
- Under 3 HUD swaps and 6 camera shifts of all 411 such observations (`k27_probe_pre230.py`), the maximum is 28.26 and
  T = 28 removes **0** Left decisions.

*Replay against try3* (non-random decisions)

| | call 0 | call 1 | call 2 | call 3 | call 4 |
|---|---|---|---|---|---|
| decisions changed | 5 | 9 | 18 | 12 | 21 |

- **All of them are Left → non-Left.** None is before x 736. There is no non-Left → Left and no release → A flip.
- A-hold → release flips: 3 / 5 / 9 / 3 / 8; of these, 2 / 3 / 2 / 1 / 2 happen while ascending.
  - Most of the ascending ones are at feet row 49: Mario walks off a pipe top with A already held, so no jump is cut.
  - The only early-ascent cut that `l30_replay` finds is c0 e17 s325 (feet 38, a jump from the pipe-4 top).
- Pivots kept:
  - every pivot of C1, T1, T2, T3, T4, E1, E122 and E4 in calls 0-4;
  - all pipe-2 apex brakes: 20/20, 20/20, 21/21, 37/37 (`g20_replay.py`);
  - all late pivots (`l30_replay.py`);
  - all pair arrivals and step-1/2 copy pivots (`r01_replay.py`).
- First changed decision in call 4, by game:

  | games | where | change |
  |---|---|---|
  | 1, 5, 9, 10, 11, 12, 13, 17, 24 | pipe 4, x 936-961 | L+A → U / D / A / R+A |
  | 3, 6, 16, 18, 26 | pipe-3 top or descent, x 766-776 | L+A → A / R+A+B / noop |

  The other 16 games are unchanged.

*Limit.* It does not reach the first, decisive pipe-4 lefts (x 914-935, pre230 21-28). In the call-4 pit-1 deaths it
removes only the later lefts (games 1, 5, 13), which perhaps adds 5-15 px to the landing.

*Verdict:* **weak.** It is a safe way to extend E4 if the lead works on the pipe-4 → pit-1 problem, but not worth a
scoring call by itself.

## 7. Residual risks and the next frontier

**Risks to watch**
- **E10.** A unit-10 firing now forces R+B. It is observed once outside the first Goomba (x 1782, harmless).
  - A gate against it has no clean signal: the scene is a background repeat, and unit 122 is 0 there.
  - Watch it if the x-1800 pair gets fixed.
- **E122.** Its A-held landings in the gap 3-4 are harmless at Goomba distances of 30-66. At dc ≤ 20 nothing helps
  anyway.
- **T2 (step 2) in the late level.** It decided 4 call-4 rows at x 1737-1781 (R+B instead of R+A+B or noop). One of them
  removed a jump at the x-1800 pair, but at dc1 14, too late to matter (`out_k19_late_units.txt`, `out_k20_x1800.txt`).
  As more games get past the pair, T2 and T3 meet the new `?`/brick rows, as the previous critic predicted.

**Remaining systematic losses in call 4** (none caused by step 3)
- First-Goomba F2: 5 games.
- Gap 2-3: 6 games, identical in calls 2 and 4.
- Pit 1 after pipe-4-top braking and a short landing: 3-4 games.
- F2 at the Koopa: 2 games, each pressing A while falling at x 1604-1631.
- The x-1800 pair: 3 games, landing at dc1 14-30 from the jump over the late `?` blocks.

## 8. Scripts, outputs and pictures

Run as `cd <packet> && <python> work/analysis/critic2/NAME.py ARGS`.

| script | what it does → output |
|---|---|
| `k00_lib.py` | helpers: zones, nets, `load(call)` (trace + state + cache) |
| `k01_cache.py` | exact caches for calls 0-4 with exactness checks → `cache_00N.npz` |
| `k02_divergence.py [LATER EARLIER]` | first differing action per game and the deciding step-3 edit → `out_k02_div_4v2.txt` |
| `k03_fire.py [CALLS] [--list EDIT]` | where E122 / E10 / E4 are active and decide, by zone, state and flip → `out_k03_fire.txt`, `out_k03_list_*_c4.txt` |
| `k04_dump.py CALL EP[,EP] [FROM TO]` | per-decision dumps with the edits' activity → `out_k04_*.txt` |
| `k05_gap34.py CALL [--full]` | gap-3-4 traversals: landing, A held, base wait, outcome → `out_k05_gap34_c2.txt`, `out_k05_gap34_c4.txt` |
| `k06_f2.py` | F2 accounting of E122 (A presses in the air, A-held landings) → `out_k06_f2.txt` |
| `k07_pair.py CALL` | post-pit-2 pair arrivals with Goomba distances → `out_k07_pair_c4.txt` |
| `k08_u10.py` | every unit-10 activation in calls 0-4 → `out_k08_u10.txt` |
| `k09_physdiv.py` | first differing picture per game and the differing actions before it → `out_k09_physdiv_4v2.txt` |
| `k10_e4.py` | E4 activity, braking-removal attribution, ascent releases → `out_k10_e4.txt` |
| `k11_u139_late.py` | unit 139 beyond the first Goomba → `out_k11_u139_late.txt`, `img/u139_late.png` |
| `k12_stages.py [A B]` | stage tables and paired stage comparison → `out_k12_stages_all.txt`, `out_k12_stages_2v4.txt` |
| `k13_deaths.py [N]` | step-3 decisions near every call-4 death → `out_k13_deaths.txt` |
| `k14_probe.py` | HUD and camera-shift robustness of the step-3 decisions → `out_k14_probe.txt` |
| `k15_sheets.py NAME SEGS [--crop] [--scale]` | picture sheets → `img/*.png` |
| `k16_e122_margins.py` | E122 near-flips outside its zones → `out_k16_e122_margins.txt` |
| `k17_p4_landing.py` | E122 at the pipe-4 short landing → `out_k17_p4_landing.txt` |
| `k18_copies_c4.py` | step-1/2 units in calls 2 and 4 → `out_k18_copies.txt` |
| `k19_late_units.py [XMIN]` | late decisions decided by any edited unit → `out_k19_late_units.txt` |
| `k20_x1800.py` | the x-1800 pair and the Koopa → `out_k20_x1800.txt` |
| `k21_pre230.py` | unit 230 by region; pipe-4 greedy lefts → `out_k21_pre230.txt` |
| `k22_p4_cross.py` | pipe-4 crossing → landing → pit 1, calls 0-4 → `out_k22_p4_cross.txt` |
| `k23_e4_whatif.py T` | linear what-if of an E4 threshold → `out_k23_e4_t28.txt` |
| `k24_cap_whatif.py C` | linear what-if of a cap on E122 → `out_k24_cap16.txt` |
| `k25_stats.py` | exact Fisher / McNemar tests → `out_k25_stats.txt` |
| `k26_gap34_dc.py CALL` | gap-3-4 landings with Goomba distances → `out_k26_gap34_dc_c2.txt`, `out_k26_gap34_dc_c4.txt` |
| `k27_probe_pre230.py` | perturbation probe of pre230 on the greedy-Left rows before pipe 3 → `out_k27_probe_pre230.txt` |
| `k28_replay.py CAND [REF]` | replay on calls 0-4 against try3 (zones, flips, pivots, first change per call-4 game) → `replay_cand_e4t28.txt` |
| `k29_make.py` | builds `cand_e4t28.npz` (with checks) |
| (other areas) `gap23/g20_replay.py`, `late/l30_replay.py`, `pairs/r01_replay.py` with REF = `work/try3.npz` | `g20_cand_e4t28.txt`, `l30_cand_e4t28.txt`, `r01_cand_e4t28.txt` |

**Pictures checked** (`img/`)

| file | what it shows |
|---|---|
| `c4_pair_jumps.png` | call-4 games 4, 10, 18: E122 take-offs, Mario above both Goombas. Game 17: running into the pair, A only at the last frame |
| `gap34_e18_c2_vs_c4.png` | game 18 and game 12, call 2 (braked, slow landing, died) vs call 4 (full-speed descent, jump over the gap-3-4 Goombas) |
| `e21_pipe4_base_c2_vs_c4.png`, `e21_pipe4_base_zoom.png` | game 21's standing jump at the pipe-4 base with the same random L+A in both calls: onto the pipe in call 2, falls back from the corner in call 4 |
| `u139_late.png` | unit 10's only firing outside the first Goomba: x 1782, the late `?`-block group in front of the hill (the background repeat), Mario bouncing on the x-1800 pair |
