# late-enemies

## summary
I'm proposing one edit, E2. It makes Mario jump at the goomba pair just after pit 2 (x ≈ 1500). It changes nothing in recorded states before x 1487. I did not find a safe edit for the goomba pair between pipe 3 and pipe 4, or for pipe 4 itself; the reasons are below. I used a locator I wrote that finds Mario and the goombas in the pictures (camera taken from the pipe lips, goombas found by their feet), checked by eye on overlay images. I counted unique trajectories in calls 000-002.

**1. Goomba pair between pipe 3 and pipe 4: 29 passes, 6 deaths**
- Deaths: c0e10 at 800, c0e18 at 864, c1/c2 e5 at 810, c1/c2 e6 at 804, c1/c2 e15 at 834, c2e28 at 807.
- Every pass follows the same script. Mario jumps from the pipe-3 face after a random release. He holds R+A+B while rising, brakes with L+A 1-6 times at the top (deaths average 3.0, survivors 2.3), and releases A (noop, up or R+B) on the way down.
- What decides the outcome is where the left goomba is when Mario's feet come down to about 20 px:
  - Already under Mario (gap −3 to −25 px): stomp, 15 survivors.
  - 24-68 px ahead with A released: he lands and jumps after 1-2 ground decisions, 4 survivors (c1e22 jumped at a 9 px gap).
  - 2-29 px ahead: side contact before he can jump. c1e5 19 px, c1e6 14, c2e28 2, c0e18 29.
- Two deaths also pressed A in the air at 14-20 px height (c1e15 at x 806, c0e18 at x 819). A was then held at landing, so the jump came too late.
- The jump timing depends on a random release at the pipe-3 face, so the goomba's position is effectively random. That makes this pair a lottery with about a 20% death rate.

**2. Pipe 4 (calls 1-2, 14 unique approaches)**
- 7 passed directly. Each released A (up, L+B, R+B or noop) at x 808-849 and then made a running jump with R+A+B from x 818-860.
- The other 7 reached the face with A held and waited 7-31 decisions for a random release.
- c1e4/c2e4 died that way. After stomping a goomba he pressed R+A at x 816 during the bounce and held R+A+B to the face. The second goomba had bounced off pipe 3, walked back and killed him after 31 decisions. c2e20 shows the same R+A press at x 816.
- R+A+B leads the best release by 0-5 at x 816-845 and by 10-27 at x 860-890, because unit 177 already fires on the late approach.

**3. Goomba pair after pit 2: 5 approaches, 3 deaths**
- Deaths: c1/c2 e2 at 1519 (noop four times while the gap shrank from 38 to 5 px), c2e20 at 1519 (an L+A hop at 1482 cut short, then noop three times), c1e26 at 1523 (R+B six times, then noop).
- Survivals: c0e2 (a random R+A+B at 1499, gap about 20 px) and c1e28 (its own L+A at 1513, gap 7 px).
- A was released in all 5, so any A press would have started a jump.
- Gap to the best action at x 1490-1517 (current net):

| action | how far behind the chosen action |
|---|---|
| R+A+B | 5.8 to 13.2 (1.2-3.2 of it is the step-2 penalty) |
| R+A | 8 to 10.6 |
| A | 0.5 to 4.4 |
| L+A | 0.2 to 1.6 |

**4. Other deaths**
- c1e28 at 1670 was a Koopa Troopa: A held through R+A+B three times and A twice, so no jump.
- c0e2 at 1792 was another goomba pair: L, then R+B, with R+A+B 8.6 behind.

**5. Units: no unit means "enemy close ahead"; the network reacts to places**
- **Unit 122** is a place unit:
  - It is active at x 255-305 (median 8, max 36), at x 765-805 while Mario is in the air (3-15; mean 11.4 even with no goomba in view), and at x 1499-1531 (6.7-17.5).
  - It is never active in the pipe 2-3 gap, even with a goomba close.
  - At a fixed x it does not follow the goomba gap: at x 275-290 it is 13.7 for gaps of 15-30 px and 14.7 for 30-45 px.
  - Its strongest inputs are different in each place: blocks at goomba 1, pipe-3 features after pipe 3, a block/brick layout at 1500.
- **Unit 139** is sparse: 8.7 at goomba-1 ground contact, 1.4-4.6 at 1500, 0 after pipe 3.
- **Unit 432** is a pipe unit: pre-activation median 11.6 on the pipe-4 approach and 16 at the face, 0 when Mario is high over the pipe, 0 at 1500.
- **Unit 129** is high everywhere around 1500 (8-21) and in the pipe 2-3 gap.
- **Conv features barely see goombas.** On 7,238 frames with the camera frozen, a goomba changes a feature by at most 1.3; a pipe gives 5-14.
- **Why W9 on unit 122 can't fix x 1500.** To make a jump win at 1500, unit 122 needs at least 0.21 per unit for A, 0.02-0.07 for L+A or 0.64 for R+A+B. The goomba-1 release that step 2 created (ep 0 step 44) flips first, at 0.154 (A) or 0.033 (L+A).
- **A penalty on L+A via unit 122 is unsafe.** I tested −0.18: it turns ep 0's rescue jump at goomba 1 (step 45, L+A) into L. Rejected.

**6. Step-2 side effects at x 763-804**
- In the calls actually played, step 2 changed three in-air decisions:

| game | x | change | result |
|---|---|---|---|
| ep 20 | 771 | R+A+B → L+A | neutral (survived the pair in both calls) |
| ep 26 | 796 | R+A+B → R+B | neutral (survived the pair in both calls) |
| ep 28 | 777 | R+A+B → L+A | harmful: max x 1670 → 807 |

  - In ep 28, call 001 was at x 798 at step 120, came down on the left goomba and reached 1670. Call 002 was 5 px shorter (793) and hit the goomba's side, dying at 807.
- On call-000 states, step 2 changes 7 decisions there: 4 become releases (R+B or down), which re-arm A and help; 3 become left steering (L+A or L), which shortens the jump.
- Net: one clear loss and no recorded gain.

**7. E2 (built and checked)**
- New unit 246 = relu(S4 − 12.5), with output only to R+A+B (+6). S4 is the sum of 4 conv features that see the block/brick layout around x 1487-1523.
- S4 values:

| where | S4 |
|---|---|
| x 1487-1523, all 5 approaches | 11.8-19.4 |
| x ≤ 1483 | ≤ 10.2 |
| x ≥ 1531 | ≤ 7.4 |
| pit-2 approach | ≤ 11.0 |
| goomba-1 area | ≤ 11.3 |
| x 1782 (c0e2 step 417, the 1790 pair) | 15.8 — the only other value over 12.5 |
- Offline it changes 19 recorded decisions (3 in call 000, 9 in call 001, 7 in call 002), all at x 1490-1523, except c0e2 step 417 at x 1782 (R+B → R+A+B at the 1790 pair, where a jump is wanted). Every change is to R+A+B.
- Zero decisions change at x < 1487 in any call.
- I confirmed the key decisions with mario_tool.forward() on 36 rebuilt states; for call 002 the recomputed Q matches the trace exactly.

## mechanism
The network has no general enemy detector. Conv features respond to a goomba by at most about 1.3 per feature, against 5-14 for pipes. Its reactions to enemies come from place units such as 122, which fire at fixed spots in the level (x 255-305, 765-805, 1499-1531) whether or not a goomba is nearby. It also cannot tell whether A is held or whether Mario is rising or falling, so each failure is a timing problem with the A button.

1. **Goomba pair after pit 2 (x ≈ 1500).** Nothing in the network says "jump here." Mario arrives running with A already released, and noop or R+B wins by 0.1-2 while every A action is 0.5-13 behind. So he runs into the pair (3 of 5 recorded approaches died). The two survivors jumped at gaps of 7-20 px, one with L+A and one with a random R+A+B. Part of R+A+B's deficit there (1.2-3.2) comes from the step-2 penalty, because unit 122 is active at that spot.

2. **Goomba pair between pipe 3 and pipe 4.** Mario's jump from the pipe-3 face starts after a random release, so where the goombas are when he comes down is random. The network always brakes with L+A at the top and then releases A.
   - If he comes down on top of a goomba, it is a stomp.
   - If the goomba is still 2-29 px ahead when his feet reach about 20 px, he touches it from the side before he can jump: death.
   - A late A press in the air (14-20 px up) leaves A held at landing, so he cannot jump at all.
   - Because unit 122 is active in the air at x 765-805 with no goomba visible, step 2's R+A+B penalty also acts there. It turned some near-tied in-air R+A+B decisions into L+A, which cost game 28 (stomp in call 001, death in call 002).

3. **Pipe 4.** The network presses R+A (often during a stomp bounce at x 816) and holds R+A+B all the way to the face. With A held there is no new jump, so Mario waits at the face for a random release. Meanwhile the second goomba, which bounced off pipe 3, walks back and can kill him; this happened once in 7 waits. The 7 direct passes all released A (up, L+B, R+B or noop) at x 808-849 and then jumped from x 818-860.

4. **Later enemies.** At the Koopa near x 1670 and the goomba pair near x 1790, the same thing happens: A is held, or there is no press, so there is no jump.

**E2** adds a place detector built from 4 conv features that see the brick and block layout when Mario is at x 1487-1523. Below that point, the step-1 and step-2 decisions are untouched.
- On the ground with A released, it turns the noop or R+B there into an R+A+B jump.
- If Mario is already rising, it keeps A held, so the jump goes full height.

## edit 1: E2: jump at the goomba pair after pit 2 (place detector in dead unit 246 → R+A+B)  (confidence medium)
### exact_change
Relative to log/steps/02/network.npz (all float32):
- 7.weight[246,:] = 0. The old untrained row had norm 0.595.
- Then 7.weight[246,114] = 7.weight[246,2517] = 7.weight[246,2752] = 7.weight[246,2778] = 1.0. These are ch2 r2 c2, ch51 r2 c4, ch56 r1 c1 and ch56 r4 c6.
- 7.bias[246]: -0.0200 → -12.5.
- 9.weight[:,246] = 0 for all 12 actions (old values ±0.035), then 9.weight[4,246] = +6.0 (row 4 = R+A+B).
- 9.bias unchanged. Nothing else changes; units 177 and 122 are untouched.
- Effect: Q[R+A+B] += 6·max(0, S4 − 12.5), where S4 = f114 + f2517 + f2752 + f2778.
- Size vs step 2: 3136 + 1 + 12 values (L2 2.09 / 12.48 / 6.0).
- The scale is free: multiplying the row and bias by s and dividing 6 by s gives the same network.
- Unit 246 is dead in all three traces (pre-activation max -1.05). Other dead units that work: 147, 32, 337, 136.
- Builder: work/agents2/late-enemies/make_edits.py E2.

### rationale
**Why these 4 features.** I chose them from statistics: features high in all 5 recorded 1500 approaches and low at goomba 1, after pipe 3 and just before x 1490. Summed, they form a clean place detector:
- x 1487-1523: S4 = 11.8-19.4 in every approach.
- x ≤ 1483: ≤ 10.2. x ≥ 1531: ≤ 7.4.
- Everywhere else: max 11.3 (goomba-1 area, x 382) and 11.0 (pit-2 approach). The one exception is 15.8 at x 1782, the 1790 goomba pair.
- They see static blocks and bricks, so the detector depends on the camera position, not on sprites.

**Threshold 12.5.** It sits 1.2 above the highest value outside the zone (11.3) and below the in-zone values from the second decision on (≥ 14.0).

**Weight 6.** At the first or second decision inside the zone, the unit gives 1.5-4.2. R+A+B trails there by 7.9-9.5, and by 13.2 at c1e2 step 205. 6 × 1.56 = 9.4 beats the 7.85 deficit at c1e26 step 229, the hardest case; 6 × 2.71 = 16.3 beats 13.2.

**Why R+A+B.** It gives the longest running jump. While Mario is rising through the zone (unit still active) it keeps A held, so the jump reaches full height.

**Why not reuse unit 122.** It is a place unit shared with goomba 1. Any weight on it that makes a jump win at 1500 first breaks step 2's goomba-1 release (ep 0 step 44).

**Why a jump at x ≈ 1490-1511 should clear the pair.** The pair is about 40 px wide and approaches at about 2.75 px per decision. A running jump covers 80-100 px. Both recorded survivors cleared the pair with jumps started at gaps of 7-20 px, even while braking with L+A.

### offline_check
I recomputed Q for every exact, non-random recorded decision in calls 000-002 against the current network (cached conv features), and checked 36 key states with mario_tool.forward(). For call 002, forward() matches the recorded Q exactly.

**Changes: 19 decisions, all to R+A+B.**
- Call 002 (7): ep 2 steps 204-207 (x 1492-1517, noop → R+A+B; first change at x 1492, gap about 38 px, margin 15.8). Ep 20 steps 208-210 (x 1493-1512, noop → R+A+B; at 1493 Mario is in an L+A hop, so this holds A and turns the hop into a full jump).
- Call 001 (9): ep 2 steps 204-207. Ep 26 steps 229-230 (x 1499 R+B → R+A+B, margin 1.46; x 1511 noop → R+A+B). Ep 28 steps 204-206 (x 1490 R+B → R+A+B, margin 9.2; this survivor now jumps at gap 34 instead of with L+A at 1513).
- Call 000 (3): ep 2 steps 386-387 (L+A → R+A+B while rising after the random jump at 1499) and step 417 (x 1782, R+B → R+A+B at the 1790 goomba pair, where it died).

**No change anywhere else:** none at x < 1487, none at goomba 1, pipes 1-4, pit 1 or pit 2 (pit-2 decisions at x 1375-1404 have S4 ≤ 11.0), and none at x 1531-1771.

**First divergence when replaying call 002:** ep 2 at x 1492 and ep 20 at x 1493. Both games died at 1519.

### expected_effect
This is a guess, not a measurement.
- Call-002 games 2 and 20, and c1e26-type approaches, jump at x 1490-1511 and very likely clear the pair. The two recorded survivors cleared it from worse positions.
- Each rescued game should gain about +150 (up to the Koopa at about 1670) to +270 (up to the pair at about 1790). That is roughly +10 to +18 on the 30-game mean at today's rate of 2 games per 30 dying there.
- More games would benefit if the pits analyst gets more games past pit 2.
- It may also help at the 1790 pair (only one recorded case, c0e2 step 417).
- No behaviour changes before x 1487, so the step-1 and step-2 gains are untouched.

### risks
- **Place-based, not goomba-based.** The pair spawns when the screen reaches it and walks left; in all 5 recorded games Mario met it at x 1505-1525. If Mario arrives much later, he meets it before x 1487 and E2 does nothing (no worse than now).
- **A held on entry.** If A is already held when Mario enters the zone, R+A+B starts no jump. That is the same as today.
- **Block overhead.** A jump at x ≈ 1490-1505 passes under the block 4 tiles up at about x 1504-1520 and may bump his head at about 48 px. That still clears 16-px goombas.
- **Next killers.** Survivors next meet the Koopa (about x 1670, where the network holds A and does not jump) and the pair at about 1790.
- **Unseen level.** In the unseen part of the level (x > 1792), other block layouts could push S4 over 12.5 and force R+A+B there (a jump, or A held). In the recorded data this happens only at x 1782.
- **Coordination.** The edit uses dead unit 246; check it against the other analysts' unit picks. The pits analyst's edits could change how Mario arrives at x 1487.
- **Size.** The bias of -12.5 and weight of 6 are large numbers, though they act only inside the zone.

## open questions
1. **Pipe 4: arriving with A held.** About half the pipe-4 arrivals (7 of 14 in calls 001-002) wait 7-31 decisions at the face, and one died. The fix would be a release on the ground approach (x ≈ 820-880), so that the R+A+B unit 177 adds at the face, or a running jump, starts at once. I found no clean pipe-4-specific signal:
   - No conv feature singles out the pipe-4 approach camera range.
   - conv-semantics' RELEASE2 signal (f2392 − 0.25·S3) also fires at 58% of pipe-3 face states in call 002.
   - A relu(z432 − T) unit would also push R+B around pipe 2 and pipe 3.
   - Unit 177 itself pushes R+A+B on the late approach (x 858-890, where z349 is 12-22), so it blocks the network's own releases there.
   I recommend designing a "release A before a tall pipe" edit together with the pipe-3 analysts.

2. **Goomba pair between pipe 3 and pipe 4.** Survival depends on where the left goomba is when Mario comes down, and the jump timing is set by a random release. Neither braking (L+A) nor steering right helps on average:
   - Removing braking would turn deaths with a 0-8 px gap into stomps.
   - It would also push survivors that had a 15-25 px gap into the danger zone (c1e3, c1e22).
   - "Don't press A while falling" and "jump on the first ground decision" both need an air/ground signal the network does not have; the best existing unit separates them with AUC about 0.65.
   - Undoing step 2's in-air L+A flips through unit 122 is unsafe because it breaks the goomba-1 rescue jump.
   If the pipe-3 analysts make Mario clear pipe 3 without stopping, the meeting point with this pair shifts, and the pair should be re-examined.

3. **Koopa Troopa at about x 1670-1700.** It killed c1e28 with A held: R+A+B three times from x 1618, then A twice. c0e2 got past by releasing at x 1646-1670 and pressing R+A at 1682. Two examples are too few for an edit; it will matter once E2 lets more games through.

4. **E2's behaviour beyond x 1792.** The S4 detector has never been seen beyond x 1792 (stairs and later blocks).

## files
<packet>\work\agents2\late-enemies\E2_pair1500.npz
<packet>\work\agents2\late-enemies\make_edits.py
<packet>\work\agents2\late-enemies\diffcheck.py
<packet>\work\agents2\late-enemies\verify_forward.py
<packet>\work\agents2\late-enemies\place1500.py
<packet>\work\agents2\late-enemies\locate.py
<packet>\work\agents2\late-enemies\locate_all.py
<packet>\work\agents2\late-enemies\overlay.py
<packet>\work\agents2\late-enemies\zoom.py
<packet>\work\agents2\late-enemies\show.py
<packet>\work\agents2\late-enemies\common.py
<packet>\work\agents2\late-enemies\encounters.py
<packet>\work\agents2\late-enemies\encounters_out.txt
<packet>\work\agents2\late-enemies\pair34.py
<packet>\work\agents2\late-enemies\pair34_out.txt
<packet>\work\agents2\late-enemies\p34summary.py
<packet>\work\agents2\late-enemies\pipe4.py
<packet>\work\agents2\late-enemies\u122map.py
<packet>\work\agents2\late-enemies\u122x.py
<packet>\work\agents2\late-enemies\u122list.py
<packet>\work\agents2\late-enemies\decomp122.py
<packet>\work\agents2\late-enemies\kneed.py
<packet>\work\agents2\late-enemies\kneed2.py
<packet>\work\agents2\late-enemies\goombaresp.py
<packet>\work\agents2\late-enemies\gapunits.py
<packet>\work\agents2\late-enemies\placefind.py
<packet>\work\agents2\late-enemies\loc_0.npz
<packet>\work\agents2\late-enemies\loc_1.npz
<packet>\work\agents2\late-enemies\loc_2.npz
<packet>\work\img\late-enemies_ov_c2e5_186-199.png
<packet>\work\img\late-enemies_ov_c2e28_113-121.png
<packet>\work\img\late-enemies_ov_c1e28_113-124.png
<packet>\work\img\late-enemies_ov_c2e4_124-139.png
<packet>\work\img\late-enemies_ov_c2e20_108-123.png
<packet>\work\img\late-enemies_c1e2_196-207.png
<packet>\work\img\late-enemies_c1e28_203-214.png
<packet>\work\img\late-enemies_c0e2_383-394.png
<packet>\work\img\late-enemies_c1e28_212-222.png
<packet>\work\img\late-enemies_c0e2_408-417.png
<packet>\work\img\late-enemies_scenes_1500_vs_g1.png
<packet>\work\img\late-enemies_frozen_goombas.png