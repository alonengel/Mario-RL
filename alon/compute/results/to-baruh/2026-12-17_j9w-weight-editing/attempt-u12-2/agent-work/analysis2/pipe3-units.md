# pipe3-units

## summary
I found no robust edit in terms of the existing hidden units, so I am not proposing one. Every pipe-3 failure that A timing can fix ends with Mario standing at the face of pipe 3 with A held for at least 6 decisions. A release-then-press at face arrival would cover all of them, but that needs a 'just arrived' vs 'static' signal, which is the camera-clock analyst's area.

**Method.** I re-ran the round-1 height estimator (work/agents/pipe3/mario_y.py) with the camera corrected from pipe rims, for calls 000-002. On call 000 (x 560-760) it gives the same height as round 1's marioy.npz on 99.6% of rows. Each decision is labelled: RISE1..4 (k-th decision after a real take-off), FALL, APEX, landing with A free or held, ground. Rows whose action prefix repeats in a later call are dropped (calls 001 and 002 share most games). Q is recomputed with log/steps/02 from the feature caches.

**1. Every approach to pipe 3 in call 002 (29 games reach the gap: 16 pass, 13 fail).** State of A at the first ground contact after pipe 2:
- **A free, 9 games (landing x 660-676):**
  - Games 9, 10 and 15 hold the take-off 10-38 decisions; all three pass (15 jumps at walking speed and only passes after waiting at the face).
  - Games 8 and 22 short-hop (release on the first decision after take-off), wait at the face and pass on a random release.
  - Games 1 and 13 short-hop and die at the face.
  - Games 23 and 27 are hit by the gap goomba when they land.
- **A held, 16 games:**
  - 6 land in the gap at x 684-701: game 7 passes after a random release; 12 and 21 die at the face; 16, 17 and 24 hit the goomba one decision after landing.
  - 10 land at the face (x 716-722): 8 pass after random releases (waits of 6-198 decisions); games 0 and 19 die.
- **No ground contact in the gap, 4 games:** 2 and 20 make clean running jumps from x about 673-675 and pass; 14 and 25 die on the goomba.
- **The 13 failures:** 6 face waits with A held, dead 6-26 decisions after arriving (games 0, 1, 12, 13, 19, 21). 7 goomba collisions at, or one decision after, the first landing (14, 16, 17, 23, 24, 25, 27); no A-timing change in the gap can prevent these.
- **Face waits in call 002:** 17 arrivals with A held. All 11 that got a release (all random) cleared pipe 3 with a base jump. Game 7, the only arrival with A free, jumped at once.
- The 17 call-000 approaches that do not repeat in later calls show the same pattern (10 pass, 7 fail).

**2. When A is pressed relative to landing (call 002).**
- In all 16 A-held landings, the last press was made in the air 1-7 decisions before landing (median 2), at x 654-702 (median about 681) and 12-103 px high (median about 26).
- 13 of those 16 presses came 1-3 decisions after a release.
- In the 9 A-free landings, the last press was at least 2 decisions and 20 px earlier, over or before pipe 2, and the network kept A released through the descent.
- The network's press is triggered by position (x about 670-690), not height. Descents that end before about x 676 get a press on the ground; later ones get a wasted press in the air.
- Typical failure (games 17, 21, 24): press at the pipe-2 edge (x 637-639, Mario already walking off), release at 649-662, press again at x 673 while 15-18 px up, land at 684-685 with A held.

**3. Q margins (current network, de-duplicated states).**

| Situation | x | Network picks A | dA (A minus best non-A) |
|---|---|---|---|
| Falling, A released | 660-680 | 43% | median -0.58 |
| Falling, A released | 680-700 | 83% | median +0.53 |
| Landing, A free | 660-680 | 86% | median +4.17 |
| Landing, A held, in the gap | 684-701 | 100% | +0.28 to +8.67 |
| Landing, A held, at the face | 716-722 | 100% | +14 to +35 (mostly unit 177: 2.5·(z349−9)) |
| First decision after a gap take-off (15 cases) | 666-689 | 9 hold, 6 release | holds 0.00 to +2.45; releases -0.41 to -1.31 |

The 6 releases after take-off are call-002 games 1, 8, 13, 22, 26 and call-000 game 23; 5 of the 6 are at x 675-681.

**4. What drives the press in the air.**
- From the release (x about 661, h about 33) to the wasted press (x 673, h 15), Q[R+A+B]−Q[noop] rises by 2.2-4.1.
- The rise comes from the airborne / open-field units fading: 447 (+2.6), 230 (+1.9), 429 (+1.6), 227 (+0.8), 20 (+0.55). The pipe unit 322 pushes the other way (−2.9).
- At real take-offs the same fade is larger (+10.7 in total), plus the ground units 463 (+2.6) and 244 (+2.5).

**5. No existing unit separates the states that need opposite actions at the same x.**
- Want-A states (first decisions of a rise, landing with A free) vs want-no-A states (falling below 40 px, landing with A held), x 655-705: the best single unit (448) still misclassifies 36 of 147; unit 153 misclassifies 46.
- The 15 first-decision-after-take-off cases vs the 6 pre-landing releases: no unit separates them (the best overlaps).
- Example: call-002 game 8's first decision after take-off and call-000 game 22's pre-landing release have z153 19.5 vs 19.6 and the same R+A+B deficit (1.21 vs 1.21).
- At x about 680, rising vs falling: unit 447 is 19.0 vs 17.8, unit 429 is 14.4 vs 14.1.
- Unit 177 does not cause the presses in the air near the face. With its output zeroed, the network still picks A in 95.1% of falls at x 680-722 (96.3% with it); only 1 decision changes.

**6. One variant tested offline and rejected.** H1: dead unit 311 = relu(z153 − 14), output +0.5 to Q[A] (file h1_hold153_a.npz). It changes 109 recorded greedy decisions:
- It fixes all 6 short-hop releases.
- It turns into A presses the pre-landing releases that gave call-000 games 10 and 20 their clean passes (and game 22's).
- About 45 changes fall outside the gap: A presses in the air at x 834-862 before the goomba pair, and jump starts on the ground at x 997-1031 before pit 1.

A release zone at x 684-701 and a fall-release at x 664-676 fail for the same reason: the decisions to keep and the decisions to flip have the same margins.

**7. Value of a face-arrival release.** A release then press within about 5 decisions of arriving would plausibly turn the 6 face deaths into passes. That is a rough guess of +80-90 mean x, using 1184 (mean max x of the 16 call-002 passes); it is not measured. Games 1, 12, 13 and 21 die at the face anyway, so fixes inside the gap add little on top of it.

At the face, unit 177 cannot separate arrival from static across games:

| Game | Unit 177 at first face decisions | Unit 177 static median |
|---|---|---|
| 6 | 12.5-19.6 | 15.8 |
| 28 | 16.5 | 10.1 |
| 19 | 0.2 | 13.1 |
| 12 | 9.3 | 24.0 |

Over all arrivals the first face decision is 0.0-16.5 and static medians are 9.4-24.0. dA is +9.5 to +29.9 on the first face decision and +8.2 to +37.8 in static states. A time-based signal is needed.

## mechanism
**Which units drive the press:** in the gap between pipes 2 and 3, the A choice is a position trigger that strengthens as pipe 3 gets closer.
- During the descent from the pipe-2 jump, airborne / open-field units push release: 447, 429, 230, 227, 20. Their Q[R+A+B]−Q[noop] weights are −0.615, −0.254, −0.274, −0.284, −0.248.
- These units fade as Mario gets low and pipe 3 nears (447 is about 25-35 at x 660, about 11-14 at x 688, 0 beyond 705).
- The always-on units 148 and 446, and the pipe units 189, 153, 322, 379, then make R+A+B win, around x 670-690.
- If Mario is already on the ground there, the ground units 463 and 244 add +2.5 each. That is a real take-off: games 9, 10, 20, about 4/9 of landings with A free.
- If he is still 12-40 px up, the press is wasted; he lands with A held (16 of 25 ground contacts in call 002), runs or slides to the face of pipe 3 (x 722).
- At the face, step 1's unit 177 adds 2.5·(z349−9) to R+A+B and Mario waits for a random non-A action (2.9% per decision).

**What the network cannot see:** it has no signal for rising vs falling, on the ground vs in the air near the pipe, or whether A is currently held.
- The first decision after a take-off in the gap needs A held. A fall just before landing needs a release. A landing with A free needs a press; a landing with A held needs a release.
- These pairs have the same hidden activations and the same Q structure at the same x: noop best, A alone and R+A+B within 0.4-1.7.
- So any re-weighting gated on existing units moves both sides together.

**Short hops:** the first decision after take-off is a coin flip (dA −1.31 to +2.45). The release cuts the hop to about 41 px. The network then presses again in the air at about 32 px (the trigger again) and lands at the face with A held.

**At the face:** the state is static after about 3 decisions, so a fixed policy cannot release and then press by itself. R+A+B (step 1) is the right constant choice, because every released base jump cleared the pipe (11 of 11 in call 002).

**Deaths:** come from the gap goomba during the wait (6 of 13), or at landing in the gap (7 of 13, unaffected by A timing).

**Where the remaining gain is:** the face arrival (first ~1-5 decisions at x 722). It needs a time-based "just arrived" signal; the existing stuck units overlap across games (section 7 of the summary).

## open questions
1. Face-arrival release (camera-clock analyst). It must override dA of +9.5 to +29.9 on the first face decisions, or neutralise unit 177's push of 2.5·(z349−9) there. Afterwards it must leave A to win on later decisions, so the next decision presses. It must not touch rising decisions during the base jump at the face, which need A (dA +3.7 to +25; unit 177 supplies 0-24 of that). Games die 6-26 decisions after arriving, so the release has to come within about 5 decisions.
2. Telling rising from falling would need a new detector of Mario's vertical motion from the conv features. Round 1 found the best single conv feature reaches only about AUC 0.84, so I did not try to build one; doing so risks fitting.
3. 20 of 29 call-002 approaches cross the top of pipe 2. A held jump from the right half of that top would, by SMB physics (peak about 48+80 px), land on or beyond pipe 3 and skip the gap and its goomba. This is not measured. The network instead presses at the very edge (x 637-639), as Mario walks off, which leads to the x 673 press in the air (games 17, 21, 24).
4. The 7 deaths at the gap goomba depend on how pipe 2 is crossed, not on A timing in the gap. Unit 122 is 0 everywhere in the gap, and I found no unit that tracks this goomba.
5. Heights from the tracker read about 5 px high while falling. Some decisions at 6-9 px are really on the ground, so take-offs are detected by the rise that follows.

## files
<packet>\work\agents2\pipe3-units\common.py
<packet>\work\agents2\pipe3-units\tracker.py
<packet>\work\agents2\pipe3-units\track000.npz
<packet>\work\agents2\pipe3-units\track001.npz
<packet>\work\agents2\pipe3-units\track002.npz
<packet>\work\agents2\pipe3-units\classes.py
<packet>\work\agents2\pipe3-units\classes000.npz
<packet>\work\agents2\pipe3-units\classes001.npz
<packet>\work\agents2\pipe3-units\classes002.npz
<packet>\work\agents2\pipe3-units\approach_table.py
<packet>\work\agents2\pipe3-units\approaches.npy
<packet>\work\agents2\pipe3-units\final_table.py
<packet>\work\agents2\pipe3-units\final_table.npy
<packet>\work\agents2\pipe3-units\lastpress.py
<packet>\work\agents2\pipe3-units\margins.py
<packet>\work\agents2\pipe3-units\margins2.py
<packet>\work\agents2\pipe3-units\unitclass.py
<packet>\work\agents2\pipe3-units\zone.py
<packet>\work\agents2\pipe3-units\decomp.py
<packet>\work\agents2\pipe3-units\trigger.py
<packet>\work\agents2\pipe3-units\rise1_decomp.py
<packet>\work\agents2\pipe3-units\overlap.py
<packet>\work\agents2\pipe3-units\hopwalk.py
<packet>\work\agents2\pipe3-units\step1_face.py
<packet>\work\agents2\pipe3-units\facestats.py
<packet>\work\agents2\pipe3-units\arrival.py
<packet>\work\agents2\pipe3-units\make_hold.py
<packet>\work\agents2\pipe3-units\h1_hold153_a.npz
<packet>\work\agents2\pipe3-units\evalchanges.py
<packet>\work\img\pipe3-units_c2e21_face.png
<packet>\work\img\pipe3-units_c2e9_77-84.png
<packet>\work\img\pipe3-units_c2e17_88-94.png