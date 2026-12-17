# action-prior

## summary
All numbers are measured on call 000, greedy decisions only (the 5% random rows are excluded). M = max Q over non-rightward actions minus max Q over rightward actions. For 9.bias edits the offline check is exact: Q_new = recorded q + change.

(1) Margins by state category
- Normal (maxQ>40), n=2087: a non-rightward action is chosen in 26.8% (559). For those, M is p10 0.19 / p25 0.48 / p50 0.96 / p75 1.50 / p90 2.30.
- Intermediate (maxQ 5-40), n=396: 35.9% non-rightward, median M 1.05.
- Stuck (maxQ<5), n=10019: 94.9% non-rightward. M is p25 0.18 / p50 0.30 / p75 0.57 / p90 0.77 / p95 0.86, max 5.77.
- Stuck choices are almost only A (3714), L+A+B (4805) and up (840). The best rightward action in stuck states is R+A in 83% of them.
- By place: on top of pipe 2 at the left screen edge (x≈611; eps 3, 4, 15, 28) the per-episode p90 of M is 0.47-0.52. At the left screen edge between pipes 3 and 4 (x≈812, ep 24) it is 0.89.
- Normal play is almost never non-rightward at x 240-320 (8%) or x 700-736 (0/42).

What non-rightward actions do in normal play. I built a Mario tracker: a camera model of SMB scrolling plus a row detector, checked by eye on about 60 frames; it is wrong about 10-15% of the time near hills and bushes. Of the 559 cases, 76 are on the ground, 118 rising, 294 falling and 71 unknown.
- noop (309): 72 are while standing at the episode start (x<45), which only wastes time. Most others are while falling, which is harmless and even useful because it releases A. A few are while rising and cut the jump short; for example ep 13 step 75 caused the short hop that left Mario in front of pipe 3.
- L+A (131): mid-air braking at the top of jumps, under the brick row (x 320-410: 45), over or after pipe 3 (29), pipe 2 (19) and pipe 4 (17). It looks like steering: ep 9 landed safely after pipe 4; ep 10 braked over the pipe-3 goombas and died at x=800.
- up (40, mostly while falling) releases A. A alone (32, mostly while rising) keeps holding A with no direction. There are also futile L+A / A choices right next to goomba 1 once Q collapses.

(2) Holding A
- The network does release A before most jumps: 74% of the 117 detected jump starts follow a decision without A (mostly R+B, then R+A+B).
- But on the ground it repeats its previous A choice. If A was held in the previous decision it picks an A action again 86% of the time (median Q[R+A+B]-Q[R+B] = +1.21). If A was released it picks A only 25% of the time (median -2.58).
- Landings: in stuck states A is held at 91% of 359 landings and stays held more than 3 further decisions in 197. In normal play A is held at 53% of 55 landings.
- All 7 goomba-1 deaths (x 305-313) are the same: Mario jumps at x 234-248, hits the ?-block at x 256 (short jump), lands at x 265-280, then chooses R+A+B / R+A / L+A for 3-6 decisions with A still held. No new jump is possible and goomba 1 walks into him. At those landing decisions R+B is 2.5-4 below the chosen action, too far for any global bias to fix.
- Pipe 3 (12 games), two variants:
  - (a) A is pressed while still falling from the pipe-2 jump, so it is already held on landing (R+A+B over R+B by only 0.57-0.63).
  - (b) Mario jumps right after landing but releases A at the next decision (noop), so the hop is short and he lands at x 717-722 with A held.
- No single active hidden unit separates falling/landing from rising.
- A global A-release bias (b9[R+B] += 0.6) helps 40 falling decisions but cuts 21 ascents short and delays 15 jump starts; it is not useful.

(3) Penalising non-rightward actions by a constant P
- P=1.0, chosen above the stuck p95 (0.86) and ep 24's p90 (0.89): changes stuck 93.0%, intermediate 17.4%, normal 13.9% of decisions. Trajectories diverge early in 29 of 30 episodes (first change at x 1-322). In 90 normal cases an action without A becomes one with A (e.g. noop → R+A while falling), which feeds the landing-with-A-held failure.
- P=0.5: stuck 67.8%, intermediate 9.1%, normal 7.2%.
- Penalising only some actions does not work. Penalising {A, L+A+B, up} by 1.0 changes 93% of stuck decisions, but 87% of them go to another non-rightward action (down 5136, L+A 2353, L 567). Left-only, A-only, up-only and noop-only behave the same way, because in stuck states the top non-rightward actions are within ~0.1-0.3 of each other. Only a penalty on all eight (equivalently, a bonus on all four rightward actions) turns stuck states rightward.

Recommendation: do not change 9.bias. Gate the rightward bonus by stuck units 349 and 322 instead (edit E2). Offline it changes 93.0% of stuck decisions (99% at the pipe-2 trap, 93% at x=812), 16.2% of intermediate ones and only 0.5% (10) of normal ones; 8 episodes are untouched.

## mechanism
Normal play (Q about 90-115). The 12 Q-values differ by about 8 (median spread). Non-rightward choices win by about 1 and are mostly mid-air: falling noop/up release A, which is harmless or useful; L+A brakes at the top of a jump. They are not the cause of the failures.

The failures come from how A is handled. A jump starts only when A goes from released to pressed while Mario is standing. The network cannot see whether A is currently held, and on the ground it tends to repeat its previous A choice (86% after an A decision). After a short or blocked jump (the ?-block at x 256, or a short hop before pipe 3) it therefore lands with A held and keeps choosing A actions (R+A+B, R+A, A). It cannot jump again, so a goomba walks into it or it is stopped by pipe 3 or 4.

Once Q falls below 5, the stuck units 349, 322, 432, 367 and 379 switch on. They are active in 100% of stuck states and in 5-32% of normal states. Their outgoing W9 weights are negative for every action (they push the value toward 0) and most negative for running right. Unit 349: R+A+B -1.306, R+B -0.434, R+A -0.172, against L+A+B -0.011, A -0.135, up -0.151. Unit 322: R+A+B -0.696, R+B -0.569, against L+A+B -0.157. Over stuck states, 349 and 322 add on average +5.6 and +3.5 to (mean non-rightward Q minus mean rightward Q); the other units nearly cancel this, leaving a net +0.99.

The result is that A / L+A+B / up beat the best rightward action (R+A) by only 0.005-0.9. Mario walks back left, gets pinned at the left screen edge (x≈611 on pipe 2, or x≈812) and presses A in place until the 2000-decision limit. A constant 9.bias penalty cannot tell these states from normal mid-air choices: the margin distributions overlap (stuck p50 0.30, p90 0.77; normal non-rightward p25 0.48, p50 0.96). The stuck units can tell them apart: units 349+322 sum to at least ~25 in 95% of deep-stuck states, versus 0 in 89% of normal states and at most 15.3 in 99%.

## edit 1: E2: rightward bonus gated by stuck units 349 and 322 (recommended)  (confidence medium)
### exact_change
9.weight[1,349] += 0.04; 9.weight[2,349] += 0.04; 9.weight[3,349] += 0.04; 9.weight[4,349] += 0.04; 9.weight[1,322] += 0.04; 9.weight[2,322] += 0.04; 9.weight[3,322] += 0.04; 9.weight[4,322] += 0.04 (float32, 8 entries, L1 0.32; nothing else changed). Effect: Q[R], Q[R+A], Q[R+B], Q[R+A+B] += 0.04*(hidden[349]+hidden[322]). Saved as work/agents/action-prior/E2_gated_right.npz.

### rationale
Units 349 and 322 are the main learned 'stuck, don't go right' signal: active in 100% of stuck states (p10 activations 11.8 and 13.9), in only 7% and 11% of normal states (p95 2.3 and 5.1), and they contribute +5.6 and +3.5 toward non-rightward actions in stuck states. At the deep-stuck locations (pipe-2 top x≈611, pipe 3 x≈722, left edge x≈812) their sum is at least ~25 (p5 per episode 25.2-34). The rightward bonus must exceed the stuck margins: p95 0.86 overall, highest per-episode p90 0.89 (ep 24). So 0.04×25 = 1.0 flips the deep-stuck states. In normal states the bonus is 0 in 89% of cases and at most 0.61 in 99%, below most normal non-rightward margins (p25 0.48, p50 0.96). All four rightward actions get the same bonus, so no new A or B preference is added; the network's own ranking (R+A first in stuck states) decides.

### offline_check
Exact (only layer 9 changes, so Q_new = q + hidden·ΔW9).
- Stuck: 9317/10019 decisions change (93.0%) → R+A 7954, R 852, R+B 355, R+A+B 156.
- Pipe-2-top trap: eps 3/4/15/28 change 1774/1824, 1818/1832, 1805/1822, 1805/1820 (→ R+A).
- ep 24 (x=812): 1656/1773 change (R 797, R+A 644, R+B 255).
- Intermediate: 64/396 change (16.2%), mostly A → R+A / R+A+B while on the ground in front of pipe 2 (x 560-608: 29) or pipe 3; 43 of the 64 were A, 37 keep A held.
- Normal: 10/2087 change (0.5%), margins 0.02-0.48, at x 416-890.
- 8 episodes have no change (0, 7, 8, 11, 16, 25, 27, 29). In the others the first change is at x 416-723 with maxQ 1-73, e.g. ep 1/3/13/18/19/28 exactly when the pipe-3 trap begins (L+A+B/A → R+A).
- Not flipped: 190 stuck non-rightward decisions, mostly in the shallow pre-pipe-2 trap (x 483-594), where 349+322 is only 15-21 (bonus 0.6-0.8, below M ≈ 1).

### expected_effect
Instead of walking back left and pressing A / L+A+B / up in place for up to ~1900 decisions, Mario keeps pressing right with A held (R+A), at pipe 3 or after leaving the pipe-2 top. Because A stays held, a new jump starts only after a random action without A (about 0.05×7/12 ≈ 2.9% per decision, roughly every 34 decisions). The next R+A then gives a full standing jump. By SMB1 jump physics that is about 66 px, against a 64 px pipe 3 (a guess, not measured): marginal but repeated many times. If that works, the pipe-2-top and x=812 games gain about 80-180 px each (the 4-5 such baseline games → roughly +10..+30 on the mean score, guessed). Normal play is essentially unchanged. Score cannot fall below max_x in these traps, since max_x is already 722 / 898 there.

### risks
(1) A is held continuously at the pipe, so jumps rely on random releases, and the standing-jump height is marginal for the 4-tile pipes 3 and 4; Mario may stay pressed against the pipe until a goomba or the time limit. (2) At pipe 3 Mario no longer escapes onto pipe 2, so a goomba patrolling between pipes 2 and 3 can kill him; max_x is still 722, so this is no loss. (3) 64 intermediate decisions change before any stuck state (e.g. the best baseline game, ep 2, first changes at x=585: A → R+B), so runs that escaped by luck may go differently. (4) 2 normal falling noops before pipe 3 (eps 10, 15) become R+A+B (A held), which could delay a re-jump. (5) It relies on units 349/322 firing in unseen stuck situations; they fire at every stuck location recorded here (x 483-1410).

## edit 2: E1: global rightward bias +1.0 in 9.bias (reference / fallback only, not recommended)  (confidence low)
### exact_change
9.bias[1] += 1.0; 9.bias[2] += 1.0; 9.bias[3] += 1.0; 9.bias[4] += 1.0 (same argmax effect as lowering the 8 non-rightward biases by P=1.0). Saved as work/agents/action-prior/E1_global_right_bias.npz.

### rationale
P=1.0 is above the stuck margin p95 (0.86) and ep 24's p90 (0.89), but below the median normal non-rightward margin (0.96). It is the smallest constant that breaks every recorded stuck trap.

### offline_check
Exact (q + Δb9).
- Stuck: 9315/10019 change (93.0%; → R+A 7902, R 895, R+B 359, R+A+B 159).
- Intermediate: 69/396 (17.4%).
- Normal: 291/2087 (13.9%): noop 150, L+A 59, up 30, A 26, L+B 16, L 10 → R+B 139, R+A 91, R+A+B 53, R 8. By phase: ground 39 / rising 61 / falling 152 / unknown 39. A status: 90 gain A, 31 lose A.
- In x 608-700 (pipe 2 to pipe 3), 40 falling noops become R+A+B / R+B / R+A.
- 29/30 episodes change in their first 3-47 decisions (x 1-322).
- For comparison, P=0.5 changes stuck 67.8%, intermediate 9.1%, normal 7.2%.

### expected_effect
Same stuck-breaking effect as E2, but it also perturbs normal play: no braking in the air, more right push in the air, and about a third of falling A releases become A holds.

### risks
Trajectories diverge early in every game. Turning falling noops into R+A / R+A+B makes Mario land with A held more often, which is the mechanism behind both the goomba-1 and pipe-3 failures. Removing L+A braking changes landing spots near goombas. The net effect on normal play is unpredictable.

## open questions
1. Not measured here: can a standing jump with R+A held clear the 4-tile pipes 3 and 4? From SMB1 physics I expect about 66 px against a 64 px pipe. If it fails, E2 only moves where Mario gets stuck; adding a running start would need a different edit.
2. The biggest losses are A-timing errors: landing with A held at goomba 1 (7/30 games) and at pipe 3. Fixing them needs a state-specific "release A" signal (on the ground with goomba 1 close ahead, or just landed in front of a pipe) that boosts R+B over the A actions for one decision. A global bias cannot do it (R+B is 2.5-4 below at the goomba-1 landings), and no single unit separates falling from rising. A 7.weight feature built from conv features (Mario's vertical motion in the frame stack) may be needed; I did not try one.
3. Untested option: a more robust E2 gate using 4 units (349, 322, 379, 367) at about 0.025 each (expected stuck bonus ≈ 0.025×(13.6+15+9.7+8.1) ≈ 1.16; all four are very selective, normal p99 ≤ 9.9). It would also cover the shallow pre-pipe-2 trap better, at the cost of more intermediate-state changes.
4. Offline checks only show where the first decision changes. Everything after that (e.g. whether Mario, walking right from the pipe-2 top, reaches 'normal' states and chooses R+B then R+A+B by itself) needs a scoring call.
5. My tracker phase labels are heuristic (28% unknown; about 10-15% error near hills, bushes and pipe tops), so the phase-split counts are approximate. The category and margin numbers are exact.

## files
<packet>\work\agents\action-prior\E2_gated_right.npz
<packet>\work\agents\action-prior\E1_global_right_bias.npz
<packet>\work\agents\action-prior\make_edits.py
<packet>\work\agents\action-prior\common.py
<packet>\work\agents\action-prior\mario_pos.py
<packet>\work\agents\action-prior\mario_track.npz
<packet>\work\agents\action-prior\context.npz
<packet>\work\agents\action-prior\a02_margins.py
<packet>\work\agents\action-prior\a09_context.py
<packet>\work\agents\action-prior\a10_aholding.py
<packet>\work\agents\action-prior\a12_penalty.py
<packet>\work\agents\action-prior\a13_subsets.py
<packet>\work\agents\action-prior\a14_units_phase.py
<packet>\work\agents\action-prior\a15_landings.py
<packet>\work\agents\action-prior\a16_stuckunits.py
<packet>\work\agents\action-prior\a17_verify.py
<packet>\work\agents\action-prior\a18_gatecheck.py
<packet>\work\agents\action-prior\a20_rb_prior.py
<packet>\work\agents\action-prior\a21_e2_flips.py
<packet>\work\agents\action-prior\a22_summary.py
<packet>\work\img\action-prior_det_e13.png
<packet>\work\img\action-prior_e10_pipe3.png
<packet>\work\img\action-prior_e09_pipe4.png
<packet>\work\img\action-prior_nonright_s5.png
<packet>\work\img\action-prior_det_e03.png
<packet>\work\img\action-prior_det_e24.png
<packet>\work\img\action-prior_zoom1.png
<packet>\work\img\action-prior_rand1.png