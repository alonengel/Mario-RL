# Step 2: keep step 1 (9.bias[R] += 1.0) and add 9.weight[R+B, h122] += 0.12

## What I found
The first Goomba is now the biggest single loss: 8 of 30 games die at x ~310 under step 1 (and 8 of 30 again in a trial
whose per-game outcomes were completely reshuffled, so this rate is systematic, not luck).

Looking at the frames of the deaths (eps 11, 24): Mario is still in the air from an earlier jump when the network presses
`R+A+B` at x ~250 for the Goomba jump. A jump can only start on the ground, and because the network then keeps holding A
(`R+A+B`, `R+A+B`, ...) no jump can start after landing either, and Mario runs into the Goomba. In the games that survive,
Mario is on the ground at x 243-251 after a few `R+B` (A released), so the `R+A+B` starts a real jump.

Hidden unit 122 is almost silent in the whole level except just before a Goomba while Mario is on the ground near it:
it is > 8 in 568 of 29793 recorded decisions, 385 of them at x 250-350 (first Goomba), 149 at x 750-800 (the two Goombas
between pipes 3 and 4) and 23 at x 1450-1550 (the Goombas near 1550). In the failing games it jumps to 19-27 at x 262-298
(Mario on the ground, A held, running at the Goomba); in the surviving games Mario is in the air there and it stays 0-14.
Its own output weights hardly differ between actions (the network uses it as a value feature).

## Why this edit
Give `R+B` (run right without A) a bonus proportional to h122. In the failing states the network's preference for
`R+A+B` over `R+B` is small at the first such decision (1.3-2.5) and grows as the Goomba comes closer (e.g. 1.4 -> 4.4 -> 10.5
in ep 24). So the bonus wins exactly once, at the first decision where h122 turns on: A is released. Holding or not holding
A gives the same frame on the ground, so at the next decision the network sees the same picture, its own urgency beats the
bonus again, it presses `R+A+B`, and now A goes from released to pressed on the ground: a real jump starts at x ~270-276.

Size 0.12 was chosen from the numbers, not by trying: for every recorded decision with h122 > 2 where the network presses
or holds A, I computed (Q_chosen - Q_R+B) / h122, the factor that would flip it. In games that survived the first Goomba the
smallest value is 0.133 (5% quantile 0.70, median 3.0), so their jumps are not touched; in the games that died there 25% of
those decisions are below 0.12 (the first ones, which is where the release is needed). 0.12 is also just enough for ep 11
(0.108). Checked on the recorded states: only 19 of 3435 (call 001) and 17 of 13053 (call 000) decisions change; at the first
Goomba all of them are in games that died there; the others are around x 770-800 (keep running `R+B` instead of `R`/`noop`,
or release A once before the Goombas between pipes 3 and 4) and one at x 1517.

## What I expect
Fewer deaths at the first Goomba (some of the 8 should now jump at x ~270), maybe slightly fewer at the Goombas between
pipes 3 and 4; everything else as in step 1. Single games are chaotic, so the mean x may move by +-50 for reasons that have
nothing to do with this edit; the thing to check is the number of deaths at x ~310.
