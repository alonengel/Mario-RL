# Step 2 — three mild "calm" units at places where a weak jump press does harm

Built on the step-1 network (score 1412.9). Step 1 worked as intended: 21 of 22 games that reached pit 1
cleared it; the take-off moved to x 1064–1085.

## What still kills Mario (step-1 trace, call 001)
Almost every remaining death is a mistimed jump at an enemy, and the same mechanism shows up again and again:
**Mario presses A while he is still in the air (falling), lands with A held, and then cannot jump** although the
network asks for a jump with Q1-Q0 = +6 … +20 (a jump only starts when A goes from released to pressed).
The network cannot see whether Mario is rising or falling (I found no conv-3 channel and no hidden unit that
separates the two), so I cannot build a general "release while falling" rule. But the harmful presses are weak
(Q1-Q0 between 0 and about +1.5) and happen at a few fixed places that the conv layers mark very cleanly:

* **Dropping off the far edge of pipes 2, 3, 4** (deaths at x 663–703 and 794–836, 6 games). The games that
  survive (e.g. episode 3) walk off the pipe with A released, land beside the goomba and jump at once
  (Q1-Q0 = +12.8). The games that die press A on the pipe top or during the drop (Q1-Q0 = +0.3 … +1.5,
  episodes 8, 12, 13, 19, 22, 28) and land unable to jump.
* **Just after pit 2** (x ~1430–1465). 10 of 30 games die at x 1502–1514 (two goombas under a low brick).
  The 5 games that walked in on the ground from the landing to x ~1480 and jumped there all survived
  (the jump hits the brick from below and Mario drops onto the goomba). Most of the dead ones made a useless
  hop at x 1440–1470 (Q1-Q0 = +0.1 … +2.3) and so arrived mistimed.
* **Too early take-off before pipe 2** (x 510–530, Q1-Q0 = +0.6 … +0.8, one decision before the normal
  trigger): the jump then ends at the foot of the pipe with A held and Mario stands there for 30–100 decisions
  (9 games stalled at pipe 2). Each stall also moves Mario about 2 picture columns to the right on the screen,
  which mistimes all later screen-based triggers (the games with Mario at column 42–43 died much more often).

## Conv-3 channels used (all checked on 7107 recorded frames)
* channels 60 and 22, grid row 5: fire only when a tall pipe (pipes 2–4) is in their field; col 1/2 = pipe whose
  left edge is at picture columns ~18–35, i.e. Mario is on top of it or has just dropped off it;
  channel 60 col 6 = pipe left edge at columns ~63–71 (still far ahead).
* channel 36, grid row 4, cols 5/6: fires at the final staircase (1.1 … 3.6) and never in the pipe zones.
  Used as an inhibitor, because without it unit (a) would also fire while Mario climbs the last stairs.
* channel 3, grid row 4, col 6: fires for the 4-block pipes 3 and 4 far ahead, not for pipe 2; used to keep unit
  (e) away from the approaches to pipes 3 and 4, where goombas walk.
* channel 43, grid row 6, col 0 (the clean gap detector from step 1): a pit just behind Mario.

## The edit: three more dead hidden units get hand-made weights (rows zeroed first)
* (a) unit 76 = relu(ch60[5,1] + ch22[5,1] + ch22[5,2] - 2 ch36[4,5] - 2 ch36[4,6]); adds -2.0 x activation to Q1-Q0
  (9.weight[0,76] = +1, [1,76] = -1). Typical contribution -1.5 … -3 while Mario is on / just past a tall pipe.
* (b) unit 285 = relu(ch43[6,0]); adds -8 x activation (typically -4 … -6) for ~35 px after a pit.
* (e) unit 418 = relu(ch60[5,6] - 2 ch3[4,6]); adds -4 x activation (about -2.5) while pipe 2 is 75–100 px ahead.

They are deliberately weak: they cancel presses with Q1-Q0 up to about +2 but leave the real reactions
(+5 … +20 at a goomba, at a pipe, at the landing) in place. Offline on the step-1 frames they flip 393 greedy
decisions, all from jump to stay, all at x 620–670, 740–800, 920–980 (pipes), 1140–1200 and 1420–1480
(after the pits) and 500–540 (before pipe 2). Example, episode 19 (died at 675): the press during the drop
(+0.42) becomes -1.96, and the landing decision stays a jump (+7.3 -> +3.7).

## What I expect
* Fewer deaths right after pipes 2 and 3 (maybe 3 of the 6), fewer deaths at x ~1505 for games whose Mario is
  at the normal screen column (maybe 3–4 of the 10), fewer stalls at pipe 2.
* Score: up by roughly 50–120, but single games move a lot by chance, so I will mainly check in the trace
  whether Mario now lands with A released at these places.
* Risks: a needed medium-strength jump inside one of the zones could be delayed by one decision;
  unit (b) also acts for ~35 px after pit 1 (flat ground, should be harmless).
