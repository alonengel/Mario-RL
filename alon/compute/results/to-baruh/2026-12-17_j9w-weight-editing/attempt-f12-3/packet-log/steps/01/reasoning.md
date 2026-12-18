# Step 1 — when the screen is not scrolling, hold "right"

## What the baseline trace shows (call 000, score 758.8)
- 9,681 of 13,143 decisions are spent without progress. Five games end by the 2000-decision limit, standing at the
  left edge of the screen (x = 611/612, 6,450 decisions) or jumping in place (x = 812, 1,485 decisions).
- In these states the network is in a different regime: only ~12 of the 512 hidden units are active (normal
  running: ~40), every Q value is about 0 (normal running: ~90), and the gaps between actions are tiny.
  The chosen actions are L+A+B (4,752), A (3,720) and up (830); the best "right" action is only 0.2-1.2 behind.
- The regime is "the background is not scrolling" (Mario blocked by a pipe, walking left, or standing).
  Ten hidden units are on in it and almost off in normal running. The two steadiest are 349 and 322:
  each 11-17 in every standing-still situation I checked (pipe 2, pipe 3, pipe 4, left edge, x = 812),
  about 0.5-0.8 on average in normal running. Their output weights push against R+B / R+A+B and for the
  "left" actions, which is what makes Mario walk away from pipe 3 back to the left edge of the screen.
- When Mario is pushed against pipe 3 and a jump does start, the network handles it well: in the air next to the
  pipe ~35 units switch on and R+A+B wins by 5-8, so the jump is held to full height and clears the pipe.

## The edit
`9.weight[a, 349] += 0.07` and `9.weight[a, 322] += 0.07` for the four right actions a = 1, 2, 3, 4
(R, R+A, R+B, R+A+B). 8 weights. Nothing else changes.

Size: h349 + h322 is 24-32 in standing-still states, so the right actions gain 1.7-2.2 there — more than the
largest deficit I measured (1.2 at x = 818). In normal running the two units sum to ~1.3, so the gain is ~0.1.
The four right actions get the same amount, so the network's own choice among them (jump or not) is untouched.

## Offline check on the recorded baseline states (no game played)
- Normal running (>= 30 units active): the chosen action changes in 1.6 % of decisions; for x < 400 in 0.1 %.
- No-scroll regime (<= 16 units active): 96 % of decisions become a right action (R+A 8,697, R 884, R+B 360).

## What I expect
- No more games that end standing at the left edge; Mario should stay pressed against a pipe instead of retreating.
- At a pipe he may hold R+A with the button already down (a jump needs A released first). The 5 % random actions and
  the network's own occasional R / R+B will release it; I expect tens of decisions of waiting at some pipes, and
  some deaths to the goombas that walk between the pipes while he waits.
- The 7 deaths at the first goomba (x ~ 310) are untouched by this edit.
- Guess: mean x rises from ~760 to roughly 900-1100, with fewer time-limit endings.
