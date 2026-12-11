# Step 1: a "gap still far ahead -> don't press A yet" unit

## What I saw (baseline, call 000, score 1149.2)
- 12 of 30 games die in the first pit (x 1125-1141). The gap is at x ~1104-1136.
- A held-A jump covers ~84 px of x. Take-offs at x >= 1041 cleared the gap (ep 4, 15, 21, 23, 24 took off
  at 1041-1050; ep 3/5/20/29 at 1064). Take-offs at x <= 1039 came down inside the gap (ep 1, 2, 7, 10, 11,
  14, 18, 27; ep 25 was a random press). 9 of the 12 deaths are "jumped too early".
- On the ground, with A released, approaching pit 1 from x 1000 to 1040, dQ = Q1-Q0 hovers at -0.2 +- 0.3,
  so Mario presses in 18-36% of these decisions: the early jump is a coin flip. At pit 2 the same distance
  gives dQ ~ -1 and no presses, so the network does know "too far" there, just not at pit 1.

## What in the network sees the gap
I rebuilt the 3136 conv features for every recorded decision (checked: they reproduce the recorded hidden
activations to float16 precision). Conv channels 43 and 40 in the bottom row of the 7x7 grid are gap-edge
detectors whose cell index acts as a ruler: cell (6,6) fires when the left edge of a gap is at picture
columns 61-70, cell (6,5) at 52-63, (6,4) at 44-54, (6,3) at 34-45. Channel 43 is exactly 0 on flat ground
(4669 recorded decisions without a visible gap), channel 40 at most 0.28.
With Mario at picture column ~39-44, cell (6,6) means the gap is still ~60-90 px ahead: too early to take
off for both pits (pit 1 needs x >= 1041; pit 2 needs x >= ~1328 and the network itself waits there).

## The edit
Hidden unit 59 never fires in the baseline (max pre-activation -0.05; smallest weight row, norm 0.58).
I reuse it as a new detector:
- `7.weight[59] = 0` except `2.0` on feature 2155 (channel 43, cell 6,6) and `1.0` on 2008 (channel 40, cell 6,6)
- `7.bias[59] = -0.4` (above the 0.28 maximum seen without a gap; far-gap values are 1.6-2.5)
- `9.weight[0,59] = +0.4`, `9.weight[1,59] = -0.4`, so it adds -0.8 * h to Q1-Q0.

## What I expect
Offline, on the 5714 recorded decisions this flips exactly 25 decisions, all press -> no press, all with the
gap at cell (6,6): the early take-offs at x 1026-1046 of ep 2, 6, 7, 9, 10, 11, 14, 16, 18, 27, two early
hops (ep 5, 29) and two hops before pit 2. Nothing anywhere else in the level changes.
So Mario should keep walking until the gap is ~55-60 px ahead and take off where the network already takes
off in the good games (dQ there is +1 to +2.6), clearing pit 1 much more often. Expected: most of the
early-jump deaths at pit 1 turn into games that reach pit 2 / the goombas at x ~1500; score up by roughly
+100 to +200. Games that never reach pit 1 are unchanged. Risks: ep 1-like cases (gap seen at col 61, take-off
at 1039) are only weakly suppressed; a game could still lose the jump to a random action.
