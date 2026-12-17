# Step 2: prefer moving right, but make weak R+A+B presses (open-field hops) lose to R+B

Built on step 1 (unit 177 = thresholded stuck detector voting for R+A+B). Changes, all in `9.bias` / one `9.weight`:
- `9.bias` +1.0 for R (1), R+A (2), R+B (3). R+A+B (4) is left unchanged.
- `9.weight[4,177]` 0.6 -> 0.7 (keeps the stuck-state margin of R+A+B now that R+B got +1).

## Why a right bias (trial call 002 = step 1 + 1.0 on all four right actions: 842.1 vs 786.5)
- At the first pit (x 1104-1135) all 6 step-1 deaths had the same shape: at x ~1078-1098 the network
  preferred L / L+A / L+B / A over every right action by 0.3-3 (Q ~85-110, normal running), so Mario slowed down,
  jumped late from the edge, often with left held, and fell. The preference comes from many general units (230, 267,
  170, 370, 37, 432 ...), not from one pit unit, so a unit-level fix is not possible; an action-level prior is.
- Moving left is essentially never needed in 1-1. +1 for the right actions only flips near-ties
  (about 13% of decisions with max Q >= 20, mostly NOOP -> R+B).
- Result of the trial: 0 deaths at the first pit (was 6), 8 games reached x 1415-1526 (was 2).

## Why R+A+B does NOT get the +1
- In the trial, 6 games still died at the first goomba (x ~305). In all of them Mario made an unnecessary hop at
  x ~140-200 (at the bush), was still falling at x ~248 when the network pressed R+A+B to jump the goomba, so that
  press was wasted (a jump only starts from the ground); A stayed held on landing and Mario walked into the goomba.
  Successful games instead ran with R+B from x ~200 to ~238 and pressed R+A+B at x ~246-250 on the ground.
- Measured margins Q[R+A+B] - Q[R+B]: the open-field hops at x 150-200 are +0.1..+1.0 (a few up to +1.7);
  the real goomba jump at x 243-250 is +2.1..+9.3. Taking 1.0 away from R+A+B relative to the other right actions
  removes most hops (21 of the fresh presses at x 100-200 in the trial states become R+B) and keeps 25 of 30 goomba
  presses. Of the held-A decisions it changes, most are releases while falling or on the ground (which re-arm the
  next jump); the rising ones it cuts are mostly the hops themselves.
- Stuck states (unit 177 > 2) still choose R+A+B in 97-99% of the recorded states.

## Expected
- Score at least as good as the right-bias trial (842); fewer first-goomba deaths (fewer airborne arrivals at x ~248),
  pit 1 still crossed. Some jumps near pipes 1-2 will start a bit later. The goomba between pipes 2 and 3 and the
  wait at pipe 3 remain the main killers.
