# Step 1 — a place table: "where is the camera" -> "hold A or not"

## What I learned from the probe call (call 000, always right+A+B, score 413)
- The 32 code numbers hardly react to Mario. While he jumps against a pipe with the screen standing still, no
  code number moves by more than ~0.1. So the network cannot know whether Mario is on the ground, rising or falling,
  and it does not see the Goombas either.
- The code follows the **camera position** `s` (how far the screen has scrolled). At the same `s` the codes of
  different games agree (distance ~0.5-1.2), 12 px further they differ by ~2, far away by ~8-11. Held-out games:
  the nearest recorded place is off by a median of 2-5 px, 90% within ~8 px.
- Mario's x is `s + 112` in a clean run; each bump into a wall freezes the camera a moment and adds 3-10 px of lag.
- Two weaknesses of the code: (1) the scenery repeats every 768 px and the code of s and s+768 can be almost
  identical (s=0 and s=768 differ by 0.5); (2) around the pipes (s 450-760) the code moves slowly (0.3-1 per 12 px).
- Game facts measured from the recording: full speed is 12 px per decision; a full jump lasts ~13 decisions (~160 px,
  ~80 px high); a jump from standing rises 63 px; the first Goomba is met at x~310; the corridor Goomba between
  pipes 2 and 3 is at 640 + 0.5*frames after Mario passes x=448 (fits the two recorded cases).

So the only workable policy is a script indexed by camera position: at each place of the level, hold A or do not.
A jump starts wherever the table switches from "no A" to "A" while Mario stands on the ground.

## The network (no training; every number is constructed)
- Layer 1 (256 = 32 x 8): for each code number x the pieces ReLU(x-k) and ReLU(-x-k), k = 0, 0.5, 1, 2. They give
  x itself and a broken-line x^2 (exact at 0, .5, 1, 2, 3).
- Layer 2: 105 **place cells**, one per ~12 px of camera travel from s=0 to s=1269 (as far as one recorded game
  got). Cell k = ReLU(1 - |code - t_k|^2 / R_k^2), where t_k is the code that the compression model itself outputs
  at that camera position (mean of the recorded decisions within 5 px, per game then over games). R_k follows a
  rule: 1.8 x the code distance to the neighbouring cell, never more than 0.8 x the distance to any place where I
  want the other action, between 1.0 and 3.2. Plus 2 "stripe" units ReLU(1 - |code_d|/0.17), d = 14, 13.
- Layer 5: each cell adds 10 x its activity to the action written for its place: action 4 (right+A+B) inside a jump
  zone, action 3 (right+B) elsewhere. Where no cell is active (unknown level beyond s=1269): action 4 by bias (+0.3),
  except on a stripe (one of two fast-changing code numbers crossing zero) -> action 3 for a moment, so that Mario
  re-presses A now and then instead of holding it forever. All other actions get bias -5.
- No weight was searched or fitted: templates are the compression model's outputs at the places, the action of
  each place comes from the table below, which I wrote from the level layout and the measured jump physics.

## The action table (camera position s; Mario x = s + 112 when clean)
| s | what | why |
|---|---|---|
| 0-30 | A | same code as s=768-798 (same scenery), where A must be held; at the start it only causes one harmless jump |
| 140-224 | A | first Goomba: press at x 245-271 (after the first ?-block, which would stop the jump), full jump lands on the brick row, Goomba passes below (3 of 3 recorded cases with a press at 244-267 survived) |
| 302-328 | A | foot of pipe 1: Mario standing against it (s=322 minus lag) jumps |
| 408-512 | A | pipe 2: press at x 517-543 at full speed, fly over it, come down at x~680-705 = on or just beyond the corridor Goomba (it is at ~682 then) |
| 596-626 | A | foot of pipe 3: jump against the wall and slide up |
| 700-796 | A | pipe 4: full jump after dropping from pipe 3; also its foot |
| 947-1020 | A | pit 1: press at x 1060-1090 (edge at 1100); even a 1-decision hop clears it from there |
| 1229-1290 | A | pit 2: press at x 1342-1368 (edge at 1372) |
| else | no A | run; A is released so that the next zone starts a new jump |

## Check before scoring
`forward()` on the 1472 recorded 4-picture stacks: the code equals the recorded one (1e-6), and the chosen action
equals the table everywhere except 38 decisions that lie within 8 px of a zone edge.

## What I expect
Most games should pass the first Goomba (was 6/30). The pipes section is delicate (three Goombas in the corridors,
timing only estimated), so I expect a wide spread: many deaths between x 600 and 900, some games reaching the pits
at 1100-1400 and a few beyond into unknown level, where the default rule takes over. Mean maybe 600-900.
The main purpose besides the score: see where the real jumps start and land, measure the camera lag, and record the
codes of the level beyond s=1269 for the next steps.
