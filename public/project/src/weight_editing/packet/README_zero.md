# Write a neural network by hand

`base.npz` holds a small neural network in which **every weight is 0**. It is meant to play the first level of Super
Mario Bros. from a map of the screen. As it is, both outputs are always equal and Mario only holds right.
**Your job: write its weights so that Mario gets as far as possible, if you can to the end of the level.**
You decide the weights by reasoning about the game and the network. You have @MAX_STEPS@ steps: the first writes the network,
the others improve it.

## Rules
1. No training: no gradients, no optimizer, no fitting (regression, least squares, imitation of recorded games), no
   automated search over weights. Computing statistics to understand the game and the network is fine. A script may
   fill in weights that you designed, for example the same detector at every position of the map. You may run
   `forward()` on recorded maps to check that a network you designed does what you meant, but no script may try several
   values of a weight and choose between them, on recorded maps or on scores.
2. You may write all arrays: @EDITABLE@. Their shapes and the layers between them are fixed.
3. Play the game only with the commands of `mario_tool.py` (do not import it to play; `forward()` is fine). It counts every scoring call and you have @MAX_CALLS@ in total
   (a step uses one). Do not change `mario_tool.py`, `grid.py`, `config.json`, `base.npz` or anything in `log/`.
   Do not build your own copy or simulation of the game.
   Run one command at a time.
   A scoring call plays @EPISODES@ games and takes 1 to 10 minutes, sometimes more. Run it in the background or with a
   time limit of at least 30 minutes: a call that is stopped early still counts.
4. Use only this folder: no other files on this computer, no internet. Put your own files in `work/`.
5. The score uses @EPISODES@ fixed test games. The final result is measured on different games that you never
   see, so a change that only fits these games is worth nothing. The network that counts is the one with your best
   score.

## Each step
1. Make the network with numpy, for example:

```python
import numpy as np
w = dict(np.load("base.npz"))       # or an earlier log/steps/NN/network.npz
w["@EXAMPLE@"][0] += 0.1            # keep float32
np.savez("work/try1.npz", **w)
```
2. Write why you chose these weights, and what you expect, to a text file, for example `work/why1.md`.
3. Log it: `@PYTHON@ mario_tool.py step work/try1.npz --reasoning work/why1.md --tokens N`
   N = the tokens you used on this step; write `unknown` if you cannot know.

Other commands: `status`, `baseline` (score the all-zero network), `score FILE.npz` (a trial that is not a step),
`tokens STEP N`. Sizes of all edits are measured against `base.npz`, so here they are the sizes of the weights.

## The game
- Mario starts at the left of the level (x = 40). The flag, the end of the level, is at about x = 3160.
- The score is the **mean, over the test games, of the furthest x reached**.
- Two actions: **0 = hold right**, **1 = hold right and A (jump)**. Mario cannot stop or go left.
- One decision lasts 4 frames (1/15 second). Holding A longer makes a higher jump. A jump starts only when A goes
  from released to pressed while Mario stands on something. If A is still held when he lands (also if it was pressed
  again in the air), nothing happens until one decision with action 0. If it was released in the air, action 1 jumps
  at the first decision on the ground.
- Mario dies by touching an enemy from the side, by falling into a pit, or when the clock runs out (400 units).
  Pipes and stairs block him until he jumps over them. Landing on most enemies kills them.
- Test games differ in two ways: 0 to 30 random actions at the start (right, right and A, or no
  button; they count as decisions, so `step` in the trace starts at their number), and each later decision is replaced by a
  random action with probability 0.05. A game also stops after 2000 decisions.

## The input: a map of the screen
The last 4 maps, oldest first, one per decision: shape (4, 13, 16), whole numbers. Each cell is 16 x 16 screen pixels:
**0 = empty, 1 = solid (ground, pipes, blocks), 2 = enemy, 3 = Mario**. Row 0 is the top of the screen, row 12 the
bottom, col 0 the left. The view scrolls with Mario, a whole column at a time. Mario fills 1 cell when he is small.
`grid.py` is the exact code that makes the map, with all details. The 4 maps are equal only at the
very beginning; you take over after the random start, so they usually differ already.

## The network
Output: 2 numbers, Q[0] and Q[1], one per action. Mario takes the action with the larger number, so **only the
difference Q[1] - Q[0] matters**. When they are equal he takes action 0.

```
map (4, 13, 16)
 -> one-hot: 16 channels, channel = 4*frame + class  (frame 0 = oldest, 3 = newest)   (16, 13, 16)
 -> conv `1`: 32 filters 3x3, stride 1, padding 1 -> ReLU                             (32, 13, 16)
 -> conv `3`: 64 filters 3x3, stride 2, padding 1 -> ReLU                             (64, 7, 8)
 -> flatten                                          3584 features: feature c*56 + row*8 + col
 -> Linear `6`: 512 outputs -> ReLU                  "hidden"
 -> Linear `8`: 2 outputs = Q[0], Q[1]
```
Cell (r, c) of conv `3`'s output is centred on cell (2r, 2c) of its input: kernel entry [i, j] reads the input cell
(2r + i - 1, 2c + j - 1). Cells outside the map count as 0.

Arrays in `base.npz` (all float32; a conv weight has shape (outputs, inputs, rows, cols), a Linear weight
(outputs, inputs)):

@ARRAYS@

`forward()` in `mario_tool.py` is the exact computation; it takes torch tensors:
`q, hidden = forward({k: torch.from_numpy(v) for k, v in w.items()}, torch.from_numpy(maps))`, maps uint8 (B, 4, 13, 16).
An array of 0s passes nothing on, so a first network needs
weights in every layer.

## What a scoring call saves
In `log/calls/NNN/`: `weights.npz`, `diff.npz` (the weights that are not 0), `result.json` (every game), and
`trace.npz`, one row per decision: `episode`, `step`, `x_before`, `q` (2), `action`, `random` (the action was forced at
random), `hidden` (@HIDDEN@), `picture` (the newest map, 13 x 16).

Run Python as `@PYTHON@`. It already has every package you need; do not install anything.
