# Write a neural network by hand

`base.npz` holds a small neural network in which **every weight is 0**. It is meant to play the first level of Super
Mario Bros. from 32 numbers that a fixed compression model computes from the picture. @ZERO@
**Your job: write its weights so that Mario gets as far as possible, if you can to the end of the level.**
You decide the weights by reasoning about the game and the network. You have @MAX_STEPS@ steps: the first writes the network,
the others improve it.

## Rules
1. No training: no gradients, no optimizer, no fitting (regression, least squares, imitation of recorded games), no
   automated search over weights. Computing statistics to understand the game and the network is fine. A script may
   fill in weights that you designed, for example the same detector at every position of the map. You may run
   `forward()` on recorded pictures to check that a network you designed does what you meant, but no script may try several
   values of a weight and choose between them, on recorded pictures or on scores.
2. You may write these arrays: @EDITABLE@. Their shapes and the layers between them are fixed. The arrays
   whose names start with `0.` are the compression model: they are protected, and the tool refuses any change to them.
3. Play the game only with the commands of `mario_tool.py` (do not import it to play; `forward()` is fine). It counts every scoring call and you have @MAX_CALLS@ in total
   (a step uses one). Do not change `mario_tool.py`, `config.json`, `base.npz` or anything in `log/`.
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
@ACTIONS@
- One decision lasts 4 frames (1/15 second). Holding A longer makes a higher jump. A jump starts only when A goes
  from released to pressed while Mario stands on something. If A is still held when he lands (also if it was pressed
  again in the air), nothing happens until one decision @WITHOUT_A@. If it was released in the air, @WITH_A@ jumps
  at the first decision on the ground.
- Mario dies by touching an enemy from the side, by falling into a pit, or when the clock runs out (400 units).
  Pipes and stairs block him until he jumps over them. Landing on most enemies kills them.
- Test games differ in two ways: 0 to 30 random actions at the start (@RANDOM@; they count as decisions, so `step` in the trace starts at their number), and each later decision is replaced by a
  random action with probability 0.05. A game also stops after 2000 decisions.

## The input: 32 numbers about the screen
The game gives the last 4 pictures, oldest first, 84 x 84 grayscale (values 0 to 255): shape (4, 84, 84). The whole screen
is squeezed into the picture, so 1 picture pixel is about 3 x 3 screen pixels. You take over after the random start.

A **fixed compression model** turns the 4 pictures into **32 numbers**, the "code". It was trained before, on 50,000
decisions of play on this level, to keep what is needed to predict the code of the next few states from the current code and
the actions. It was not trained to name anything: nobody knows what each of the 32 numbers means. Each number is scaled so
that it has mean 0 and standard deviation 1 over those 50,000 pictures. The model's weights are in `base.npz` (the arrays
`0.*`, protected), and `forward()` computes the code exactly. Every scoring call saves the code of every decision next to the
picture it came from (see the end), so you can study what the numbers react to.

## The network
Output: @OUTPUTS@, one per action. @CHOICE_ZERO@

```
pictures (4, 84, 84), values / 255
 -> compression model (protected): conv 32 8x8 stride 4 -> ReLU -> conv 64 4x4 stride 2 -> ReLU
    -> conv 64 3x3 stride 1 -> ReLU -> Linear 3136 -> 32, then (x - `0.code_mean`) / `0.code_std`    "code" (32)
 -> Linear `1`: 256 outputs -> ReLU                       hidden layer 1 (256)
 -> Linear `3`: 256 outputs -> ReLU                       hidden layer 2 (256)
 -> Linear `5`: @LAST@
```
Hidden unit h of layer 2 adds @EFFECT@, where W5 is `5.weight`.

Arrays in `base.npz` (all float32; a conv weight has shape (outputs, inputs, rows, cols), a Linear weight
(outputs, inputs)):

@ARRAYS@

`forward()` in `mario_tool.py` is the exact computation; it takes torch tensors:
`q, hidden = forward({k: torch.from_numpy(v) for k, v in w.items()}, torch.from_numpy(pictures))`, pictures uint8
(B, 4, 84, 84). `hidden` is the 32 code numbers, then hidden layer 1, then hidden layer 2 (32 + 256 + 256 columns).
An array of 0s passes nothing on, so a first network needs weights in every layer you write.

## What a scoring call saves
In `log/calls/NNN/`: `weights.npz`, `diff.npz` (the weights that are not 0 or that differ from `base.npz`), `result.json` (every game), and
`trace.npz`, one row per decision: `episode`, `step`, `x_before`, `q` (@N@), `action`, `random` (the action was forced at
random), `hidden` (the code, then the two hidden layers), `picture` (the newest 84 x 84 picture, values 0 to 255).

Run Python as `@PYTHON@`. It already has every package you need; do not install anything.
