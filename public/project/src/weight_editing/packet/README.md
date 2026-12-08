# Edit a neural network by hand

`base.npz` holds the weights of a small neural network that plays the first level of Super Mario Bros.
It often fails before the end of the level. **Your job: change its weights so that Mario gets further.**
You decide each change by reasoning about the network and what it does. You have @MAX_STEPS@ edit steps.

## Rules
1. No training: no gradients, no optimizer, no fitting (regression, least squares), no automated search
   over weights. Computing statistics to understand the network is fine.
2. Edit only these arrays: @EDITABLE@. The tool refuses any other change.
3. Play the game only with the commands of `mario_tool.py` (do not import it to play; `forward()` is fine). It counts every scoring call and you have @MAX_CALLS@ in total
   (a step uses one). Do not change `mario_tool.py`, `config.json`, `base.npz` or anything in `log/`.
   Run one command at a time.
   A scoring call plays @EPISODES@ games and takes 1 to 10 minutes, sometimes more. Run it in the background or with a
   time limit of at least 30 minutes: a call that is stopped early still counts.
4. Use only this folder: no other files on this computer, no internet. Put your own files in `work/`.
5. The score uses @EPISODES@ fixed test games. The final result is measured on different games that you never
   see, so a change that only fits these games is worth nothing.

## Each step
1. Make the edited network with numpy, for example:

```python
import numpy as np
w = dict(np.load("base.npz"))       # or an earlier log/steps/NN/network.npz
w["@EXAMPLE@"][0] += 0.1            # keep float32
np.savez("work/try1.npz", **w)
```
2. Write why you made this change, and what you expect, to a text file, for example `work/why1.md`.
3. Log it: `@PYTHON@ mario_tool.py step work/try1.npz --reasoning work/why1.md --tokens N`
   N = the tokens you used on this step; write `unknown` if you cannot know.

Other commands: `status`, `baseline` (score the unedited network; a good first call), `score FILE.npz` (a trial
that is not a step), `tokens STEP N`. Sizes of all edits are measured against `base.npz`.

## The game
- Mario starts at the left of the level (x = 40). The flag, the end of the level, is at about x = 3160.
- The score is the **mean, over the test games, of the furthest x reached**.
- Two actions: **0 = hold right**, **1 = hold right and A (jump)**. Mario cannot stop or go left.
- One decision lasts 4 frames (1/15 second). Holding A longer makes a higher jump. A jump starts only when A goes
  from released to pressed while Mario stands on something: after landing, action 0 is needed once before the next
  jump.
- Mario dies by touching an enemy from the side, by falling into a pit, or when the clock runs out (400 units).
  Pipes and stairs block him until he jumps over them. Landing on most enemies kills them.
- Test games differ in two ways: 0 to 30 random actions at the start, and each later decision is replaced by a
  random action with probability 0.05. A game also stops after 2000 decisions.

## The network
Input: the last 4 pictures, oldest first, 84 x 84 grayscale, values 0 to 1: shape (4, 84, 84).
The whole screen is squeezed into the picture, so 1 picture pixel is about 3 x 3 screen pixels.
Output: 2 numbers, Q[0] and Q[1], one per action: its estimate of the discounted future reward (discount @GAMMA@).
Mario takes the action with the larger number, so **only the difference Q[1] - Q[0] matters**.

@NETWORK@

Arrays in `base.npz` (all float32; a Linear weight has shape (outputs, inputs)):

@ARRAYS@

`forward()` in `mario_tool.py` is the exact computation.

## What a scoring call saves
In `log/calls/NNN/`: `weights.npz`, `diff.npz` (changed weights), `result.json` (every game), and `trace.npz`, one
row per decision: `episode`, `step`, `x_before`, `q` (2), `action`, `random` (the action was forced at random),
`hidden` (@HIDDEN@), `picture` (the newest 84 x 84 picture, values 0 to 255).

Run Python as `@PYTHON@`. It already has every package you need; do not install anything.
