# Brief for analysis agents (read fully before starting)

Folder: `<packet>` (Git Bash path `<packet>`). `README.md` there describes the task; read it.
Goal of the overall project: hand-edit the editable layers (`7.weight` (512,3136), `7.bias` (512), `9.weight` (12,512),
`9.bias` (12)) of the small DQN in `base.npz` so that Mario gets further in level 1-1. YOUR job is only ANALYSIS: understand
the network and its failures from the recorded data, and report evidence. The lead decides the edits.

## Hard rules (breaking any of these ruins the project)
1. NEVER run `mario_tool.py` with `baseline`, `score`, `step` or `tokens` (scoring calls are strictly limited and counted).
   Do not play the game in any other way either (no gym / nes_py / emulator use). You may `import mario_tool` only to use
   `forward()` (the helpers in `work/scripts/common.py` already do this).
2. No training of any kind: no gradients, no optimizers, no regression / least squares / fitting, no automated search
   over weights (e.g. do not loop over many candidate weight values and pick the best by a metric). Computing statistics
   (means, correlations, percentiles, activation tables) to UNDERSTAND the network is fine. If you evaluate the effect of a
   specific hand-specified edit on recorded states, keep it to the few edits you were asked about and just report effects.
3. Use only files inside `<packet>`. No internet. Do not read anything outside this folder.
4. Do not modify `base.npz`, `config.json`, `mario_tool.py`, `README.md` or anything in `log/`. Do not modify the shared
   scripts in `work/scripts/` (copy them into your own folder if you need a variant). Write ONLY inside your own output
   folder `work/analysis/<your-name>/`.
5. Python: `<python>` (Git Bash: `<python>`). Packages: numpy, torch. There is
   NO PIL, matplotlib, scipy, pandas, sklearn. Do not install anything. Write Python to `.py` files and run them (inline
   `python -c` with complex quoting and shell variables trips the command-permission checker). Run commands from
   `<packet>` with paths like `work/analysis/<you>/x.py`. Avoid shell variables like `$P` in commands.

## Data
- `log/calls/000/` = the baseline scoring call of the unedited network (score 758.8 = mean over 30 games of max x;
  median 722; 0/30 finished). `result.json`: per game `episode, start_steps, length, max_x, end` (died / time_limit).
- `log/calls/000/trace.npz`: one row per decision (13143 rows): `episode`, `step`, `x_before` (Mario x before the decision),
  `q` (12 Q values), `action`, `random` (action was forced at random, prob 0.05), `hidden` (512 activations after ReLU, float16),
  `picture` (newest 84x84 grayscale uint8 frame). One decision = 4 game frames.
- The network input at decision i is [pic(i-3), pic(i-2), pic(i-1), pic(i)] of the same episode, so it can be rebuilt
  exactly for every row with >= 3 earlier rows in its episode (13053 rows). Verified: rebuilt inputs reproduce the
  recorded Q to 4e-5 and argmax 100%.
- `work/cache/feat_000.npz`: `rows` (indices into the trace) and `feat` (float16, (13053, 3136)) = the input of Linear 7
  (flattened conv output, feature index c*49 + row*7 + col over a 7x7 spatial grid, 64 channels). Hidden pre-activation of
  unit u = feat @ W7[u] + b7[u]. Use this for fast what-if computations on Linear 7 / Linear 9.
- Actions: 0 noop, 1 R, 2 R+A, 3 R+B, 4 R+A+B, 5 A, 6 L, 7 L+A, 8 L+B, 9 L+A+B, 10 down, 11 up. A = jump (a jump starts
  only when A goes released->pressed while standing; holding A longer = higher jump; after landing one decision without A
  is needed before the next jump). B = run.
- Grayscale = 0.2125R+0.7154G+0.0721B of the NES picture, then bilinear (antialiased) resize 256x240 -> 84x84. Sky = 137.
  Small Mario is ~5x5 picture pixels. Screen x of Mario is usually about picture column 33-40 while the screen scrolls.

## Helper scripts (work/scripts, run from the packet folder)
- `common.py`: `load_trace(call)`, `load_weights(path)`, `stack_index(t)`, `run_forward(w, t, rows)` (exact Q and hidden for
  rebuilt inputs, any weights dict), `cached_features(call)`, `NAMES`.
- `png.py`: `save_png(path, uint8 array HxW or HxWx3)`, `upscale(img,k)`, `montage(list, cols)`. View PNGs with the Read tool.
- `frames.py CALL EP FROM TO [STEP] [--scale K] [--cols C] --out NAME.png`: montage of one episode's pictures with a text legend
  (writes to work/img/; copy the script if you want to write elsewhere).
- `qrows.py CALL EP FROM TO`: full Q vectors (relative to max) per decision. `seq.py CALL EP FROM TO`: compact
  pos:x:action:Qmax sequence. `trace_summary.py CALL --tail N`, `units.py CALL`, `value_split.py CALL`, `a_adv.py CALL`.

## UPDATE after step 1 (read this first)
- Round-1 analysis reports: `work/analysis/SYNTHESIS.md` (start here), `work/analysis/{low-regime,jump-phase,first-goomba,
  pipe-zone}/REPORT.md`, `work/analysis/unit-atlas-{A,B,C}/ATLAS.md`. Reusable data for call 000:
  `work/analysis/jump-phase/labels.npz` (`phase` per trace row: 0 GROUND 1 UP 2 DOWN 3 APEX 4 UNSURE; `land`; `f` feet row),
  `work/analysis/jump-phase/loc.npz` (Mario feet row `y`, `top`, screen x `m`, scroll `S`), `work/analysis/low-regime/
  hidden_exact.npz` (`rows`, exact float32 `h`, `q`), `work/analysis/low-regime/sub.npy` (sub-situation labels),
  `work/analysis/pipe-zone/{mario_pos,goombas}.npz`. The locator scripts are hard-coded to call 0.
- Step 1 (= scoring call 001, `log/calls/001/`, weights `work/try1.npz`) changed 2 entries of 9.weight:
  W9[4,367] += 0.90 (R+A+B gets a big bonus whenever the 'pressed against a tall pipe below its lip' unit 367 fires,
  which removed the retreat/edge hop loops) and W9[4,122] -= 0.18 (release A when a Goomba is close ahead and Mario stands).
  Score 758.8 -> 979.67 (median 898.5; 0 time-outs; 6 of 7 first-Goomba deaths fixed). Conv-feature cache for call 001:
  `work/cache/feat_001.npz`. `work/scripts/compare.py 0 1` compares games.
- Where call 001's 30 games end: x 313 (ep 29); x 675-699 open ground before pipe 3 (eps 2, 14, 17, 22, 25, 27; eps 2 and
  17 are regressions from 1792 / 1410); x 722-724 pipe-3 base, landed with A held, pushes R+A+B until a Goomba walks in
  from behind (eps 0, 1, 13, 19, 23); x 813-899 pipe-4 zone (eps 15, 20, 21, 28); x 1111-1132 first pit (eps 5, 6, 7,
  16, 18; e.g. ep 6 jumps at x 1025, lands holding A, then brakes with L and slides into the pit); x 1232-1244 (eps 9,
  11, 12, 24); x 1405-1430 second pit (eps 4, 8, 26); x 1513-1527 (eps 3, 10).
- The A-HELD TRAP is still the common thread. Round 1 found no hidden unit and no single conv feature that separates
  DOWN (descending) from UP, but that search pooled all screen positions; it was never conditioned on where Mario is.

## Findings so far (by the lead; verify rather than trust)
- Q values are ~90-115 while running freely, ~0-5 when stuck, negative just before death (reward ~ x progress, gamma 0.9).
- Only 67 of 512 hidden units are ever active in the baseline trace (~18 active per decision); 445 never fire.
  Two regimes: (a) LOW/stuck regime (Qmax <= 5; 10526 rows, mostly the 5 timeout games): units 129, 432, 463, 335, 137, 322,
  349, 244, 379, 367 are on; their output weights push AGAINST R+A+B / R+B (unit 349: W9 centered R+A+B -1.05; 367: -0.73)
  and FOR L+A+B. (b) HIGH/running regime (Qmax > 50): ~30 other units (471, 267, 313, 280, 480, 79, 102, 179, ...).
  Units 148 and 446 are always on (~50) and favour R+A+B. Mean row m of W9 gives a value readout v = m.h that separates the
  regimes (Qmax <= 0 -> v <= -0.4; Qmax > 80 -> v >= 50).
- 9.bias strongly favours R+A+B (0.52) and R+B (0.32).
- Failure clusters (30 games): 7 deaths at x 305-313 (first Goomba); 12 games end at x 681-723 (pipe 3, which blocks Mario
  at x~722; 4 of them time out); 6 end at x 800-900 (Goombas between pipes 3-4, pipe 4 blocks at x~898; 1 time-out); 5
  later (x 1122, 1231, 1244, 1410, 1792). Pipe 2 blocks at x~594 (often a long stall there but passed).
- A-HELD TRAP: the net keeps choosing A-actions (R+A, R+A+B, A, L+A+B) after landing, so A is never released and no new
  jump can start. Seen at the first Goomba (e.g. ep 8: R+A x242, 254, 266, then R+A+B/R+A while landing -> walks into the
  Goomba) and at the base of pipe 3 (ep 13 pos 62-66).
- RETREAT LOOP: at the base of a tall pipe (x 722 / 898) Q collapses to ~0, the net picks L+A+B repeatedly, runs back to
  the left screen edge (x ~611 / ~812) and then hops in place (A / L+A+B / up) until the 2000-decision limit.
- Escapes happen when a non-A action (random or 'up'/'R+B') releases A and the net then presses A and holds R+A+B; during
  a successful jump the Q values climb back to the high regime (ep 17 pos 194-202; pipe 4 standing jump pos 292-302).
- When the net holds A in the HIGH regime it prefers that strongly (median A-advantage 2-6 over the same action without A);
  in the LOW regime the A-preference is a uniform ~0.3-0.4.
