# Shared brief for analysts (read fully before working)

Project folder: `<packet>` (bash: `<packet>`). Read `README.md` there first: it defines the task and the rules.
Python: `<python>` (has numpy + torch; no PIL/matplotlib/scipy). Run analysis scripts from the project folder.

## HARD RULES (breaking any of these ruins the experiment)
- NEVER run `mario_tool.py` with `baseline`, `score`, `step` or `tokens`. Scoring calls are a scarce, counted resource
  owned by the lead. (`status` is harmless but unnecessary.) Never import mario_tool to play the game; importing it only to
  call `forward()` or `read_npz()` is fine.
- Never modify anything outside `work/`. Never touch `base.npz`, `config.json`, `mario_tool.py`, or `log/`.
  Write your own files ONLY in your own folder `work/agents/<your-name>/` (create it).
- Never read files outside `<packet>` (no other folders on this computer, no internet).
- No training: no gradients, no optimizer, no regression/least-squares/fitting, no automated search over weights
  (no parameter sweeps, no picking values by trying many candidates against an objective). Computing statistics
  to UNDERSTAND the network is fine. When you propose an edit, choose the numbers by reasoning (e.g. "the observed
  margin is about 0.4, so a change of 1.0 flips it with room to spare"), and you may check ONE or TWO hand-designed
  variants offline on recorded states to verify the edit does what you intend (that is a check, not a search).
- Editable arrays: only `7.weight` (512x3136), `7.bias` (512), `9.weight` (12x512), `9.bias` (12). Keep float32.

## Network and game (see README for details)
Q = W9 @ relu(W7 @ feat + b7) + b9, feat = 3136 conv features (64 channels x 7 x 7, index c*49 + row*7 + col; protected).
Greedy action = argmax Q; ties -> lowest index. Actions: 0 noop, 1 R, 2 R+A, 3 R+B, 4 R+A+B, 5 A, 6 L, 7 L+A, 8 L+B,
9 L+A+B, 10 down, 11 up. A jump starts only when A goes released->pressed while standing; holding A longer = higher jump
(standing jump ~64 px high, fast running jump ~80 px). B = run. Score = mean over 30 games of the furthest x reached
(start x=40, flag ~3160). 5% of decisions are random actions; 0-30 random actions at the start.
IMPORTANT: since the score is the MAX x reached, dying at x=722 is exactly as bad as being stuck forever at x<=722.

## Data
- Baseline scoring call: `log/calls/000/` -> `result.json` (per game), `trace.npz` (13143 decisions):
  `episode, step, x_before, q (12), action, random, hidden (512, float16, after ReLU), picture (84x84 uint8 newest frame)`.
- `work/cache/feat000.npz`: `feat` (13143 x 3136 float16 conv features, recomputed; exact for `exact`==True rows),
  `idx` (N x 4 indices into the trace giving the 4-frame stack, oldest first). Q recomputed from these matches the
  trace to 4e-5 on exact rows.
- `work/summary_000.txt`: per-game summary and the last 14 decisions of every failed game.
- Scripts in `work/scripts/`: `summarize.py CALL`, `xtraj.py CALL EP[,EP] [--start S --end T --every K]`
  (x trajectory: `step:x:action[*=random]:maxQ`), `render.py CALL EP FROM TO [--every K --ncol N --scale S --out NAME]`
  (writes a PNG grid of frames to `work/img/`, which you can view with the Read tool), `png.py` (write_png, tile),
  `units.py`, `features.py`.
  Pass a different `--out` name to render.py so you do not overwrite others' images (prefix with your name).

## Baseline result (call 000): mean x 758.8, median 722, best 1792, 0/30 finished
Sorted max_x: 305 308 309 310 310 312 313 | 681 683 686 721 722x6 723 723 | 800 864 890 898 898 899 | 1122 1231 1244 1410 1792
Level landmarks (approx., x of left edge): ?-block x~256; goomba 1 met around x~300; pipe1 x~448 (2 tiles high),
pipe2 x~608-640 (3 tiles), pipe3 x~736-768 (4 tiles), pipe4 x~912-944 (4 tiles); pits around x~1104-1136, ~1376-1424,
~2448-2480; stairs near the end. Mario is ~13 px wide, so "x=722" means blocked by pipe 3, "x~898" blocked by pipe 4.
The camera never scrolls left: x~611-612 / x~812 in long games = Mario pinned at the LEFT EDGE of the screen.

## Findings so far (lead)
1. Early deaths (7 games, x~305-313): Mario jumps around x~242-256 (often bumping the ?-block above) and then touches
   goomba 1 from the side near x~300. Q drops from ~100 to ~10 in the last 3-5 decisions.
2. Pipe 3 (12 games end at x 681-723): Mario often arrives in front of pipe 3 still in the air from the jump over pipe 2,
   lands at x~717-722 with A still held, so no new jump. Then the network picks L+A+B / A / up (Q all ~0, gaps 0.005-0.4).
   Either a goomba (bounced off pipe 2) walks into him, or he walks back left onto pipe 2 and stays at the left screen
   edge (x~611) pressing A / L+A+B for ~1900 decisions (4 games time out like that).
3. Between pipe 3 and pipe 4 (6 games, x 800-899): similar stuck behaviour (A repeated; L+A+B; left edge x~812).
4. Q scale: ~90-115 when running freely, ~0 when stuck. Q rows of W9 are highly correlated; only differences matter.
5. 445 of 512 hidden units are NEVER active in the baseline trace (dead) -> free capacity. Hidden activations of active
   units are large (mean of nonzero ~16, max ~82); |W9| ~0.06.
6. "Stuck" states (max Q < 5, 10526 rows, mostly from the 5 time-limit games) have units 322, 349, 367, 379, 432, 137, 463
   active ~100% of the time, while they are active in only 5-15% of "normal" states (max Q > 40). In stuck states the
   hidden part of Q[R+A+B]-Q[A] averages -2.6 (bias part +0.48), so R+A+B is never chosen there.
