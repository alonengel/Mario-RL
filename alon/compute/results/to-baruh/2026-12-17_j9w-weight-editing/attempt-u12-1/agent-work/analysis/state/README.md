# Per-decision state table

```
cd <packet> && <python> work/analysis/state/make_state.py CALL      # ~16 s
```
writes `work/analysis/state/state_CALL.npz` (3-digit CALL, e.g. `state_000.npz`). It only reads `log/calls/CALL/trace.npz`
and `result.json`, and never plays. Load it with `z = dict(np.load("work/analysis/state/state_000.npz"))`. Every array
has one entry per trace row, in the same order as `trace.npz`, so `z["on_ground"][i]` describes trace row `i`.

Helpers in this folder (all offline):
- `check_state.py CALL`: physics consistency checks (below).
- `columns.py CALL`: dtypes and per-x-region summary.
- `validate.py CALL NAME ROW [ROW ...]` (or `--preset 0` for a stratified sample) writes zoomed crops to
  `img/NAME.png`. The dotted box marks the detected Mario (rows top..bottom). The ticks mark the predicted column. A
  white bar right of the box means `on_ground`. A dashed vertical line means not found.
- `pixdump.py CALL ROW`: picture, background and residual numbers around Mario.

Code: `make_state.py` (columns), `camlib.py` (camera and background panorama), `detect.py` (Mario detector).

## How it works (short)
1. **Camera.** For each pair of consecutive decisions, the screen scroll (0..15 screen px) is found by registering the
   picture against the previous one. These scrolls are summed per episode. The camera at the first recorded row is
   found by matching the episode's first 6 pictures against a background panorama. In call 0 most episodes start at
   camera 0; the exceptions are ep 0 (13), ep 8 (7), ep 10 (10) and ep 27 (31).
2. **Background.** 64 screen px is exactly 21 picture columns. So pictures whose cameras differ by a multiple of 64
   sample the level on the same pixel grid, and a per-phase panorama gives a pixel-exact static background. That
   covers 98.3% of Mario's column bands; the rest uses a smoothed panorama. Mario's own region is never used for the
   background. Pixels that often disagree with the mean (flashing `?` blocks) are masked.
3. **Mario.** The column comes from `x_before` and the camera and is accurate to about 0.3 columns. The rows come from
   `|picture - background|` in a 5-column band around that column. Candidate row runs are scored by:
   - the number of Mario-grey pixels (70..172);
   - minus 4 × the near-black/near-white pixels that are darker/brighter than the background (Goomba eyes and feet,
     score pop-ups);
   - a height prior of 6 rows;
   - the distance of the run's centre from the predicted column.

   Continuity with the previous feet row breaks ties.
4. **Picture lag.** The picture shows the game about 1 frame before `x_before` (the NES renders one frame late). This
   matters for landing and `can_jump` (below).

## Columns
Picture coordinates: row 0 = top, col 0 = left, 84x84. One row is 2.86 screen px and one column is 3.05 screen px.
Feet screen y ≈ (row + 1) * 2.86.

| column | meaning | reliability |
|---|---|---|
| `episode, step, x_before` | copied from the trace | exact |
| `x_after` | `x_before` of the next row of the same episode (step + 1), else -1 | exact |
| `dx` | `x_after - x_before` (float, NaN at episode end) | exact |
| `dx_prev` | `x_before - x_before[prev]` (NaN at the first row) | exact |
| `x_max_so_far` | running max of `x_before` in the episode | exact |
| `since_progress` | decisions since `x_before` last set a new episode maximum | exact |
| `action, random` | copied | exact |
| `prev_action` | action of the previous decision, -1 if unknown (first recorded row) | exact |
| `holds_A/R/L/B` | the chosen action holds A (2,4,5,7,9) / Right (1-4) / Left (6-9) / B (3,4,8,9) | exact |
| `a_held_prev` | 1 if the previous action held A, 0 if not, -1 unknown | exact |
| `a_run` | number of decisions in a row, just before this one, that held A (-1 at the first row) | exact |
| `qmax, qgap` | top Q; top1 − top2 | exact |
| `greedy, greedy_holds_A` | argmax action (ties → lowest id) and whether it holds A | exact |
| `q_chosen` | Q of the action taken | exact |
| `qA_best, qN_best` | best Q among A actions / among non-A actions | exact |
| `a_pref` | `qA_best − qN_best`; > 0 means the greedy choice holds A. **This is the clearest "A vs no-A" number.** | exact |
| `margin_A` | `Q[chosen]` − best Q of the A actions other than the chosen one | exact |
| `margin_nonA` | `Q[chosen]` − best Q of the non-A actions other than the chosen one | exact |
| `stuck_q` | `qmax < 5` | exact |
| `camera_x` | level x of the screen's left edge, in screen px, as seen in the picture | exact in call 0 (see validation) |
| `scroll` | camera change since the previous decision | exact in call 0 |
| `cam_ok, cam_err` | the camera is the best integer within ±2 against the panorama; mean abs error | 100% ok in call 0 |
| `mario_screen_x` | `x_before − camera_x`: Mario's left edge on screen (0..~131; 0 = left edge) | ±1-3 px from the picture lag |
| `at_left_edge` | `mario_screen_x <= 8`. The leftmost 8 px hide sprites, so Mario is half visible at 0. 71% of call-0 rows (pipe-2 top at x≈611) | exact |
| `mario_col_pred` | predicted centre column (always available) | ±0.3 col (80%) |
| `found` | Mario detected in the picture | 99.6% of rows |
| `mario_row_top, mario_row_bottom` | top row / **feet row** of the detected Mario (-1 if not found) | see below |
| `mario_col` | detected centre column (NaN if not found) | ±0.5 col |
| `mario_reliable` | found, centre within 1.5 columns of the prediction, exact background, height 4-8 rows, and no height-prior extension; in front of a hill or bush only if the residual is strong | 96.5% of rows |
| `mario_mass, mario_dark, mario_extreme, mario_nruns, mario_extended, exact_bg, bg_behind` | detector diagnostics: residual mass; dark part; near-black/white part; number of row runs in the band; height-prior extension (+1 down / −1 up); exact-background fraction in the band; fraction of non-sky background behind Mario | diagnostics |
| `gap_below` | rows from the feet to the first non-sky static background below (1..6, 99 = none) | |
| `solid_below` | `gap_below <= 2`. Something static is right under the feet: ground, pipe, block. Caveat: hills and bushes are non-sky too. | |
| `dy` | `mario_row_bottom − previous mario_row_bottom` (negative = up, NaN if either is missing). ±1 jitter on the ground is normal. | |
| `at_stand_row` | the feet row is a tile-top row. Mario can only stand at screen y = 16k; ground → rows 71-73, pipe 1 → 60-62, pipe 2 → 55-56, pipes 3/4 → 49-50 | |
| `landing` | falling into this picture (`dy >= 2`), feet at or up to 2 rows above a standing row, solid within 4 rows, and **not still falling in the next picture** (uses the next row) | |
| `on_ground` | (`at_stand_row` & `solid_below` & \|dy\| <= 1 & not the top of a jump) or `landing` | see checks |
| `airborne` | found & not on_ground | |
| `ascending, descending` | airborne & dy <= −1 / >= +1. An airborne row with dy = 0 is near the apex. | |
| `can_jump` | `on_ground & a_held_prev == 0`: pressing A now starts a jump | see checks |
| `jump_start` | `can_jump & holds_A` | 98.7% followed by a clear rise |
| `blocked` | the previous action held Right and x did not increase (`dx_prev <= 0`) | exact (as defined) |
| `ep_end, steps_to_end, ep_max_x` | episode end (0 died, 1 time limit, 2 flag), decisions left, episode max x (from result.json) | exact |

## Validation (call 0)
**Camera.** Every scroll registration had a clear minimum (margin ≥ 0.3, typically ≥ 1). The anchors were unambiguous
(error 0.17 vs ≥ 1.17 for the next candidate). For 13143/13143 rows the chosen camera beats ±1 and ±2 against the
final panorama, so there is no drift.

**Visual check (zoomed crops, PNGs in `img/`).**
- `final_0/1`: 36 random rows, 36/36 correct. These are mostly stuck states: on the pipe-2 top at the left edge, at
  the pipe-4 area, and in the air.
- `diverse_0/1`: 36 deliberately hard rows (left edge, pipe bases, jumps, Goomba zone, start hill, x > 1000, and
  frames where Mario was not found). Of the 30 found frames, 29 were on Mario. The 30th was a Goomba below Mario in
  the air; the column-distance penalty fixed it, and I re-rendered the sheets with the final code. Of the 6 not-found
  frames, 2 were correct (Mario had fallen into a pit) and 4 were misses: 2 in front of the start hill, 1 score pop-up
  merged with Mario at x 711, and 1 at x 1383.
- `ep9b`, `recheck`: jumps over Goombas in front of bushes (ep 9 and ep 13 at x 668-700) are tracked frame by frame.

**Physics consistency** (`check_state.py 0`):

| check | result |
|---|---|
| `jump_start` → next `dy <= -2` | 98.7% (`dy < 0`: 99.5%, n = 597) |
| `on_ground` & A held in the previous decision → next `dy >= -1` (no new jump) | 98.8% (n = 5668) |
| `on_ground` & no A → next `dy >= -1` | 99.2% (n = 1193) |
| Of the 696 new rises: `on_ground` before them | 95.5% |
| Of the 696 new rises: `jump_start` | 84.6% (the rest are mostly A held, i.e. Goomba stomp bounces or missed ground) |

Estimated `on_ground` recall at jump origins is about 95%. `can_jump` precision is about 98-99%.

## Known weaknesses (use `mario_reliable` and the x region)
- **In front of hills** (x < 100 at the start, also the hill slopes around x 770-850, 1030, 1540): Mario's legs and
  cap have nearly the hill's grey level.
  - The detection may be short (`mario_extended != 0` marks a 6-row height prior) or missing. Found 97% / reliable 84%
    for x < 100.
  - At x 760-900, where 72% of rows have non-sky behind Mario, the exact background still works (reliable 94%).
- **Goombas directly under or next to Mario, and score pop-ups:** usually handled, but a stomp can give 1-2 wrong
  frames. Watch for |dy| > 9 in one decision.
- **x > 1300:** only 2 episodes reached it, so the background is less exact. Found 79%, reliable 26%.
- **Left edge** (`mario_screen_x` < 8): Mario is half hidden and the feet row can be 1 row high. Standing on the pipe-2
  top gives rows 50-56 or 51-56 (feet 56), which is consistent.
- **Landing frames:** the picture lags one frame, so a falling Mario can be up to ~2 rows above the surface when he is
  already landing. `landing` uses the next picture to decide. Frames where he lands at the very last frame are
  ambiguous for `can_jump`. Most observed "A pressed but no jump" cases are landing frames.
- **Big Mario:** the 6-row height prior assumes small Mario. Big Mario was not seen in call 0.
- **Later calls.** If a later network reaches regions no other episode covers, the panorama there comes from fewer
  pictures and gets less exact. If many episodes start beyond x 80, the camera anchoring uses all episodes. The
  calibrated constants (column offset −0.15, grey ranges, standing rows) are properties of the game and renderer, not
  of the network.
