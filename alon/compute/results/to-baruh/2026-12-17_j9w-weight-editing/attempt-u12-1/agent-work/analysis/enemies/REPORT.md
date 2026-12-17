# Enemies and later-level deaths in call 000: analysis

Area: `work/analysis/enemies/`. All numbers come from `log/calls/000` (the baseline: 30 games, 13143 decisions), the state
table `work/analysis/state/state_000.npz`, and my own offline tables. Nothing was played, and nothing was fitted or
searched. The scripts are listed at the end. Image files are in `work/analysis/enemies/img/`.

## Summary

1. **The first Goomba is not the cause of the 7 deaths at x 305–313. The A button is.** All 23 games that got
   past it did the same thing. Mario was on the ground with A released at x 241–254, pressed A (jump start) and
   held it for about 6 decisions. He then landed on the brick row (feet row ~50, x 312–368), or in 2 games on the
   ground beyond the Goomba. The Goomba walked underneath.
   - In 6 of the 7 deaths, Mario reached the take-off zone **still in the air** from an earlier hop. A was pressed
     while he was falling, either by the network (position-triggered, aPref +1.3 to +16) or by a random action.
     So he **landed at x 246–275 with A already held**, and a held A cannot start a jump. The network then kept A
     pressed for 3–6 more decisions on the ground (aPref +0.8 to +8.6) and walked into the Goomba.
   - In the 7th death (ep 29), a random action released A one decision after a correct take-off. The short hop
     came down onto the Goomba.
2. **Partly luck.** Every game sees the same Goomba: it appears at x 335–352 and walks left at ~2.5 px per decision.
   What differs is Mario's phase.
   - Early "hops" on open ground (x 80–200) are marginal decisions (median aPref +1.7, some +0.01).
   - A hop started at x ≥ 132 and held 4–5 decisions, or started at x 182 and held 2, lands at x 258–275 instead of
     ≤ 250. Where the hop starts depends on the random start.
   - 3 of the 7 deaths were started or caused by random actions (ep 0, 7, 29).
   - 4 come from the policy alone (ep 8, 11, 16, 27).
3. **Most later "enemy" deaths have the same root.** "On the ground with A held while a jump is needed" appears in
   the last 12 decisions of **19 of the 25 deaths**.
   - Pipe-3 base (5 deaths): Mario lands at x 722 with A held, gets stuck, and the Goomba that bounced off pipe 2
     walks into him **from behind**.
   - Pipe-2 top (2): Mario walks off the edge because A has been held since he landed on the pipe, and drops in
     front of the Goomba.
   - Between pipes 3 and 4 (4), pit 1 (1) and x 1792 (1).
   - Other deaths: 2 bad landing spots (ep 25 at x 681, ep 10 at x 800); 2 mid-air hits on a Goomba that had
     dropped onto the brick-?-brick group (x 1231, 1244); 1 short pit jump made while steering left (x 1410).
4. **The network barely sees enemies.**
   - Erasing the enemy from all 4 input frames changes the centred Q by ≤ 1.6 on average, and the A-preference by
     +0.3 to +1.
   - Pasting a Goomba 32–64 px ahead of Mario on open ground raises the A-preference by only +0.2 to +0.4. Greedy
     choices holding A go from 30% to 31–34%.
   - No hidden unit is enemy-selective (selectivity ≤ 0.3 SD). The G1 Q collapse (from ~90 to ~10) happens almost
     unchanged with the Goomba erased; it is driven by Mario's position on the ground at x 270–300.
   - The network also has no "falling" signal. At the G1 take-off it prefers A **more** when Mario falls than when
     he rises at the same heights.
5. **No principled small edit fixes this.**
   - No single unit can carry a "release A while falling" edit. Even with the best unit (189), flipping 50% of the
     harmful presses in the air also flips 25% of the essential A-holds while rising and 46% of jump starts. Every
     other unit is worse.
   - The replayed candidates either miss most pivotal decisions (global A bias, units 227 and 432) or change many
     other decisions:
     - global A bias: 88% of stuck decisions;
     - unit 89: 25–30% of all jump starts;
     - unit 432: 49% of stuck decisions.
   - Only the unit-89 edit helps G1 in replay: it shortens 65–88% of the early hops. But it also removes 25–30%
     of all recorded jump starts elsewhere. I do not recommend it as a step.
   - Score at stake: if the 7 G1 deaths had played like the 23 games that passed (mean 895.5), the mean score
     would be about **+137** higher. Deaths at a pipe base cost nothing, because max x was already reached.

## Data and tools I built

- `enemy_table.py`: static background from the `state/camlib.py` panorama (exact cameras). Moving objects =
  |picture − background| > 22 outside Mario's box and outside flashing-block pixels, grouped into column runs.
  - Output: `enemies_000.npz` (12188 objects: level x of left and right edge, rows, pixel count).
  - The Goomba is found reliably on sky. It is sparse (4–25 pixels) in front of hills and bushes.
  - Speed check: the first Goomba moves 2.48 px per decision (median), about 0.62 px per frame.
- `enemylib.py`: erases detected objects with the background (Mario's box is never touched).
  `img/ablate_check.png` (original | erased) shows the Goombas removed; a faint remnant can stay in front of hills.
- `ep_dump.py EP FROM TO`: decisions with state-table columns and objects relative to Mario (`[+rel rTOP-BOTTOM nPIX]`).
- `show_ep.py`, `death_sheet.py`: raw-grey pictures.

## 1. The first Goomba (x 305–313): 7 deaths vs 23 passes

### 1.1 What the passing games do
The scripts are `g1_summary.py`, `g1_timing.py` and `g1_goomba.py` (output in `g1_goomba_out.txt`).

- In all 23 passing games the jump that clears the Goomba starts **at x 241–254 from the ground (or a landing frame)
  with A released in the decision before**.
- 19 are labelled `jump_start`. Eps 15, 22, 23 and 25 jump from a landing frame at x 243–244.
- A is held for 6–7 decisions (R+A+B, then R+A). Exceptions: ep 5 held 3 (random `up`) and ep 12 held 4 (random R+B);
  both still made it.
- Mario lands on the brick row (feet row 49–53) at x 312–368, or on the ground beyond the Goomba (ep 20 and 24, x 341).
- At take-off the Goomba is 71–101 px ahead (median ~89) and walking left.
- A-preference at take-off: +0.2 to +8.1 (typically 3–7; 19 games checked).
- Q stays at 100–118 during the climb.
- Speed is not a factor. In all 30 games Mario reaches x 230–250 at full run speed (11–12 px per decision; R+B is the
  greedy action on the ground there).

### 1.2 What the dying games do

| ep | how Mario reached x≈240 | A pressed in the air (pivot) | landing | ground decisions with A held (aPref) | random involvement |
|---|---|---|---|---|---|
| 0 | random **L+A at x 202** (step 38) started a hop | step 42 x 248 feet 59 R+A+B (aP +1.25); step 43 x 260 R+A (+4.86) | x 271, A held, Goomba +57 px | R+A+B, L+A, L+A, R+A+B, R+A+B (+1.8…+6.1); R+B at 301 too late | initiating |
| 7 | hop from a random R+A at x 90 | **random A** at step 27 (x 234, greedy was R+B aP −5.4) | x 246, **random L+A+B** at the landing, Goomba +92 | R+A+B ×5 (+1.3…+8.6) | causal: 2 random actions in a row |
| 8 | policy hop at x 182 (aP +1.08), A held 2 | steps 38–40 R+A at x 242/254/266 (feet 56/62/69, aP +1.5, +2.1, **+16.3**) | x 275 A held, Goomba +54 | R+A+B, R+A, R+A+B (+1.6…+3.8); R+B at 303 too late | none |
| 11 | policy hop at x 132 (aP +1.91), A held 5 | step 34 x 246 feet 66 R+A+B (aP +2.74) | x 258 A held, Goomba +80 | R+A+B, R+A, R+A+B, L+A (+1.0…+6.8); noop at 306 too late | none |
| 16 | policy hop at x 139 (**aP +0.12**), A held 4 | step 45 x 247 feet 66 R+A+B (aP **+9.28**) | x 259 A held | R+A+B ×3, L+A (+0.8…+7.1); random A at 306 | none (a random R+A in the air at 175 also held A, like greedy) |
| 27 | policy hop at x 183 (aP +6.58), A held 2 | steps 38–40 R+A / R+A+B / R+A (aP +1.7, +2.3, **+16.2**) | x 274 A held, Goomba +48 | R+A+B, R+A, R+A+B (+2.5…+3.1); R+B at 302 too late | none |
| 29 | policy hop at x 123 (aP +0.01) + random R+A+B in the air (x 219) | – (released at step 34) | landed x 243, **jump started correctly** (R+A+B) | **random R at step 36** cut the jump after 1 decision (greedy was R+A, aP +6.1). Short hop, came down onto the Goomba at x 303–313 (feet 65) | causal |

Pictures: `img/deaths_g1.png` (one row per game, last 6 decisions); `img/ep0_end_zoom.png`. Mario lands near the hill,
and the Goomba walks in from the right while Mario stands or runs with A held.

### 1.3 Where the Goomba was
The Goomba is the same in every game. It is first seen at x 335–352 when Mario is at x 205–243, walks left at
~2.5 px per decision, and is at about 305–325 when Mario passes over it. At the A-held landings it was 48–92 px ahead
(ep 7: 92 and ep 11: 80, the same distance as a normal take-off; ep 0, 8, 27: 48–57). So the failures are not caused
by the Goomba doing anything unusual. They are caused by Mario's own state when he reaches the take-off zone.

### 1.4 What Q showed
- Q is ~90 during the fall through the zone and drops to 41–60 at the A-held landing. Ep 7 is the exception: 98 at
  the landing, 78 one decision later.
- By the last decision Q is −5.6…+18.5.
- The ablation (`ablate_rows.py 0 38 50 8 36 45 27 36 45 7 26 34`) shows the drop is **not driven by the Goomba**.
  With the Goomba erased from all 4 frames, Q follows the same path within ~11 points, typically 1–5. Examples:
  ep 8 step 43 6.1 vs 11.1; ep 0 step 46 20.0 vs 16.4; ep 7 step 33 18.5 vs 18.9.
- The action ranking is also mostly unchanged. The network's pessimism comes from "Mario on the ground at x 270–300",
  a state it has learned is fatal.

### 1.5 Systematic or luck, and the pivotal decision
**The mechanism is systematic.** The policy has a **position-triggered A press at x ≈ 242–270** that fires
regardless of whether Mario is on the ground or falling.
- Falling at x 242–248 with feet 56–66: aP +1.25 … +9.28.
- At x 266 with feet 69, one decision before landing: aP **+16**.
- The network has no way to know A is already held, so after an A-held landing it keeps choosing A-holding actions
  (R+A+B / R+A / L+A) until it is too late.

The policy does **not** jump too early or too late: the take-off x of the dying games' intended jumps is the same as in
the passing games. It is **not "landing on the Goomba's side"**, except ep 29.

**Whether the trigger meets a falling Mario is phase luck.** In 6 of 7 deaths Mario was in the air at x≈240.
- Early hops at x 80–200 are marginal: 25 policy hops, aPref quantiles 0.01 / 0.38 / 1.67 / 2.56 / 6.58.
- A hop from x ≤ 130 held 4–5 decisions lands at x 244–250 with A released (passes: ep 1, 2, 18, 20).
- A hop from 132–139 lands at 258–259 (dies: ep 11, 16). A hop from 182–183 held 2 lands at 274–275 (dies: ep 8, 27).
  The same hop held 1 lands at 254 (passes: ep 10).
- Which hop happens depends on where the random start leaves Mario: the first recorded x ranges from 1 to 122.

**Pivotal decision:**
- Ep 7: two random actions in a row. A while falling at x 234 (greedy was R+B, aP −5.4), then L+A+B at the landing
  (greedy was R+A+B, aP +3.0). With greedy actions Mario would have taken off normally at x 246, with the Goomba
  92 px ahead.
- Ep 11: the press at x 246 (aP +2.74) on the decision before landing. Released there, the landing decision's greedy
  R+A+B (aP +1.5) would have started a jump with the Goomba 80 px ahead, like the passes.
- Ep 0, 8, 27: the network presses A on **every** decision of the fall, up to +16 on the decision before landing. A
  fix would need 2–3 consecutive non-A decisions in the air and then A at the landing.
- Ep 16: the press at x 247 (aP +9.28).
- Ep 29: the random R at step 36.

## 2. Other deaths, classified (pictures checked)

Score-relevant means the death reduced max x. Stuck-then-killed games had already reached their max x.

| ep | max x | where / what | evidence | A held on the ground in the last 12? | random | class |
|---|---|---|---|---|---|---|
| 6 | 686 | Landed on the pipe-2 top with A held (pressed falling, step 187, aP +6.2). R+A+B ×4 on the top, so he walked off the edge without a jump. noop ×3 falling; landed at 681 with the Goomba +19 | `deaths_p23.png` row 1; objects table | 3 | – | A-held, pipe-2 Goomba |
| 14 | 683 | Pipe-2 top with A held (R+A+B ×3); `up` released A; at the edge **noop beat R+A by 0.011**, so he walked off and fell in front of the Goomba (+40). The jump at the landing (x 671) was too late | `ep14_pipe2_edge.png` | 2 | – | A-held + coin-flip decision |
| 25 | 681 | Long jump over pipe 2 from the ground (x 548, A held 8). Came down at x 667–681 right behind the Goomba, which was walking right after bouncing off pipe 2 (its track 656 → 689), and touched it from the side. Pressed A while falling at 667 | `deaths_p23.png` row 3; objects table | 0 | – | landing spot / timing |
| 1, 13, 23 | 722–723 | Landed between the pipes at 667–668 and jumped with the Goomba +20 ahead, which by then was **walking right** (it had bounced off pipe 2). The next decision was noop (A released), so only a short hop over it. Re-pressed A while rising and held it, landed at the pipe-3 base with A held, stuck. The Goomba arrived **from behind** within 4–8 decisions | `ep13_goomba_behind.png`; Goomba track 688→703 in ep 13 | 2–3 | – | A-held at pipe-3 base; Goomba from behind |
| 19 | 722 | Jump from the pipe-2 top. A released while rising (noop ×2 at x 649–660), re-pressed at x 670 near the top and held through the fall (R+A+B ×5). Landed at 722 with A held; Goomba from behind | dump | 3 | – | same |
| 22 | 722 | Random `up` cut a jump; A re-pressed while rising; landed at 722 with A held; stuck 11 decisions; Goomba from behind (−40 → −13) | dump | 11 | yes | same |
| 10 | 800 | High jump over pipe 3 from x ~690. Came down at x 797 **between the two Goombas** (−7 and +20) | `ep10_zoom.png` | 0 | – | landing spot / timing |
| 18 | 864 | Jump from the pipe-3 top. **Pressed A while falling** (x 819 feet 63, aP +6.5), landed at 825 with A held, R+A+B ×3 / A into the two Goombas walking left | `ep18_zoom.png` | 4 | – | A-held |
| 20 | 890 | Stomped one Goomba (score pop-up), landed at 865 with A held, stuck at the pipe-4 base, then **walked left holding L+A+B ×12** into the second Goomba at x 804 | `ep20_stomp.png` | 9 | – | A-held / stuck |
| 21 | 898 | Random L+A at 856 started a short hop; landed at 873 with A held; stuck at the pipe-4 base pressing A ×20; Goomba from behind | dump | 12 | yes | A-held / stuck |
| 5 | 899 | After reaching 899, walked back to x 818 (left screen edge) and pressed `A` for 30 decisions; a Goomba walked in from the right | dump | 12 | – | stuck holding A |
| 26 | 1122 | **Pit 1.** Pressed A while falling at x 1007; landed at 1029 with A held; ran R+A+B ×8 with A held (aP up to **+12**: the network wanted to jump) into the pit | `deaths_late.png` row 1 | 4 | – | A-held, no enemy |
| 12 | 1231 | A Goomba dropped from the high brick row onto the mid-height brick-?-brick group (x ~1232–1280). Mario's jump hit it from the side in mid-air. The jump was late: an A-held landing at 1152 blocked the jump the network wanted (aP +10…+11) until a random `up` at 1176 released A | `ep12_zoom.png` | 3 | yes | Goomba on blocks + A-held delay |
| 9 | 1244 | Same Goomba-on-blocks situation; mid-air side contact at x 1238. Random L+A+B at x 1180 slowed him slightly | `ep9_zoom.png` | 0 | minor | Goomba on blocks, timing |
| 17 | 1410 | **Pit 2** (x ~1376–1423). Jumped at x 1323 with `A` only (no Right), then **L, L+A, L+A in the air** (x 1359–1379) killed the forward speed; fell short | `ep17_end.png` | 0 | – | air steering, no enemy |
| 2 | 1792 | Pressed A while falling at x 1713 (feet 62); landed at 1727 with A held; R+A+B ×3, then L, R+B (no jump) while **two Goombas** walked in from the right | `ep2_zoom.png` | 4 | random R+A+B at 1690 earlier | A-held |

In total, **19 of 25 deaths** have at least one decision in the last 12 where Mario was on the ground with A held from
the previous decision while the greedy action also held A (`death_table.py`).

In normal (non-stuck) play:
- The greedy action holds A in ~50% of falling decisions.
- 36% of landings (81/227) happen with A held. After such a landing, A stays held for a median of 2 and a mean of 5.2
  decisions (≥ 3 in 40 of 81).

**Score impact:**
- G1: 7 games at ~310 against 895.5 for the games that passed G1, about **137 points of mean score**.
- Ep 10 (~98 px lost), ep 18 (~34), ep 6/14/25 (~40 each) together are about 8 points.
- The Goomba deaths at the pipe-3 and pipe-4 bases cost **nothing**: max x was already reached, and the game would
  have run to the time limit anyway.
- Later deaths (1122, 1231, 1244, 1410, 1792) cut runs that could have gone further. Their size is unknown.

## 3. Representation: which units respond to an enemy, and how they push actions

### 3.1 Erasing the enemy
Scripts: `ablate.py`, `ablate_stats.py`, `ablate_units.py`. 1600 valid rows have a ground enemy at −30…+140 px.
The forward pass was checked: |q − recorded| ≤ 4e-5.

- Erasing changes the centred Q by ≤ 1.6 on average (largest for R+A+B). The A-preference changes by +0.3 to +1 when
  the enemy is 20–140 px ahead.
- qmax changes by ≤ 3 when the enemy is 20–60 px ahead on the ground.
- The argmax changes in 8–23% of rows, almost always where the gaps are tiny.
- No unit is enemy-specific. The largest relative change (mean Δ / unit SD over all rows) is ≤ 0.31.
- Units that **increase** with an enemy 0–60 px ahead (centred W9 push in brackets):
  - 26: 0.52 → 0.68 (R+A+B −0.57)
  - 463: 3.9 → 4.3 (R+A+B +0.41)
  - 335: +0.28 (R+A+B +0.16)
  - 244: +0.32 (R+A+B +0.28)
  - 322: +0.30 (R+A+B −0.38, R+B −0.25)
  - 379: +0.17 (R+A+B −0.23)
- Units that **decrease**:
  - 258: 5.6 → 5.0
  - 15: 9.6 → 8.7 (R+A+B +0.48)
  - 89, the "open space ahead" unit: 5.7 → 5.2 (R+A −0.20, R+B +0.13)
  - 132, 305
- Enemy behind or overlapping Mario: 335, 463, 137, 244, 349, 322 and 432 rise by 0.5–1.1; 258, 213, 132 and 92 fall.
- Net effect on Q:
  - Enemy 20–140 px ahead: R+A+B gains +0.3…+0.9 and R+B +0.15…+0.35 relative to the mean.
  - Enemy within 20 px or behind: R+A+B does not gain.
- The R+A+B − R+B difference moves by only +0.2 in total (enemy 0–90 px ahead):
  - Pushing it up: 447 (+0.49), 230, 20, 102.
  - Pushing it down: 15 (−0.34), 132 (−0.24), 305, 79.
  - These are large, general-purpose units. The enemy changes them by ~5%.

### 3.2 Pasting a Goomba in
Script: `insert_goomba.py`; check image `img/insert_check.png`. A Goomba sprite (residual of a recorded frame) was pasted
into 406 enemy-free observations at x 60–230, at a fixed distance ahead of Mario and walking left 2.4 px per decision.

| distance | 16 px | 32 | 48 | 64 | 96 | 128 |
|---|---|---|---|---|---|---|
| ΔaPref on ground | −0.71 | +0.43 | +0.38 | +0.35 | +0.17 | +0.06 |
| greedy holds A (base 0.30) | 0.31 | 0.34 | 0.32 | 0.33 | 0.31 | 0.31 |
| Δ qmax | −1.7 | −0.6 | +0.1 | −0.2 | −0.3 | −0.3 |

**There is no general "enemy ahead → jump" reflex.** The G1 routine (jump at x≈245 onto the bricks) is a
position-triggered habit that works because the Goomba is always in the same place at the same time.

### 3.3 Conv features
Script: `conv_enemy.py`. The enemy changes the 3136 conv features by 5% on average (mean |Δ| 0.0095 vs |F| 0.197).
- Channels 38, 6, 4 and 48 rise by 0.1–0.25 per cell in the bottom grid row, 1–3 cells ahead of Mario.
- Channels 54, 53, 63 and 15 fall.
- The signal exists but is small and mixed with scenery.

### 3.4 Obstacle units
Script: `unit_profile.py`.
- **432** is on the ground in front of obstacles: G1 zone 13.2, before pipe 2 10.0, before pipe 4 8.8–10.4, stuck 10.8.
  It is much lower in the air (0.8 at G1). It pushes L / L+A+B up and R+A+B down. It ramps up 7 → 20 as the Goomba nears in the G1 death
  sequences, which explains the L+A choices there (ep 0, 11, 16) and the walk left into the second Goomba (ep 20).
- **463 / 137** are similar "obstacle ahead" units that push R+A+B (+0.41 / +0.52).
- **349** is pipe-only (0 in the G1 zone).

### 3.5 Why A is pressed while falling
Scripts: `vert_units.py`, `desc_units.py`, `g1_units.py`, `conv_motion.py`, `synth_motion.py`, `synth_conv.py`.
- No hidden unit separates falling from rising (best d' 0.25–0.6), and no conv channel does either (d' ≤ 0.5 at Mario's
  cell).
- Controlled test: identical backgrounds and identical Mario heights, only the order of the 4 frames reversed.
  - At x ~200 the network prefers A slightly more when rising (rise −2.2 vs fall −3.4).
  - **At the G1 take-off it prefers A more when falling**:
    - ep 8 template: fall −0.63 vs rise −2.57.
    - ep 16 template: fall +0.10 vs rise −1.10; "landing next frame" +3.49.
  - Units that differ: 429, 447, 228, 339, 15 and 427 are +5…+9 higher when rising; 181 and 153 are +3.5…+4.7 higher
    when falling. All of them are also strongly driven by position.
  - At the conv level, the fall − rise differences mostly track Mario's height in the newest frame (sign consistency
    0.62–0.95; real data d' −0.47…+0.05). They are not a velocity signal.

## 4. Candidate edits, replayed offline

### 4.1 What a fix would have to do
- **G1:** make the decisions while falling through x 234–270 (feet 56–69, aPref +1.25…+16) non-A, keep the landing
  decision A, and leave alone:
  - the take-off decisions at 241–254 (aPref +0.2…+8.1);
  - the rising A-holds at 256–330 (+7…+20).

  These states have nearly the same hidden activity. As far as I know SMB's physics, holding A while falling has no
  physical effect: the falling gravity applies either way and the sprite is the same. If so, the replay is a valid
  counterfactual up to the landing.
- **Pipe bases:** release A once after an A-held landing, then hold it for ≥ 6 decisions. This is the stuck-state
  problem (other areas).

### 4.2 Can one unit do it?
Script: `release_feasibility.py`.
- Sets (non-stuck rows):
  - FLIP: 152 harmful presses (falling, landing within 3 decisions with A still held).
  - KEEP1: 692 A-holds while rising.
  - KEEP2: 151 jump starts.
- Edit family: lower all 5 A actions by d·h_u.
- Best units at 50% of FLIP, ranked by the sum of the two KEEP fractions: 189 (KEEP1 25%, KEEP2 46%), 486 (29%, 44%),
  93 (42%, 33%), 273 (52%, 26%). Every other unit has a larger sum.
- Among the ten best, the units that can reach 80% of FLIP at all (280, 427, 313, 471) then flip ≥ 73% of KEEP1 and
  ≥ 75% of KEEP2.
- R+A+B is the greedy action in 126/152 FLIP, 417/692 KEEP1 and 108/151 KEEP2, so a per-action trick does not help
  either. Jump starts even have the lower median aPref (1.29 vs 2.06).

**Conclusion: a selective release needs a new falling or landing feature that the network does not compute.**
Building one in `7.weight` from conv features would amount to designing a classifier from labels (outside the rules)
and has weak support (3.5).

### 4.3 Replayed candidates
Script: `replay.py` (exact `forward()` on all 13053 valid rows). Output in `replay_out.txt` and
`replay_u89_015.txt`; `replay_detail.py` lists the changed jump starts.

| edit (exact) | mechanism | all changed | stuck changed | non-stuck changed | jump starts flipped | G1 descents with A flipped (want) | G1 take-offs / rising (keep) | early hops shortened | pivots fixed |
|---|---|---|---|---|---|---|---|---|---|
| `9.bias[[2,4,5,7,9]] -= 0.5` | release A where the margin is small | 72.9% | 87.9% | 10.7% | 28.2% | 0% | 5.3% / 2.6% | 29% | only 26/217 |
| `9.weight[[2,4,5,7,9],89] -= 0.3` (89 = open space ahead) | "do not jump or hold A on open ground" | 2.9% | 0% | 15.2% | 29.5% | 36% | 5.3% / 2.6% | 88% | 0/42, 8/38, 8/39, 27/38, 27/39 (but 0/43, 8/40, 27/40 stay A; 16/46 landing → noop) |
| same, `-= 0.15` | same, smaller | 2.3% | 0% | 12.0% | 25.0% | 14% | 5.3% / 1.7% | 65% | 8/38, 27/38 |
| `9.weight[2,227] = 0.1242` (was 0.5744; mean of R and R+B) | remove 227's R+A push | 1.0% | 0% | 4.9% | 7.7% | 21% (14% to non-A) | 0% / 18% (8.6% lose A) | 26% | 8/38, 27/38 |
| `9.weight[6:10,432] = 9.weight[1:5,432]` | stop 432 steering left in front of obstacles | 40.2% | 49.2% | 2.4% | 3.8% | 0% | 0 / 0 | 0 | none |

The jump starts flipped by the unit-89 edits are mostly:
- hops on the brick row at x 341–380 (16 games);
- jumps from the pipe-1 top at 459–476 (feet row 61, aPref +0.15…+1.0; 8 games);
- jumps between pipes 3 and 4 at 795–837, right where the 2 Goombas are (6);
- jumps before pit 1 at 973–1008 (4);
- the G1 take-off of ep 19.

### 4.4 Recommendation
- **No enemy-specific edit is justified.** There are no enemy units to amplify, and the deaths do not come from
  failing to see enemies.
- The only candidate with a G1 benefit in replay is `9.weight[[2,4,5,7,9],89] -= 0.15` or `0.3`.
  - What it does at G1: it shortens the early hops (x 100–200), so Mario arrives at the take-off on the ground.
  - First changed decision in each G1 death (`replay_g1eps.py`), at d = 0.3:
    - ep 16: the hop start at x 139 becomes R+B (no hop).
    - ep 11: the hop is cut after 3 decisions (A→L+B at x 168).
    - ep 8: the hop from x 182 is cut after 1 decision (R+A→up at 194), which in ep 10 landed at 254 and passed.
    - ep 27: the first change is an earlier hop at x 148, so it cannot be judged.
    - ep 0, 7, 29: random actions remain decisive or the trajectory changes too early to judge.
  - At d = 0.15 only ep 11 and 16 change in this way.
  - My guess: 2–4 of the 7 G1 deaths avoided (ep 11, 16, possibly 8 and 27). Ep 0, 7 and 29 are random-driven.
  - The cost: it is enemy-blind. It also removes about a quarter of all jump starts, including jumps over the
    pipe 3–4 Goombas.
  - If you can spare a scoring call to test the "early hops" hypothesis, this is the experiment. I would not spend
    a step on it blind.
  - Ready-made files from `make_candidates.py` (only those 5 entries changed, float32, checked):
    `work/analysis/enemies/cand_u89_015.npz` and `cand_u89_030.npz`.
  - What to watch in such a call: the G1 death count (7 now), and deaths or stalls between pipes 3 and 4, on the brick
    row and at pipe 1.
- The real lever is the A-held landing, the same root as the pipe-3 stuck states. Any mechanism the stuck-state work
  finds for "release A once after landing, then hold" also helps:
  - 6 of 7 G1 deaths in principle, and the 722 deaths (no score effect);
  - ep 18, 26 and 2 (score-relevant).

## 5. Notes for the lead
- **Check G1 when testing other edits.** G1 is sensitive to anything that lengthens A-holds in the air or adds hops
  on open ground: a hop from x ≥ 132 that lasts 4–5 decisions lands at ≥ 258 and is fatal.
  `python work/analysis/enemies/replay.py --npz work/<candidate>.npz` prints the G1 categories, the near-enemy and stuck
  change rates, and the 21 pivotal decisions (the `PIVOTS` list in `replay.py`) for any candidate network.
- Edits on units 432, 463 and 137 (active in stuck states) also act on the G1 ground states (432: 13.2 mean there).
  Edits on 349 do not (0 at G1).
- Random actions decide about 3 G1 deaths (ep 0, 7, 29) and contribute to ep 21, 22 and 12. That part is not fixable
  by editing.

## Scripts (all in `work/analysis/enemies/`, run as `cd <packet> && <python> work/analysis/enemies/NAME.py ARGS`)

**Building tables:**
- `enemy_table.py`: object detector and table (`enemies_000.npz`, `pano_000.npz`).
- `enemylib.py`: panorama, object access, enemy erasing.
- `objs.py EP FROM TO`: objects per decision.

**Episode dumps:**
- `ep_dump.py EP FROM TO`: decisions with state and objects.
- `g1_dump.py XLO XHI EP...`: decisions in an x window.
- `pixdump.py`: raw picture values.

**First Goomba:**
- `g1_summary.py`: jumps, holds, landings and random actions per game.
- `g1_timing.py`: state at x≥236.
- `g1_goomba.py`: Goomba track, gaps and speed.
- `early_hops.py`: early hops and their landings.

**Deaths and A statistics:**
- `death_table.py`: A-held-at-death statistics.
- `a_descent_stats.py`: A while falling, A-held landings.

**Ablation:**
- `ablate.py`: input ablation, writes `ablate_000.npz` and `img/ablate_check.png`.
- `ablate_stats.py`, `ablate_units.py`: ablation analysis.
- `ablate_rows.py EP FROM TO ...`: Q with and without the enemy.

**Insertion, conv and motion tests:**
- `insert_goomba.py`: enemy insertion test.
- `conv_enemy.py`: conv-level enemy response.
- `conv_motion.py`: conv channels vs vertical state (writes `feat_nonstuck.npy`).
- `synth_motion.py [EP STEP]`: synthetic rise/fall stacks.
- `synth_conv.py`: conv-level rise/fall.

**Units:**
- `vert_units.py`, `desc_units.py`, `g1_units.py`, `hop_units.py`: unit statistics.
- `unit_profile.py U,...`: unit activation by x and state.
- `units_in_deaths.py U,... EP FROM TO`: unit traces along deaths.
- `weights_of.py U,...`: 9.weight columns.

**Edits:**
- `release_feasibility.py`: single-unit release feasibility.
- `replay.py [EDIT|--npz FILE]`, `replay_detail.py EDIT`: offline edit replay.
- `replay_g1eps.py EDIT`: changed decisions in the G1-death games.
- `make_candidates.py`: writes the two exploratory unit-89 networks.

**Pictures:**
- `show_ep.py EP FROM TO NAME [COLS SCALE R0 R1 C0 C1]`, `death_sheet.py NAME N EP...`: images.
