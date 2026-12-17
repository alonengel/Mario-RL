"""Build ATLAS.md (and xbins_table.txt) from atlas_data.json plus hand-written observations from the montages."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "atlas_data.json").read_text())
bins = D["bins"]
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
G = {148: "always-on", 432: "LOW", 137: "LOW", 244: "LOW", 486: "HIGH-sit", 267: "HIGH-fam", 280: "HIGH-fam", 102: "HIGH-fam",
     234: "HIGH-fam", 248: "HIGH-fam", 162: "HIGH-fam", 447: "HIGH-fam", 307: "HIGH-sit", 273: "HIGH-sit", 258: "HIGH-sit",
     181: "HIGH-sit", 448: "HIGH-sit", 70: "HIGH-sit", 382: "specific", 399: "HIGH-sit", 17: "specific", 122: "specific",
     159: "specific"}

# (short label for the table, confidence, montage observations, one-line 'detects', extra output/decision notes)
N = {
    148: ("always on; boosted by tall pipe at screen centre", "high / med",
          "Top (57-62): all at the tall pipes - pipe 3 (e24 x722, e5 x720, e26 x724, e22 x721, e3 x722, e18 x721, e17 x716, "
          "e28 x718) and pipe 4 (e20 x861, e9 x903, e2 x899, e21 x863); Mario at/above the pipe base, pipe at screen centre. "
          "Weak (29-40): open screens - level start (e26 x40: 28.7), e27 x230, e21 x434, e24 x640.",
          "Never off (28.7-61.6): a bias-like unit whose level is raised by a tall pipe at the screen centre-bottom (the "
          "stuck screens: x-bins 600-650, 700-750, 800-900 = 51-55; most other bins 28-45).",
          "Largest single R+A+B source in this set: centered +0.24 -> +12.8 per LOW row, +8.5 per HIGH row (centered 9.bias "
          "R+A+B is only +0.38). In LOW near-ties it keeps A/up ahead of L+A+B (L+A+B->A 3761, L+A+B->up 847 flips)."),
    432: ("stuck/blocked scene (tall pipe ahead, Goomba contact)", "high / med",
          "Top (18-24): Mario on the ground pressed against pipe 3 (e17 x721, e28 x718, e18/e19 x719, e12 x718, e15 x696) or "
          "pipe 4 (e24/e20 x888, e21 x893, e5 x894), and touching the first Goomba just before death (e27 x302, e8 x303, Q -5/-6). "
          "Weak (2.5-5.6): pipe 2 some distance ahead (x498-536, Q 3-6), open screens (x1, x153, x829).",
          "Stuck/blocked scene: Mario low with a tall pipe (or a Goomba) right in front; ~11 everywhere on the pipe-3 loop "
          "screen (x715-723: 11.4, loop left edge x605-615: 11.2), so it marks the scene, not the exact contact.",
          "Pushes against R+A+B (-4.1 mean per LOW row) and for L+A+B (+1.8). Rises to 7-21 with 122 in the last decisions "
          "of all 7 first-Goomba deaths."),
    137: ("Mario left of a tall pipe (pipe 3/4); pit fall", "med",
          "Top (22-34): just left of / at pipe 3 (e26 x695, e28 x721, e24 x722, e2 x704, e4 x722, e15 x696, e18 x709, e22 x722, "
          "e12 x718, e5/e3 x722); max 33.9 = e17 x1410 falling into the pit (Q -10). Weak (3.7-6.5): approaching pipe 2 "
          "(x504-546), left edge of the pipe-4 loop (e24 x812), e17 x1042.",
          "Mario close to the left side of a tall pipe (stuck regime: on in 100% of LOW rows); the bottom-left cells "
          "(6,0)-(6,2) carry strong negative input (blue in its weak rows).",
          "Favours R+A+B in the stuck state (+5.5 per LOW row) - i.e. it works AGAINST the retreat, opposite to 432."),
    244: ("tall pipe next to Mario, esp. pipe 4 (weaker 137)", "med-low",
          "Top (16-27): pipe 4 (e18 x853 with two Goombas, e24 x886, e20 x890, e5 x894, e17 x881, e12 x860, e21 x857, e2 x875 "
          "Q118) and pipe 3 (e26 x695, e15 x696, e4 x722, e28 x713), Mario usually airborne beside the pipe. Weak: pipe-4 "
          "loop left edge (e24 x812: 0.1), pipe 1/2 approach (x432-627).",
          "A tall pipe right of Mario, strongest for pipe 4; also mildly on at the level start (x0-100: ~5.6).",
          "Small R+A+B/R+B push (+1.5/+0.9 per LOW row)."),
    486: ("open-area running/jumping; tiny elsewhere", "low",
          "Top (10-17): high-Q running/jumping in open areas - under the first ?-blocks (e5 x322, e28 x323, e6 x310, e22 x319, "
          "e4 x331), just past pipe 4 (e17 x980, e9 x982, e12 x985, e26 x986), e2 x1204, pipe 1 ahead (e25 x417, e18 x424). "
          "Weak (~0.0-0.1): the loop screens (x611, x812), e10 x302.",
          "Running in the open with no obstacle directly ahead (positive (5,3),(6,2),(6,3) contributions); near-zero "
          "(median 0.38 when active) most of the time.",
          "Negligible output (|typical| <= 0.17); its 15% 'decisive' rate is LOW near-ties (median Q margin 0.05)."),
    267: ("clear path ahead; Mario airborne over open ground", "high / med",
          "Top (50-63): Mario airborne above open ground - e2 x1301, e17 x1311 (brick area), e25 x417, e10 x415, e18 x424, "
          "e1 x444, e4 x442 (over pipe 1), e9 x1000, e12 x1008 (just past pipe 4), e23/e22/e26 x392-395. Weak (1.8-7.3): "
          "stalled in front of pipe 2 (e6 x523, e2/e10 x495, e12 x557, e22 x526; Q 2-6), pipe lip in cells (5,3)-(5,4).",
          "Running regime: nothing (pipe lip / obstacle) at Mario's height just ahead, strongest when Mario is in the air.",
          "Mild: R+A -2.9, R+B +1.5 per active row; mainly a value unit (W9 mean +0.14 -> +3.9 to all Q)."),
    280: ("clear path; Mario elevated (first Goomba/bricks)", "high / med",
          "Top (47-51): all x304-363, Mario high in the air or on the first brick row above the first Goomba, Q 109-118. "
          "Weak (1.3-11): a pipe directly in front (e24 x722, e2 x899, e12 x902, e3 x569, e6 x437, e28 x433).",
          "Same as 267 (HIGH family): clear path ahead, maximal with Mario elevated.",
          "Centered column tiny (|w| <= 0.05); value unit (+4.7 to all Q)."),
    102: ("clear path; Mario airborne", "high / med",
          "Top (48-52): airborne x185-344 (e20 x185, e23 x255, e15 x256, e12 x269, e28 x335, e4 x331, e26 x339, e10 x338, "
          "e13 x344) and on the brick platforms x1238-1244 (e2, e17, e9). Weak (1-8.4): pipe directly ahead (x704, 717, 726, "
          "898, 523) or pipe 1 under Mario (x432).",
          "HIGH family: clear path ahead, Mario airborne.",
          "R+B +2.4, R+A+B -1.6, up -1.2 per active row; flips up->R+B (280), R+A+B->R+B (246), up->noop (229)."),
    234: ("clear path; Mario airborne over open ground", "high / med",
          "Top (43-47): airborne over open ground - e6/e11/e1/e20/e7 x172-180, e19/e24/e26/e13 x344-363, e17 x1243, "
          "e9 x1238, e2 x1522; strong positive bottom row (empty ground under Mario). Weak: pipe ahead (x722, 689, 687, 570, 514).",
          "HIGH family: open ground below/ahead, Mario airborne.",
          "R+A+B +2.2 per active row (the only family member favouring R+A+B); value +4.2."),
    248: ("clear path; Mario on/above first brick row", "high / med",
          "Top (44-52): x334-353 only (e13, e2, e19, e4, e26, e24, e20, e28, e10, e6, e21, e18): Mario on or above the first "
          "brick row, Goomba below, mostly R+B/noop chosen. Weak: pipe ahead (x552, 563, 659, 898), Goomba near (e0 x279).",
          "HIGH family; peak scene = Mario elevated over the first Goomba.",
          "Centered column negligible (|w| <= 0.04); value +4.0."),
    162: ("clear path; Mario on/above bricks", "high / med",
          "Top (30-34): x312-375 on/above the first bricks (e9, e26, e19, e10, e22, e1, e24, e21, e13, e25) and e2/e17 x1243-1244. "
          "Weak: pipe ahead (x432-434, 717), level start (e2 x1), e17 x1056, e9 x249.",
          "HIGH family; peaks with Mario elevated on block rows.",
          "L+A+B +1.3, R+B -0.9, R+A+B -0.9 per active row; value +2.7."),
    447: ("clear path; Mario on/above first bricks; R+A+B brake", "high / med",
          "Top (46-56): x303-375 (e13 x344, e2 x346, e19 x349, e4 x343, e24 x353, e26 x339, e15 x304, e23 x303, e28 x335, "
          "e20 x341, e9 x375, e18 x303): Mario on/above the first brick row. Weak (1.8-10): Mario low near the hill or a pipe "
          "(e26 x78, e15 x77, e28 x507, e20 x564, e17 x853, e23 x428).",
          "HIGH family (most selective: 0% of LOW rows); clear path / Mario elevated.",
          "Main R+A+B brake of the running regime: -0.53 -> -10.2 per active row (mean dQ(R+A+B - R+B) -9.4 in HIGH). "
          "Changes 1104 of 1901 active HIGH policy decisions: R+A+B->R+B 452, ->noop 217, ->R+A 144, ->L+A 127."),
    307: ("Mario airborne before/over pipe 1 (also pipe 4)", "low-med",
          "Top (16-21): 11 of 12 are Mario airborne approaching/over pipe 1 (x424-444: e17, e1, e21, e3, e4, e5, e9, e6, e18, "
          "e13, e20) plus e2 x923 over pipe 4; ?-block at the upper left adds positive input. Weak (0.0-0.5): pipe at the right "
          "screen edge (x370-378), loop x815, open x143-158.",
          "Mario jumping toward a short pipe at screen centre while the right screen edge (cells (3..5,6)) is empty; also "
          "level-start rows (x0-100 mean ~7).",
          "Small: R+B +0.8, R+A -0.6 per active row; value +2.1."),
    273: ("Mario elevated near block rows", "med-low",
          "Top (32-48): x318-346 Mario elevated near the first ?-block/brick row (e5, e28, e4, e20, e6, e13, e2, e3, e19, e26, "
          "e22) and e12 x1226 on bricks. Weak (0-2.0): pipe 2/3 ahead (x493-518, x668), loop (e5 x818), level start (x57).",
          "Mario elevated in the block-row areas (x-bins 300-450: 10-23, 1200-1500: 14-23).",
          "R+A+B +1.2, L+A+B -0.7 per active row."),
    258: ("Mario mid-jump at left-centre, ground below empty", "med-low",
          "Top (23-26): x303-314, Mario rising over the first Goomba (Goomba below-right), R+A chosen in 11 of 12. "
          "Weak (0.3-2.2): pipe ahead (x479, 660), on the brick row (e2 x1325), level start.",
          "Mario mid-jump (rising) left of centre with empty ground under him; x-bins 150-350 strongest.",
          "Tiny (+/-0.5 per active row); value -2.4 (W9 mean -0.33)."),
    181: ("clear ground directly ahead (cell (5,4)); flat running", "med-high",
          "Top (36-39): x233-246 (e3, e12, e4, e7, e24, e25, e14, e21, e6, e28, e26, e5), Mario running on flat ground (R+B) "
          "with the first Goomba still at the right edge. Weak (0.2-4.7): pipe 2 ahead (x558-566), pipe 1 ahead (x399), "
          "Goomba near (x313), bricks (x1218).",
          "Nothing at ground level directly ahead of Mario (strong negative weights at (5,4) explain 32% of its variance).",
          "Small: R+A +0.9, R+A+B -0.75 per active row; value +5.7 (largest W9 mean in the family)."),
    448: ("Mario mid-jump over the first Goomba (A held)", "med",
          "Top (21-25): x301-314 (e23, e19, e25, e15, e26, e14, e18, e10, e24, e13, e21, e2), Mario mid-air over the first "
          "Goomba with R+A held. Weak (0-2): level start, loop (e3 x612), pipe 2/4 screens.",
          "Mario in the air at left-centre height (cells (3,2)-(4,3)) with the Goomba below.",
          "R+B -1.8, noop -0.6, R+A +0.7, L+A+B +0.8 per active row: keeps A held during the jump."),
    70: ("Mario airborne mid-height (Goomba 1, pipe 1)", "med",
         "Top (21-25): over the first Goomba (e6 x310, e5 x322, e9 x297, e14 x295, e21 x299, e3 x306, e18 x291; R+A), over "
         "pipe 1 (e23 x440, e4 x442, e1 x444), e17 x1335, e2 x1686. Weak (0.1-3): open/level start, Mario low.",
         "Mario airborne at mid height while jumping an obstacle.",
         "R+A+B -3.0, R+B -1.2, R+A +1.45 per active row: prefers jumping without B."),
    382: ("Mario left of an upcoming pipe; pushes LEFT", "med",
          "Top (8.5-15): Mario (mostly airborne) a short distance left of a pipe - pipe 2 (e12 x559, e6 x548, e2 x542, "
          "e10 x518), pipe 1 (e28 x435, e14 x415, e3 x414, e23 x434), pipe 4 (e24 x849, e20 x865, e9 x834, e21 x857); "
          "Q 2-60. Weak: level start (x1-29), x420, 521, 711.",
          "Mario left of a pipe that blocks the way (mostly pipe 2), low/medium value.",
          "Retreat driver: L+A+B +1.8, L+A +1.5, R+A+B -3.6, R+B -2.0 per active row. 77% of its mass is at x450-600 and "
          "62% in LOW rows: the non-loop pipe-2 stalls of games 2, 6, 10, 12, 22, 26 (LOW rows there sit at x450-600; 382 "
          "is on in 46-97% of them). Turns a non-left choice into a left one in 218 of 858 active policy rows, never the "
          "reverse."),
    399: ("Goomba below/ahead of airborne Mario", "low",
          "Top (10-17): e9 x1214, e2 x1216, e12 x1210, e17 x1207 (Goombas on the floating brick platform, Mario jumping), "
          "x298-315 (first Goomba below), e13 x236, e11 x246. Weak (0.4-1.2): mixed open scenes.",
          "Goomba(s) below/ahead while Mario is in the air (evidence thin: 510 active rows, mean 3.9).",
          "R+A -2.4, noop +0.85, R+B +0.7 per active row."),
    17: ("level start, Mario left of his usual column", "high",
         "Top (14-16): the level-start screen with Mario at x2-32 near the left edge (hill at left), Q 44-50, actions noop/R+B "
         "(e2 x30, e5 x29, e25 x25, e26 x2, e22 x26, e17 x32, e21 x27). Weak (1.5-3.7): same screen with Mario at x46-106.",
         "Start screen with Mario left of the usual screen column (x < ~100); 98% of its mass is at x < 100.",
         "R+A+B -6.5, A -1.3, up/L+B/noop +1.7-2.0 per active row. Causes standing still at the start: 79 noop decisions in "
         "20 episodes (ep 2: 16, ep 26: 15); median Q[noop]-Q[R+B] on those rows is +0.91 with 17 and -0.84 without its "
         "contribution."),
    122: ("first Goomba close ahead on the ground", "high",
          "Top (14-36): the first Goomba right in front of grounded Mario at x269-294 - e7 x288 (35.9, Q17), e0 x286, e27 x291, "
          "e8 x292, e16 x283, e11 x294 (all first-Goomba deaths) - plus e14/e25/e10/e12 x269-290 airborne (Q 103-114) and "
          "Goombas between pipes 3-4 (e18 x761, e17 x776). Weak (0.4-2.7): Goomba still further right (x257-299).",
          "Goomba close ahead at ground level. In all 7 first-Goomba deaths it ramps up over the last 3-6 decisions (peaks "
          "14-36); in 6 of them Qmax collapses from ~90 to between -5.5 and 18.5 at the end (ep 29 died with Qmax ~94). "
          "At x260-305 it is active in all rows of the 7 dying games (mean 19.2 when active) and in 82% of rows of the "
          "23 games that passed (mean 7.4, Mario usually above the Goomba).",
          "Weak output: L+A +1.0, L+A+B +0.6, A/up/R+A -0.6 per active row; value -5.3. It does not promote a jump "
          "(decisive in only 18 rows)."),
    159: ("pipe 1 directly ahead (scene-specific)", "med-high",
          "Top (7-17): x406-435 only (e5 x416, e28 x429, e14 x415, e6 x430, e3 x414, e21 x431, e23 x435, e12 x406, e18 x424, "
          "e5 x424, e14 x408) + e2 x1646; brick row/?-block at the left of the screen. Weak: same place (x402-434).",
          "Pipe 1 directly ahead of Mario (50 of 52 active rows at x400-450).",
          "R+A+B -3.7, R+B -2.2, R+A +1.8, L+A+B +1.2 per active row; only 52 rows, decisive in 18."),
}


OUT_NOTE = {
    148: "Largest single R+A+B source here: +12.8 per LOW row, +8.5 per HIGH row (centered 9.bias R+A+B is only +0.38); "
         "its LOW flips are near-ties in which it keeps A/up ahead of L+A+B.",
    432: "Mean per LOW row: R+A+B -4.1, L+A+B +1.8. Peaks 10-21 together with 122 in the last decisions of all 7 "
         "first-Goomba deaths.",
    137: "Mean per LOW row: R+A+B +5.5 - it works against the retreat, opposite to 432.",
    244: "Mean per LOW row: R+A+B +1.5, R+B +0.9.",
    486: "Output negligible; its flips are LOW near-ties (median Q margin 0.05).",
    267: "Mainly a value unit (+3.9 to all Q).",
    280: "Centered column tiny (|col| <= 0.05); mainly a value unit.",
    102: "Mainly a value unit; small R+B preference.",
    234: "The only family member that favours R+A+B.",
    248: "Centered column negligible (|col| <= 0.04); value unit.",
    162: "Slight L+A+B preference; small.",
    447: "Main R+A+B brake of the running regime: mean dQ(R+A+B - R+B) = -9.4 over its active HIGH rows; inside HIGH it "
         "changes 1104 of 1901 active policy decisions (R+A+B->R+B 452, ->noop 217, ->R+A 144, ->L+A 127).",
    307: "Small effects.",
    273: "Small effects.",
    258: "Tiny; its W9 mean (-0.33) lowers all Q.",
    181: "Small; W9 mean +0.46 (value +5.7).",
    448: "Mainly disfavours R+B (and noop) while Mario is mid-jump; R+A, L+A+B, L+B, L+A gain about equally. Its W9 mean "
         "(+0.72) is the largest in this set.",
    70: "Prefers jumping without B: R+A beats R+A+B by 4.5 per active row.",
    382: "Retreat driver. 77% of its mass is at x450-600 and 62% in LOW rows: the non-loop pipe-2 stalls of games 2, 6, 10, "
         "12, 22, 26 (their LOW rows sit at x450-600; 382 is on in 46-97% of them). Turns a non-left choice into a left one "
         "in 218 of 858 active policy rows, never the reverse.",
    399: "Evidence thin.",
    17: "Causes standing still at the start: 79 noop decisions in 20 games (ep 2: 16, ep 26: 15); on those rows the median "
        "Q[noop]-Q[R+B] is +0.91 with 17 and -0.84 without its term. W9 mean -0.86 (most negative here).",
    122: "It does not promote a jump (flips only 18 rows).",
    159: "Only 52 rows (flips 18).",
}
N = {u: v[:4] + (OUT_NOTE[u],) for u, v in N.items()}


def cells(m, k=3):
    m = np.array(m)
    o = np.argsort(-m.ravel())[:k]
    return o


def fmt_cells_mass(d):
    mass, net = np.array(d["mass_map"]).ravel(), np.array(d["net_map"]).ravel()
    o = np.argsort(-mass)[:3]
    tot = mass.sum()
    return ", ".join(f"({i // 7},{i % 7}) {mass[i]:.1f} [{'+' if net[i] >= 0 else '-'}{abs(net[i]):.1f}]" for i in o) + \
        f" (top-3 = {100 * mass[o].sum() / tot:.0f}% of total mass {tot:.0f})"


def fmt_disc(d):
    m = np.array(d["disc_map"]).ravel()
    o = np.argsort(-m)[:3]
    on = np.argsort(m)[:2]
    return ", ".join(f"({i // 7},{i % 7}) {m[i]:+.1f}" for i in o) + "; most negative " + \
        ", ".join(f"({i // 7},{i % 7}) {m[i]:+.1f}" for i in on)


def fmt_bins(d):
    v = np.array(d["xbin_mean_all"], float)
    nn = d["xbin_n"]
    o = np.argsort(-np.nan_to_num(v, nan=-1))[:4]
    return ", ".join(f"{bins[b]}-{bins[b + 1]}: {v[b]:.1f} (n{nn[b]})" for b in o)


out = []
P = out.append
P("# Unit atlas A - 23 hidden units of Linear 7 (baseline trace, call 000)")
P("")
P("Analyst: unit-atlas-A. Data: `log/calls/000/trace.npz` (13143 rows, 30 games), conv features `work/cache/feat_000.npz` "
  "(13053 rebuildable rows; relu(feat@W7[u]+b7[u]) reproduces the recorded hidden values to <= 0.018), `base.npz`. "
  "No game play, no fitting, no edits evaluated. Scripts, raw outputs and PNGs are in this folder (`atlas.py`, `corr.py`, "
  "`checks.py`, `scroll.py`; `summary_part1-4.txt`, `corr_out.txt`, `checks_out.txt`, `scroll_out.txt`; `img/`).")
P("")
P("**Definitions.** LOW = Qmax <= 5 (10526 rows), HIGH = Qmax > 50 (2056 rows), MID = the rest (561). *Loop rows* = rows of "
  "the 5 time-limit games (3, 4, 15, 24, 28) from the first time they reach max_x-10 (9450 rows, 99.9% LOW). "
  "*f* = fraction of rows with activation > 0; *act* = mean / max activation over active rows; *loop share* = fraction of "
  "the unit's summed activation that comes from loop rows. Output: *col* = centered W9 column (W9[:,u] - mean over "
  "actions; only differences matter); *typical* = mean act x col; *value* = mean act x mean(W9[:,u]) (shifts all Q "
  "equally); *flips* = active policy rows whose argmax changes if this unit's term h_u*W9[:,u] is removed (attribution "
  "only; in LOW rows the median Q margin best-second is 0.05 vs 1.18 in HIGH, so LOW flip rates mostly reflect near-ties).")
P("")
P("**Spatial grid.** Conv cell (r,c) sees picture rows 8r..8r+35 and cols 8c..8c+35 (centre 8r+17.5). Mario normally stands "
  "at picture cols 33-40 -> cells (5..6, 2..3); a pipe or Goomba just in front of him falls in (4..6, 3..4); rows 0-1 = "
  "HUD/clouds; col 5-6 = right part of the screen. *Mass* = sum over the 64 channels of |W7| x mean feature (all rows), "
  "bracket = signed net contribution of that cell. *Disc* = mean per-cell contribution in active rows minus inactive rows "
  "(always-on 148: top vs bottom quartile) = the cells that switch the unit on. Overlays in the montages: red = cell pushes "
  "the unit up in that row, blue = down (painted on the 8x8 centre block of each cell).")
P("")
P("## Summary table")
P("")
P("| unit | group | f all / LOW / HIGH | act mean / max | loop share | detects (short) | conf | favours (col) | disfavours (col) | typical +/- |")
P("|---:|---|---|---|---:|---|---|---|---|---|")
for u in D["units"]:
    d = D["data"][str(u)]
    P(f"| {u} | {G[u]} | {d['f_all']:.2f} / {d['f_low']:.2f} / {d['f_high']:.2f} | {d['mean_act_active']:.1f} / {d['max_act']:.0f} | "
      f"{d['mass_from_loop']:.2f} | {N[u][0]} | {N[u][1]} | {d['fav2'][0]} {d['fav2_val'][0]:+.2f}, {d['fav2'][1]} {d['fav2_val'][1]:+.2f} | "
      f"{d['dis2'][0]} {d['dis2_val'][0]:+.2f}, {d['dis2'][1]} {d['dis2_val'][1]:+.2f} | "
      f"{d['typ_contrib_fav2'][0]:+.1f} / {d['typ_contrib_dis2'][0]:+.1f} |")
P("")
P("Groups: *always-on* = never 0; *LOW* = on in (almost) all stuck rows; *HIGH-fam* = the redundant running family "
  "(within HIGH rows 280/102/234/248/162/447 correlate 0.59-0.91 with each other, 267 at 0.20-0.44; over all rows 0.82-0.99); "
  "*HIGH-sit* = HIGH-regime "
  "units tied to a sub-situation; *specific* = one place or situation.")
P("")
P("Full centered W9 columns (W9[a,u] - mean_a W9[a,u]) and the W9 mean (value weight):")
P("")
P("| unit | " + " | ".join(NAMES) + " | mean |")
P("|---:|" + "---:|" * 13)
for u in D["units"]:
    d = D["data"][str(u)]
    P(f"| {u} | " + " | ".join(f"{c:+.2f}" for c in d["w9_centered"]) + f" | {d['w9_mean']:+.2f} |")
P("")
P("## Cross-unit findings")
P("")
P("1. **Two regimes, geometry-driven, not motion-driven.** 98% of LOW rows have a static screen (ground rows unchanged over "
  "the 4-picture stack) vs 15% of HIGH rows, but inside each regime scrolling hardly matters: in HIGH rows 267 is 28.8 "
  "(static) vs 34.4 (scrolling), 280 22.4 vs 27.8; in LOW rows 432 is 10.8 vs 12.5 and 137 10.5 vs 15.0 "
  "(`scroll_out.txt`). What flips the regime is the scene right in front of Mario: the HIGH family is shut off by a pipe "
  "lip / obstacle in cells (5,2)-(5,4) and (6,3) (their disc maps; their weak rows are mostly 'pipe directly ahead', "
  "a few 'Goomba ahead' or level start).")
P("2. **In the stuck regime this subset pushes FOR R+A+B, not against it.** Mean centered contribution per LOW row: "
  "148 R+A+B +12.8, 137 +5.5, 244 +1.5, 432 -4.1; sum R+A+B +15.7, R+B +2.5, L+A+B -3.5, A -1.6 (centered 9.bias "
  "R+A+B is +0.38). Of the units here only 432 (and the stall unit 382) push toward the left. So any net LOW-regime push "
  "against R+A+B (lead's note: 349 -1.05, 367 -0.73) has to come from the other LOW units (129, 463, 335, 322, 349, 379, "
  "367), not from 137/244 (which favour R+A+B) or 148.")
P("3. **The running family is mostly a value signal.** 267/280/102/234/248/162/447 add +22.4 on average to every Q in HIGH "
  "rows (0.05 in LOW). Their summed centered effect per HIGH row is R+A+B -9.6, R+A -3.0, R+B +3.5, noop +3.3; the "
  "R+A+B part comes almost entirely from 447 (-10.2 per active row), the R+A part mostly from 267 (-0.11 x ~33).")
P("4. **Danger/obstacle detectors exist but have weak or misdirected outputs.** 122 (Goomba close ahead) ramps up over "
  "the last 3-6 decisions of all 7 first-Goomba deaths (peaks 14-36) but its column barely moves the policy (|col| <= "
  "0.11, flips 18 rows). 432 rises with it (peaks 10-21). 382 (Mario left of a pipe) pushes LEFT (L+A+B +0.38, R+A+B -0.73) and is concentrated "
  "in the pipe-2 stalls. 159 (pipe 1 ahead) and 70/448 (airborne) push R+A (jump without B) over R+A+B.")
P("5. **Level start.** 17 makes the net stand still (noop) at x < 100 in 20 of 30 games (79 decisions).")
P("")
P("Overview images: `img/top50_mean_frames.png` (mean of each unit's 50 strongest pictures), `img/spatial_maps.png` "
  "(per unit: net |w|*meanfeat map, variance-share map, disc map; red +, blue -), `img/xbin_strips.png` (x profile, all "
  "rows and non-loop rows, each unit scaled to its own max). Full x-bin table: `xbins_table.txt`.")
P("")
P("## Per-unit sections")
for u in D["units"]:
    d = D["data"][str(u)]
    lab, conf, mont, det, outn = N[u]
    P("")
    P(f"### Unit {u} - {lab} ({G[u]}; confidence {conf})")
    P(f"- **Firing:** all {d['f_all']:.3f}, LOW {d['f_low']:.3f}, HIGH {d['f_high']:.3f}, MID {d['f_mid']:.3f} "
      f"({d['n_active']} rows, {d['episodes_active']} games). Active: mean {d['mean_act_active']:.2f}, median "
      f"{d['median_act_active']:.2f}, max {d['max_act']:.2f}; mean over all LOW rows {d['mean_low']:.2f}, HIGH {d['mean_high']:.2f}. "
      f"b7 {d['b7']:+.3f}, pre-activation mean {d['pre_mean']:.1f} (sd {d['pre_std']:.1f}). corr with Qmax {d['corr_qmax']:+.2f}.")
    P(f"- **x profile (bins of 50, all rows):** top {fmt_bins(d)}; active x p10/50/90 = {d['x_active_p10_p50_p90']}. "
      f"Loop share {d['mass_from_loop']:.2f}, LOW share {d['mass_from_low']:.2f}"
      + (" - mostly the stuck loops." if d['mass_from_loop'] > 0.5 else (" - mostly non-loop stalls." if d['mass_from_low'] > 0.5 else " - not from the loops.")))
    P(f"- **Montage** (`img/u{u:03d}_top.png`, `img/u{u:03d}_weak.png`): {mont}")
    P(f"- **Where it looks:** mass {fmt_cells_mass(d)}. Disc: {fmt_disc(d)}.")
    P(f"- **Detects:** {det}")
    col = np.array(d["w9_centered"])
    fl = (f" Flips {100 * d['decisive_frac']:.0f}% of active policy rows (HIGH {100 * d['decisive_frac_high']:.0f}%, LOW "
          f"{100 * d['decisive_frac_low']:.0f}%); top (without->with): " + ", ".join(f"{k} {v}" for k, v in list(d['decisive_pairs'].items())[:3]) + "."
          ) if "decisive_frac" in d else ""
    P(f"- **Output:** favours {d['fav2'][0]} {d['fav2_val'][0]:+.2f} / {d['fav2'][1]} {d['fav2_val'][1]:+.2f}, disfavours "
      f"{d['dis2'][0]} {d['dis2_val'][0]:+.2f} / {d['dis2'][1]} {d['dis2_val'][1]:+.2f}; typical per active row "
      f"{d['fav2'][0]} {d['typ_contrib_fav2'][0]:+.2f}, {d['fav2'][1]} {d['typ_contrib_fav2'][1]:+.2f}, {d['dis2'][0]} "
      f"{d['typ_contrib_dis2'][0]:+.2f}, {d['dis2'][1]} {d['typ_contrib_dis2'][1]:+.2f}; value shift {d['typ_value_shift']:+.2f}.{fl} "
      f"{outn}")
P("")
P("## Caveats")
P("- Descriptions come from looking at 12 top + 6 weak pictures per unit (newest picture only; the net also sees 3 older "
  "pictures) plus the statistics; Mario's height was judged by eye (no reliable automatic Mario detector in grayscale - "
  "Goombas and bricks share his gray values).")
P("- The 30 baseline games are strongly correlated (same level, same failure points); x bins beyond ~1000 have few rows "
  "(e.g. 1450-1500: 5 rows), so high bin means there are anecdotal.")
P("- 'Flips' is an attribution statistic on recorded rows (Q minus this unit's term), not a prediction of what an edit "
  "would do in play (states would change).")
(HERE / "ATLAS.md").write_text("\n".join(out) + "\n", encoding="utf-8")

# full x-bin table
lines = ["Mean activation per x bin of 50 (all rows of all 30 games); second line per unit = non-loop rows only; n = rows per bin",
         "bin   " + " ".join(f"{b:>5d}" for b in bins[:-1]),
         "n     " + " ".join(f"{v:>5d}" for v in D['data'][str(D['units'][0])]['xbin_n']),
         "n_nl  " + " ".join(f"{v:>5d}" for v in D['data'][str(D['units'][0])]['xbin_n_nonloop'])]
for u in D["units"]:
    d = D["data"][str(u)]
    lines.append(f"{u:<5d} " + " ".join("    -" if v != v else f"{v:5.1f}" for v in d["xbin_mean_all"]))
    lines.append(f"  nl  " + " ".join("    -" if v != v else f"{v:5.1f}" for v in d["xbin_mean_nonloop"]))
(HERE / "xbins_table.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote ATLAS.md and xbins_table.txt")
