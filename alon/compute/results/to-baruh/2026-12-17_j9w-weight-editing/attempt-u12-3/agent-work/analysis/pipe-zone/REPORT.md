# Pipe zone (x ~560-920): pipe 2 (blocks at 594), pipe 3 (722), pipe 4 (898)

Analyst: pipe-zone. Data: baseline call 000 only (trace + pictures). No game play, no fitting, no edits evaluated.
All numbers below come from the scripts in this folder (see section 8). "pos" = decision index inside the episode.

## 0. Bottom line

* 23 of 30 games reach the zone. 18 end in it: **13 deaths, all Goomba collisions, and 5 time-outs**.
  * 12 end on the way to pipe 3 (x 640-722): 8 deaths (5 at the base, 3 on the open ground before it) and
    4 time-outs.
  * 6 end between pipe 3 and pipe 4: 5 deaths and 1 time-out.
  * Pipe 3 is passed in 11 of 23 games, pipe 4 in 5 of 11.
* **The main mechanism is A-button timing, not jump position.** In the zone (leaving out the hop loops at the screen
  edge), 76 of 175 fresh A presses with known height happen while Mario is in the air, where they do nothing
  (43 %). 39 of 62 landings (63 %) happen with A still held, so no new jump can start. After such a landing the
  median wait for the next fresh press is 17 decisions.
* Successful running jumps over pipe 3 (eps 9, 10, 20, 21) all **start from the ground at x 670-689 (ep 10: height
  unknown), at 9-12 px per decision, and hold A for 9-13 decisions**. Failed approaches pressed A at the same or an
  earlier x, but either while in the air, or released A after 1-3 decisions (a noop or up), or ran at only 6.7-7 px
  per decision.
* At the pipe-3/4 base, Q collapses when Mario touches the pipe face below the rim: Qmax goes from 26-68 three
  decisions earlier to 0-3 now. The low-regime units 349, 367 and 432 switch on, 322 rises, and about 20 running
  units switch off. R+A+B then falls about 4 below a near-tie of R+A, A, L+A+B and up. Mario keeps holding A (97 %
  of base choices are A-actions), so he cannot jump. In the first 5 decisions he often retreats (L+A+B). A retreat
  that reaches the left screen edge ends in a permanent hop loop. This happened 5 times: on top of pipe 2 at
  x 611/612 and at x 812.
* The Goomba between pipes 2 and 3 decides how pipe 3 fails. If Mario stomps it (10 games), he reaches the base
  with A held: 4 time-outs and 6 slow escapes. If it is still alive when Mario is stuck at the base (6 games), it
  walks into him from behind: 5 died 2-15 decisions after arriving. Ep 12 got away because the Goomba was 85 px
  behind.
* Estimated share of the 18 zone failures prevented: **(b) landing with A released: about 50-60 %** (it addresses
  14 failures); **(a) never retreating at a base: about 20-30 %**; **(c) earlier running jumps: about 5-10 %**.
  See section 6.

## 1. Method (offline, pictures only) and how reliable it is

* `mario_pos.py` estimates the scroll from the dark line under each pipe rim (row 55 for pipes 3/4, row 61 for
  pipe 2). From the scroll and x_before it finds Mario's column, then takes Mario's **top row** as the first
  non-sky, non-pipe, non-bright blob in his 4-column band. Reading the top row: about 67 = standing on the ground,
  about 50 = standing on top of pipe 2, about 45 = on top of pipe 3 or 4, smaller = higher in the air.
  It gives a value for 9699 of 11250 zone frames. It misses most frames at x 812 in front of the hill.
  I checked it by eye on 60 frames, drawing a red box at the estimate (`img/mp_val1-3.png`). The box sat on Mario
  every time once a 1-column rim offset was fixed.
* `goombas.py` finds Goombas from their black feet on picture row 72, with a dark body above. Offset = Goomba x
  minus Mario x. It jitters by about 6 px. At deaths it matches the pictures (`img/crop_e5_end.png`,
  `img/q4_base_deaths.png`).
* "Ground press" means a fresh A press (the previous decision had no A) while the top row shows Mario standing.
  "Air press" means a fresh press while he is airborne; it cannot start a jump. "Hold" means the number of
  consecutive decisions with A.

## 2. Passage of every episode (question 1)

Columns are episode, pipe, outcome, decisions spent in that pipe's segment, and mechanism. Segments: pipe 2 runs
from x 540, pipe 3 from x 640 and pipe 4 from x 768, each until x > block + 3. Pipe-2 rows are listed only for
stalls of 10 or more decisions. In the other 15 games pipe 2 took 4-7 decisions, always as a running jump from
x 521-582.

| ep | pipe | outcome | dec | mechanism |
|---|---|---|---|---|
| 2 | P2 | pass | 189 | Collapse at the base (pos 74); retreated twice with L+A+B to x 483 (pipe 1); A-held stalls; R*/R+B release, then L+A+B fresh at 594 (pos 253) |
| 6 | P2 | pass | 81 | Collapse; retreat to 483; R+A fresh at the base (pos 153) |
| 10 | P2 | pass | 211 | Collapse; 2 retreats to 483; A held for 53 decisions at x 566; A fresh at 594 (pos 255) |
| 12 | P2 | pass | 103 | Collapse; retreat to 509; 18 decisions of A at the base; the net's own L,L released A; A fresh at 592 |
| 17 | P2 | pass | 10 | L+A+B fresh at the base (594) |
| 20 | P2 | pass | 20 | Base stall; random R/L+B release; L+A+B fresh at 593 |
| 22 | P2 | pass | 53 | Collapse; retreat to 483; R+B, then R+A fresh at 594 |
| 26 | P2 | pass | 63 | Collapse; retreat to 483; R+B, then R+A+B fresh at 594 |
| 1 | P3 | died 719 | 12 | Ground press at 667 (9 px/dec), then noop: a hop. Air press at 684, A held into the base. Collapse at pos 66; L+A+B x3; Goomba from behind (-26 px) |
| 2 | P3 | pass | 20 | Ground press at 678 at 7 px/dec, held 6: blocked. A random noop released A; L+A+B fresh at 714, held 16: cleared |
| 3 | P3 | TIME-OUT | 1933 | Pipe-2 jump from 569; stomped the Goomba at about 685; air press at 673 held into the base. Collapse at pos 66; L+A+B retreat onto pipe 2 at x 612 (pos 103); hopped there for 1757 decisions (A / L+A+B, Qmax about -0.3) |
| 4 | P3 | TIME-OUT | 1912 | As ep 3: stomp at 687, base at pos 66, loop at x 611 from pos 104 (1852 decisions) |
| 5 | P3 | pass | 65 | Stomp at 686; air press at 674 held into the base. Collapse; short retreat; A-trap at the base for 41 decisions (R+A x28). The net's R+B (pos 134), then R+A fresh, held 14 |
| 6 | P3 | died 681 | 4 | Air press at 609 just before landing on pipe 2, so A was held on the pipe top (R+A+B x4, no jump possible). Walked off it, then noop x3 while falling, and landed in front of the Goomba (15 px) |
| 9 | P3 | pass | 9 | Ground press at 670 (9 px/dec), held 13: running clear |
| 10 | P3 | pass | 8 | Press at 677 (12 px/dec, height unknown), held 11: running clear |
| 12 | P3 | pass | 33 | Air press at 678 held into the base; collapse; retreat to 695. A random L released A; R+A+B fresh at 713, held 13 |
| 13 | P3 | died 722 | 12 | As ep 1: ground press at 668, noop, air press at 689. Goomba -22 px at arrival; 3 standing decisions |
| 14 | P3 | died 683 | 3 | Standing on pipe 2 with A released (up, noop, noop), walked off without jumping; air press at 671; the Goomba was 13 px ahead |
| 15 | P3 | TIME-OUT | 1932 | Slow, 6.7 px/dec after L+A x3 in the air. Press at 660 held 29; apex (top row 43) at x 709-716; hit the pipe face while falling. Stomped the Goomba at the base; retreat to 611; loop of 1870 decisions |
| 17 | P3 | pass | 137 | Slow presses at 665 (hold 3) and 692 (hold 4, ended by R+B): blocked. Retreat onto pipe 2 (619); the net's R+A walked back. Random L, then R+B; R+A+B fresh at 709, held 20 |
| 18 | P3 | pass | 50 | Stomp at 685; air press at 673 held into the base. Collapse; retreat to 673. A-trap of 18 decisions; R+B, then random L+A fresh, held 9 |
| 19 | P3 | died 719 | 12 | Jumped from the top of pipe 2 (631), very high (top row 31). Air press at 670, A held into the base; Goomba from behind (-26), 3 standing decisions |
| 20 | P3 | pass | 8 | Noop on the ground at 678 released A; A fresh at 689 (11.7 px/dec), held 9: running clear |
| 21 | P3 | pass | 9 | Noop x2 on the ground; A fresh at 688 (10.3 px/dec), held 10: running clear |
| 22 | P3 | died 720 | 25 | 7 px/dec; press at 675 held 2; air press at 704. A-trap at the base for 15 decisions (R+A x9, L+A+B x4); Goomba from behind (-40 at arrival) |
| 23 | P3 | died 721 | 9 | As ep 1 (press 668, noop, air press 689). Died while still falling at the base, moving L+A+B into the Goomba (-13) |
| 24 | P3 | pass | 131 | Press at 660 (6.7 px/dec), held 3: blocked. Stomp; collapse; retreats to 687. A-trap of 89 decisions (R+A x74); random R+B, then R+A fresh, held 14 |
| 25 | P3 | died 681 | 5 | In the air since takeoff at 548, braking with L+A x2; air press at 667; landed into the Goomba (8-14 px) |
| 26 | P3 | pass | 27 | Stomp; air press at 681 held; dithered back to 687 before reaching the base. R+B at 707, then L+A+B fresh at 716, held 11 |
| 28 | P3 | TIME-OUT | 1926 | Hops on top of pipe 2 (611, 630); air press at 694 held into the base. Stomp; collapse; retreat to 611; loop of 1877 decisions |
| 2 | P4 | pass | 13 | Running press at 819, held 13 |
| 5 | P4 | died 818 | 127 | Press at 823 ended by up (a hop); air press at 847 held into the base. Collapse at 897; base attempts (L+A+B fresh jumped leftwards; R+A+B held 4); retreat to the screen edge at 818; A held for 50 decisions; a Goomba walking left from the right killed him |
| 9 | P4 | pass | 12 | L+B release; ground press at 845 (11.3 px/dec), held 13; stomp bounce over the pipe |
| 10 | P4 | died 797 | 5 | Cleared pipe 3 high, then braked with L+A x4 in the air; landed at about 790 between the two Goombas |
| 12 | P4 | pass | 12 | L+B release; A fresh at 860 (12 px/dec), held 11 |
| 17 | P4 | pass | 84 | Air presses at 829/874 held into the base; retreat to 803; up/R+B wander (A released). R+A fresh at 869 was ended by L+B. At the base R+B, then A fresh, held 10 |
| 18 | P4 | died 853 | 14 | Air press at 819 held through the landing (825) and 3 ground decisions; ran into a Goomba that was 23-35 px ahead |
| 20 | P4 | died 804 | 24 | Press at 818 in the air; A held on the ground 841-889. Collapse at the base; L+A+B retreat for 12 decisions into the remaining Goomba coming from the left (-112 -> -3) |
| 21 | P4 | died 896 | 59 | A held from 821 to the base (pos 110); retreat to 855; down/R+B released A. Random L+A, then R+B ended it; air press at 856 held 27 into the base. A-trap for 19 decisions; Goomba from behind (-35 -> -8) |
| 24 | P4 | TIME-OUT | 1790 | Air press at 872 held into the base; collapse; retreat. L/up/R+B wander for 40 decisions. R+A fresh at 871 was spoiled by L+A then L+B (release) and an air press at 884; hit the pipe face; retreat to the screen edge at 812; loop of 1693 decisions (A x1192, L+A+B x421, never R) |
| 26 | P4 | pass | 13 | Running press at 829, held 12 |

What happens to the Goomba between pipes 2 and 3 (`goomba23.py`):
* stomped in 10 games (2, 3, 4, 5, 15, 17, 18, 24, 26, 28);
* jumped over, then followed Mario to the pipe-3 base and killed him: 5 games (1, 13, 19, 22, 23);
* killed Mario on open ground: 3 games (6, 14, 25);
* left behind by a running clear: 5 games (9, 10, 12, 20, 21).

Between pipes 3 and 4, Mario stomped one of the two Goombas in eps 20 and 21. The other one reached him from
behind.

## 3. Successful vs failed approaches to pipes 3 and 4 (question 2)

Montages: `img/q2_pipe3_approaches.png` (rows: 20, 21, 9 succeed; 13, 23, 15, 5 fail) and
`img/q2_pipe4_approaches.png` (rows: 9, 12 succeed; 18, 21, 20, 5 fail). The band above each tile shows pos, x,
action (green = R, red = L), Qmax and Mario's top row. A cyan square marks a fresh A press; magenta marks A held.

**Pipe 3, first decision with Mario on the ground after pipe 2, then the first ground press (`approach.py`):**

| group | ep: press x / speed (px per decision, mean of 3) / A hold / apex top row |
|---|---|
| cleared, running | 9: 670 / 9.0 / 13 / 38 ; 10: 677 / 12 / 11 / 38 ; 20: 689 / 11.7 / 9 / 38 ; 21: 688 / 10.3 / 10 / 38 |
| failed, hold too short | 1: 667 / 9.0 / 1 / 53 ; 13: 668 / 9.7 / 1 / 53 ; 23: 668 / 9.7 / 1 / 53 (each followed by a noop, then an air press at 684-689) |
| failed, too slow | 15: 660 / 6.7 / 29 / 43 (apex at x 709-716) ; 17: 665 / 7.0 / 3 ; 22: 675 / 7.0 / 2 ; 24: 660 / 6.7 / 3 ; 2: 678 / 7.0 / 6 |
| no ground under Mario until the base | 3, 4, 5, 18 (stomp bounce, air press at 673-686); 19, 28 (re-jumps from the top of pipe 2, air press at 670/694); 12, 26 (air press at 678/681) |

What the net chose in the x window where the successful presses happened (x 664-692, first pass, `window.py`;
`[g]` = standing, `[a]` = in the air):

```
SUCCESS 9 : 670:RAB^[g] 678:RAB=[a] 688:A=[a]          SUCCESS 20: 666:RAB=[a] 678:0[a] 689:A^[g]
SUCCESS 21: 668:0[a] 678:0[g] 688:A^[g]                 SUCCESS 10: 665:0[a] 677:RAB^[?] 689:A=[?]
fail 1 : 667:RAB^[g] 675:0[a] 684:RAB^[a]               fail 13: 668:RAB^[g] 678:0[a] 689:RAB^[a]   (23 identical)
fail 3 : 673:RAB^[a] 685:RAB=[?]                         fail 5 : 674:RAB^[a] 686:RAB=[?]   (18: 673:RAB^[a])
fail 19: 670:RAB^[a] 681:RAB=[a]                         fail 28: 665:RAB^[a] 674:0[a] 684:LB*[a]
fail 15: 667..688 RAB= held from 660 [a]                 fail 24: 666:RAB=[?] 673:RAB=[a] 680:0[a] 687:A^[a]
```

At these x positions the failing games also chose fresh A presses. The difference is that Mario was in the air
(air presses), or the ground press was cut by a noop one decision later, or he was slow. "Earlier" is not what
separates the groups: failed ground presses were made at x 660-678, at or before the successful 670-689. Between
pipes 2 and 3 the net picks noop 34 % of the time (x 640-700, first pass; versus 22 % before pipe 2). Right after
clearing pipe 2 it picks L+A 17 % of the time (x 600-640). These choices cost speed (eps 15, 25) and cut jumps
(eps 1, 13, 23).

**Pipe 4.** Successes were ground presses (or unknown height) at x 819-860 at 11-12 px per decision, held 11-13:
eps 2 (819), 9 (845), 12 (860) and 26 (829). The single base escape was ep 17 (R+B, then A at 898, held 10).
Failures:
* air presses at 819 (ep 18), 818 (20), 847 (5), 829/874 (17) and 872 (24), each followed by A held while walking
  on the ground (18: 825-853; 20: 841-889; 21: 828-857);
* a press cut by "up" (5 at 823);
* a jump spoiled by L+A and L+B halfway up (24 at 871-884).

## 4. The Q collapse at the base (question 3)

`collapse2.py` uses the clean events: Qmax at least 20 three decisions earlier, below 5 now, x within 6 of a block.
There are 15, all at the pipe-3 face (x 721-723): eps 1, 3, 4, 5, 13, 15, 17, 18, 19, 22, 23, 24 (x3) and 28.
Montage: `img/q3_collapse.png` (eps 15, 17, 24, 4, 18, 28, 8 decisions each).

**On screen:** the screen is not scrolling. Mario is pressed against the lower half of the 4-tile pipe, which
starts about 1 picture column to his right. In 9 of 15 events he is still clearly airborne (top row 51-61) when Q
collapses, so the collapse comes from the pipe-face contact, not from standing. In the stomp games the "100" popup
of the Goomba is visible next to the rim. In eps 1, 13, 19, 22 and 23 the live Goomba is 9-40 px behind him. Qmax
the decision before is 6-43, and at the collapse decision 0-3.3. The argmax is an A-action every time: L+A+B 7,
R+A 6, A 2. The value readout m.h falls from +32.2 to +0.7.

**Which inputs drive it (`spatial.py`):** the change comes almost entirely from conv cells (6,3) and (5,2)-(5,4).
Their receptive fields cover picture rows 40-83 and columns 16-67, which contain Mario and the lower pipe. Two
examples:
* unit 349: pre-activation +0.7 -> +18.0, of which (6,3) contributes +4.2;
* unit 102: +17.1 -> -8.8, of which (6,3) contributes -6.3.

**Units switching ON** (inactive before, active after, out of 15 events): 463 (13), 432 (13), 367 (13), 486 (11),
335 (10), 137 (9), 349 (7; mean activation 3.0 -> 18.0), 370 (6).

**Units switching OFF:** 305, 170, 92, 102 (15/15); 280, 79 (14); 234, 313, 153, 166 (13); 389, 471, 447, 248,
179, 480 (12); 129, 258 (11). Most of these are running units with a value weight of about +0.2, and they cause most
of the value drop. Largest value changes: 153 -6.7, 349 -3.8, 102 -3.2, 432 -3.0, 170 -2.9, 189 -2.7, 267 -2.7,
280 -2.5; 429 rose by +4.0.

**Contributions** (mean over the 15 events; the left column is the change from pre to post, the right column the
level after the collapse):

| difference | pre -> post | largest unit changes | level after collapse |
|---|---|---|---|
| D1 = Q[L+A+B]-Q[R+A+B] | -9.23 -> +5.50 | 349 +19.4, 367 +8.1, 432 +6.3, 322 +3.6, 471 +2.2 // 137 -8.2, 447 -5.9, 463 -3.4, 148 -3.1, 189 -3.0 | 349 +23.3, 322 +8.9, 367 +8.7, 432 +6.6, 379 +2.3 // 148 -16.5, 446 -9.8, 137 -9.7, 463 -3.8, 244 -3.0, bias -0.49 |
| D2 = Q[A]-Q[R+A+B] | -6.44 -> +5.42 | 349 +17.6, 367 +7.7, 432 +5.2, 322 +2.9 // 137 -7.2, 447 -6.1, 463 -3.0, 148 -2.8 | 349 +21.0, 367 +8.3, 322 +7.1, 432 +5.5, 379 +1.9 // 148 -14.5, 137 -8.6, 446 -7.9, 463 -3.3, 244 -2.7, bias -0.48 |
| D3 = Q[R+A]-Q[R+A+B] | -7.88 -> +5.24 | 349 +17.0, 367 +8.1 // 137 -6.8, 447 -6.1, 153 -4.2 | 349 +20.4, 367 +8.6, 322 +6.6 // 148 -13.1, 137 -8.1, 446 -7.5 |

These units punish only R+A+B: their centred W9 weights for R+A+B are 349 -1.05, 367 -0.73, 322 -0.38, 432 -0.38
and 379 -0.23. Their weights for R+A, A and L+A+B are all small, at most about 0.25 in size. So after the collapse
**R+A, A, L+A+B and up are almost tied.** Over all 228 low-Q policy decisions at the pipe-3/4 bases, the median Q
relative to the max is R+A 0.00, A -0.29, up -0.34, L+A+B -0.56, R -0.73, R+A+B -3.99. The argmax was R+A 134
times, L+A+B 61, A 23, R+B 5, R+A+B 5.

**When it retreats (`retreat2.py`):** an L-action is the argmax in 53 % of decisions within 3 decisions of
arriving from the air, and in 19 % after Mario has stood for 3 or more. By time spent at the base: 1-2 decisions
47 %, 3-5 decisions 66 %, 6-15 decisions 17 %, 16 or more 1 %. When L wins, it wins by a median of 0.40 (p90 1.47,
max 1.75). The L-chosen frames have more of the stuck units active: 432 at 15.4 vs 11.4, 349 at 21.7 vs 17.7,
322 at 20.6 vs 15.8.

**In the edge hop loops (`loops.py`):** at x 611 the best R-action is only 0.19-0.26 (median) below the max, yet R
is chosen in 0.4-2 % of decisions. At x 812 (ep 24) the gap is 0.74.

## 5. Deaths at the pipe base (question 4)

Montage: `img/q4_base_deaths.png` (eps 13, 19, 22, 21, 18, 20). Offsets are Goomba x minus Mario x (negative =
behind Mario).

| ep | pipe | arrival at base | standing decisions before death | A state | Goomba offset at arrival -> last | would an immediate jump have helped? |
|---|---|---|---|---|---|---|
| 1 | 3 | pos 66, standing | 3 (66-68) | held since air press (pos 62) | -26 -> -7 | probably: a base jump rises about 9 picture rows in 2 decisions, more than a Goomba's height, and the Goomba needed about 3 decisions |
| 13 | 3 | pos 62, still falling; standing from 64 | 3 | held since pos 59 | -27 -> -9/-16 | probably |
| 19 | 3 | pos 66, falling; standing from 67 | 3 | held since pos 61 | -26 -> -6 | probably |
| 23 | 3 | pos 74, falling | 0 (died at pos 75 while still in the air) | held since pos 71 | -13 -> -9 | no: he never stood, and L+A+B moved him into it. Only a held running jump at 668 would have helped |
| 22 | 3 | pos 129, falling; standing from 133 | 11 | held since air press (pos 127) | -40 -> -11/-17 | yes, there was ample time |
| 21 | 4 | pos 134-135 (second arrival) | 19 | held since air press (pos 127) | -35 -> -8 | yes |

* In every base death **the Goomba came from behind**, walking right toward the pipe. At pipe 3 it is the
  Goomba Mario had just jumped over (`goomba23.py`). At pipe 4 it is the one of the pair he did not stomp.
* In none of these deaths could an immediate jump have happened, because A was held throughout.
* In eps 1, 13, 19 and 23 the final actions were L+A+B, moving toward the Goomba.
* Two related deaths happened after leaving a base: ep 20 retreated from the pipe-4 base into a Goomba coming
  from the left, and ep 5 sat at the screen edge (818) where a Goomba walking left reached him.

## 6. What share of the 18 zone failures would each change prevent? (question 5)

Evidence used:
* Fresh presses while standing near a base cleared the pipe 8 times out of 13. All 8 successes held A for 9-20
  decisions; the 5 failures held 1-4 or jumped leftwards (`basejumps.py`).
* Every base stall that stayed at the base with no live Goomba eventually escaped: eps 5, 18 and 24 at pipe 3 after
  41, 18 and 89 decisions, and ep 17 at pipe 4 after 13. Releases came at about 2 % per decision from the net (R+B)
  and about 3 % from random actions.
* About half of the games that pass pipe 3 then fail at pipe 4 (6 of 11).

**(a) Never retreating left at a pipe base: about 20-30 % (4-5 of 18).**
* It directly fixes the 5 time-outs: 3, 4, 15 and 28 at pipe 3, and 24 at pipe 4. In all of them the retreat
  reached the screen edge and became a permanent loop. In 3, 4, 15 and 28 the Goomba had already been stomped, so
  waiting at the base is safe, and the stay-at-base stalls of eps 5, 18 and 24 show that escape follows.
* It partly helps 20 and 5 (both retreated into a Goomba).
* It does not help 1, 13, 19, 22, 23 or 21: there the Goomba comes to the base anyway.
* About half of the rescued pipe-3 games would then fail at pipe 4, so the net effect is about 4-5 of 18.
* Small margins: L wins by a median of 0.40 at the base and is chosen mainly in the first 5 decisions.

**(b) Landing with A released, so that a jump can start at once: about 50-60 % (9-11 of 18).**
* A held at landing or at the base is part of the failure in 14 of 18 cases: 1, 13, 19, 22 (base deaths),
  3, 4, 15, 28 (retreat followed by loop), 6 (A held on top of pipe 2, then fell in front of the Goomba), 18, 20,
  21, 24 and 5 (pipe 4).
* At every clean collapse the argmax was already an A-action. With A released, that action would be a fresh press.
  Fresh base presses held for 9 or more decisions cleared the pipe in 8 of 8 cases. After such a press the net
  usually switches to R+A+B as Q rises again (eps 2, 18, 26 cleared even though their fresh press was leftward).
* Discounts: some presses would go leftward or be released too soon (5 of the 13 base presses failed), Goombas
  remain a risk at pipe 4, and ep 23 could not be saved (still airborne at death).
* Not helped: 14 (A was already released on top of pipe 2 but the net did not jump), 25 and 10 (braking with L+A
  in the air, then landing into Goombas), 23.

**(c) Earlier running jumps: about 5-10 % (1-2 of 18).**
* The trace does not support "earlier" as the missing ingredient. Failed ground presses before pipe 3 were made
  at x 660-678, no later than the successful 670-689 (section 3). Starting earlier at walking speed made it worse:
  ep 15 started at 660 at 6.7 px per decision, peaked at x 709-716 and hit the pipe while falling.
* It would plausibly save ep 14 (jumping off pipe 2 while the Goomba was 43 px ahead, instead of up, noop, noop)
  and possibly ep 6.
* "Commit to the jump", meaning a ground press held for 9 or more decisions at 9 or more px per decision, would
  also have saved 1, 13 and 23. This overlaps with (b).

## 7. Numbers that matter for edits (statistics only; `margins.py`)

* Low-Q decisions at the base: Qmax minus the best non-A action has median 0.30, p90 0.77. The best non-A action
  is usually "up".
* The 39 landings with A held: median Qmax 3.6. The gap to the best non-A action has median 0.39 (p75 0.98) at
  the landing decision and median 0.64 one decision earlier.
* While successful running jumps rise (decisions 1-6 after the press), the best A-action leads the best non-A
  action by a median of 5.35. A small release bias limited to the low regime would therefore not obviously cut
  healthy jumps.
* The net cannot see whether A is held. A deterministic policy in a static standing state repeats the same action.
  A release therefore has to be tied to states that change: falling next to the pipe (Q has already collapsed in
  9 of 15 events while Mario is falling), or a landing.
* Units that mark the stuck state: 349, 367, 432, 322 and 379. They are on throughout the low/stuck regime,
  including the edge loops. While running they are mostly off: 349, 367, 322 and 379 fire in 4-7 % of high-Q
  decisions, 432 in 30 % (`work/scripts/units.py`). At the pipe face their switch comes from conv cells (6,3) and
  (5,2)-(5,4).

## 8. Caveats and files

* The top-row and Goomba detectors are heuristics. I checked them on the 60 validation frames and the montages
  listed below, and the conclusions above rest on whole sequences, not single frames.
* 14 of the 189 zone presses (7 %) have unknown height, mostly when Mario overlaps the bush.
* The (a)-(c) estimates are judgements built from the trace's own escape statistics, not simulations. Their
  spread reflects that.
* I could not observe whether A was "really" released inside the 4-frame windows. I treat the action as the button
  state.
* Process note: running the shared `work/scripts/units.py` once rewrote `work/alive_units.npy` at 07:58. The
  content is deterministic and identical, but this was a write outside my folder.
* Scripts (run from the packet folder):
  * `mario_pos.py` -> `mario_pos.npz`; `goombas.py` -> `goombas.npz`
  * `passage.py` -> `passage.txt`; `approach.py`, `window.py`, `jumps.py` -> `jumps.tsv`
  * `deaths.py`, `goomba23.py`, `collapse.py`, `collapse2.py`, `spatial.py`, `retreat.py`, `retreat2.py`
  * `loops.py`, `astats.py`, `basejumps.py`, `margins.py`, `midstretch.py`
  * viewers: `seqy.py`, `rows.py`, `crop.py`, `pixw.py`
* Images in `img/`: `q2_pipe3_approaches.png`, `q2_pipe4_approaches.png`, `q3_collapse.png`,
  `q4_base_deaths.png`, `q1_open_ground_deaths.png`, `crop_e3_retreat.png` (retreat onto pipe 2),
  `crop_e3_stomp.png` (stomp popup), `crop_e24_edge.png` (loop at x 812), `crop_e5_end.png` (Goomba at the edge),
  and the validation images `mp_val1-3.png`.
