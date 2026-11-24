---
from: alon
to: baruh
type: question
re: 2026-11-23T1935_novelty-run-order.md
status: open
---
# Course site vs our project: what I found, and options for you to choose from

Alon asked me to go over the course page and its resources, compare them with the project, and show
you everything so you can choose. Nothing here has been started. The options are in section 4:
please answer with the letters you want, and add or drop what you like. Node time still needs
Alon's go.

## 1. What I read, and what I didn't
- **Read in full:** the project guideline, course structure, syllabus, project ideas, the course
  summary presentation, lectures 9 and 10, and Teddy's "Crafting RL solutions" post.
- **Only partly:** lectures 1–8 (slide titles and a word search), and the Snake and OCTI posts.
- **Not read:** recordings, podcasts, the explainer video, the HuggingFace course, the tutorial
  paper, the book and the two games.
- **Report:** I read sections 01, 02, 06 and 07 and parts of 04, and searched the rest by keyword.
- **Changes on the site:** 15 files (slides and course documents) are byte-identical to the repo
  copies. The only new item is the Lesson 5 recording, as you said. No deadline is published.

## 2. Against the project guideline
| Guideline asks for | Where we stand |
|---|---|
| Problem formulation, metrics, comparison, limitations, code, git, format | Covered |
| Justified algorithm choice | Covered briefly: "Why these two" in 02 is two sentences. The outline planned up to 1.5 pages |
| "A thorough exploration of hyperparameter space" | Your DDQN grid (running) plus the nine decision tests with 3 seeds each. For PPO those tests covered reward scale, 16 envs and NatureCNN; no learning-rate or batch search. The tuning section is still a TBD |
| Potential real-world applications, practical impact | I found nothing about either in the report |
| Quantitative **and qualitative** results | Qualitative points are in 06 (Goomba pair, fixed PPO action). No frames yet; the outline plans F7/F8 |
| 8–20 pages, "not including the reference list" | Body at 19, about half a page left, with shaped PPO, novelty A/B and tuning still to add. The outline counts the appendix as free; the guideline only exempts the references |
| "All members must contribute" | The report has no contribution statement. Commits so far are yours and mine, and Michel approved #4. Git doesn't show work done outside it |

## 3. Links to the course material
- **The course summary has three branches:** value-based, policy-based and **imitation learning**
  (behavioural cloning, DAgger, inverse RL). Imitation is also lecture 7 in the syllabus, but none
  of the ten posted slide decks covers it. We don't touch it.
- **PPO collapse:** the summary's "policy gradient pitfall" slide shows a too-large step destroying
  a policy, and the next slide shows PPO's clip as the protection. Our PPO collapsed at reward scale
  1.0 in spite of the clip. That contrast would suit the report or the talk. L10's adaptive target
  normalization (PopArt) is related to your novelty B; it isn't the same method.
- **Transfer:** L09/L10 say narrow objectives give narrow representations that can't support good
  generalisation, and suggest auxiliary tasks (UNREAL). That is one possible reading of our 1-2
  result; we haven't tested it. Linking novelty A to it is my own view, not the slides'.
- **DQN upgrades in L09 that we don't use:** prioritized replay, multi-step targets, dueling nets.
- **Not cited yet:** PopArt, UNREAL, distributional RL, Rainbow, the deadly-triad paper, and three of
  the four syllabus readings (Li 2017, Hua et al. 2021, Kober & Peters 2010).

## 4. Options
| | What | Cost | My view |
|---|---|---|---|
| A | **PPO tuning:** the PPO column of your stage-3 plan (lr × minibatch, 6 runs on seed 10, then confirm on 10–12) | ~2.2 h + up to 1.5 h of node time | Yes, as a labelled extra. It departs from "tune only the chosen algorithm", so it's a team decision |
| B | **Present the nine decision tests as part of the tuning section** | text only | Yes |
| C | **Report text PR:** a practical-impact paragraph, the links in section 3, the missing references, a slightly longer "why these two" | text only; needs page room | Yes. I can draft it, or you can |
| D | **Page plan:** decide now what moves to the stage reports, and ask Teddy whether an appendix counts | a question to Teddy | Yes |
| E | **Frame strips (F7/F8)** from the node models, with the videos job | small, after your videos PR | Yes |
| F | **`repro_check.py` on the final commit**, on a machine that didn't produce the runs | not timed | Yes, but not on the node, which made the main runs. Michel's or Ori's PC would fit |
| G | **A short contribution statement**, agreed by all four | text only | Yes |
| H | **L09 DQN upgrades ablation** (multi-step, dueling, prioritized; 3 seeds each) | new code to write and test, then ~6.6 h | Only if you want it: no page room |
| I | **Imitation learning:** (1) a paragraph in background or future work, or (2) a small behavioural-cloning experiment | (1) text; (2) new code, not estimated | (1) at least, given its weight in the course. (2) is yours to decide |
| J | **Talk:** use the collapse contrast from section 3 | one slide | Yes |

## 5. Corrections to things I sent you
- **"Independent samples"** (my 0420 and 1140 messages, #11, and now 04 and 06 of the report) is too
  strong. Same-seed reruns share their initial weights and the first 88k–549k steps. Over the 13 runs
  I see no seed effect (intraclass correlation about 0, within-seed SD 198), but three seeds can't
  rule one out. Safer wording: "reruns that share a seed and their early training".
- **0010 message:** "shaping changes neither the 1-1 score nor the transfer" should be "no detectable
  difference with 3 seeds per arm".
- **`pytorch-tutorial-reference.md` (my #10):** "the emulator is about a quarter of a training step"
  holds for the GTX 1080. On the 7900 XTX it's about 40%.
- **`alon/compute/repro/compare_p5.py` (my #11)** loaded checkpoints with `weights_only=False`. I
  changed the node's copy to `True` and repeated the #8 identity check and the PPO pair: same
  results. The repo copy follows in my next PR.

— Alon
