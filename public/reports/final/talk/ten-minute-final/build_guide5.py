"""Team guide for talk v5 (31.12.26): who presents what, what to learn, what to say on every slide, likely questions.
Writes mario-rl-talk-v5-guide.md and .docx (same text)."""
import os, sys
from docx import Document
from docx.shared import Pt
D = os.path.dirname(os.path.abspath(__file__))

PARTS = [
 ("Part 1 · slides 1–3 · the setting and the two algorithms", "one of Alon / Michelle / Ori (you choose)", "about 2.5 min"),
 ("Part 2 · slides 4–5 · tuning DDQN and PPO", "one of Alon / Michelle / Ori", "about 2 min"),
 ("Part 3 · slides 6–7 · our idea 1: the map", "one of Alon / Michelle / Ori", "about 2 min"),
 ("Part 4 · slides 8–11 + Extra · the language model, the summary, extra slides", "Baruh", "about 4 min + extra"),
]

LEARN = {
 1: ["The RL loop: state → action → reward → next state; the agent learns which action brings the most reward over time.",
     "Why the state is 4 frames: one frame shows where Mario is, not how fast or in which direction he moves.",
     "The input-size formula: 4 × 84 × 84 = 28,224 pixels, each one of 256 gray levels = 8 bits. Two different numbers, do not mix them: the SIZE of one input = 28,224 pixels × 8 bits = 225,792 bits ≈ 2^18; the NUMBER of different inputs = 256^28,224 = (2^8)^28,224 = 2^(8 × 28,224) = 2^225,792, because every pixel can take any of its 256 values independently, so the counts multiply. "
     "Rule used: a power of a power multiplies the exponents, (a^m)^n = a^(m·n). (Multiplying two powers of the same base adds the exponents, a^m · a^n = a^(m+n); that is a different rule.) "
     "225,792 is the number of bits; 2^225,792 is the number of different inputs.",
     "Where the pixels come from: the NES draws 256 × 240 pixels from a palette of 64 colours (about 54 distinct); the emulator gives us an RGB image (3 numbers per pixel), "
     "and our preprocessing turns it into ONE gray value per pixel (0–255) and shrinks it to 84 × 84. So the agent sees 1 number per pixel, not 3.",
     "The reward (the game's standard one): + for every step to the right (toward the flag), − for the clock ticking (time used), −15 when Mario dies, at most ±15 per step. "
     "So it pays to go right, fast, and stay alive; there is no bonus just for surviving while standing still.",
     "1M steps = the training budget: every agent gets exactly 1,000,000 decisions of practice (a decision every 4 frames), then it is frozen and tested. It is NOT 'until it wins'.",
     "The action space: 12 button combinations (nothing, right, right+jump, right+run, right+run+jump, jump, left, left+jump, left+run, left+run+jump, down, up).",
     "Classic RL keeps a table Q(s, a) updated by Bellman; with 2^225,792 rows that is impossible, so a CNN approximates the table (deep RL).",
     "Double DQN: value-based; outputs Q for each button and presses the highest; replay memory; a slow target network; ε-greedy exploration (random button with probability ε, 1 → 0.05 over the first 100k steps).",
     "PPO: policy gradient; outputs odds per button and samples; learns only from fresh games (8 at once); clips each update. No ε: sampling explores. At test time everyone gets ε = 0.05."],
 2: ["How a test score is made: the final network plays 30 games of level 1-1 (random start 0–30 steps, ε 0.05, at most 2,000 decisions); the score is how far right Mario got (x), averaged; the flag is at 3,161. Each bar = the mean of 3 networks trained with different seeds.",
     "The three dashed lines: random play 561; the human 1,159 (Michelle, 40 games at the keyboard); the best public researcher 1,742 (vietnh1009's PPO agent on GitHub, the best published Mario agent we found).",
     "DDQN settings: ε schedule, γ (discount: how much future reward counts; 0.9 looks ~10 steps ahead, 0.99 ~100), n-step returns (1-step vs 3-step: how many real rewards go into each target), dueling (the head splits 'how good is the state' from 'how much better is each button').",
     "The tutorial's ε multiplies by 0.99999975 each step: after 1M steps it is still 0.78, so the agent keeps pressing random buttons. 'Fast ε': linear 1 → 0.05 in 100k steps.",
     "PPO settings: γ, reward scale (÷15 fixed vs normalised by a running estimate of its spread), minibatch size.",
     "Under each bar all its settings are listed; the orange one is what differs. Two bars change two things at once (3-step + dueling; γ 0.9 + minibatch 128): say so."],
 3: ["The map: a 13 × 16 grid per frame, 4 kinds per cell (empty, solid, enemy, Mario), 4 frames.",
     "It is NOT a network and nothing is trained: every frame we read the game's own memory (RAM), so the same frame always gives the same map (deterministic).",
     "One cell = one 16 × 16-pixel block of the game (the NES builds levels from 16 × 16 blocks). 13 × 16 = 208 cells per frame; × 4 frames = 832 cells.",
     "Blocks come from the collision table the game itself uses (so clouds and hills, which are only decoration, never appear); enemies from the game's 5 enemy slots; Mario from his position.",
     "Size of one map: 832 cells × 4 kinds = 3,328 ≈ 2^12 numbers. Number of different maps: every cell is any of 4 kinds independently → 4^832 = (2^2)^832 = 2^1,664, instead of 2^225,792 different pictures. Small example: 3 cells × 2 kinds = 6 slots, but 2^3 = 8 different maps.",
     "Same learners and settings, only the state changes: every learner improves; PPO with normalised reward jumps 1,568 → 2,512; DDQN on the map 2,651 (best trained agent).",
     "'PPO, reward normalised' = PPO where the reward is divided by a running estimate of its spread while learning (instead of a fixed ÷15).",
     "The honest catch: it reads memory; a camera could not. That is why the Extra has a pixels-only compression."],
 4: ["Weight-space programming (Takehi, Teoh, Zhang, Khattab, MIT CSAIL, blog post, 2 Nov 2026): a language model reads and edits a network's weights directly, no gradients.",
     "One round: read → edit some weights (and say why) → the edited network plays 30 practice games → if the average went up keep the edit, else undo → next round; up to 10 rounds. Practice games use a different seed; the final score is 30 other games run afterwards by a separate program.",
     "Repair: start from a trained network. From zero: start from all-zero weights; the model writes the same kind of network as our map DDQN (map in → a value per button → press the highest; 1.86M weights).",
     "The reference '3 hand-set rules': a network whose weights were set directly (no training) to: jump next to a wall, next to an enemy, or at the edge of a pit; otherwise run right. It was written in one go by our review agent on 13 Dec, before the first attempt, and never tuned.",
     "Control: random edits of the same size with the same number of tries never passed the same bar.",
     "Limits: the models know Mario from their training; the map reads memory."],
}

SLIDES = [
 (1, "1 · Cover", "20 s", "Mario RL: human versus AI. We taught agents to play Super Mario from the screen with the course algorithms, compared them with a person and with the best published agent, and then let a language model write the network itself.", []),
 (1, "2 · The setting", "1 min",
  "This is the loop. The state is the last 4 frames: one frame shows where Mario is, not how fast he moves. Each frame is 84 by 84 gray pixels, 256 levels each, so 8 bits. The number of possible inputs is 256 to the power 4 × 84 × 84; since 256 is 2 to the 8, that is 2 to the 225,792. No table can hold that. The network outputs one number for each of the 12 button combinations, the action space. The reward: plus for going toward the flag, minus for time, minus 15 for dying. Every agent trains for one million decisions, a fixed budget. The clip: random play, odds 1 in 12 per button: 561 of 3,161.",
  [("Why 4 frames and not 1?", "Speed and direction: from one still frame you cannot tell if Mario is rising or falling, or how fast he runs. 4 is the standard from the Atari DQN paper."),
   ("Is 2^225,792 the number of real screens?", "No, it is how many different inputs are possible; most never appear in the game. The point: no table, the network must generalise."),
   ("Isn't the NES 16-bit / RGB?", "The NES has a 64-colour palette; the emulator gives RGB (3 values per pixel), and we convert to one 8-bit gray value per pixel before the network."),
   ("Is the reward 'time alive'?", "No: progress right, minus time used, minus 15 at death. Surviving while standing still earns nothing; the clock even costs.")]),
 (1, "3 · Classic → deep RL", "1 min",
  "Classic RL from the course keeps a table, Q of state and action, updated by Bellman. Here a table needs one row per possible input, 2 to the 225,792 rows. So a CNN replaces it. Double DQN outputs a value per button, presses the highest, explores epsilon-greedy from 1 down to 0.05, and learns from a replay memory with a slow target network. PPO outputs odds per button and samples, so it explores by itself, and learns from fresh games, 8 at a time.",
  [("Did you use ε-greedy?", "Yes, DDQN trains with ε-greedy (1 → 0.05 in 100k steps) and every agent is tested with ε = 0.05. PPO trains without ε because it samples."),
   ("Why Double?", "The second (target) network scores the action the first one picks; that reduces the overestimation of plain DQN.")]),
 (2, "4 · Tuning Double DQN", "1 min",
  "Under each bar, all four settings; the orange one is what changed. The tutorial's epsilon is still 0.78 after a million steps, so the agent mostly presses random buttons: 391, below random play. The fast ε falls to 0.05 in 100,000 steps: 916. Discount 0.99 instead of 0.9: 976, about the same, the seeds differ by more. Then two changes at once, 3-step returns and dueling: 2,349, above the human and the best public researcher. On the right the agent itself: what it sees, its value per button, the controller. Below, the human with the buttons she pressed.",
  [("Why is the tutorial ε below random?", "It keeps pressing random buttons (ε 0.78) during training, so it rarely sees the later parts of the level and learns little; at test time it plays with ε 0.05 using a weak network, and one seed got stuck repeating one action."),
   ("Is 976 vs 916 a real difference?", "No; the three seeds of each row spread by a few hundred (e.g. 599 to 1,228)."),
   ("Why does the last bar change two things?", "We added 3-step returns and dueling together; we did not test them separately with 12 buttons.")]),
 (2, "5 · Tuning PPO", "1 min",
  "PPO from its original setting: gamma 0.99, reward divided by 15, minibatch 256: 572, about random play. Normalising the reward with a running scale: 1,568. Gamma 0.9 together with minibatch 128: 1,894, above the best public researcher. On the right, PPO's odds per button.",
  [("What does normalising the reward do?", "It divides the reward by a running estimate of its spread, so the value targets keep a steady scale while the agent improves.")]),
 (3, "6 · Our idea 1: the map", "1 min",
  "Our main idea: shrink what the agent looks at. Instead of pixels, a 13 by 16 map of what is where. It is not a network and nothing is trained: every frame we read the game's memory, so the same frame always gives the same map. One cell is one 16 by 16-pixel block. Blocks from the game's collision table, enemies from its 5 enemy slots, Mario from his position. 4 kinds is 2 bits per cell, 832 cells over 4 frames: 2 to the 1,664 possible inputs instead of 2 to the 225,792. The catch: it reads memory, a camera could not.",
  [("Is that cheating?", "It is a different state, not a different game: same reward, buttons and test. We say clearly that it reads memory."),
   ("Why are there no clouds or hills?", "They are decoration; the collision table only has what Mario can stand on or bump into.")]),
 (3, "7 · Map results", "1 min",
  "Same learners, same settings, only the state changes. Left: the human and each learner on the picture and on the map, with scores. Every learner improves with the map; PPO with normalised reward jumps from 1,568 to 2,512. Right: the best, DDQN on the map, 2,651, with the map it sees. The small chart puts them all on one scale up to the flag.",
  [("Does it transfer to new levels?", "Somewhat: on 1-2 the picture DDQN is at random play (319) and the map DDQN reaches 719. The Extra shows 7 new levels.")]),
 (4, "8 · Idea 3: a language model edits the weights", "45 s",
  "Normally millions of games nudge all weights a little. Here Claude reads the weights and the game rules, edits some weights and says why; the edited network plays 30 practice games; if the average went up the edit stays, otherwise it is undone; up to 10 rounds. The final score is 30 other games by a separate program. Repair starts from a trained network; from zero starts from all zeros. The idea is from MIT CSAIL, November 2026.",
  [("Is it Google's?", "No: Takehi, Teoh, Zhang, Khattab, MIT CSAIL, blog post 2 Nov 2026."),
   ("Isn't it random search?", "Random edits of the same size with the same number of tries never passed the bar.")]),
 (4, "9 · Repair", "1 min",
  "The big clip is the best repair: Fable on the map DDQN, 2,126. On the right the starting networks and the other repairs. The chart: the picture DDQN goes from 830 to about 990 with either model; the map DDQN from 1,267 to 2,126, above the best public researcher.", []),
 (4, "10 · From zero", "1 min",
  "An empty network, every weight zero; the model wrote all 1.86 million weights: the map goes in, a value per button comes out, the agent presses the highest. No training, but rounds of write, test, rewrite. The yardstick, fixed before: 3 hand-set rules, 1,807. Fable 2,834, Opus 3,030, and Opus even takes the warp pipe. Opus is two sessions; the third was stopped by the model's safety filter.",
  [("What network did it write?", "The same Q-network shape as our map DDQN (2 conv layers, a 512 layer, 12 outputs). It is used greedily, never trained."),
   ("Could it correct itself?", "Yes, up to 10 rounds of write → test on practice games → rewrite."),
   ("Who wrote the 3 rules?", "Our review agent, in one go on 13 Dec, before the model's work started; the weights are set directly to 3 rules.")]),
 (4, "11 · Everything", "1 min",
  "All on one chart. Tuning took the course algorithms from about the human to above the published agent. Changing the state helped more than changing the algorithm. A language model, with no training, wrote the best network. Limits: 3 runs per row, the map reads memory, the models know Mario.", []),
 (4, "Extra · compression, black sky, new levels, planning", "only if time",
  "Compression: 32 numbers from pixels; next-code compression 1,599, above an encoder-decoder (1,300), below the full picture. Black sky: picture agents break (2,349 → 467), the map agent does not care. New levels: random 285; simple rules transfer best (728). Planning: 5 numbers from memory, count 1M steps, value iteration: 1,365; the picture CNN plus these 5 numbers (J17): 2,439 vs 2,349 for the picture alone, a small gain within the seed spread; the map stays best (2,651).", []),
]

def md():
    out = ["# Mario RL: Human vs AI — team guide (talk v5, 31.12.26)", "",
           "**How to use this:** read the 'Learn first' list of your part until you can explain each point in your own words, then practise the 'Say' text with the slides. "
           "Every number is checked against the records. The deck: talk v5 (web: the shared artifact link; file: mario-rl-talk-v5.pptx).", "",
           "## Who presents what (Baruh's split, 28.12)", "", "| Part | Slides | Who | Time |", "|---|---|---|---|"]
    for p, who, t in PARTS:
        out.append(f"| {p.split(' · ')[0]} | {p.split(' · ', 1)[1]} | {who} | {t} |")
    out += ["", "Alon, Michelle and Ori: choose among yourselves who takes parts 1, 2 and 3 (Michelle already prepares slides 4–5). Main talk ≈ 10 min, then Extra only if there is time.", ""]
    for part in (1, 2, 3, 4):
        out += [f"## {PARTS[part-1][0]}", "", "### Learn first", ""] + [f"- {x}" for x in LEARN[part]] + [""]
        for p, title, t, say, qa in SLIDES:
            if p != part: continue
            out += [f"### Slide {title} ({t})", "", f"**Say:** {say}", ""]
            for q, a in qa: out.append(f"- **Q: {q}** {a}")
            out.append("")
    return "\n".join(out)

text = md()
open(D + "/mario-rl-talk-v5-guide.md", "w", encoding="utf-8").write(text)
doc = Document(); doc.styles["Normal"].font.name = "Arial"; doc.styles["Normal"].font.size = Pt(11)
for line in text.splitlines():
    if line.startswith("# "): doc.add_heading(line[2:], 0)
    elif line.startswith("## "): doc.add_heading(line[3:], 1)
    elif line.startswith("### "): doc.add_heading(line[4:], 2)
    elif line.startswith("|---"): continue
    elif line.startswith("| "): doc.add_paragraph(" · ".join(c.strip() for c in line.strip("|").split("|")))
    elif line.startswith("- "):
        p = doc.add_paragraph(style="List Bullet"); body = line[2:]
        if body.startswith("**Q:"):
            q, a = body[2:].split("**", 1); r = p.add_run(q); r.bold = True; p.add_run(a)
        else: p.add_run(body)
    elif line.startswith("**Say:**"):
        p = doc.add_paragraph(); r = p.add_run("Say: "); r.bold = True; p.add_run(line[9:])
    elif line.strip(): doc.add_paragraph(line.replace("**", ""))
doc.save(D + "/mario-rl-talk-v5-guide.docx"); print("ok")
