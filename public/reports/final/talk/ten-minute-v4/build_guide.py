"""Speaker guide for talk v4: every line on every slide, what it means, and likely questions. -> mario-rl-talk-v4-guide.docx"""
import os, sys
from docx import Document
from docx.shared import Pt, RGBColor
D = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else D + "/mario-rl-talk-v4-guide.docx"

G = []   # (title, time, [(on screen, what it means)], [(question, answer)])

G.append(("1 · Cover: Mario RL: Human vs AI", "20 s", [
 ("Mario RL: Human vs AI", "The question of the talk: who plays Super Mario better, a person, the standard RL algorithms from the course, or networks that a language model wrote."),
 ("Baruh · Michelle · Alon · Ori; Prof. Teddy Lazebnik · 31.12.26", "Team, lecturer, date."),
 ("The background picture", "A real frame of level 1-1 from our runs: Mario jumping over a Goomba."),
], []))

G.append(("2 · The setting: why Mario is hard for RL", "1 min", [
 ("State s: last 4 frames, gray, 84×84", "What the agent receives each step. 4 frames because one still frame cannot show speed or direction. Gray and 84×84 is the standard Atari-DQN preprocessing (smaller input, colour adds little)."),
 ("CNN, 1.69M weights", "The network: 3 convolution layers and one 512-unit layer, 1,690,284 weights in total. Same body for DDQN and PPO."),
 ("Action a: one of 12 button combos", "The network outputs one number per combination: a value (DDQN) or a probability (PPO)."),
 ("Reward r = right − time − dying", "The game's standard reward: + for moving right, − for each clock tick, −15 for dying; clipped to ±15 per step."),
 ("The video on the right (full illustration)", "The same panel as the web artifact. Left: the game. Under it: the controller, lit buttons = pressed. Top right: what the computer sees (the 84×84 gray picture). Bottom right: the 12 choices; for random play every choice has odds 1/12 = 8%, and the highlighted row is the one pressed."),
 ("Random play: 561 · the flag is at 3,161", "561 = how far random play gets on average (in-game x position, 30 games). 3,161 = the x position of the flag, the end of the level. All scores in the talk use this x scale."),
 ("2^225,792 possible inputs: 28,224 pixels × 8 bits", "Where it comes from: 4 frames × 84 × 84 = 28,224 pixels; each pixel is 8 bits (256 gray levels); so the input is 8 × 28,224 = 225,792 bits, and there are 2^225,792 different possible inputs. Most never occur, but it shows why a table of states is impossible."),
 ("12: the action space (12 button combinations in total)", "The action space = all the moves the agent may choose from. The game's full 'complex' set has 12 combinations (nothing, right, right+jump, right+run, right+run+jump, jump, left, left+jump, left+run, left+run+jump, down, up). All results in the talk use all 12."),
 ("1M: steps of practice per agent", "Every agent trains for 1 million decisions (one decision every 4 frames)."),
], [
 ("Why not color?", "It triples the input and the standard DQN/PPO setup is gray; colour matters later (black sky)."),
 ("Is 2^225,792 the number of real game screens?", "No: it is the size of the input space. The real game has far fewer screens, but the network can't know which ones, so it must generalise."),
]))

G.append(("3 · From classic RL to deep RL", "1 min", [
 ("Classic RL: a table Q(s, a), Bellman update", "From the course: one row per state, one column per action, updated by Q(s,a) ← r + γ max Q(s',a')."),
 ("2^225,792 rows? · 28,224 pixels × 8 bits", "The table would need one row per possible input, i.e. 2^225,792 rows (explained on slide 2). Impossible, so:"),
 ("Deep RL: a CNN approximates it", "The network takes the state and outputs the whole row at once. Same network body for both algorithms."),
 ("Double DQN, value-based", "Outputs Q(s,a) for the 12 buttons and presses the highest. Learns from a replay memory of old moves; a second, slower target network scores the next state, which reduces over-estimation ('double')."),
 ("γ 0.9 · lr 2.5e-4 · batch 32 · replay 100k · target sync 10k", "Discount, learning rate, minibatch size, memory size, how often the target network is copied."),
 ("ε-greedy exploration: ε 1 → 0.05 in 100k steps", "YES, we use ε-greedy. With probability ε it presses a random button, otherwise the best one. ε starts at 1 (all random) and falls linearly to 0.05 over the first 100,000 steps, then stays at 0.05."),
 ("PPO, policy gradient", "Outputs a probability π(a|s) for each button and samples one. Learns only from fresh games (8 in parallel), and clips each update so the policy moves a little at a time."),
 ("γ 0.99 · GAE λ 0.95 · lr 2.5e-4 · rollout 8×128 · minibatch 256 / 4 epochs", "Discount; how far advantages look ahead; learning rate; 8 games × 128 steps per update; minibatch and passes over the data."),
 ("exploration: samples its odds, no ε", "PPO explores by itself: it samples from its probabilities, so it does not need ε-greedy during training."),
 ("Footer: at test time every agent gets ε = 0.05", "In the final scoring all agents, PPO included, press a random button 5% of the time, plus a random start of 0–30 steps, so no two test games are the same."),
], [
 ("Didn't you use ε-greedy?", "Yes: DDQN trains with ε-greedy (1 → 0.05 in 100k steps), and every agent is tested with ε = 0.05. PPO alone trains without ε because sampling its own odds already explores."),
]))

G.append(("4 · Tuning Double DQN", "1 min", [
 ("Bars", "Each bar = mean score on level 1-1 of 3 independently trained networks (3 seeds), each tested on 30 games. Longer = further right on average."),
 ("Dashed vertical lines", "Reference points on the same scale: random play 561 (gray), the human 1,159 (blue), the best public agent 1,742 (green)."),
 ("Gray dashed boxes: 'result coming: Alon is running it'", "Not a result: runs in progress (J16) on Alon's GPU. They will become bars when he uploads them."),
 ("Tutorial ε: still 0.78 after 1M steps", "The tutorial's ε multiplies by 0.99999975 each step with a floor of 0.1, so after a million steps ε is still about 0.78: the agent mostly presses random buttons and never uses what it learned."),
 ("γ = 0.99: plans ~100 steps ahead", "With γ = 0.99 rewards ~100 steps away still count (1/(1−γ) = 100); with 0.9 about 10 steps. Mario mostly needs the next few jumps."),
 ("Ours: ε → 0.05, γ = 0.9: 916", "Our starting DDQN: linear ε to 0.05 in 100k steps, γ 0.9. Mean 916."),
 ("+ 3-step returns + dueling: 2,349 (the orange bar)", "THE ORANGE (RED) BAR = the change that helped most. 3-step returns: the target uses the next 3 rewards instead of 1, so credit reaches the jump that earned it sooner. Dueling: the network splits 'how good is this state' from 'how much better is each button'. Together 916 → 2,349, above the human and the best public agent."),
 ("Legend: before / the change that helped most", "Light bars = earlier settings; orange = the winning change."),
 ("Full illustration (right)", "The 3-step + dueling DDQN playing. Bottom right: its value for each of the 12 choices; the bars run from its lowest to its highest value; it presses the highest (highlighted row). The controller shows the pressed buttons."),
 ("Human clip", "One of Michelle's 40 games at the keyboard; her mean is the blue line, 1,159."),
], [
 ("What is the red graph?", "The orange bar: the best change on that slide (3-step + dueling). The gray dashed boxes are pending runs, not results."),
 ("Why only 3 seeds?", "Compute: each run is 1M steps. Three seeds per row everywhere; the report shows the spread."),
]))

G.append(("5 · Tuning PPO", "1 min", [
 ("Original: γ 0.99, reward ÷ 15 (pending)", "Our first PPO setting; Alon is re-running it with 12 buttons (J16)."),
 ("Reward normalised: 1,568", "Instead of a fixed ÷15, the reward is divided by a running estimate of its spread while learning, so the value targets stay on a steady scale."),
 ("γ = 0.9, minibatch 128: 1,894 (orange)", "A shorter horizon and smaller minibatches. Above the best public agent. Each bar changes one thing from the original; they are not stacked."),
 ("Full illustration (right)", "PPO's odds for each of the 12 choices, in percent; it samples from them (at test time it presses the most likely)."),
 ("Human clip", "Same as slide 4."),
], []))

G.append(("6 · Our idea 1: a map of objects (how it is built)", "1 min", [
 ("Frame → 13 × 16 map", "We replace the picture with a small map of what is where: empty, solid, enemy, Mario."),
 ("Built from the game's memory · no training", "No network makes the map. We read the emulator's RAM directly."),
 ("Blocks: the collision table the game itself uses", "The game keeps a table of which tiles are solid (memory 0x500–0x69F). Clouds and hills are scenery, not in that table, so they never appear in the map."),
 ("Enemies: the game's 5 enemy slots", "The game tracks up to 5 enemies (type, x, y). We place each in its cell."),
 ("Mario: his position; small 1 cell, big 2", "From Mario's x, y in memory."),
 ("2^225,792 → 2^1,664", "Pixels: 28,224 × 8 bits. Map: 832 cells (13 × 16 × 4 frames), each one of 4 kinds = 2 bits, so 1,664 bits: 2^1,664 possible inputs."),
 ("Same look in every level and colour; it reads memory, a camera could not", "The strength (no colours or scenery) and the honest catch (not from pixels)."),
], [
 ("Is that cheating?", "It is a different state, not a different game: same rewards, same actions, same test. We say clearly it reads memory; slide 14 (Extra) shows a pixels-only alternative."),
]))

G.append(("7 · Map results: every learner gets better", "1 min", [
 ("Six clips (left), each with its mean score", "One median game of each agent (the first run of each row, so no clip was picked for its look). Human 1,159; DDQN picture 2,349; PPO γ 0.9 picture 1,894; PPO normalised picture 1,568; PPO γ 0.9 map 1,936; PPO normalised map 2,512. Gray names = picture, orange = map."),
 ("Full illustration (right): DDQN · map 2,651", "The best map agent. Top right is now the 13 × 16 map it sees (gray solid, orange enemy, blue Mario), not a picture. Values per choice as before. It reaches the flag in about 2 of 3 games."),
], [
 ("Does it transfer?", "Somewhat: on level 1-2, never trained, DDQN picture 319 vs map 719 (random 324). Extra slide 16 has 7 new levels."),
]))

G.append(("8 · Our idea 2: count the game, then solve the table", "1 min", [
 ("1 · Read 5 numbers = one cell", "From memory: Mario's x, y, speed, whether he is in the air, and the nearest enemy. Rounded into boxes, the 5 together are one cell (one row of a table)."),
 ("2 · Count: next cell + reward per button", "Play 1M ordinary steps; for every cell and button count which cell came next and what reward. That table is a model of the game (model-based RL)."),
 ("3 · Solve: value iteration", "The Bellman equation from the lectures, solved exactly on the table: every cell gets its best button. No network."),
 ("Value iteration, cells = map: 667", "Same method but the cell is the whole object map: far too many cells, each seen rarely, so it barely beats random."),
 ("Exact planner, 5 numbers: 1,365 (orange)", "Above the human (1,159), below the best public agent (1,742)."),
 ("Full illustration (right)", "The planner playing. Top right: the 5 numbers it reads instead of pixels. The highlighted row is the table's best button; there are no values to show, only the choice."),
 ("Why lower with 12 buttons", "Each cell has 12 possible moves to count from the same 1M steps (6× more than with 2 buttons), so every count is based on fewer examples."),
 ("Human clip", "The human baseline for comparison."),
], []))

G.append(("9 · Our idea 3: a language model edits the weights", "45 s", [
 ("The network is just numbers", "A network is 1.69M numbers (weights). The squares illustrate a few of them; orange = the ones the model chose to change."),
 ("No gradients, no training", "Normally millions of games nudge all weights a little (gradient descent). Here none of that happens."),
 ("1 · Read: the weights + the game rules", "Claude gets the weights as numbers, the rules of the game and of the scoring."),
 ("2 · Edit: change chosen weights, say why", "It picks specific weights, changes them, and writes its reasoning."),
 ("3 · Test: 30 practice games → a score", "A tool plays 30 games with the edited network and returns the mean score."),
 ("4 · Keep or undo, up to 10 rounds", "If the score got worse it can undo; then it edits again. At most 10 rounds."),
 ("Practice games", "PRACTICE GAMES = games the model may use to check its own edits (a different random seed, 3000). They are NOT the final score. The final score is 30 other games (seed 1000), run afterwards by a separate program the model never sees."),
 ("Repair vs from zero", "Repair starts from a trained network. From zero starts from a network whose weights are all 0, and the model writes every weight."),
 ("Footer: Takehi, Teoh, Zhang, Khattab (MIT CSAIL), 2 Nov 2026", "Checked 27.12: the idea ('Sparks of Weight-Space Programming') is a blog post by four MIT CSAIL researchers, not Google. URL: rikiyat.github.io/blog/weight-space-programming. They tried it on small control and language tasks; we tried it on Mario from pixels and from the map."),
], [
 ("Is it Google's research?", "No. MIT CSAIL (Takehi, Teoh, Zhang, Khattab), a blog post of 2 Nov 2026, with many follow-up preprints since."),
 ("Isn't this just random search?", "We ran random edits of the same size with the same number of tries; none passed the same bar."),
]))

G.append(("10 · Repair: fixing a trained network", "1 min", [
 ("Picture DDQN · unedited: 830", "The basic picture DDQN we handed to the model."),
 ("Picture DDQN · Opus repair: 990 / Fable repair: 991", "After the model's edits. Both add about 160."),
 ("Map DDQN · unedited: 1,267", "A weaker map DDQN used as the starting point."),
 ("Map DDQN · Fable repair: 2,126", "+860, above the best public agent."),
 ("Footer: mean of the best 2 of 3 attempts", "Each model had 3 independent sessions; each bar is the mean of its best 2 (your choice: drop the worst session). All 3: Opus picture 982 / 836 / 999; Fable picture 904 / 968 / 1,013; Fable map 1,595 / 2,026 / 2,227."),
 ("Clip: map DDQN after Fable's repair, attempt 1: 1,595", "The first session's network (the weakest of the three, not hand-picked)."),
], []))

G.append(("11 · From zero: it writes the whole network", "1 min", [
 ("We gave it an empty network, every weight 0", "The model wrote every weight itself, as readable rules (e.g. 'pit edge ahead: jump'), again in rounds of write → practice games → write."),
 ("Our 3 rules, written by hand: 1,807", "Our own baseline, fixed before the experiment: a network we wrote by hand with three rules."),
 ("Fable 5.2, from zero: 2,834", "Mean of the best 2 of 3 sessions (2,616 and 3,051; the third 2,609)."),
 ("Opus 5.5, from zero: 3,030", "Two sessions, 3,066 and 2,994; the third was stopped by the model's safety filter, so Opus has 2."),
 ("Three clips", "Our rules, Fable's network, Opus's network (Opus even takes the warp pipe)."),
 ("Footer: the models may know Mario from their own training", "Honest limit."),
], []))

G.append(("12 · Everything on one chart", "1 min", [
 ("Light bars: course RL, tuned", "DDQN first settings 916; PPO γ 0.9 1,894; DDQN 3-step + dueling 2,349."),
 ("Orange: our state", "Exact planner 1,365; PPO normalised map 2,512; DDQN map 2,651."),
 ("Peach: written by a language model", "AI repairs the map DDQN 2,126; from zero Fable 2,834, Opus 3,030."),
 ("Lines", "Random 561, human 1,159, best public agent 1,742."),
 ("Three clips", "One per category: course RL (DDQN 3-step + dueling), our state (DDQN map), language model (Opus from zero)."),
 ("Message", "Tuning took the course algorithms from about the human to above the published agent; changing the state helped more than changing the algorithm; a language model with no training wrote the best network."),
], [("Limits?", "3 runs per row; the map reads memory; the models know Mario.")]))

G.append(("13 · Extra (divider)", "-", [("Extra", "Only if time remains. The main talk ends on slide 12.")], []))

G.append(("14 · Extra: squeeze the picture into 32 numbers", "45 s", [
 ("4 frames → encoder → 32 numbers → PPO / DDQN", "A pixels-only way to shrink the state: an encoder compresses the 4 frames to 32 numbers, and the learner sees only those."),
 ("Trained to predict the next code from the current code + button", "Our encoder is trained to predict the future (next code), not to redraw the picture."),
 ("DINOv2 + value iteration: 631", "A ready-made image model (Meta's DINOv2) as the compressor, then the table planner. Control."),
 ("Encoder-decoder + PPO: 1,300", "A plain autoencoder that redraws the picture. Control."),
 ("Our compression + PPO: 1,599", "Better than the encoder-decoder, below the full picture (1,894). 9 runs (3 encoders × 3 seeds)."),
 ("Our compression + AI (Fable): 2,207", "Fable wrote a network on our 32 numbers (best 2 of 3)."),
 ("What the AI found", "The 32 numbers mostly track the camera position, hardly Mario, so its networks are routes remembered by scenery; with a black sky our compression + PPO drops 1,599 → 591."),
], []))

G.append(("15 · Extra: paint the sky black", "45 s", [
 ("Bars", "Same networks, same level; only the sky colour changes from blue to black. DDQN 2,349 → 467; PPO 1,894 → 623; the map DDQN stays at 2,651."),
 ("Clips", "Top: the picture DDQN on a black sky stands still at the start (the clip is cut at 20 s; it stays there until the 2,000-step limit). Bottom: the map DDQN on a black sky plays exactly as on blue and reaches the flag."),
 ("Why", "A CNN's filters respond to pixel values; the sky is most of the screen, so a new colour shifts every feature. The agent learned what 1-1 looks like, not what an enemy is. The map has no colours."),
], []))

G.append(("16 · Extra: 7 levels never trained on", "45 s", [
 ("Bars", "Mean furthest x over levels 2-1, 3-3, 4-2, 5-1, 6-2, 6-4, 7-1 (30 games each). Random play 285 (the only line: the human and the public agent played only 1-1)."),
 ("Message", "The tuned picture agents barely beat random; the map helps, most when trained on 22 levels (693); our 3 simple rules transfer best (728); the AI networks fit 1-1."),
], []))

doc = Document()
st = doc.styles["Normal"]; st.font.name = "Arial"; st.font.size = Pt(11)
doc.add_heading("Mario RL: Human vs AI — speaker guide", 0)
doc.add_paragraph("Talk v4, 31.12.26, 12 main slides (~10 min) + 4 extra. For every slide: each line on the screen and what it means, then questions you may get. "
                  "All scores: in-game x position on level 1-1 (flag = 3,161), final networks, 30 test games each (random start 0–30 steps, ε = 0.05), "
                  "mean of 3 training runs unless stated; 12 buttons.")
for title, t, items, qa in G:
    doc.add_heading(f"{title}  ({t})", 1)
    tb = doc.add_table(rows=1, cols=2); tb.style = "Light Grid Accent 1"
    tb.rows[0].cells[0].text, tb.rows[0].cells[1].text = "On the slide", "What it means / what to say"
    for a, b in items:
        r = tb.add_row().cells; r[0].text, r[1].text = a, b
    for q, a in qa:
        p = doc.add_paragraph(); rr = p.add_run("Q: " + q + "  "); rr.bold = True; p.add_run(a)
doc.save(OUT); print(OUT)
