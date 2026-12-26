<!-- Slide number: 1 -->
INTRODUCTION TO REINFORCEMENT LEARNING · UNIVERSITY OF HAIFA
Teaching an agent to play Mario, then changing what it sees
Baruh · Michelle · Alon · Ori
Prof. Teddy Lazebnik · [talk date]

### Notes:
30 seconds. “We taught an agent to play Super Mario from the screen. First the RL story on level 1-1: what we changed and why. Then our innovation: we changed what the agent sees, and let a language model write the network.”

<!-- Slide number: 2 -->
THE RL PROBLEM
Mario as a loop: see, act, get rewarded
![Gray game screen 1 of 4](Picture 3)
Action a · 2 buttons
![Gray game screen 2 of 4](Picture 4)
run right
Agent
a neural network
![Gray game screen 3 of 4](Picture 5)
Game
deterministic: same state + button → same next screen
![Gray game screen 4 of 4](Picture 6)
run right + jump
![Random play on level 1-1: Mario runs and dies early](random.mp4)
State s
last 4 screens, gray, 84 × 84
Reward r
progress right − time − dying
Random play: 845
our zero line on 1-1

### Notes:
1 minute. Walk the loop with your hand. State: the last 4 gray screens, because one picture does not show speed. The agent is a neural network that picks one of 2 buttons. The game is deterministic: same state and button, same result. Reward: progress to the right, minus time, minus dying. Point at the clip: “This is random play. It reaches 845 on average. On 1-1, every score today is compared with 845.” The flag is about 3,100 pixels away.

<!-- Slide number: 3 -->
TWO ALGORITHMS FROM THE COURSE
Learn values, or learn the policy
Double DQN
![Four gray screens](Picture 8)
value of right
value-based
network
12.3
press the higher value
replays old games from memory
value of right + jump
14.1
one network picks, a second scores: less overestimation
PPO
![Four gray screens](Picture 25)
P(right)
policy gradient
network
30%
sample a button
8 games at once, fresh data only
P(right + jump)
70%
clipped updates: small steps

### Notes:
1 minute. Both read the same 4 screens with the same network body. DDQN, value-based: it estimates how good each button is, and presses the best. It learns again from old games in a replay memory, and one network chooses while a second one scores, which stops it from overestimating. PPO, policy-gradient: it outputs how likely each button is and samples. It learns only from fresh games, 8 at a time, and clips each update so the policy changes a little at a time. The numbers on the slide are an illustration.

<!-- Slide number: 4 -->
MAKING DOUBLE DQN LEARN · LEVEL 1-1
Each change, and why it helps
Stop exploring sooner
658
tutorial schedule
tutorial ε is still 0.78 after 1M steps (mostly random); ours reaches 0.05 by 100k, then uses what it learned
1,176
ours
Plan a shorter horizon
753
γ = 0.99
γ 0.9 instead of 0.99: Mario needs the next few jumps, and nearer targets are steadier
1,176
γ = 0.9
Pass reward back faster
849
1-step
3-step returns (+ dueling): the reward moves back 3 steps per update, not 1
1,771
3-step + dueling
Training score on 1-1 (random play = 845): mean of the last 3 evaluations, 3 seeds, 1M steps. Dueling alone: within the noise (940).

### Notes:
1 minute. Each row changes one thing, on 1-1, and says why in RL terms. Exploration: the tutorial’s epsilon decays so slowly that it is still 0.78 after 1M steps, so the agent stays mostly random and rarely uses what it learned. Ours falls from 1 to 0.05 in the first 100k steps, then it exploits. Discount: gamma 0.9 instead of 0.99. Mario only needs to plan the next few jumps, and a shorter horizon gives steadier targets. Three-step returns: the reward moves back three steps per update instead of one, so it reaches the jump that earned it sooner. Dueling alone stayed within the noise. The third row is compared with a rerun of the same settings on the newer code, 849. Final networks of this agent score 1,471 over 30 games; that is the number on the later slides.

<!-- Slide number: 5 -->
MAKING PPO LEARN · LEVEL 1-1
Each change, and why it helps
Shrink the reward
638
raw
raw reward: every seed collapsed into one button. ÷ 15 stops that; score gain within noise
793
÷ 15
Normalise the reward
638
raw
a running scale likely keeps the value targets steady while it learns
1,863
normalised
Plan a shorter horizon
950
γ = 0.99
same settings (minibatch 128), only γ changes: better in all 6 settings we tried
1,922
γ = 0.9
Training score on 1-1 (random play = 845): mean of the last 3 evaluations, 3 seeds, 1M steps. 1,922 is the best of 12 settings: optimistic.

### Notes:
1 minute. PPO started badly. With the large raw reward, the updates were so large that every seed collapsed into pressing one button: its entropy fell to zero. Dividing the reward by 15 stopped the collapse; the score gain itself is within the noise. Normalising the reward while it learns works much better: it likely keeps the value targets on a steady scale, and every seed beat DDQN. Then gamma 0.9 instead of 0.99 helped PPO in all six settings we tried. In the same setting, minibatch 128, it goes from 950 to 1,922. That is the best of 12 settings, so 1,922 is optimistic.

<!-- Slide number: 6 -->
THE GAP
Tuned, they tie. A new level breaks both
5 FRESH SEEDS · 1-1
![A strong PPO agent on level 1-1, running far](ppo.mp4)
![The same PPO agent on level 1-2, dying at the first enemies](ppo12.mp4)
1,775
1,735
Trained level 1-1: 1,912
New level 1-2: 412 (random 648)
Double DQN
PPO
Bars: training score (mean of last 3 evaluations), 5 fresh seeds. Clips and 1,912 / 412: final networks of the γ = 0.9 PPO (3 seeds), 30 games.

### Notes:
45 seconds. We retrained the best version of each on five fresh seeds: they tie. So which algorithm wins depends on the settings. Then play the two clips: the same agent on 1-1 and on 1-2. Every picture agent trained on 1-1 scores below random play on 1-2, which gets 648.

<!-- Slide number: 7 -->
WHY IT FAILS
It learned the look, partly
![Level 1-1 with its normal blue sky](Picture 3)
![The same moment of level 1-1 with a black sky](Picture 4)
1,122 → 546
Double DQN on 1-1
1,912 → 775
PPO on 1-1
4 of 5 agent groups fell to about random play (845) or below
Level 1-1, as trained
Same level, black sky
Our idea: change what the agent sees, not the algorithm

### Notes:
45 seconds. Same level, same enemies, only the sky is black: four of five agent groups fall to about random play or below. They learned much of what 1-1 looks like, not only what an enemy is. The exception, PPO with reward normalisation, still drops from 1,740 to 1,206. The game is deterministic, so from one exact state two buttons lead to at most two next states, but the agent must find that inside 28,224 pixels. So our idea: change the state, not the algorithm.

<!-- Slide number: 8 -->
OUR INNOVATION · 1
Give the agent a map of objects
![A frame of level 1-1: Mario, a Goomba, blocks and the ground](Picture 3)
ON 1-1 · DDQN, 1M STEPS
1,471
picture
2,264
map
7 NEW LEVELS · PPO, 22 TRAINING LEVELS · × RANDOM PLAY
13 × 16 map from game memory: solid · enemy · Mario. Same look in every level.
1.21 ×
picture
1.75 ×
map
1-1: final networks, 30 games, 3 seeds. New levels: levels split in advance (22 train, 7 test); ratio to random play with 7 buttons.

### Notes:
1.5 minutes. Our main innovation. Instead of pixels, the agent gets a 13 by 16 map of what is where: solid, enemy, Mario. It is closer to a true Markov state, and it looks the same in every level, whatever the colours. On 1-1, the same DDQN with the map instead of the picture goes from 1,471 to 2,264. On the 7 levels it never saw, PPO trained on the same 22 levels goes from 1.21 to 1.75 times random play, and every map run beat every picture run. The catch, said out loud: the map is read from the game’s memory. It shows what a good state is worth, not that pictures cannot get there.

<!-- Slide number: 9 -->
OUR INNOVATION · 2
A good state makes the future predictable
states → cells
position, speed, jump, nearest enemy
count
which cell follows which button
value iteration
solve the Bellman equation exactly
SCORE ON 1-1 BY CELL SIZE · FEWER POSSIBLE NEXT CELLS → BETTER PLAN
coarse
485
≈ 4 next cells · below random
medium
2,349
2.9 – 3.0
fine
2,606
2.3 – 2.4 · flag in 57 of 90
random = 845
Cells read from game memory; built from 1M steps of play. It memorises 1-1, so it is not a race against the pixel agents.

### Notes:
45 seconds. Model-based RL, from the Bellman lectures. No network: we group game states into cells, count which cell follows which button, and solve the table exactly with value iteration. In the real game a button leads to exactly one next state. Coarse cells hide so much that a button seems to lead to four places, and the plan is worse than random. Fine cells come close to one, and the plan finishes 1-1 in 57 of 90 games. It reads memory and memorises one level, so it measures the state, it does not compete with the pixel agents.

<!-- Slide number: 10 -->
OUR INNOVATION · 3
A language model repairs our network by hand
Our trained DDQN on 1-1: 1,105. Claude edits its weights. No training, no gradients.
Fable 5.2: 1,105 → 1,433 (mean of 3)
the 7 model edits beat 418 of 420 equal-size random edits
420 random edits
average −8
7 by the model
+131 to +429
-600
-300
0
+300
change in score on 1-1 after the edit
Orange: Fable 5.2 (3 attempts + pilot); blue: Opus 5.5 (3). Same network, same 30 games. Idea: Takehi et al. 2026 (MIT). Did not help on 1-2.

### Notes:
45 seconds. A language model got our trained DDQN’s weights and a scoring tool. No training, no gradients: it edits weights by hand. Every attempt improved 1-1, by 131 to 429. The control matters: 420 random edits that change as many of the network’s decisions. They gain about nothing on average, minus 8. The model’s 7 edits, Fable and Opus together, beat 418 of the 420; both misses are Opus controls. So it matters which decisions change. Limits: one starting network, one level; it did not help on 1-2.

<!-- Slide number: 11 -->
OUR INNOVATION · 3
It can even write a network from zero
All weights start at 0. The model writes rules into them, such as “pit edge ahead: jump”. The network reads the map.
![A network written by Opus takes the warp pipe on level 1-1 and reaches the flag](b12warp.mp4)
2,765
on 1-1 · Fable 5.2, 2 buttons, mean of 3
65 of 90
games reach the flag
3,030
on 1-1 · Opus 5.5, 12 buttons, takes the warp pipe
Bar fixed in advance: our three-rule network, 1,891 (2 buttons) / 1,807 (12). Caveat: Opus knew 1-1 from training; new levels 511, below the rules’ 728.

### Notes:
45 seconds. Talk over the clip. Every weight starts at zero, and the model writes them by hand, as readable rules such as “pit edge ahead: jump”. The network reads the map. With our 2 buttons, Fable’s networks reach 2,765 on 1-1 and the flag in 65 of 90 games. All eight finished attempts beat the bar we fixed in advance, our own three-rule network: 1,891 with 2 buttons, 1,807 with 12. With 12 buttons, Opus takes the warp pipe: 3,030 on 1-1. Say the limit honestly: the model knows Mario from its own training, and Opus knew 1-1 from its training, one session named the warp pipe before playing, and on new levels it scores 511, below the three-rule network’s 728.

<!-- Slide number: 12 -->
EVERYTHING ON LEVEL 1-1
■ RL tuning
■ our innovation
From random play to the flag
flag ≈ 3,100
845
Random play
754
PPO, first settings
1,122
DDQN, first settings
1,471
DDQN, 3-step + dueling
1,740
PPO, normalised reward
1,912
PPO, γ = 0.9
1,433
DDQN repaired by hand (from 1,105)
2,264
DDQN reading the map
2,606
Exact planner, fine cells
2,765
Written from zero, 2 buttons
3,030
Written from zero, 12 buttons
Final networks, 30 games on 1-1 with random starts and 5% random presses. Map, planner and written networks read game memory.

### Notes:
1 minute. Everything on one chart: final networks on 1-1, 30 test games each. Gray is random play. Blue is the RL work: from the first settings to tuned DDQN and PPO. Orange is our innovation: the map, the exact planner, and networks repaired or written by a language model, up to the warp pipe near the flag. Three take-aways: the choice of algorithm mattered least: settings moved 1-1 most, and the state is what helped on new levels; a lead must survive fresh seeds; and the limits: few seeds, the map and planner read memory, and the language model already knows Mario. Next: learn the map from pixels. Then questions.
