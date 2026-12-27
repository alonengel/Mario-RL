<!-- Slide number: 1 -->
![Level 1-1 of Super Mario Bros.: Mario jumps over a Goomba](Picture 1)
INTRODUCTION TO REINFORCEMENT LEARNING · UNIVERSITY OF HAIFA
Mario RL:
Human vs AI
Reinforcement learning on Super Mario Bros., all 12 button combinations
Baruh · Michelle · Alon · Ori
Prof. Teddy Lazebnik · 31.12.26

### Notes:
20 seconds. “Mario RL: human versus AI. We taught agents to play Super Mario from the screen with the course algorithms, compared them with a person and with published agents, and then let a language model write the network itself.” All results today use all 12 button combinations of the game.

<!-- Slide number: 2 -->
THE SETTING
Why Mario is hard for RL
![Gray game frame 1 of 4](Picture 3)
![Example game: Random play: 561 · the flag is at 3,161](random12.mp4)
![Gray game frame 2 of 4](Picture 4)
CNN
3 conv + 512 · 1.69M weights
12 buttons
a value or a probability each
Game
1 decision per 4 frames
![Gray game frame 3 of 4](Picture 5)
![Gray game frame 4 of 4](Picture 6)
Reward r  = progress right − time − dying (±15 per step)
Random play: 561
the flag is at 3,161
State s
last 4 frames · gray · 84 × 84
10^67,970
12
1M
possible inputs: 256 values per pixel, 28,224 pixels
button combinations, every 4 frames
steps of practice per agent
Most possible inputs never occur in the game, but the agent sees pixels, so a table of states is impossible: a network must generalise.

### Notes:
1 minute. The setting. The state is the last 4 frames, gray, 84 by 84, because one frame shows no speed. Each pixel has 256 values, so there are 256 to the power 28,224 possible inputs, about 10 to the 67,970. Most of them never appear in the game, but the network has to work on pixels, so no table can hold them: a CNN, 3 convolution layers and a 512 layer, 1.69 million weights, turns the frames into a score for each of the 12 buttons. A decision every 4 frames. Reward: moving right, minus time, minus 15 for dying, clipped to plus or minus 15 per step. Random play reaches 561 on level 1-1; the flag is at 3,161.

<!-- Slide number: 3 -->
FROM CLASSIC RL TO DEEP RL
A table is impossible, so a network learns it
Classic RL: a table Q(s, a)
Bellman update, one row per state
Deep RL: a CNN approximates it
same network body for both algorithms
10^67,970 rows?
Double DQN
PPO
value-based
policy gradient
Q(s, a) for 12 buttons → press the highest
π(a | s) over 12 buttons → sample one
γ (discount)
0.9
γ (discount)
0.99
learning rate
2.5e-4
GAE λ
0.95
batch
32
learning rate
2.5e-4
replay memory
100k moves
rollout
8 games × 128 steps
target network sync
every 10k steps
minibatch / epochs
256 / 4
ε (exploration)
1 → 0.05 in 100k steps
clip / entropy
0.1 / 0.01
Starting values. Both: 1M agent steps, the same CNN. PPO’s learner sees the reward ÷ 15; the next slides change one value at a time.

### Notes:
1 minute. Classic RL from the course keeps a table: Q of state and action, updated by the Bellman equation. With 10 to the 67,970 inputs there is no table, so a network replaces it. Two families. Double DQN is value-based: the network outputs Q for each of the 12 buttons and the agent presses the highest. It learns from a replay memory of old moves, and a second, slower target network scores the chosen button, which reduces overestimation. PPO is a policy gradient: the network outputs a probability for each button and samples. It learns only from fresh games, 8 at once, and clips every update so the policy moves a little at a time. Point at the parameters: these are our starting values; the next two slides change them one at a time.

<!-- Slide number: 4 -->
TUNING DOUBLE DQN · 12 BUTTONS
One change at a time: did it help?
Michelle (human) 1,159
random play 561
best public agent 1,742
![Example game: DDQN, 3-step + dueling · first run, a median game](b12dqn3.mp4)
Tutorial ε
Alon is running it (J16)
still 0.78 after 1M steps: mostly random
γ = 0.99
Alon is running it (J16)
plans ~100 steps ahead
DDQN, 3-step + dueling
first run, a median game
Ours: ε → 0.05, γ = 0.9
916
explores 100k steps, then exploits
+ 3-step returns + dueling
2,349
reward moves back 3 steps per update
Final networks on 1-1, 30 games each, mean of 3 runs. Dashed: random play, Michelle (40 games, keyboard), best public agent (vietnh1009 PPO, its 7 buttons).

### Notes:
1 minute. Double DQN, one change at a time, all with 12 buttons. Exploration: the tutorial’s epsilon decays so slowly that it is still 0.78 after a million steps, so the agent keeps pressing random buttons; ours falls to 0.05 in the first 100,000 steps and then uses what it learned. Discount: 0.9 instead of 0.99; Mario needs to plan the next few jumps, and nearer targets are steadier. Alon is running these two now, the bars come on the 29th. Then three-step returns and dueling: the reward moves back three steps per update instead of one, so it reaches the jump that earned it sooner. 916 to 2,349: above the person and above the best public agent.

<!-- Slide number: 5 -->
TUNING PPO · 12 BUTTONS
One change at a time: did it help?
Michelle (human) 1,159
random play 561
best public agent 1,742
![Example game: PPO, γ = 0.9 · first run, a median game](b12ppo.mp4)
Original: γ 0.99, reward ÷ 15
Alon is running it (J16)
the stage-2 setting
Reward normalised
1,568
a running scale keeps targets steady
PPO, γ = 0.9
first run, a median game
γ = 0.9, minibatch 128
1,894
shorter horizon, smaller batches
Final networks on 1-1, 30 games each, mean of 3 runs. Each bar changes one thing from the original setting.

### Notes:
1 minute. PPO, one change at a time from the original setting, which was gamma 0.99 and the reward divided by 15; Alon is running that one with 12 buttons now. Normalising the reward while it learns keeps the value targets on a steady scale: 1,568. Gamma 0.9 instead of 0.99, with minibatch 128: 1,894, above the best public agent. Each bar changes one thing from the original, they are not stacked.

<!-- Slide number: 6 -->
OUR IDEA · 1
Shrink the state: a map of objects
![A frame of level 1-1: Mario, a Goomba, blocks and the ground](Picture 3)
BUILT FROM THE GAME’S MEMORY · NO TRAINING
Blocks
the collision table the game itself uses: no clouds, no hills
Enemies
the game’s 5 enemy slots: type and position
Mario
his position: small 1 cell, big 2 cells
solid  ·  enemy  ·  Mario  ·  13 × 16 cells · 4 frames
10^67,970  →  10^501
Same look in every level and every colour. The catch: it reads memory, a camera could not.
possible inputs: pixels → map (4 kinds, 832 cells over 4 frames)

### Notes:
1 minute. Our main idea: shrink what the agent has to look at. Instead of pixels, a 13 by 16 map of what is where: solid, enemy, Mario. How we built it: no network was trained for it. We read the game’s own memory. The blocks come from the collision table the game itself uses, so clouds and hills are never in it. The enemies come from the game’s five enemy slots, with type and position, and Mario from his position. Four kinds, four frames. That is 4 to the power 832 possible inputs, about 10 to the 501, instead of 10 to the 67,970, and it looks the same in every level and in any colour. Said honestly: it reads memory, a camera could not.

<!-- Slide number: 7 -->
OUR IDEA · 1 · RESULTS
With the map, every learner gets better
Michelle (human) 1,159
random play 561
best public agent 1,742
![Example game: DDQN reading the map · first run, reaches the flag](b12map.mp4)
2,349
DDQN 3-step + dueling · picture
2,651
DDQN 3-step + dueling · map
1,894
PPO γ 0.9 · picture
DDQN reading the map
first run, reaches the flag
1,936
PPO γ 0.9 · map
1,568
PPO normalised · picture
2,512
PPO normalised · map
Final networks on 1-1, 30 games, mean of 3 runs. Never-seen level 1-2: DDQN picture 319 → map 719 (random play 324).

### Notes:
1 minute. Same learners, same settings, only the state changes. With the map, every learner is at or above the best public agent, and PPO with a normalised reward jumps from 1,568 to 2,512. The map DDQN reaches 2,651 and the flag in about two thirds of the games. On level 1-2, which none of them trained on, the picture DDQN is at random play and the map DDQN more than doubles it: 319 to 719.

<!-- Slide number: 8 -->
OUR IDEA · 2
No network: count, then solve the table
states → cells
position, speed, air, enemy
count
which cell follows which button
value iteration
solve the Bellman equation exactly
Why lower with 12 buttons?

Each cell has 12 next moves to count from the same 1M steps: 6× more than with 2, so every count is thinner.
Michelle (human) 1,159
random play 561
best public agent 1,742
Value iteration on the map
667
cells = the object map
Exact planner, fine cells
1,365
position, speed, air, enemy
Final policies on 1-1, 30 games, mean of 3 runs. Cells read from game memory; the table is built from 1M steps of ordinary play.

### Notes:
45 seconds. Model-based RL, from the Bellman lectures, with no network at all. We group game states into cells: position, speed, in the air or not, nearest enemy. From a million steps of play we count which cell follows which button, and solve the table exactly with value iteration. It beats the person, 1,365, but not the best public agent. With 12 buttons each cell has 12 next moves to learn from the same million steps, six times more than with 2, so the table is thinner. Like the map, it reads memory.

<!-- Slide number: 9 -->
OUR IDEA · 3
A language model edits the weights by hand
network weights
Claude edits them
30 practice games
up to 10 rounds
![Example game: Fable’s map repair · attempt 1: 1,595](b12fixmap.mp4)
No gradients, no training. Final score on 30 new games.
Michelle (human) 1,159
random play 561
best public agent 1,742
830
Picture DDQN, unedited
Fable’s map repair
attempt 1: 1,595
repaired by Opus 5.5
990
mean of the best 2 of 3
repaired by Fable 5.2
991
mean of the best 2 of 3
1,267
Map DDQN, unedited
repaired by Fable 5.2
2,126
mean of the best 2 of 3
1-1, 30 new games per network. No random edit of the same size passed the same bar. Idea: weight-space programming (MIT CSAIL, 2026).

### Notes:
1 minute. A different way to make a network: a language model edits its weights by hand. No gradients, no training. It gets the network, the rules of the game and a tool that plays 30 practice games; it edits, tests, and edits again, up to 10 times. The final score is on 30 new games. Repair starts from a trained network; the next slide starts from all zeros. The bars are the mean of the best two of three attempts. On the picture DDQN both models add about 160. On the map DDQN Fable adds about 860, to 2,126. No random edit of the same size passed the same bar.

<!-- Slide number: 10 -->
OUR IDEA · 3
It can write a network from zero
Michelle (human) 1,159
![Example game: Opus’s network · takes the warp pipe](b12warp.mp4)
random play 561
best public agent 1,742
flag 3,161
Our 3 rules, written by hand
1,807
the bar fixed in advance
Fable 5.2, from zero
2,834
mean of the best 2 of 3
Opus’s network
takes the warp pipe
Opus 5.5, from zero
3,030
2 of 3; the 3rd was stopped
1-1, 30 games per network, reading the map. The models may know Mario from their own training.

### Notes:
45 seconds, talk over the clip. Every weight starts at zero and the model writes them, as readable rules such as “pit edge ahead: jump”. Also iterative: write, test on practice games, write again. The bar fixed before: our own network of three hand-written rules, 1,807. Fable reaches 2,834, Opus 3,030; Opus takes the warp pipe. Mean of the best two of three; Opus’s third session was stopped by the model’s safety filter. Honest limit: the models know Mario from their own training.

<!-- Slide number: 11 -->
EVERYTHING ON LEVEL 1-1 · 12 BUTTONS
Human vs AI: who plays Mario best?
Michelle (human) 1,159
random play 561
best public agent 1,742
flag 3,161
![Example game: Michelle · one of her 40 games](human.mp4)
916
DDQN, first settings
1,894
PPO, γ = 0.9
2,349
DDQN, 3-step + dueling
1,365
Exact planner
Michelle
one of her 40 games
2,512
PPO normalised · map
2,651
DDQN · map
2,126
AI repairs the map DDQN
2,834
AI from zero · Fable
3,030
AI from zero · Opus
■ course RL, tuned   ■ our state   ■ written by a language model
Final networks, 30 games, mean of 3 runs (AI: best 2 of 3). Michelle: 40 games, no random start. Map, planner and AI networks read memory.

### Notes:
1 minute. Everything on one chart, all with 12 buttons. Gray lines: random play, Michelle, the best public agent. Tuning moved the course algorithms from about Michelle’s level to above the published agent. Changing the state helped more than changing the algorithm. And a language model, with no training, wrote the best network of all. Limits: three runs per row, the map reads memory, and the models know Mario. Then: extra slides if there is time.

<!-- Slide number: 12 -->
Extra
If there is time: a black sky · the 7 new levels · squeezing the picture into 32 numbers

### Notes:
Only if there is time. The main talk ends on the previous slide.

<!-- Slide number: 13 -->
EXTRA · A SMALL CHANGE
Paint the sky black: the picture agents break
Michelle (human) 1,159
![Level 1-1 with its normal blue sky](Picture 3)
random play 561
best public agent 1,742
Why?

CNN filters respond to pixel values. The sky is most of the screen, so a new colour shifts every feature. It learned the look of 1-1, not what an enemy is.
2,349
DDQN · blue sky
467
DDQN · black sky
![The same moment of level 1-1 with a black sky](Picture 4)
1,894
PPO · blue sky
623
PPO · black sky
2,651
map · black sky
Final networks on 1-1, 30 games, mean of 3 runs, 12 buttons. DDQN = 3-step + dueling; PPO = γ 0.9; map = DDQN 3-step + dueling on the map.

### Notes:
Extra, 45 seconds. Same level, same enemies, only the sky is black. The picture agents fall: DDQN from 2,349 to 467, PPO from 1,894 to 623. Why: a CNN’s filters respond to pixel values, the sky is most of the screen, so a new colour shifts every feature it computes. The agent learned what level 1-1 looks like, not what an enemy is. The map agent has no colours, so it does not move at all.

<!-- Slide number: 14 -->
EXTRA · 7 LEVELS NEVER TRAINED ON
Who transfers? Simple rules win
random play 285
![Example game: The 22-level map agent · on level 2-1, never trained](b12map22n.mp4)
331
DDQN 3-step + dueling
427
PPO γ = 0.9
487
DDQN · map
PPO · map, 22 levels
693
The 22-level map agent
on level 2-1, never trained
trained on 22 other levels
AI repairs the map DDQN
441
mean of 3
AI from zero · Opus
511
mean of 2
AI from zero · Fable
632
mean of 3
728
Our 3 rules, by hand
Mean furthest x on 2-1, 3-3, 4-2, 5-1, 6-2, 6-4, 7-1 (30 games each), 12 buttons. Michelle and the public agent played 1-1 only.

### Notes:
Extra, 45 seconds. The seven levels nobody trained on. Random play reaches 285. The tuned picture agents barely beat it. The map helps, most when trained on 22 levels. The AI-written networks do well on 1-1 but transfer less than our three simple rules, which are the best here at 728. So the optimisations and the language model fit level 1-1; the simple, general rules transfer.

<!-- Slide number: 15 -->
EXTRA · OUR COMPRESSION
Squeeze the picture into 32 numbers
4 frames
encoder
32 numbers
PPO / DDQN
What the AI found

The 32 numbers follow the camera position, hardly Mario. Black sky: our compression + PPO 1,599 → 591.
Trained to predict the next code from the current code + button (the future, not the picture).
Michelle (human) 1,159
random play 561
best public agent 1,742
DINOv2 + value iteration
631
a ready-made image model
Encoder-decoder + PPO
1,300
redraws the picture
Our compression + PPO
1,599
predicts the next code
Our compression + AI (Fable)
2,207
best 2 of 3 · a remembered route
Final networks on 1-1, 30 games, mean of 3 runs (9 for our compression + PPO), 12 buttons.

### Notes:
Extra, 45 seconds. The other way to shrink the state, from pixels only: squeeze the picture into 32 numbers. Our encoder is trained to predict the next code from the current code and the button, so it should keep what matters for the future. A plain encoder-decoder and DINOv2 are the controls. PPO on our code reaches 1,599, above the encoder-decoder, 1,300, but below the full picture, 1,894. When Fable wrote a network on our code, it found that the 32 numbers follow the camera position, hardly Mario, so its networks are routes remembered by scenery: 2,207 on 1-1, and they break with a black sky.
