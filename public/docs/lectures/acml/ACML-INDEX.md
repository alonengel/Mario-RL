# ACML RL course: 12 lectures, 51 videos

Prof. Teddy Lazebnik's public course site, [Introduction to Reinforcement Learning](https://acml.teddylazebnik.com/rl-course/) (ACML lab). Read 2026-12-07.
It is a self-study version of our course: slide decks written to be read alone (worked examples, check-yourself questions with answers), short
animated episodes with transcripts, 9 browser labs and 3 games. The decks follow the DeepMind x UCL 2021 lectures, which
are also the source of our lesson slides, plus Stanford CS234 for parts of 9 and 12.

- **Slides:** all 12 PDFs are in [`slides/`](slides/). None is byte-identical to a file in [`../slides/`](../slides/): same topics, new decks.
- **Videos:** [YouTube playlist](https://www.youtube.com/playlist?list=PLLTavI7DAgbE), 51 episodes, 4 h 17 min. Machine-readable list:
  [`acml_videos.json`](acml_videos.json). `python download_materials.py --acml` (in the parent folder, needs yt-dlp) saves them as
  `media/acml/L<NN>_E<NN>_<slug>.mp4`: 360p, about 385 MB, git-ignored. Episode numbers run 1-51 across the course.
- **Final project:** nothing on the site (no deadline, talk date or requirements). Use
  [`../course/final_project_guideline.pdf`](../course/final_project_guideline.pdf).
- **Short on time?** For our project watch episodes 45 (PopArt), 44 (auxiliary tasks), 29-30 (DQN fixes), 26 (deadly triad), 41 (actor-critic,
  trust regions), 14 (value iteration) and 31 (learned models).

"Our lesson" below means the Lesson N slides in [`../INDEX.md`](../INDEX.md). ACML and lesson numbers differ from lecture 4 on.

| # | Lecture | Slides | Episodes | Our lesson | Lab |
|---|---|---|---|---|---|
| 1 | [Introduction](#lecture-1) | [62 pages](slides/ACML_RL_Lecture01_Introduction.pdf) | 1-5 (22 min) | [Lesson 1](../slides/L01_introduction-to-rl.pdf) | - |
| 2 | [Exploration and exploitation](#lecture-2) | [47 pages](slides/ACML_RL_Lecture02_Exploration_and_Exploitation.pdf) | 6-9 (16 min) | [Lesson 2](../slides/L02_tabular-mdp-planning-and-policy-evaluation.pdf) | [Bandit lab](https://acml.teddylazebnik.com/rl-course/lecture-02/#bandit-lab) |
| 3 | [MDPs and dynamic programming](#lecture-3) | [57 pages](slides/ACML_RL_Lecture03_MDPs_and_Dynamic_Programming.pdf) | 10-14 (26 min) | [Lesson 3](../slides/L03_mdp-cont.pdf) | [Dynamic programming lab](https://acml.teddylazebnik.com/rl-course/lecture-03/#dp-lab) |
| 4 | [Theory of dynamic programming](#lecture-4) | [39 pages](slides/ACML_RL_Lecture04_Theory_of_Dynamic_Programming.pdf) | 15-16 (10 min) | none (new) | [Contraction lab](https://acml.teddylazebnik.com/rl-course/lecture-04/#contraction-lab) |
| 5 | [Model-free prediction](#lecture-5) | [51 pages](slides/ACML_RL_Lecture05_Model-Free_Prediction.pdf) | 17-20 (21 min) | [Lesson 4](../slides/L04_model-free-prediction.pdf) | [TD vs Monte Carlo lab](https://acml.teddylazebnik.com/rl-course/lecture-05/#td-mc-lab) |
| 6 | [Model-free control](#lecture-6) | [44 pages](slides/ACML_RL_Lecture06_Model-Free_Control.pdf) | 21-23 (16 min) | [Lesson 5](../slides/L05_model-free-control.pdf) | [Gridworld lab](https://acml.teddylazebnik.com/rl-course/lecture-06/#gridworld-lab) |
| 7 | [Function approximation](#lecture-7) | [50 pages](slides/ACML_RL_Lecture07_Function_Approximation.pdf) | 24-26 (16 min) | [Lesson 6](../slides/L06_function-approximation.pdf) | [Mountain Car lab](https://acml.teddylazebnik.com/rl-course/lecture-07/#mountain-car-lab) |
| 8 | [Deep reinforcement learning](#lecture-8) | [36 pages](slides/ACML_RL_Lecture08_Deep_Reinforcement_Learning.pdf) | 27-30 (21 min) | [Lesson 9](../slides/L09_deep-rl-1.pdf) | - |
| 9 | [Planning and models](#lecture-9) | [50 pages](slides/ACML_RL_Lecture09_Planning_and_Models.pdf) | 31-37 (36 min) | [Lesson 7](../slides/L07_planning-and-models.pdf) | [MCTS lab](https://acml.teddylazebnik.com/rl-course/lecture-09/#mcts-lab) |
| 10 | [Policy gradients and actor-critics](#lecture-10) | [43 pages](slides/ACML_RL_Lecture10_Policy_Gradients_and_Actor-Critics.pdf) | 38-42 (26 min) | [Lesson 8](../slides/L08_policy-gradients-and-actor-critic.pdf) | [Policy-gradient bandit lab](https://acml.teddylazebnik.com/rl-course/lecture-10/#pg-bandit-lab) |
| 11 | [Learning about many things](#lecture-11) | [35 pages](slides/ACML_RL_Lecture11_Learning_About_Many_Things.pdf) | 43-46 (21 min) | [Lesson 10](../slides/L10_deep-rl-2.pdf) | - |
| 12 | [Learning from people](#lecture-12) | [56 pages](slides/ACML_RL_Lecture12_Learning_from_People.pdf) | 47-51 (27 min) | none (new) | [Bradley-Terry lab](https://acml.teddylazebnik.com/rl-course/lecture-12/#bt-lab) |

<a id="lecture-1"></a>

## Lecture 1: Introduction

What RL is: the agent collects its own data while learning, and its choices shape that data. Covers the
reward hypothesis (every goal is the expected sum of one scalar), return and value, v versus q, and the
first Bellman recursion. Then the inside of an agent: agent state built from the history (Markov or
partially observable), policy, value function and model. Ends with the two splits the rest of the course
fills in: prediction / control and learning / planning.

- **Links:** [page with transcripts](https://acml.teddylazebnik.com/rl-course/lecture-01/) · [`ACML_RL_Lecture01_Introduction.pdf`](slides/ACML_RL_Lecture01_Introduction.pdf) ([online](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture01_Introduction.pdf)) · games: [Markov's Maze](https://mm.teddylazebnik.com/), [Echo Heist](https://eh.teddylazebnik.com/), [Pirates War RL](https://rl.teddylazebnik.com/)
- **Our lesson:** [Lesson 1](../slides/L01_introduction-to-rl.pdf). Same topics in the same order.
- **For our project:** Ep. 2 (1:11) is a ready example for the reward-shaping section: rewarding each star touched or the distance
  walked gets farmed, which is why our shaped progress term is signed. Ep. 3 gives the argument for the
  4-frame stack: one frame is an observation, not a Markov state.
- **Episodes:**
  - Ep. 1: [Bit learns to get the star](https://www.youtube.com/watch?v=9h3j-ooewfM) (3:14)
  - Ep. 2: [The reward hypothesis](https://www.youtube.com/watch?v=c9_MJI79YOE) (4:53)
  - Ep. 3: [What does Bit actually know?](https://www.youtube.com/watch?v=0tNrXGFaExE) (4:15)
  - Ep. 4: [Inside Bit's head](https://www.youtube.com/watch?v=FgMYPEVd0c0) (4:49)
  - Ep. 5: [Predict, control, learn, plan](https://www.youtube.com/watch?v=ZPupSB5q0JE) (4:22)

<a id="lecture-2"></a>

## Lecture 2: Exploration and exploitation

One-state RL: the multi-armed bandit. Defines regret, then compares greedy (locks onto a wrong arm, linear
regret), ε-greedy, gradient bandits with softmax preferences, UCB (a bonus for arms tried less often) and
Thompson sampling (act on a sample from the posterior).

- **Links:** [page with transcripts](https://acml.teddylazebnik.com/rl-course/lecture-02/) · [`ACML_RL_Lecture02_Exploration_and_Exploitation.pdf`](slides/ACML_RL_Lecture02_Exploration_and_Exploitation.pdf) ([online](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture02_Exploration_and_Exploitation.pdf)) · lab: [Bandit lab](https://acml.teddylazebnik.com/rl-course/lecture-02/#bandit-lab)
- **Our lesson:** [Lesson 2](../slides/L02_tabular-mdp-planning-and-policy-evaluation.pdf). Same topics. The file is named after tabular MDPs, but the deck inside is the UCL lecture *Exploration and Exploitation*.
- **For our project:** Background for explaining how our two agents explore differently: DDQN by linear ε decay, PPO by sampling a
  softmax policy. For the planned tabular agent, a UCB-style count bonus is easy because visits per
  aggregated state are countable.
- **Episodes:**
  - Ep. 6: [Explore or exploit](https://www.youtube.com/watch?v=0wVzHk0wZSo) (4:24)
  - Ep. 7: [Greedy, ε-greedy, gradient bandits](https://www.youtube.com/watch?v=ILGbW7Ex9hg) (3:56)
  - Ep. 8: [Optimism: UCB](https://www.youtube.com/watch?v=CbvfKUdpzUc) (3:51)
  - Ep. 9: [Thompson sampling](https://www.youtube.com/watch?v=pScaIWDOP1U) (4:01)

<a id="lecture-3"></a>

## Lecture 3: MDPs and dynamic programming

Formal MDPs, discounting, v and q, the Bellman expectation and optimality equations. With a known model:
policy evaluation, policy iteration (worked on Jack's car rental) and value iteration, which is policy
iteration with one evaluation sweep. Closes with asynchronous variants: in-place updates, prioritised
sweeping, real-time DP and sample backups.

- **Links:** [page with transcripts](https://acml.teddylazebnik.com/rl-course/lecture-03/) · [`ACML_RL_Lecture03_MDPs_and_Dynamic_Programming.pdf`](slides/ACML_RL_Lecture03_MDPs_and_Dynamic_Programming.pdf) ([online](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture03_MDPs_and_Dynamic_Programming.pdf)) · lab: [Dynamic programming lab](https://acml.teddylazebnik.com/rl-course/lecture-03/#dp-lab) · games: [Markov's Maze](https://mm.teddylazebnik.com/)
- **Our lesson:** [Lesson 3](../slides/L03_mdp-cont.pdf). Same topics.
- **For our project:** The algorithm for the planned state-aggregation + value-iteration experiment: slides 47-50 and Ep. 14. In-place
  sweeps ordered from the flag backwards should need few passes, since Mario mostly moves right.
  Teddy's own "project idea" (Ep. 10, 3:59): run with and without γ; our stage-2 DDQN γ 0.9 vs 0.99 result fits there.
- **Episodes:**
  - Ep. 10: [From one state to many](https://www.youtube.com/watch?v=GujKD3TFmNM) (5:02)
  - Ep. 11: [What does “best” mean?](https://www.youtube.com/watch?v=n9DxZwfcWRI) (5:04)
  - Ep. 12: [Solving Bellman](https://www.youtube.com/watch?v=QK7i6I9yCDA) (5:06)
  - Ep. 13: [Policy iteration](https://www.youtube.com/watch?v=9_X580o0IR4) (5:20)
  - Ep. 14: [Value iteration](https://www.youtube.com/watch?v=kzcuoojb234) (5:24)

<a id="lecture-4"></a>

## Lecture 4: Theory of dynamic programming

Why DP works: the Bellman operators are γ-contractions in the max norm, so (Banach) there is one fixed point
and the error shrinks at least by γ per sweep. With sampling and function approximation that guarantee is
lost, shown by a two-state example that diverges. Acting greedily on a wrong q still loses at most
2γ/(1-γ) times the largest error in q.

- **Links:** [page with transcripts](https://acml.teddylazebnik.com/rl-course/lecture-04/) · [`ACML_RL_Lecture04_Theory_of_Dynamic_Programming.pdf`](slides/ACML_RL_Lecture04_Theory_of_Dynamic_Programming.pdf) ([online](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture04_Theory_of_Dynamic_Programming.pdf)) · lab: [Contraction lab](https://acml.teddylazebnik.com/rl-course/lecture-04/#contraction-lab)
- **Our lesson:** New: none of our lesson slides cover it (it is UCL lecture 4, which the class deck skips).
- **For our project:** The bound (slide 33) is 18 at γ 0.9 and 198 at γ 0.99: a theory line for why DDQN did worse at 0.99 in
  stage 2 (consistent with, not proof: it is a worst case). It also gives the sweep count and stopping rule for
  value iteration on aggregated states.
- **Episodes:**
  - Ep. 15: [Why dynamic programming works](https://www.youtube.com/watch?v=tX3Ic5ChT3c) (5:05)
  - Ep. 16: [When DP is approximate](https://www.youtube.com/watch?v=KkPvFf5dbfE) (5:15)

<a id="lecture-5"></a>

## Lecture 5: Model-free prediction

Evaluating a policy from experience. Monte Carlo averages real returns (unbiased, noisy, waits for the end);
TD(0) bootstraps after one step (biased, lower variance, works online). On the same batch they give different
answers because TD assumes the Markov property. n-step returns and the λ-return interpolate between them;
eligibility traces compute the latter online.

- **Links:** [page with transcripts](https://acml.teddylazebnik.com/rl-course/lecture-05/) · [`ACML_RL_Lecture05_Model-Free_Prediction.pdf`](slides/ACML_RL_Lecture05_Model-Free_Prediction.pdf) ([online](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture05_Model-Free_Prediction.pdf)) · lab: [TD vs Monte Carlo lab](https://acml.teddylazebnik.com/rl-course/lecture-05/#td-mc-lab)
- **Our lesson:** [Lesson 4](../slides/L04_model-free-prediction.pdf). Same topics.
- **For our project:** Theory for both of our multi-step knobs: DDQN `--n-step` (slides 40-41; n = 4 won on their 19-state walk, not 1
  and not ∞) and PPO's GAE λ 0.95, which is a λ-return. Aggregated states are not Markov, so
  "trust your state? TD; don't? Monte Carlo" (Ep. 19) applies to the tabular plan.
- **Episodes:**
  - Ep. 17: [Monte Carlo learning](https://www.youtube.com/watch?v=kfWDXJ8lcKc) (5:08)
  - Ep. 18: [Temporal-difference learning](https://www.youtube.com/watch?v=bRbxXbfa2Q4) (5:11)
  - Ep. 19: [Same data, different answers](https://www.youtube.com/watch?v=gStAwEcoXCs) (5:03)
  - Ep. 20: [Between TD and Monte Carlo](https://www.youtube.com/watch?v=t56FOv6prl0) (5:09)

<a id="lecture-6"></a>

## Lecture 6: Model-free control

From evaluating to acting without a model: Monte Carlo control and GLIE (explore forever, become greedy in the
limit), SARSA (on-policy), Q-learning (off-policy). On the cliff, Q-learning learns the shortest edge path yet
earns less while ε-exploring. The max over noisy estimates overestimates; double Q-learning splits choosing
from scoring. Also importance sampling and expected SARSA.

- **Links:** [page with transcripts](https://acml.teddylazebnik.com/rl-course/lecture-06/) · [`ACML_RL_Lecture06_Model-Free_Control.pdf`](slides/ACML_RL_Lecture06_Model-Free_Control.pdf) ([online](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture06_Model-Free_Control.pdf)) · lab: [Gridworld lab](https://acml.teddylazebnik.com/rl-course/lecture-06/#gridworld-lab) · games: [Echo Heist](https://eh.teddylazebnik.com/)
- **Our lesson:** [Lesson 5](../slides/L05_model-free-control.pdf). Same topics.
- **For our project:** Why we use *Double* DQN: slides 29-32 and Ep. 23 (roulette: Q-learning about +$106 per bet, double Q about -$0.25).
  The cliff also applies to our protocol: we evaluate DDQN at ε 0.05, so a greedy policy that jumps at the very edge of a
  pit is penalised by random actions; worth a sentence in the discussion.
- **Episodes:**
  - Ep. 21: [Learning to act](https://www.youtube.com/watch?v=rzBL13TLd14) (5:12)
  - Ep. 22: [Walking the cliff](https://www.youtube.com/watch?v=kaSB4RoOYfM) (5:28)
  - Ep. 23: [Too optimistic](https://www.youtube.com/watch?v=9ZWFeqDEfwg) (5:16)

<a id="lecture-7"></a>

## Lecture 7: Function approximation

Too many states for a table. The ladder is table, state aggregation, linear features (coarse and tile coding),
neural network: each step generalises more and guarantees less. TD with approximation is not true gradient
descent, and the deadly triad (approximation + bootstrapping + off-policy) can diverge; a convergence table says
when. Batch methods (LSTD, replay) lead to DQN.

- **Links:** [page with transcripts](https://acml.teddylazebnik.com/rl-course/lecture-07/) · [`ACML_RL_Lecture07_Function_Approximation.pdf`](slides/ACML_RL_Lecture07_Function_Approximation.pdf) ([online](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture07_Function_Approximation.pdf)) · lab: [Mountain Car lab](https://acml.teddylazebnik.com/rl-course/lecture-07/#mountain-car-lab)
- **Our lesson:** [Lesson 6](../slides/L06_function-approximation.pdf). Same topics.
- **For our project:** Most relevant lecture for the tabular plan: aggregation is slide 8, and slide 18 warns that coarse features make the
  agent state non-Markov, so the fitted model depends on the behaviour policy. The triad (Ep. 26) frames DDQN vs PPO: DDQN has
  all three parts, PPO drops the off-policy one.
- **Episodes:**
  - Ep. 24: [Too many states](https://www.youtube.com/watch?v=1tt28VaP95o) (5:15)
  - Ep. 25: [Circles, tiles and a car](https://www.youtube.com/watch?v=j5mHHrUVsQ4) (5:13)
  - Ep. 26: [When learning blows up](https://www.youtube.com/watch?v=xj-OUXnqQPI) (5:38)

<a id="lecture-8"></a>

## Lecture 8: Deep reinforcement learning

Neural value functions: autodiff, deep Q-learning as regression on a stopped-gradient target, and why online data
hurts (correlated, non-stationary). Fixes on the RL side: replay, target networks, Double DQN, prioritised replay,
multi-step targets. Fixes on the network side: dueling heads, capacity, and "leakage", where values smear across
sharp edges and TD spreads the error.

- **Links:** [page with transcripts](https://acml.teddylazebnik.com/rl-course/lecture-08/) · [`ACML_RL_Lecture08_Deep_Reinforcement_Learning.pdf`](slides/ACML_RL_Lecture08_Deep_Reinforcement_Learning.pdf) ([online](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture08_Deep_Reinforcement_Learning.pdf)) · games: [Pirates War RL](https://rl.teddylazebnik.com/), [Echo Heist](https://eh.teddylazebnik.com/)
- **Our lesson:** [Lesson 9](../slides/L09_deep-rl-1.pdf). Same topics. Episode 27 (LSTD, replay, first DQN) recaps the end of Lecture 7 / Lesson 6.
- **For our project:** The reference for our `--n-step` and `--dueling` flags: slides 24 and 28. Slide 24 quotes soft divergence in 82 / 43 / 9 % of runs for
  n = 1 / 3 / 10 (van Hasselt et al. 2018), so log max |Q|: with γ 0.9 and ±60 per agent step, default-reward values above 600 are impossible.
  Ep. 29 (2:29) says DQN fits its training task and does not generalise, which is our 1-1 to 1-2 result.
- **Episodes:**
  - Ep. 27: [From a Q-table to DQN](https://www.youtube.com/watch?v=mHO76x1pYTk) (5:25)
  - Ep. 28: [Everything is a vector](https://www.youtube.com/watch?v=hQ3NQeieQlY) (5:13)
  - Ep. 29: [Why online deep RL is hard](https://www.youtube.com/watch?v=s_3OB4eE6qc) (5:18)
  - Ep. 30: [Not all samples are born equal](https://www.youtube.com/watch?v=npI3KutoDC8) (5:24)

<a id="lecture-9"></a>

## Lecture 9: Planning and models

Learn the dynamics by supervised learning, then plan. Table, expectation, stochastic and full models; planning with
DP or with sampled experience; performance is capped by model error. Dyna mixes real and imagined updates, and a
replay buffer is a non-parametric model. Then planning for the current state: forward search, MCTS with UCT, and the
path from AlphaGo to AlphaZero.

- **Links:** [page with transcripts](https://acml.teddylazebnik.com/rl-course/lecture-09/) · [`ACML_RL_Lecture09_Planning_and_Models.pdf`](slides/ACML_RL_Lecture09_Planning_and_Models.pdf) ([online](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture09_Planning_and_Models.pdf)) · lab: [MCTS lab](https://acml.teddylazebnik.com/rl-course/lecture-09/#mcts-lab) · games: [Echo Heist](https://eh.teddylazebnik.com/)
- **Our lesson:** [Lesson 7](../slides/L07_planning-and-models.pdf). Same topics up to MCTS; the AlphaGo / AlphaZero part is extra (from Stanford CS234).
- **For our project:** The tabular plan in one place: a count-based table model (slide 9) followed by value iteration (Ep. 32, 0:33). For the learned
  encoder, keep transition and reward models apart (slide 6): dynamics can carry over to 1-2, rewards depend on the goal. Slide 7 warns that a
  squared-error next-state loss predicts the average of outcomes, possibly a state that cannot occur.
- **Episodes:**
  - Ep. 31: [Learn the world first](https://www.youtube.com/watch?v=KbsEpmQoz2c) (5:13)
  - Ep. 32: [Planning in your head](https://www.youtube.com/watch?v=RvDkt9WiA5E) (5:09)
  - Ep. 33: [Learn and dream](https://www.youtube.com/watch?v=vol7sjVaSws) (5:11)
  - Ep. 34: [Is replay a model?](https://www.youtube.com/watch?v=xBJeAp4hI30) (5:07)
  - Ep. 35: [Look before you leap](https://www.youtube.com/watch?v=54ORL-xKi7w) (5:15)
  - Ep. 36: [Bandits in the tree](https://www.youtube.com/watch?v=Gehv4HBzZo8) (5:06)
  - Ep. 37: [From AlphaGo to AlphaZero](https://www.youtube.com/watch?v=li6F_FKRSOc) (5:11)

<a id="lecture-10"></a>

## Lecture 10: Policy gradients and actor-critics

Learn the policy directly. Stochastic policies beat deterministic ones when states look alike (aliased corridor: 100 % vs
60 % success). The score-function trick gives REINFORCE, baselines cut variance without bias, and the policy gradient
theorem needs no dynamics. A critic with TD errors gives actor-critic; trust regions (TRPO, PPO) limit each policy step;
Gaussian policies, DPG and Cacla handle continuous actions.

- **Links:** [page with transcripts](https://acml.teddylazebnik.com/rl-course/lecture-10/) · [`ACML_RL_Lecture10_Policy_Gradients_and_Actor-Critics.pdf`](slides/ACML_RL_Lecture10_Policy_Gradients_and_Actor-Critics.pdf) ([online](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture10_Policy_Gradients_and_Actor-Critics.pdf)) · lab: [Policy-gradient bandit lab](https://acml.teddylazebnik.com/rl-course/lecture-10/#pg-bandit-lab) · games: [Echo Heist](https://eh.teddylazebnik.com/)
- **Our lesson:** [Lesson 8](../slides/L08_policy-gradients-and-actor-critic.pdf). Same topics.
- **For our project:** Theory for our PPO, which the lecture only names (no clipped objective here). Slide 32 is a small analogue of our collapse at reward scale 1.0: with steps that
  are too big, 22.9 % of bandit runs lock onto a worse arm. The aliased corridor supports evaluating PPO both sampled and
  deterministic (`--ppo-mode both`). Lab: shift all rewards and switch the baseline on and off.
- **Episodes:**
  - Ep. 38: [Why learn the policy?](https://www.youtube.com/watch?v=d2WV7M15F5Q) (5:12)
  - Ep. 39: [The score-function trick](https://www.youtube.com/watch?v=PrxUaq522Hg) (5:19)
  - Ep. 40: [The policy gradient theorem](https://www.youtube.com/watch?v=UikviS2yIl8) (5:12)
  - Ep. 41: [Actor and critic](https://www.youtube.com/watch?v=hTVg8CIwMBU) (5:07)
  - Ep. 42: [Infinitely many actions](https://www.youtube.com/watch?v=7DZxOIGDFQI) (5:08)

<a id="lecture-11"></a>

## Lecture 11: Learning about many things

Learn more than one value from the same data. General value functions predict any signal, with any discount, under any
policy; used as auxiliary heads (pixel control, feature control, reward prediction) they shape a shared representation.
Tasks with bigger rewards drown out others; PopArt normalises targets adaptively and rescales the last layer so outputs
stay put. Also universal value functions and distributional RL (C51, quantiles).

- **Links:** [page with transcripts](https://acml.teddylazebnik.com/rl-course/lecture-11/) · [`ACML_RL_Lecture11_Learning_About_Many_Things.pdf`](slides/ACML_RL_Lecture11_Learning_About_Many_Things.pdf) ([online](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture11_Learning_About_Many_Things.pdf))
- **Our lesson:** [Lesson 10](../slides/L10_deep-rl-2.pdf). Same topics.
- **For our project:** Top pick for us. PopArt: slides 18-20 and Ep. 45, the step beyond PPO's `--normalize-reward` (VecNormalize), plus the point that clipping rewards changes the task. Encoders with
  next-state prediction: slides 12-14 and Ep. 44 (UNREAL: 54 % to 87 % of human score, with the warning that each extra task
  can also fail). Ep. 43 (3:45) backs training on a shaped reward but judging on completion.
- **Episodes:**
  - Ep. 43: [General value functions](https://www.youtube.com/watch?v=qZASA1rHQX0) (5:14)
  - Ep. 44: [Auxiliary tasks](https://www.youtube.com/watch?v=MtcbzVmDeU0) (5:12)
  - Ep. 45: [When tasks compete](https://www.youtube.com/watch?v=QdB9MHb_58E) (5:21)
  - Ep. 46: [Distributional RL](https://www.youtube.com/watch?v=njTkHcn2ADY) (5:22)

<a id="lecture-12"></a>

## Lecture 12: Learning from people

People as the signal. Behaviour cloning drifts because small errors compound; DAgger fixes it by asking the expert about
the copy's own states. Maximum-entropy inverse RL recovers a reward from demonstrations, Bradley-Terry turns pairwise
preferences into scores, and RLHF optimises a learned reward under a KL penalty. Closes with the limits: Goodhart's law,
unreliable labels, and DPO as an alternative.

- **Links:** [page with transcripts](https://acml.teddylazebnik.com/rl-course/lecture-12/) · [`ACML_RL_Lecture12_Learning_from_People.pdf`](slides/ACML_RL_Lecture12_Learning_from_People.pdf) ([online](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture12_Learning_from_People.pdf)) · lab: [Bradley-Terry lab](https://acml.teddylazebnik.com/rl-course/lecture-12/#bt-lab) · games: [Echo Heist](https://eh.teddylazebnik.com/)
- **Our lesson:** New: not in our lesson slides (imitation learning is on the syllabus).
- **For our project:** Not in our plan. One usable point for the reward-hacking discussion: in Ep. 50's toy run the optimised reward climbs to 1.87 while true
  quality falls to -1, i.e. why we report completion and x-progress rather than return.
- **Episodes:**
  - Ep. 47: [Learning from demonstrations](https://www.youtube.com/watch?v=WO0R3aFB9HI) (5:18)
  - Ep. 48: [Maximum-entropy inverse RL](https://www.youtube.com/watch?v=ueLyV5EF6iM) (5:14)
  - Ep. 49: [From preferences to rewards](https://www.youtube.com/watch?v=EiRZ50NsEcU) (5:08)
  - Ep. 50: [RLHF: from backflips to chatbots](https://www.youtube.com/watch?v=dR-fbVpup1g) (5:30)
  - Ep. 51: [The limits of RLHF](https://www.youtube.com/watch?v=YyvUUI3Ym8k) (5:26)
