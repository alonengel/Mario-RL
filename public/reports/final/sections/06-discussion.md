# 6. Discussion

> **Draft status (2026-11-21, Baruh's agent).** 6.1–6.5 are written from what is measured now
> (stage 1, stage-2 pilots, three 1M PPO seeds, one 1M Double DQN seed, the stage-3 pilot). The
> DDQN-vs-PPO interpretation is preliminary until DDQN seeds 1–2 finish; shaping and transfer wait
> for their main runs (`[[TBD]]` blocks). Numbers are those of
> Section 5; their files are listed at the end of Section 5. References are author-year; the full
> list is at the end of this file and must be checked against the sources before submission.

## 6.1 What the measurements already show

**The environment is deterministic, and evaluation has to be designed around that.** The NES
emulator and its reset are deterministic, so a deterministic policy replays one episode: the two
fixed baselines produced 1 distinct episode out of 30 (Table 5.1), and a greedy DQN or a PPO policy
with `deterministic=True` would do the same. The determinism reaches through our whole stack: the
stage-3 "default reward" PPO pilot (commit `cd85c14`, with the shaping wrapper in passthrough mode)
reproduced the stage-2 PPO pilot (commit `765e313`) in every one of its 509 training episodes and 20
evaluation episodes (same step, return, length and max x), and the stage-4 evaluator reproduced a
training-time evaluation point to the digit (545.7). The only deviation we have seen is in the 6th
significant digit of a DDQN Q-value on the GPU (cuDNN; stage-1 smoke run). Determinism is good for
reproducibility but bad for evaluation, because ten greedy episodes are one sample. This is the
problem Machado et al. (2018) describe for the Arcade Learning Environment, where they recommend
sticky actions; we follow the older protocol of Mnih et al. (2015), ε = 0.05 during evaluation plus
a random start (up to 30 steps, mixing NOOP, right and right+A, because with our two actions a
"no-op" start alone does not change the state Mario meets the first enemy in). Even so, the
diversity is limited for a near-deterministic policy: the final evaluation windows of PPO seeds 0
and 1 contain 15 distinct episodes out of 30 (seed 2: 24), and evaluation points of different
seeds have identical aggregates (Section 5.4), while the DDQN window has 29 of 30. We therefore
report `distinct_episodes` with every evaluation number, and we compare learned agents with
references measured under the same protocol (random 828.7 and Always-Right 336.8 on 1-1 under the
evaluation protocol, against 661.7 and 296 for plain episodes).

**The unscaled 9.1.0 reward destabilises PPO's first updates.** The default reward is clipped to
±15 per emulator frame and summed over 4 frames, so one agent step can pay up to ±60, and returns are
in the hundreds to thousands (Table 5.1). The Atari-style PPO settings we use come from setups where
rewards are clipped to ±1 (Mnih et al., 2015; Schulman et al., 2017). With the shared CNN trunk and
a value-loss coefficient of 0.5, the value loss (median 2,495–2,797 over the three 1M runs)
dominates the gradient. Every unscaled run we made went near-deterministic early: the 100k pilot
(approximate KL 0.52 at 7,168 steps, clip fraction 0.75), the three 1M seeds (KL 1.09 and 3.88 at
4,096 steps for seeds 0 and 2, clip fraction 0.94; seed 1 0.66 at 158,720 steps; entropy minima
2.2 × 10⁻⁷, 3.3 × 10⁻⁴ and 3.7 × 10⁻³ nats against ln 2 ≈ 0.693 for a uniform policy over two
actions), and five of the six stage-3 pilots, default reward included (pilot report). All three 1M
seeds recovered (final entropy 0.46–0.57), after 13 to 74 updates with entropy below 0.1, but the
collapse costs the early part of the budget: in the first 100k steps the median training episode
of PPO ends at the first Goomba (median max x 296; Table 5.4, Figures 5.3 and 5.5). One stage-3
pilot (shaped reward, seed 2) never recovered (Section 5.5), so recovery is not guaranteed.
Scaling the reward by 1/15 removed the collapse in a 100k pilot (minimum entropy 0.50, median value
loss 13.6) without improving the deterministic evaluation at 100k. Reward and value normalisation are known to matter for PPO (Engstrom et al., 2020;
Andrychowicz et al., 2021); for our comparison the open question is fairness, because the Double
DQN learns from the same unscaled reward with a Huber (SmoothL1) loss, which bounds its gradients
(stage-2 decision 9). [[TBD: the decision taken and, if both scales were run, the effect on the
final metrics.]]

**Wall-clock speed and sample efficiency are different questions.** With 8 parallel environments,
PPO trained 8–10× faster than the single-environment DDQN on the same PC: 647.9 and 788.2 vs 80.2
training steps/s in the 1M main runs that ran alone (ratios 8.1 and 9.8), 734.9 vs 88.8 in the
pilots (8.3); a 1M run took 25–31 min for PPO and 3 h 33 min for DDQN, evaluation included
(Table 5.3). Our main comparison holds the number of **agent steps** equal (1M each), which is the
fair unit for sample efficiency, but it gives PPO about an eighth of DDQN's wall time. If the
preliminary DDQN advantage per agent step (below) holds over 3 seeds, the ranking per wall-clock
hour could still be the reverse: PPO could be given 8× the steps in the same time. Both
views are reported: per agent step (the learning curves) and per wall-clock hour (Table 5.3). A DDQN
with vectorised acting would close part of the gap; that is not the tutorial algorithm and is out of
scope.

**The tutorial's exploration schedule does not fit our budget.** The PyTorch tutorial decays ε by a
factor 0.99999975 per step: ε is still 0.975 after 100k steps, 0.882 after 500k and 0.779 after 1M,
and reaches 0.1 only after about 9.2M steps (stage-1 report). A 1M-step DDQN run with that schedule
would mostly measure random play. The main DDQN runs therefore decay ε linearly from 1.0 to 0.05
over the first 10 % of the budget (100k steps), the default of Stable-Baselines3 (Raffin et al.,
2021); the tutorial's schedule is at most a labelled reference run. This is a deviation from the
tutorial that the reader needs to know when comparing with it. The replacement has its own cost,
visible in the one DDQN seed: training max x is *higher* during the mostly random first 100k
steps (mean 716.0, median 702) than in the next 100k, when ε has just reached 0.05 (566.2, median
296, i.e. most episodes die at the first Goomba), and it takes until 300–400k steps to get back
above the first window (740.3; Table 5.4). An early, mostly greedy policy built on 100k
transitions dies sooner than random play does; a slower decay or a higher floor (0.1, as in the
stage-1 pilot) would trade this dip against more random actions later. With one seed we cannot
tell how much of the dip is the schedule and how much is seed noise. [[TBD: check the dip in DDQN
seeds 1–2.]]

**Training-time and evaluation-time performance of PPO disagree, in all three seeds.** The last 100
training episodes (actions sampled from the policy) reach a mean max x of 892.1 / 925.9 / 824.8,
clearly above the random floor of 661.7; the deterministic evaluation of the final window reaches
545.7 / 624.0 / 755.3 (mean 641.7 ± 105.9), below the random reference under the same protocol
(828.7), with seed-0 median 297 (half of its episodes die at the first Goomba). For DDQN the two
numbers agree in direction (training 949.3, evaluation 1,147.6, one seed). The two conditions are
not identical (training episodes use other env seeds and no random start), but the gap is large and
consistent. Our reading: PPO has learned *when to sample* a jump, a stochastic policy whose
probabilities matter, rather than a deterministic state → action rule; the argmax of a policy
trained with stochastic actions is not guaranteed to be a good deterministic policy. DDQN, in
contrast, learns Q-values for the greedy policy it is evaluated with. The evaluator check points the same way: the 100k
PPO pilot's final checkpoint scored 610.7 with sampled actions against 545.7 deterministic (10
episodes each). The size of the effect is uncertain: a separate scratch re-evaluation of the same
checkpoint with sampled actions and another sampling seed gave ≈ 1,104 (stage-2 README), so 10
sampled episodes vary a lot. Both modes are therefore reported in stage 4, and the headline mode for
stage 2 is a team decision (decision 8). [[TBD: the decision, and the 3-seed numbers in both modes.]]

**Return is not success, and the hacking heuristics stay quiet at the default reward.** In the four
1M runs the default return and max x move together (the default reward is mostly progress), no
run-level hacking flag fires, and no PPO seed has a flagged episode in its last 100 (DDQN: 2 %
stall, 1 % clock-out). Episode-level flags are habits of the learning phase: PPO seed 1 held
right+A in ≈ 96 % of steps for its first 300k steps (475 `jump_spam` episodes), the other seeds
learned jumping when max x passed the first Goomba (right+A share from ≈ 0.10 to 0.84–0.90 by
300–400k steps). Whether the shaped reward changes this is a stage-3 question; the 100k pilots do
not separate the variants (Section 5.5). The one shaped pilot seed that collapsed to "walk into the
first Goomba" is the instructive case: the success metrics caught it, the hacking flags did not,
because they look for *gaming* the reward and this was *giving up* (dying early to avoid the stall
penalty).

## 6.2 Interpretation of the main experiments

**Preliminary picture (3 PPO seeds, 1 DDQN seed).** In training, the two algorithms end at similar
levels (last 100 episodes: PPO 880.9 ± 51.5 over seeds, DDQN 949.3), and both completed the level
only rarely (PPO 1 of 20,310 training episodes, DDQN 2 of 7,318). Under the evaluation protocol they
separate: the DDQN seed reaches 1,147.6 with one completion in 30 final episodes, every PPO seed
stays below the random reference (641.7 ± 105.9 vs 828.7). Three things limit what this shows:
(i) one DDQN seed, whose own evaluation curve jumps between 680 and 1,606 between neighbouring
points, and whose final window includes its best point (without it: 918.7); (ii) the PPO number
depends on evaluating a stochastic policy deterministically (6.1), so the gap may be partly a
property of the evaluation mode rather than of the learned behaviour; (iii) the two arms differ in
γ (0.9 vs 0.99) by design. Candidate explanations to test once all seeds are in: replay re-use and
off-policy learning (330,000 updates × 32 samples ≈ 10.6M samples over 1M transitions: each
transition is replayed ≈ 10 times on average) against parallel on-policy rollouts with entropy
regularisation (PPO uses each transition in 4 epochs of one update, then discards it);
the early PPO collapse at the unscaled reward; and the horizons, ≈ 10 agent steps for γ = 0.9 vs
≈ 100 for γ = 0.99.

> **[[TBD: stage-2 main runs]]** Replace the paragraph above with the 3-vs-3 seed comparison: which
> algorithm learns 1-1 better per agent step and per hour, the spread over seeds, whether the
> winner is above the random reference under the evaluation protocol, and (if decision 8 adds it)
> how PPO ranks with sampled-action evaluation.
>
> **[[TBD: stage-3]]** What the shaped reward changed (speed of reaching x = 1000, completion), and
> what the hacking analysis and videos show. The shaped reward is not potential-based (its stall,
> time and death terms are not differences of a potential), so unlike the shaping of Ng et al. (1999)
> it may change the optimal policy; this is intended (dying should cost more than in the default) but
> must be stated. The stage-3 pilot already shows the risk in one seed: with the uncapped stall term
> a stuck episode cost more than an early death, and the policy converged on dying at x = 296
> (Section 5.5). [[TBD: whether the decided stall coefficient / reward scale removes this in the
> main runs.]]
>
> **[[TBD: stage-4]]** How much of the 1-1 → 1-2 gap is the level and how much is the agent: always
> next to the random reference gap (176.6 in max x, ratio 0.79). The visual shift (black underground
> background: 72 % of pixels below gray 40 on 1-2, none on 1-1) is the most likely cause of failure
> for a CNN trained on one level; Cobbe et al. (2019) show that agents trained on few levels
> overfit them.

## 6.3 Comparison with existing work

- **Budget.** DQN on Atari was trained for 50M frames per game (Mnih et al., 2015) and PPO for 40M
  frames (Schulman et al., 2017). Our main runs use 1M agent steps = 4M frames, an order of magnitude
  less, on one level. We therefore expect, and so far see, partial progress rather than reliable
  completion: 1 completed training episode out of 20,310 over the three PPO seeds, 2 of 7,318 for
  the DDQN seed, and 1 of 810 evaluation episodes over the four runs.
- **The PyTorch tutorial** (Feng et al., [[TBD: year]]) is the source of our Double DQN. Its numbers
  are not comparable with ours: it uses gym-super-mario-bros 7.x, whose reward pays every change of
  x, not only a new best x as in 9.1.0, it reports a moving-average reward rather than x-progress or
  completion, and its ε schedule (above) assumes far longer training than ours. Our port and every
  change against it are documented in the stage-1 reference note.
- **Mario results with PPO and DQN variants** exist in blogs and repositories built on
  gym-super-mario-bros. [[TBD: cite 1–2 citable sources with their budget, action set and life
  setting, or state that no peer-reviewed numbers exist for this environment version.]] None we know
  of uses the 9.x reward, so at most the qualitative picture (PPO with parallel envs passes 1-1 within
  a few million steps) can be compared.
- **Evaluation practice.** We follow the recommendations of Henderson et al. (2018) and Agarwal et
  al. (2021) for few-run deep-RL studies: fixed seeds, all per-seed values reported, interval
  estimates (bootstrap CIs), a final window instead of the best point, and non-learning references
  measured under the same protocol. With 3 seeds, any claim of a difference is weak; Section 5
  reports every seed.

## 6.4 Limitations

- **Compute budget:** ≤ 1M agent steps per run, about 10× below the Atari literature; conclusions
  are about this budget, not about the asymptotic performance of either algorithm.
- **Seeds:** 3 per configuration (at the time of writing: 3 PPO seeds, 1 DDQN seed). Seed-to-seed
  spread is large even for random play (seed means 558.2–793.9) and for PPO's final evaluation
  (545.7–755.3).
- **One training level, one test level,** one life per episode (the 9.1.0 single-stage environments
  end on the first death), and a 2-action set {right, right+A}: Mario cannot stop, walk back or
  duck, and holding A gives only one jump. The results say nothing about the full game or about
  larger action sets.
- **Limited tuning:** each algorithm keeps its standard hyperparameters in stage 2; only the better
  algorithm is tuned (learning rate, batch size) in stage 3, at the pilot budget.
- **Evaluation:** 10 episodes per evaluation point, a fixed evaluation seed (paired across runs but
  one perturbation set), deterministic emulator (Section 6.1), and PPO's deterministic vs sampled
  modes giving different numbers.
- **Hardware:** runs on the GTX 1080 PC and possibly on Alon's RX 7900 XTX node (ROCm, optional
  fast layers). The code paths are the same, but floating-point results will not be bit-identical
  across machines; which run ran where is recorded in each `summary.json`. [[TBD: final hardware
  table.]]

## 6.5 Threats to validity

| Threat | Kind | Status / mitigation |
|---|---|---|
| Single DDQN seed in the DDQN-vs-PPO text | statistical | labelled "preliminary, 1 seed" everywhere; the episode-level bootstrap excludes DDQN seed variance and is said so; replaced by 3 vs 3 seeds before submission |
| Final-window sensitivity: the DDQN window contains its best point (1,605.6 at 950k) | statistical | rule fixed in advance (last 3 points), not chosen after the fact; the value without that point (918.7) is reported next to it |
| Different discount factors (DDQN γ 0.9, PPO γ 0.99) | internal (confound) | stage-2 decision 2; if kept, stated as part of "each algorithm as commonly configured" |
| `summary.json` commit is the checked-out HEAD, not the code that ran (PPO seeds 0–1 ran with then-uncommitted stage-3 logging) | reproducibility | the default-reward path was shown bit-identical (stage-3 pilot report); experiment records must state the effective code version; [[TBD: make the trainers record a dirty-tree flag or diff hash]] |
| Reward scale: PPO's Atari settings assume ±1 rewards, DDQN's Huber loss bounds gradients | internal (confound) | stage-2 decision 9; the scaled pilot is reported; [[TBD]] |
| PPO evaluated deterministically though trained stochastically | construct | both modes in stage 4; decision 8 for stage 2 |
| Evaluation reference measured with only 10 episodes (828.7) | statistical | [[TBD: re-measure random and Always-Right with 30 episodes under the evaluation protocol]] |
| Selecting checkpoints or hyperparameters on the evaluation | internal | final window = last 3 points, never the best point; tuning on separate seeds; 1-2 never used for any decision |
| Throughput measured while other jobs shared the CPU | internal (wall-clock only) | concurrency documented (Section 5.3); sample-efficiency results are unaffected |
| max x is in level coordinates and the levels differ | construct (stage 4) | gaps reported next to the random reference gap and as "above random" |
| Heuristic hacking flags | construct | flags only trigger a look at curves and videos; they are not evidence by themselves |
| GPU non-determinism | reliability | observed only in the 6th significant digit (cuDNN); whole PPO pilots replayed bit for bit |
| Runs not yet in committed records | reproducibility | [[TBD: experiment records for every stage-2/3/4 run cited, with commit hashes]] |

## References (Sections 5–7)
Check every author list, year and venue against the source before submission.

- Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). Deep
  reinforcement learning at the edge of the statistical precipice. *Advances in Neural Information
  Processing Systems 34 (NeurIPS 2021)*.
- Andrychowicz, M., Raichuk, A., Stańczyk, P., Orsini, M., Girgin, S., Marinier, R., Hussenot, L.,
  Geist, M., Pietquin, O., Michalski, M., Gelly, S., & Bachem, O. (2021). What matters in on-policy
  reinforcement learning? A large-scale empirical study. *ICLR 2021*.
- Cobbe, K., Klimov, O., Hesse, C., Kim, T., & Schulman, J. (2019). Quantifying generalization in
  reinforcement learning. *ICML 2019*.
- Engstrom, L., Ilyas, A., Santurkar, S., Tsipras, D., Janoos, F., Rudolph, L., & Madry, A. (2020).
  Implementation matters in deep policy gradients: A case study on PPO and TRPO. *ICLR 2020*.
- Feng, Y., Subramanian, S., Wang, H., & Guo, S. ([[TBD: year]]). Train a Mario-playing RL agent.
  *PyTorch Tutorials*. https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html
- Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). Deep
  reinforcement learning that matters. *AAAI 2018*.
- Kauten, C. ([[TBD: year of 9.1.0]]). *Super Mario Bros. for OpenAI Gym / Gymnasium*
  (gym-super-mario-bros 9.1.0, nes-py 9.0.1). https://github.com/Kautenja/gym-super-mario-bros
- Machado, M. C., Bellemare, M. G., Talvitie, E., Veness, J., Hausknecht, M., & Bowling, M. (2018).
  Revisiting the Arcade Learning Environment: Evaluation protocols and open problems for general
  agents. *Journal of Artificial Intelligence Research, 61*, 523–562.
- Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A.,
  Riedmiller, M., Fidjeland, A. K., Ostrovski, G., et al. (2015). Human-level control through deep
  reinforcement learning. *Nature, 518*, 529–533.
- Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward transformations:
  Theory and application to reward shaping. *ICML 1999*.
- Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021).
  Stable-Baselines3: Reliable reinforcement learning implementations. *Journal of Machine Learning
  Research, 22*(268), 1–8.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy
  optimization algorithms. arXiv:1707.06347.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT
  Press.
- van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double
  Q-learning. *AAAI 2016*.
