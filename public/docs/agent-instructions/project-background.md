# Project background

## The course
| Field | Value |
|---|---|
| Course | Introduction to Reinforcement Learning (214.3704), University of Haifa, semester 1 2027 |
| Lecturer | Prof. Teddy Lazebnik (contact details in the syllabus) |
| Course site | teddylazebnik.com → Teaching (password-protected; the team has the link) |
| Grade | **90% final project + 10% presentation in class** |
| Team | Baruh, Michelle, Alon, Ori (max group size is 4, and larger groups are expected to deliver more) |
| Deadline | ❓ Not published yet. Fill this in when announced |

Syllabus topics: intro and MDPs; tabular planning and policy evaluation; Q-learning; policy gradients and
actor-critic (3 lectures); imitation learning; rewards; deep RL (2); data-efficient RL; RL evaluation.
Slides: [../lectures/INDEX.md](../lectures/INDEX.md).

## What the project must deliver (from `final_project_guideline.pdf`)
- **Written report**, 8–20 pages excluding references, Arial 12, 1.5 line spacing, 1-inch margins.
  Sections: overview, problem formulation (states, actions, reward, dynamics), methodology (algorithms,
  implementation, **hyperparameter tuning**), results (quantitative and qualitative), discussion
  (comparison to existing work, limitations), conclusion.
- **Code**: clean and commented, **reproducible** (clear run instructions), **under version control**.
- **Presentation**: 15 minutes, slides and demo are your call.
- **Graded on**: problem formulation, algorithm selection (justified against the problem and state of
  the art), implementation quality. Originality, thorough hyperparameter exploration and good evaluation
  metrics are explicitly encouraged.

## Our project (current plan — from the ChatGPT planning chat, see past-conversations/)
**Working title:** *Learning to Play Super Mario Bros: Comparing RL Algorithms, Reward Functions, and
Generalization.* About 6 weeks, 120–180 team-hours.

| Part | Plan |
|---|---|
| Environment | `gym-super-mario-bros` 9.1.0 (Gymnasium API), level **1-1 train**, **1-2 zero-shot test** |
| Observation | 4 stacked grayscale, downscaled frames (84×84), frame-skip 4 |
| Actions | Reduced set: right, jump, right+jump |
| Reward | (a) env default vs (b) our shaped reward (progress, completion, death/stall penalties) |
| Episode end | death, level complete, or step limit |
| Algorithms | **DQN (Double DQN) vs PPO** under the same step budget |
| Baselines | Random, Always-Right |
| Protocol | ≥ 3 seeds per main experiment; 100k-step pilot, then 0.5–1M steps per main run; tuning kept separate from final evaluation |
| Metrics | level completion rate, max x-progress, mean return, steps to milestone (sample efficiency), variance across seeds. **Reward alone is not success.** |
| Stack | PyTorch 2.14 (+ maybe Stable-Baselines3), TensorBoard, pandas, matplotlib |

**Experiments:** (1) DQN vs PPO; (2) basic vs shaped reward, watching for reward hacking; (3)
generalization 1-1 → 1-2; plus limited tuning (learning rate, batch size) of the better algorithm.
Optional extensions: prioritized replay, curriculum, action-set size.

**Weekly plan:**
1. Setup: repo, emulator install check on every machine, wrappers, random agent + video.
2. Always-Right baseline; DQN and PPO wired up; checkpoints and logging.
3. Fair DQN vs PPO comparison, learning curves.
4. Reward shaping and tuning.
5. Generalization on 1-2; success/failure videos.
6. Report, README, reproducibility check, 15-minute talk.

**Roles (proposed, not final):** environment · DQN · PPO · evaluation. Everyone writes the report.
**Fallback:** if training is too slow by the end of week 2, cut to DQN vs PPO on 1-1 plus reward shaping.
**Suggested:** send Teddy a one-paragraph proposal for a sanity check (not required by the guideline).

## Reference implementation
PyTorch tutorial "Train a Mario-playing RL Agent" (Double DQN):
https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html

Use it for the **algorithm** only: CNN 32-64-64 → 512 → |A|, replay buffer 100k, batch 32, Adam
lr 2.5e-4, SmoothL1, γ 0.9, ε decay 0.99999975 to 0.1, burn-in 1e4, learn every 3, target sync every 1e4.
**Don't copy its install steps.** It pins the old `gym` 0.26 and gym-super-mario-bros 7.4.0.

⚠️ **gym-super-mario-bros 9.x changed things** (June 2026):
- Gymnasium API: `reset()` returns `(obs, info)` and `step()` returns 5 values.
- New default reward: progress counts only at a new best x, plus the clock penalty, score/coin/
  power-up terms, death −25 and flag +50. The sum is still clipped to ±15, per emulator frame, so
  one agent step (4 frames) ranges from −60 to +60. Breakdown is in `info["reward_components"]`.
- Random-stage environments were removed.

Results from 7.x and 9.x are **not comparable**, so the whole team uses the pinned 9.x stack.

## Other references
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed. (link in INDEX.md)
- Li, "Deep RL: An Overview", arXiv:1701.07274 · François-Lavet et al., "An Introduction to Deep RL",
  arXiv:1811.12560
- HuggingFace Deep RL course · Stable-Baselines3 docs
