# Background and related work {#sec:background}

<!-- Draft, stage 5. Author: Baruh (agent); first draft 2026-11-20, condensed 2026-11-21.
Citations: [@key] -> ../references.md (BibTeX copy with the same keys: ../references.bib).
Tutorial facts: reports/stage-1-baseline/pytorch-tutorial-reference.md. -->

## Value-based RL: from Q-learning to Double DQN {#sec:bg-ddqn}
An RL problem is a Markov decision process (MDP) in which the agent seeks a policy maximising the
expected discounted return $\mathbb{E}_\pi[\sum_t \gamma^t r_t]$; if it sees only an observation
of a hidden state, it is a POMDP [@puterman1994; @kaelbling1998; @sutton2018]. Q-learning
[@watkins1992] learns the optimal action values off-policy from the Bellman target
$y = r + \gamma \max_{a'} Q(s', a')$ [@bellman1957]. DQN [@mnih2015] represents $Q$ by a CNN over
stacked 84×84 frames and is stabilised by **experience replay** [@lin1992] and a periodically
synchronised **target network** $Q_{\theta^-}$. It also set the Atari conventions we keep: frame
skip 4, grayscale, a 4-frame stack, the "Nature" CNN and evaluation at $\varepsilon = 0.05$. The
max in the target overestimates, because the same noisy estimates choose and evaluate the next
action [@vanhasselt2010]. Double DQN [@vanhasselt2016] lets the online network choose and the
target network evaluate:

$$y^{DDQN} = r + \gamma \, Q_{\theta^-}(s', \arg\max_{a'} Q_\theta(s', a'))$$

## Policy gradients and PPO {#sec:bg-ppo}
Policy-gradient methods ascend $\mathbb{E}[\nabla_\theta \log \pi_\theta(a_t \mid s_t) \hat{A}_t]$
[@williams1992; @sutton2000], with a learned value baseline and generalized advantage estimation
[@schulman2016] to reduce variance. TRPO [@schulman2015] bounds each policy step by a KL trust
region; PPO [@schulman2017] approximates this with a clipped surrogate, where
$\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{old}}(a_t \mid s_t)$:

$$L^{CLIP}(\theta) = \mathbb{E}_t[\min(\rho_t \hat{A}_t, \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon) \hat{A}_t)]$$

It runs a few epochs of minibatch updates on rollouts from parallel environments, as A2C does
[@mnih2016]. Because PPO's results depend on implementation details [@engstrom2020; @huang2022],
we use a maintained library [@raffin2021] with the RL Zoo Atari settings [@raffin2020].

**Why these two.** They represent off-policy value learning and on-policy policy optimisation,
both standard for discrete actions from pixels: DQN reuses data but needs an exploration schedule;
PPO discards data quickly but parallelises and explores through its stochastic policy.

## Reward shaping and generalization {#sec:bg-shaping}
@ng1999 proved that **potential-based** shaping, $F = \gamma \Phi(s') - \Phi(s)$, leaves the
optimal policies unchanged, and that no other additive form guarantees this. Other terms can
change what is optimal or be collected without doing the task, which is reward hacking
[@amodei2016]. Deep RL agents also memorise training levels [@zhang2018]: on procedurally
generated games, @cobbe2019 and @cobbe2020 found large train–test gaps unless training covered
many levels, and @kirk2023 survey this zero-shot setting. Our 1-1 → 1-2 test is its smallest
case. In a deterministic emulator a memorised action sequence can score without looking at the
screen, so @machado2018 recommend stochastic evaluation, as we do (@sec:eval).

## Imitation learning {#sec:bg-imitation}
The course's third family of methods, next to value-based and policy-based RL, learns from an
expert instead of a reward. **Behavioural cloning** fits a policy to expert state–action pairs by
supervised learning, as ALVINN did for road following [@pomerleau1989]; its errors compound,
because the learner reaches states the expert never visited. **DAgger** [@ross2011] fixes this by
letting the learner act, asking the expert to label the states it reaches, and retraining on the
growing data set. **Inverse RL** [@ng2000] instead recovers a reward function that explains the
expert's behaviour. We do not use imitation; @sec:conclusion returns to it as future work.

## Prior work on Mario {#sec:bg-mario}
The Mario AI Competition [@togelius2010; @karakovskiy2012] used a Java clone with structured
observations. `gym-super-mario-bros` [@kauten2018], now on Gymnasium [@towers2024], exposes the
NES game's 32 levels, and was used to study curiosity-driven exploration [@pathak2017; @burda2019].
The usual starting point is the PyTorch tutorial [@feng2020]: Double DQN, actions {right, right+A},
the Nature CNN, $\gamma = 0.9$ and $\varepsilon$ multiplied by 0.99999975 per step. It uses version
7.4.0 (another reward); its printed run (7,554 agent steps) ends before the 10,000-step burn-in, so
its "mean reward ≈ 670" comes from an untrained policy, and its $\varepsilon$ is still 0.78 after 1M
steps. With no learning curve or completion rate, there is no published number on our setup.
<!-- src: reports/stage-1-baseline/pytorch-tutorial-reference.md (7,554 steps, 670.425) and
baselines-and-pilot.md (epsilon table: 0.779 at 1M) -->
