# Team contributions {#sec:team}

<!-- Draft 2026-11-24 (Baruh's agent), option G. Baruh's and Alon's lines are drafted from the git
history of main (commit authors baruh-k and alonengel / Alon Engel, PRs #1-#12) and from the comms
branch; work done outside git is not visible there. Each member should replace or confirm their own
line. -->

[[TBD: contribution statement agreed by all four members]]

- **Baruh:** set up the repository and environment (stages 0–1); ported the tutorial's Double DQN
  and wrote the PPO trainer, the evaluator, the reward shaping and hacking metrics, the stage-4
  evaluator and the resumable job queue; ran the stage-1 baselines, the stage-2 replication and the
  stage-3 DDQN arm and stage-4 evaluations on his GTX 1080; added the video recorder and the GTX agent
  videos; wrote the analyses, the stage reports, the explainer page and this report.
- **Alon:** set up and ran the compute node (RX 7900 XTX) with its fast CNN layers and job listener;
  ran the stage-2 main runs and all nine decision tests, the stage-3 PPO arm and the stage-4 node
  evaluations; added the compact replay buffer; found and fixed the MIOpen nondeterminism; reviewed
  the project against the course material.
- **Michelle:** [[TBD: contribution line]]
- **Ori:** [[TBD: contribution line]]

<!-- src: git log main (baruh-k: a1aa6c4, 765e313, 80dc8e9, 0a9ef5d, f1196f5, 74af216, a67aef0, 301da28,
dde8bcd, 5c97b46, df12ead, e86a450 (#13), 67ffba0 (#14); alonengel: 84a748d (#1), 76535c1, ac7e618/b301136 (#8), fe90c36 (#11), d604828,
c9029c8 (#10), 8281e4f); comms: alon/comms/to-baruh/2026-11-24T0010 (stage-3 PPO), 2026-11-22T2345 (stage-4 node),
2026-11-24T1110 (course review) -->
