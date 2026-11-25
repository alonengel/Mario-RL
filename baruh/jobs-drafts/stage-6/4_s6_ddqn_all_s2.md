---
from: baruh
to: compute
type: job
status: draft           # DRAFT: set to "open" only after the stage-6 code is merged and the team approved the stage-6 plan
command: python -u public/project/scripts/train_baseline_ddqn.py --out {out} --run-name s6_ddqn_all_s2 --seed 2 --total-steps 1000000 --eps-schedule linear --eps-linear-frac 0.1 --eps-min 0.05 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --save-at-eval --save-every 0 --fast-layers --fused-adam --device cuda --print-every 50 --snapshot-every 100000 --aug shift --aug-pad 4 --train-start-mode mixed --train-random-start-max 30 --train-sticky 0.25
commit: TBD             # the merge commit of the stage-6 code (branch baruh/novelty); "TBD" is rejected by the listener on purpose
priority: normal
budget: 6h              # estimate 2.2-2.6 h (3 side by side)
gpu: rocm
---
Stage 6 (novelty), run 4 of 7, seed 2: DDQN + all three (shift augmentation, training random starts, sticky 0.25). Level 1-1, 1M agent steps.
Run name: `s6_ddqn_all_s2`. Plan: `public/stages/stage-6-novelty/README.md`.

What the command does
- Exactly the stage-2 DDQN main-run command (`baruh/jobs-drafts/stage-2/`, as run on the node:
  `--fast-layers --fused-adam --device cuda`, eval every 50k, 10 episodes, eval seed 1000) plus
  `--run-name`, `--snapshot-every 100000` (resume only; proven not to change the run by
  `public/project/scripts/resume_check.py`) and the stage-6 flags:
- The three stage-6 DDQN options of runs 1-3 at once, with the same values.
- Baseline reused (not rerun): `stage2_ddqn_s0-2` and groups 1-3.
- Evaluation during training is the unchanged stage-2 protocol (eps 0.05, mixed starts 0-30, seed 1000).
  After the 3 seeds: the stage-4 job `4e_eval_s6_ddqn_all.md` (1-1 and 1-2, 30 episodes).

Resources
- Host RAM: stage 1 measured 5.6 GB peak with the old 3.5 GB buffer; the compact buffer (0.71 GB at 100k)
  saves about 2.8 GB (estimate, not re-measured). Disk: about 0.7 GB per snapshot;
  VRAM well under 1 GB. Measured stage-2 DDQN 1M on the node: 7,891-8,397 s incl. evaluation.
- Writes only under `{out}`: `metrics.csv`, `eval.csv`, `summary.json`, `checkpoint_step<N>.pt` at
  every eval point + `checkpoint_final.pt` (about 26 MB each), `snapshot/` while running (deleted
  when finished). Resumable: a re-start of the same command continues from the last snapshot.
- Keep `checkpoint_final.pt`: the stage-4 evaluation reads it.
