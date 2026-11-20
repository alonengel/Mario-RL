# Stage-4 job drafts (NOT submitted)

One evaluation-only job: every stage-2 main run's final checkpoint, zero-shot on 1-1 and 1-2.
Format as in `../stage-2/README.md`; deliberately **outside `baruh/comms/to-compute/`** and with the
two safety catches `status: draft` and `commit: TBD`.

| File | What | Budget | Estimate |
|---|---|---|---|
| `eval_generalization_stage2.md` | 6 stage-2 final checkpoints (DDQN greedy, PPO deterministic + sampled) + random/always-right, levels 1-1,1-2, 10 episodes each | 2h | 5–60 min |

Before sending:
1. The six stage-2 main runs are finished and their output folders are readable by a job on the
   node (a job cannot read another job's files unless Alon allows it: if not, this evaluation runs
   on any member's PC after copying the six `checkpoint_final.*` files, which are 25.7 MB (DDQN, with
   Adam state) and a few MB (PPO) each).
2. Replace the `{runs}` placeholders with the real run folders, and `commit:` with the merged sha.
3. Alon says the hand tool is ready; copy to `baruh/comms/to-compute/YYYY-MM-DDTHHMM_<name>.md`,
   `status: open`.
