---
from: baruh
to: compute
type: job
status: open
command: python -u public/project/scripts/eval_generalization.py --out {out} --checkpoint {runs}/grid_ddqn_n3duel_s0 --label grid_ddqn_n3duel_s0 --checkpoint {runs}/grid_ddqn_n3duel_s1 --label grid_ddqn_n3duel_s1 --checkpoint {runs}/grid_ddqn_n3duel_s2 --label grid_ddqn_n3duel_s2 --levels 1-1,1-2,1-3 --episodes 30 --eval-seed 1000 --eps 0.05 --start-mode mixed --reference random --device cuda
commit: 47c1fbe
priority: normal
budget: 3h
gpu: rocm
---
Stage-4 evaluation, after the three grid_ddqn_n3duel runs. `{runs}` = their folders on the node. Don't run 5-1 or 6-1: they are scored once, at the end.
