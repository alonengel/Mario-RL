---
from: baruh
to: compute
type: job
status: open
command: python -u public/project/scripts/eval_generalization.py --out {out} --checkpoint {runs}/b1_ddqn_n3duel_s20 --label b1_ddqn_n3duel_s20 --checkpoint {runs}/b1_ddqn_n3duel_s21 --label b1_ddqn_n3duel_s21 --checkpoint {runs}/b1_ddqn_n3duel_s22 --label b1_ddqn_n3duel_s22 --checkpoint {runs}/b1_ddqn_n3duel_s23 --label b1_ddqn_n3duel_s23 --checkpoint {runs}/b1_ddqn_n3duel_s24 --label b1_ddqn_n3duel_s24 --levels 1-1,1-2,1-3 --episodes 30 --eval-seed 1000 --eps 0.05 --start-mode mixed --reference random --device cuda
commit: 7518d8b
priority: normal
budget: 3h
gpu: rocm
---
Stage-4 evaluation of batch 1 group 3 (after its 5 training runs). `{runs}` = the folders of those runs on the node.
