"""B5: frame -> discrete state id -> exact tabular planning (the "encoder-decoder table").

The state the policy gets is the evaluator's own observation (4 x 84 x 84 grey frames), so recolored
tests (black sky) reach it. A front-end turns the last two frames into three ids (fine, medium, coarse);
the fine id is the state, the coarser ones are the fallback in an unseen state. The counts of
(id, action) -> reward, next id are kept in B4's CellTable; four algorithms act on them (solvers.py).
"""
