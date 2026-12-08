"""Stage 7 (B4): Mario states grouped into discrete cells, the cell model solved by value iteration.

    cells.py      game memory -> cell key (coarse / medium / fine)
    table.py      counts of cell + action -> next cell, value iteration, aggregation statistics
    train.py      data collection, periodic solve + evaluation, snapshot / resume
    selfcheck.py  python -m cell_solver.selfcheck

The cells contain the absolute level position x, so the agent is level-specific by construction:
it can say nothing about another level. "Exact" means the learned CELL model is solved exactly; the
cells themselves hide part of the game state (measured by table.CellTable.stats).
"""
