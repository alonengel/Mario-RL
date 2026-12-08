"""The learned cell model and its solution.

Per (cell, action): visits, summed reward, terminal count, and the count of every next cell.
A pair has the flat index sa = 2*cell + action. Next-cell counts sit in one dict keyed sa<<32 | next,
turned into sorted arrays for each solve, so a sweep is one np.bincount.
"""
from __future__ import annotations

import numpy as np

N_ACTIONS = 2


class CellTable:
    def __init__(self) -> None:
        self.index: dict[int, int] = {}             # cell key -> cell number
        self.next_counts: dict[int, int] = {}       # sa<<32 | next cell -> count (non-terminal steps)
        self.n = np.zeros(1024, dtype=np.int64)     # visits of sa (capacity; only [:2*cells] is used)
        self.reward = np.zeros(1024)                # summed reward of sa
        self.terminal = np.zeros(1024, dtype=np.int64)
        self.q = np.zeros(0)                        # last solution, one value per sa known at that time
        self.solved = np.zeros(0, dtype=bool)       # sa had data at the last solve

    @property
    def n_cells(self) -> int:
        return len(self.index)

    # -- learning the model ---------------------------------------------------------------------
    def cell(self, key: int) -> int:
        """Cell number of `key`; a new cell is added."""
        s = self.index.get(key)
        if s is None:
            s = self.index[key] = len(self.index)
            if 2 * s + 1 >= len(self.n):
                for name in ("n", "reward", "terminal"):
                    old = getattr(self, name)
                    setattr(self, name, np.concatenate([old, np.zeros_like(old)]))
        return s

    def add(self, s: int, action: int, reward: float, next_s: int | None) -> None:
        """Record one step; next_s=None means the episode ended there (value 0 afterwards)."""
        sa = 2 * s + action
        self.n[sa] += 1
        self.reward[sa] += reward
        if next_s is None:
            self.terminal[sa] += 1
        else:
            k = sa << 32 | next_s
            self.next_counts[k] = self.next_counts.get(k, 0) + 1

    def _transitions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(sa, next cell, count), sorted: the same table gives the same float sums after a resume."""
        k = np.fromiter(self.next_counts.keys(), dtype=np.int64, count=len(self.next_counts))
        c = np.fromiter(self.next_counts.values(), dtype=np.int64, count=len(self.next_counts))
        order = np.argsort(k)
        k, c = k[order], c[order]
        return k >> 32, k & 0xFFFFFFFF, c

    # -- solving it -----------------------------------------------------------------------------
    def solve(self, gamma: float, tol: float = 1e-3, max_sweeps: int = 10_000) -> dict:
        """Value iteration from the previous solution until no Q changes by tol or more.

        An untried action is left out of the max (no optimism inside the plan); a cell with no tried
        action has value 0.
        """
        m = N_ACTIONS * self.n_cells
        sa, nxt, c = self._transitions()
        n = self.n[:m]
        seen = n > 0
        safe_n = np.maximum(n, 1)
        mean_r = self.reward[:m] / safe_n
        weight = gamma * c / safe_n[sa]
        q = np.zeros(m)
        q[:len(self.q)] = self.q
        delta, sweeps = np.inf, 0
        while delta >= tol and sweeps < max_sweeps:
            v = np.where(seen, q, -np.inf).reshape(-1, N_ACTIONS).max(axis=1)
            v[np.isneginf(v)] = 0.0
            new = mean_r + np.bincount(sa, weights=weight * v[nxt], minlength=m)
            delta = float(np.abs(new - q).max(initial=0.0))
            q, sweeps = new, sweeps + 1
        self.q, self.solved = q, seen
        return {"sweeps": sweeps, "delta": delta}

    # -- using it -------------------------------------------------------------------------------
    def greedy(self, s: int | None) -> tuple[int | None, int]:
        """(best solved action of cell s or None, number of solved actions). Ties go to right+A."""
        if s is None or 2 * s >= len(self.q):
            return None, 0
        ok0, ok1 = bool(self.solved[2 * s]), bool(self.solved[2 * s + 1])
        if ok0 and ok1:
            return int(self.q[2 * s + 1] >= self.q[2 * s]), 2
        if ok0 or ok1:
            return int(ok1), 1
        return None, 0

    def value(self, s: int | None) -> float | None:
        a, _ = self.greedy(s)
        return None if a is None else float(self.q[2 * s + a])

    def explore_action(self, s: int, eps: float, rng: np.random.Generator) -> int:
        """Training: eps-random; else an untried action; else greedy where both values are solved.

        Random when both actions are untried, or when one was first tried after the last solve.
        """
        if rng.random() < eps:
            return int(rng.integers(N_ACTIONS))
        tried0, tried1 = self.n[2 * s] > 0, self.n[2 * s + 1] > 0
        if tried0 != tried1:
            return int(tried0)
        a, n_solved = self.greedy(s)
        return a if n_solved == 2 else int(rng.integers(N_ACTIONS))

    # -- how much the cells hide ----------------------------------------------------------------
    def stats(self, min_visits: int = 10) -> dict:
        """Next-cell spread, averaged over visits. The end of the episode counts as one next cell.

        1 distinct / 0 bits would mean the cell decides what happens next. A pair visited once
        always looks deterministic, so the *_min10 columns use only pairs with >= 10 visits.
        """
        m = N_ACTIONS * self.n_cells
        sa, _, c = self._transitions()
        ended = np.flatnonzero(self.terminal[:m])
        sa, c = np.concatenate([sa, ended]), np.concatenate([c, self.terminal[ended]])
        n = self.n[:m]
        p = c / n[sa]
        distinct = np.bincount(sa, minlength=m)
        bits = np.bincount(sa, weights=-p * np.log2(p), minlength=m)

        def mean(values, keep):
            w = n[keep].sum()
            return round(float((values[keep] * n[keep]).sum() / w), 4) if w else None

        often = n >= min_visits
        return {"cells": self.n_cells, "pairs": int((n > 0).sum()), "visits": int(n.sum()),
                "next_distinct": mean(distinct, n > 0), "next_entropy_bits": mean(bits, n > 0),
                "visit_share_min10": mean(often, n > 0),
                "next_distinct_min10": mean(distinct, often), "next_entropy_bits_min10": mean(bits, often)}

    # -- snapshot -------------------------------------------------------------------------------
    def arrays(self) -> dict[str, np.ndarray]:
        m = N_ACTIONS * self.n_cells
        sa, nxt, c = self._transitions()
        return {"keys": np.fromiter(self.index, dtype=np.int64, count=self.n_cells),
                "n": self.n[:m], "reward": self.reward[:m], "terminal": self.terminal[:m],
                "next_key": sa << 32 | nxt, "next_count": c, "q": self.q, "solved": self.solved}

    @classmethod
    def from_arrays(cls, a) -> "CellTable":
        t = cls()
        for key in a["keys"].tolist():
            t.cell(key)                              # also grows the arrays
        m = N_ACTIONS * t.n_cells
        t.n[:m], t.reward[:m], t.terminal[:m] = a["n"], a["reward"], a["terminal"]
        t.next_counts = dict(zip(a["next_key"].tolist(), a["next_count"].tolist()))
        t.q, t.solved = a["q"], a["solved"]
        return t
