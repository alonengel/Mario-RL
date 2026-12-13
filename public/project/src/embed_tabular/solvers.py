"""Four tabular algorithms on the same counts (B4's CellTable: visits, reward sums, next-id counts).

    vi      A: certainty-equivalence value iteration every --solve-every steps (B4 unchanged; Lecture 3).
            Acting: epsilon-greedy, epsilon 1.0 -> 0.05 linearly over the first 100k steps.
    mbie    B: optimism in the face of uncertainty (Lecture 2; MBIE-EB, Strehl & Littman 2008): value
            iteration on mean reward + beta / sqrt(n), untried actions worth Vmax, re-solved every
            --optimistic-every steps; acts greedily on it, no epsilon. Evaluation: the plain solution.
    psweep  C: prioritized sweeping (Moore & Atkeson 1993; Sutton & Barto 8.4): after each step, up to
            --backups model backups, largest change first, spreading to predecessors. Linear epsilon.
    qlearn  D: tabular Q-learning (Lecture 5) with a GLIE schedule: epsilon_k = c / (c + k) after k
            episodes, step size 1 / n(s,a)^0.6 (sum alpha = inf, sum alpha^2 < inf). Model-free: the
            counts are kept only for the aliasing statistics. Lecture 5's theorem: converges to q* of
            the (id) MDP -- if the ids are Markov and every pair is tried infinitely often.

In every algorithm an action never tried in a state is left out of that state's max (no optimism inside
the plan, as in B4), and a state with no tried action has value 0. Training tries an untried action first.
"""
from __future__ import annotations

import heapq

import numpy as np

from cell_solver.table import N_ACTIONS, CellTable

ALGOS = ("vi", "mbie", "psweep", "qlearn")


class Base(CellTable):
    algo = "base"

    def configure(self, gamma: float, **kw) -> "Base":
        self.gamma, self.kw = gamma, kw
        return self

    # values held in self.q (one per sa); grown with the cells
    def _ensure_q(self) -> None:
        m = N_ACTIONS * self.n_cells
        if len(self.q) < m:
            self.q = np.concatenate([self.q, np.zeros(m - len(self.q))])

    def state_value(self, s: int) -> float:
        n0, n1 = self.n[2 * s] > 0, self.n[2 * s + 1] > 0
        if not (n0 or n1) or 2 * s + 1 >= len(self.q):
            return 0.0
        return max(self.q[2 * s + a] for a, ok in ((0, n0), (1, n1)) if ok)

    def greedy(self, s):
        """Over the tried actions, from self.q. Ties go to right+A."""
        if s is None or 2 * s + 1 >= len(self.q):
            return None, 0
        ok0, ok1 = bool(self.n[2 * s] > 0), bool(self.n[2 * s + 1] > 0)
        if ok0 and ok1:
            return int(self.q[2 * s + 1] >= self.q[2 * s]), 2
        if ok0 or ok1:
            return int(ok1), 1
        return None, 0

    def explore_action(self, s: int, eps: float, rng: np.random.Generator) -> int:
        if rng.random() < eps:
            return int(rng.integers(N_ACTIONS))
        tried0, tried1 = self.n[2 * s] > 0, self.n[2 * s + 1] > 0
        if tried0 != tried1:
            return int(tried0)
        if not tried0:
            return int(rng.integers(N_ACTIONS))
        return self.greedy(s)[0]

    def observe(self, s, a, r, s2) -> None:
        self.add(s, a, r, s2)

    def tick(self, step: int) -> None:
        """Called after every training step."""

    def before_eval(self) -> dict:
        return {}

    def after_load(self) -> None:
        self._ensure_q()


class VI(Base):
    algo = "vi"

    def explore_action(self, s, eps, rng):
        return CellTable.explore_action(self, s, eps, rng)

    def greedy(self, s):
        return CellTable.greedy(self, s)

    def before_eval(self) -> dict:
        return self.solve(self.gamma)

    def after_load(self) -> None:
        """q and solved come from the last solve, as in B4."""


class MBIE(VI):
    algo = "mbie"

    def __init__(self) -> None:
        super().__init__()
        self.q_opt = np.zeros(0)

    def optimistic_solve(self, tol: float = 1e-2, max_sweeps: int = 2000) -> dict:
        g, beta, vmax = self.gamma, self.kw["beta"], self.kw["vmax"]
        m = N_ACTIONS * self.n_cells
        sa, nxt, c = self._transitions()
        n = self.n[:m]
        safe = np.maximum(n, 1)
        r = np.where(n > 0, self.reward[:m] / safe + beta / np.sqrt(safe), vmax)
        w = g * c / safe[sa]
        q = np.full(m, vmax)
        q[:len(self.q_opt)] = self.q_opt[:m]
        delta, sweeps = np.inf, 0
        while delta >= tol and sweeps < max_sweeps:
            v = q.reshape(-1, N_ACTIONS).max(axis=1)
            new = np.where(n > 0, r + np.bincount(sa, weights=w * v[nxt], minlength=m), vmax)
            delta = float(np.abs(new - q).max(initial=0.0))
            q, sweeps = new, sweeps + 1
        self.q_opt = q
        return {"sweeps": sweeps, "delta": delta}

    def explore_action(self, s, eps, rng):
        if 2 * s + 1 >= len(self.q_opt):                # new since the last optimistic solve
            tried0, tried1 = self.n[2 * s] > 0, self.n[2 * s + 1] > 0
            return int(tried0) if tried0 != tried1 else int(rng.integers(N_ACTIONS))
        q0, q1 = self.q_opt[2 * s], self.q_opt[2 * s + 1]
        return int(rng.integers(N_ACTIONS)) if q0 == q1 else int(q1 > q0)

    def tick(self, step: int) -> None:
        if step % self.kw["optimistic_every"] == 0:
            self.optimistic_solve()

    def after_load(self) -> None:
        self.q_opt = np.zeros(0)
        self.optimistic_solve()


class PSweep(Base):
    algo = "psweep"

    def __init__(self) -> None:
        super().__init__()
        self.succ: dict[int, dict[int, int]] = {}
        self.pred: dict[int, set[int]] = {}

    def backup_value(self, sa: int) -> float:
        n = self.n[sa]
        mean_r = self.reward[sa] / n
        nx = self.succ.get(sa)
        if not nx:
            return mean_r
        return mean_r + self.gamma * sum(c * self.state_value(s2) for s2, c in nx.items()) / n

    def observe(self, s, a, r, s2) -> None:
        self.add(s, a, r, s2)
        self._ensure_q()
        sa = 2 * s + a
        if s2 is not None:
            d = self.succ.setdefault(sa, {})
            d[s2] = d.get(s2, 0) + 1
            self.pred.setdefault(s2, set()).add(sa)
        theta, heap = 1e-4, []
        p = abs(self.backup_value(sa) - self.q[sa])
        if p > theta:
            heapq.heappush(heap, (-p, sa))
        for _ in range(self.kw["backups"]):
            if not heap:
                break
            _, x = heapq.heappop(heap)
            self.q[x] = self.backup_value(x)
            for y in self.pred.get(x >> 1, ()):
                py = abs(self.backup_value(y) - self.q[y])
                if py > theta:
                    heapq.heappush(heap, (-py, y))

    def after_load(self) -> None:
        super().after_load()
        sa, nxt, c = self._transitions()
        for x, s2, k in zip(sa.tolist(), nxt.tolist(), c.tolist()):
            self.succ.setdefault(x, {})[s2] = k
            self.pred.setdefault(s2, set()).add(x)


class QLearn(Base):
    algo = "qlearn"

    def observe(self, s, a, r, s2) -> None:
        self.add(s, a, r, s2)
        self._ensure_q()
        sa = 2 * s + a
        target = r if s2 is None else r + self.gamma * self.state_value(s2)
        self.q[sa] += (target - self.q[sa]) / self.n[sa] ** 0.6


CLASSES = {"vi": VI, "mbie": MBIE, "psweep": PSweep, "qlearn": QLearn}


def make_table(algo: str, gamma: float, **kw) -> Base:
    return CLASSES[algo]().configure(gamma, **kw)


def load_table(algo: str, arrays, gamma: float, **kw) -> Base:
    t = CLASSES[algo].from_arrays(arrays).configure(gamma, **kw)
    t.after_load()
    return t
