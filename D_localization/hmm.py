"""Part D: HMM localisation on the orchard grid (hidden state = cell).

  forward filter   B_{t+1}(s') ∝ P(o_{t+1}|s') Σ_s P(s'|s,a_t) B_t(s)
  Viterbi          δ_{t}(s') = P(o_t|s') max_s δ_{t-1}(s) P(s'|s,a_t)
  particle filter  systematic resampling, optional random-particle injection (augmented MCL)
Observation o_0 arrives before any action; a_t is executed between o_{t-1} and o_t.
"""
from __future__ import annotations

import csv

import numpy as np

from common.orchard import Orchard, Sensor, ACTIONS


class HMM:
    def __init__(self, orch: Orchard, sensor: Sensor | None = None, mud_success=0.6, floor=0.0):
        self.o = orch
        self.s = sensor or Sensor(orch)
        self.n = orch.n
        self.floor = floor                                             # sensor-failure probability (0 = brief's model)
        self.T = orch.transition_tensor(mud_success)                   # (6, n, n)
        # compact sampling tables: up to 4 outcomes per (action, cell)
        self.nxt = np.zeros((6, self.n, 4), dtype=int)
        self.cum = np.ones((6, self.n, 4))
        for a in range(6):
            for i in range(self.n):
                if a < 4:
                    outs = orch.move_dist(i, a)
                else:
                    outs = [(1.0, i)]
                outs = outs + [(0.0, outs[0][1])] * (4 - len(outs))
                self.nxt[a, i] = [d for _, d in outs]
                c = np.cumsum([p for p, _ in outs])
                c[-1] = 1.0
                self.cum[a, i] = c
        self.xy = np.array(orch.cells, dtype=float)
        self.uniform = np.full(self.n, 1.0 / self.n)

    # ------------------------------------------------------------ helpers
    def lik(self, o):
        return (1 - self.floor) * self.s.likelihood(tuple(o)) + self.floor / 45      # 9 counts x 5 bands

    def step(self, b, a, o):
        """One forward-filter step; returns (new belief, normaliser P(o | history, a))."""
        pred = b @ self.T[a]
        post = pred * self.lik(o)
        z = post.sum()
        if z <= 0 or not np.isfinite(z):               # o is impossible under the belief (0/0): restart from uniform
            return self.uniform * self.lik(o) / (self.uniform * self.lik(o)).sum(), 0.0
        return post / z, z

    def filter(self, actions, obs):
        """Beliefs B_0..B_T as an array (T+1, n).  B_0 = uniform prior corrected by the observation at t = 0."""
        assert len(obs) == len(actions) + 1
        self.resets = []                                                # steps where the belief lost all support
        b = self.uniform * self.lik(obs[0])
        b /= b.sum()
        out = [b]
        for t, (a, o) in enumerate(zip(actions, obs[1:]), 1):
            b, z = self.step(b, a, o)
            if z == 0.0:
                self.resets.append(t)
            out.append(b)
        return np.array(out)

    def viterbi(self, actions, obs):
        """Most likely state sequence s_0..s_T given a_1..a_T, o_0..o_T (uniform prior on s_0).
        Returns (path of length T+1, log joint probability of path and observations)."""
        with np.errstate(divide="ignore"):
            logT, logO = np.log(self.T), [np.log(self.lik(o)) for o in obs]
        delta = np.log(self.uniform) + logO[0]
        back = []
        for a, lo in zip(actions, logO[1:]):
            cand = delta[:, None] + logT[a]                              # (s, s')
            back.append(cand.argmax(0))
            delta = cand.max(0) + lo
        path = [int(delta.argmax())]
        for bp in reversed(back):
            path.append(int(bp[path[-1]]))
        return path[::-1], float(delta.max())

    def path_loglik(self, path, actions, obs):
        """log P(s_0..s_T, o_0..o_T | a_1..a_T) of a given path."""
        with np.errstate(divide="ignore"):
            tot = np.log(self.uniform[path[0]]) + np.log(self.lik(obs[0])[path[0]])
            for t, a in enumerate(actions, 1):
                tot += np.log(self.T[a, path[t - 1], path[t]]) + np.log(self.lik(obs[t])[path[t]])
        return float(tot)

    # ----------------------------------------------------- particle filter
    def _weigh_resample(self, parts, o, rng):
        """Weight by P(o|s), estimate the belief from the weighted particles, then resample systematically."""
        N = len(parts)
        w = self.lik(o)[parts]
        w_avg = float(w.mean())
        w = w / w.sum() if w_avg > 0 else np.full(N, 1.0 / N)            # no particle explains o: keep them all
        hist = np.bincount(parts, weights=w, minlength=self.n)
        pos = (rng.random() + np.arange(N)) / N
        parts = parts[np.minimum(np.searchsorted(np.cumsum(w), pos), N - 1)]
        return parts, hist, w_avg

    def particle_filter(self, actions, obs, N, rng, augmented=False, a_slow=0.01, a_fast=0.3):
        """Returns belief estimates (T+1, n) and the injection probability used at each step.
        augmented=True: p_inject = max(0, 1 - w_fast/w_slow), w_* = running means of the average likelihood."""
        parts = rng.integers(self.n, size=N)
        hist, inj = [], []
        self.dead = []                                                   # steps where every particle had weight 0
        w_slow = w_fast = None
        for t, o in enumerate(obs):
            if t > 0:                                                    # motion update
                a = actions[t - 1]
                k = (rng.random(N)[:, None] > self.cum[a, parts][:, :3]).sum(1)
                parts = self.nxt[a, parts, k]
            parts, h, w_avg = self._weigh_resample(parts, o, rng)
            if w_avg == 0:
                self.dead.append(t)
            p = 0.0
            if augmented:
                w_slow = w_avg if t == 0 else w_slow + a_slow * (w_avg - w_slow)
                w_fast = w_avg if t == 0 else w_fast + a_fast * (w_avg - w_fast)
                p = max(0.0, 1.0 - w_fast / max(w_slow, 1e-300))
                m = rng.random(N) < p
                parts[m] = rng.integers(self.n, size=int(m.sum()))
            hist.append(h)
            inj.append(p)
        return np.array(hist), np.array(inj)

    # -------------------------------------------------------------- metrics
    def expected_error(self, b, true_cell):
        d = np.linalg.norm(self.xy - self.xy[true_cell], axis=1)
        return float(b @ d)

    def entropy_bits(self, b):
        p = b[b > 0]
        return float(-(p * np.log2(p)).sum())


def tv(p, q):
    return 0.5 * float(np.abs(p - q).sum())


# ----------------------------------------------------------------- run logs
def load_run(path, orch):
    """Official CSV: t, action, trunk_count, band, true_row, true_col, note.
    Row t = 0 has an observation but no action, so len(obs) = len(true) = len(actions) + 1.
    `true` and `kidnap` are for scoring only and are never passed to a filter."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["t"]) for r in rows] == list(range(len(rows))) and rows[0]["action"] == ""
    kid = [int(r["t"]) for r in rows if "kidnap" in (r["note"] or "")]
    return dict(actions=[ACTIONS.index(r["action"]) for r in rows[1:]],
                obs=[(int(r["trunk_count"]), int(r["band"])) for r in rows],
                true=[int(orch.cell_id[int(r["true_row"]), int(r["true_col"])]) for r in rows],
                kidnap=kid[0] if kid else None)
