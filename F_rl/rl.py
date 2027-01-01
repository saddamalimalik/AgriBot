"""Part F: tabular model-free (Q-learning, SARSA) and model-based (R-max style) RL against the hidden simulator.

The simulator is the true Part-E model but the agents only call env.step(); they never read probabilities.
State id s = (cell*(B+1)+battery)*2^K + mask (same as E_mdp.mdp.MDP.sidx).  Q tables are dicts s -> [6 floats]
(created lazily), so memory scales with visited states.
"""
from __future__ import annotations

import math
import random
from multiprocessing import get_context

import numpy as np
import scipy.sparse as sp

from common.orchard import Orchard
from E_mdp.mdp import MDP, cached_qstar

NA = 6
T_CRIT = {9: 2.262, 19: 2.093, 4: 2.776, 2: 4.303}


def ci95(x, axis=0):
    x = np.asarray(x, dtype=float)
    n = x.shape[axis]
    return T_CRIT.get(n - 1, 1.96) * x.std(axis=axis, ddof=1) / math.sqrt(n)


class Env:
    """Pure-python simulator of the harvesting MDP (same dynamics/rewards as E_mdp.mdp)."""

    def __init__(self, orch, B_max=15, mud_success=0.6, max_steps=200):
        self.o, self.B, self.M, self.nB = orch, B_max, 1 << orch.K, B_max + 1
        self.full, self.dock, self.max_steps = orch.full_mask, orch.dock, max_steps
        self.cost = [orch.leave_cost(i) for i in range(orch.n)]
        self.adj = [int(a) for a in orch.adj_mask]
        self.dests, self.cums = [], []
        for i in range(orch.n):
            dd, cc = [], []
            for a in range(4):
                outs = orch.move_dist(i, a, mud_success)
                c = np.cumsum([p for p, _ in outs]); c[-1] = 1.0
                dd.append([int(d) for _, d in outs]); cc.append(c.tolist())
            self.dests.append(dd); self.cums.append(cc)
        self.popc = [bin(x).count("1") for x in range(self.M)]
        self.rng = random.Random(0)

    def sid(self, cell, b, m):
        return (cell * self.nB + b) * self.M + m

    def reset(self):
        self.cell, self.b, self.m, self.t = self.dock, self.B, 0, 0
        return self.sid(self.cell, self.b, self.m)

    def step(self, a):
        """returns (s', reward, terminal, stranded, truncated)"""
        cell, b, m = self.cell, self.b, self.m
        if a < 4:
            c = self.cost[cell]
            u = self.rng.random()
            cs = self.cums[cell][a]
            k = 0
            while u > cs[k]:
                k += 1
            ncell = self.dests[cell][a][k]
            nb = b - c if b > c else 0
            nm, gain = m, 0
        elif a == 4:
            ncell, nb = cell, (b - 1 if b > 1 else 0)
            nm = m | self.adj[cell]
            gain = self.popc[nm] - self.popc[m]
        else:
            ncell, nm, gain = cell, m, 0
            nb = self.B if cell == self.dock else (b - 1 if b > 1 else 0)
        stranded = nb == 0 and ncell != self.dock
        success = nm == self.full and ncell == self.dock
        r = -1.0 + 25.0 * gain - (100.0 if stranded else 0.0) + (50.0 if success else 0.0)
        self.cell, self.b, self.m = ncell, nb, nm
        self.t += 1
        term = stranded or success
        return self.sid(ncell, nb, nm), r, term, stranded, (self.t >= self.max_steps and not term)


def greedy(q, rnd):
    mx = max(q)
    best = [i for i in range(NA) if q[i] >= mx - 1e-12]
    return best[0] if len(best) == 1 else rnd.choice(best)


def eps_at(ep, e0=1.0, tau=300.0, floor=0.02):
    return max(floor, e0 / (1.0 + ep / tau))


def run_model_free(cfg, algo, seed, episodes):
    """Q-learning ('q') or SARSA ('sarsa'); alpha_n = a0/(1+n/c)^w with w=0.75 (sum=inf, sum of squares<inf)."""
    env = Env(cfg["orch"], cfg["B"], cfg["p"], cfg["max_steps"])
    env.rng = random.Random(seed)
    rnd = random.Random(seed + 7)
    g = cfg["gamma"]
    Q, N = {}, {}
    ret_d, ret_u, strand, steps = [], [], [], []
    for ep in range(episodes):
        s = env.reset()
        eps = eps_at(ep)
        q = Q.setdefault(s, [0.0] * NA)
        a = rnd.randrange(NA) if rnd.random() < eps else greedy(q, rnd)
        gd, gu, disc, st, strd = 0.0, 0.0, 1.0, 0, False
        while True:
            s2, r, term, strd, trunc = env.step(a)
            gd += disc * r; gu += r; disc *= g; st += 1
            q2 = Q.setdefault(s2, [0.0] * NA)
            a2 = rnd.randrange(NA) if rnd.random() < eps else greedy(q2, rnd)
            if term:
                target = r
            elif algo == "q":
                target = r + g * max(q2)
            else:
                target = r + g * q2[a2]
            key = s * NA + a
            n = N.get(key, 0); N[key] = n + 1
            alpha = 0.5 / (1.0 + n / 20.0) ** 0.75
            q[a] += alpha * (target - q[a])
            if term or trunc:
                break
            s, q, a = s2, q2, a2
        ret_d.append(gd); ret_u.append(gu); strand.append(1.0 if strd else 0.0); steps.append(st)
    return dict(ret_d=ret_d, ret_u=ret_u, strand=strand, steps=steps, Q=Q, N=N)


def plan(known, counts, rsum, nsa, term_states, g, Vopt, V_prev, iters=400, tol=1e-4):
    """Value iteration on the estimated model: known (s,a) use R_hat + g*sum P_hat V ; unknown pairs are worth Vopt."""
    ids = {}
    def nid(s):
        i = ids.get(s)
        if i is None:
            i = len(ids); ids[s] = i
        return i
    rows, cols, vals = [[] for _ in range(NA)], [[] for _ in range(NA)], [[] for _ in range(NA)]
    rhat = [[] for _ in range(NA)]
    krow = [[] for _ in range(NA)]
    for (s, a) in known:
        i = nid(s)
        n = nsa[(s, a)]
        krow[a].append(i); rhat[a].append(rsum[(s, a)] / n)
        for s2, c in counts[(s, a)].items():
            j = nid(s2)
            rows[a].append(i); cols[a].append(j); vals[a].append(c / n)
    nn = len(ids)
    Pm = [sp.csr_matrix((vals[a], (rows[a], cols[a])), shape=(nn, nn)) for a in range(NA)]
    krow = [np.array(k, dtype=int) for k in krow]
    rh = [np.array(r) for r in rhat]
    terminal = np.zeros(nn, dtype=bool)
    for s in term_states:
        if s in ids:
            terminal[ids[s]] = True
    V = np.full(nn, float(Vopt))
    for s, i in ids.items():
        if s in V_prev:
            V[i] = V_prev[s]
    V[terminal] = 0.0
    for _ in range(iters):
        Qm = np.full((NA, nn), float(Vopt))
        for a in range(NA):
            if len(krow[a]):
                Qm[a, krow[a]] = rh[a] + g * (Pm[a] @ V)[krow[a]]
        Vn = Qm.max(0)
        Vn[terminal] = 0.0
        d = np.abs(Vn - V).max()
        V = Vn
        if d < tol:
            break
    Qm = np.full((NA, nn), float(Vopt))
    for a in range(NA):
        if len(krow[a]):
            Qm[a, krow[a]] = rh[a] + g * (Pm[a] @ V)[krow[a]]
    Qm[:, terminal] = 0.0
    return {s: Qm[:, i].tolist() for s, i in ids.items()}, {s: float(V[i]) for s, i in ids.items()}


def run_model_based(cfg, seed, episodes, m_thresh=5, replan_every=500):
    """R-max style learner.  Full value iteration on the estimated model every `replan_every` episodes.  Between two
    plans, a pair that reaches m visits immediately gets a single one-step backup with its estimated model; without
    it the stale plan would keep the optimistic value Vopt and repeat the same pair for the rest of the block."""
    env = Env(cfg["orch"], cfg["B"], cfg["p"], cfg["max_steps"])
    env.rng = random.Random(seed)
    rnd = random.Random(seed + 7)
    g = cfg["gamma"]
    Vopt = 25.0 * cfg["orch"].K + 50.0
    counts, rsum, nsa, known, term_states = {}, {}, {}, set(), set()
    Qp, Vp = {}, {}
    ret_d, ret_u, strand, steps = [], [], [], []
    for ep in range(episodes):
        if ep % replan_every == 0 and nsa:
            Qp, Vp = plan(known, counts, rsum, nsa, term_states, g, Vopt, Vp)
        s = env.reset()
        gd, gu, disc, st, strd = 0.0, 0.0, 1.0, 0, False
        while True:
            q = Qp.setdefault(s, [Vopt] * NA)
            a = greedy(q, rnd)
            s2, r, term, strd, trunc = env.step(a)
            gd += disc * r; gu += r; disc *= g; st += 1
            if term:
                term_states.add(s2)
            key = (s, a)
            d = counts.setdefault(key, {})
            d[s2] = d.get(s2, 0) + 1
            n = nsa[key] = nsa.get(key, 0) + 1
            rsum[key] = rsum.get(key, 0.0) + r
            if n == m_thresh:
                known.add(key)
                q[a] = rsum[key] / n + g * sum(c / n * (0.0 if j in term_states else Vp.get(j, Vopt)) for j, c in d.items())
                Vp[s] = max(q)
            if term or trunc:
                break
            s = s2
        ret_d.append(gd); ret_u.append(gu); strand.append(1.0 if strd else 0.0); steps.append(st)
    Qp, Vp = plan(known, counts, rsum, nsa, term_states, g, Vopt, Vp)
    return dict(ret_d=ret_d, ret_u=ret_u, strand=strand, steps=steps, Q=Qp, N={s * NA + a: v for (s, a), v in nsa.items()})


# ----------------------------------------------------------- evaluation
def reference(cfg):
    """Q*, V*, and the evaluation set (states reachable under pi*) for the config."""
    m, Q, V = cached_qstar(cfg["orch"], cfg["B"], cfg["p"], cfg["gamma"])
    pi = Q.argmax(0)
    seen, _ = m.reachable(pi)
    ref = np.where(seen & ~m.terminal)[0]
    return m, np.ascontiguousarray(Q.T), V, ref


def near_mud_states(m, low=5):
    """Non-terminal states on a mud cell or next to one, with battery <= low."""
    o = m.o
    near = o.is_mud | o.is_mud[o.nbr].any(1)
    s = np.arange(m.nS)
    c, b, _ = m.decode(s)
    return s[near[c] & (b <= low) & ~m.terminal]


def metrics(res, ref_info, default):
    """Compare a learned table with Q*.  Unvisited entries keep `default` (the learner's initial value)."""
    m, Qs, Vs, ref = ref_info
    Q = np.full((m.nS, NA), float(default))
    ids = np.fromiter(res["Q"].keys(), dtype=int)
    Q[ids] = np.array(list(res["Q"].values()))
    N = np.zeros(m.nS * NA)
    N[np.fromiter(res["N"].keys(), dtype=int)] = np.fromiter(res["N"].values(), dtype=float)
    N = N.reshape(m.nS, NA)
    vis = np.where((N.sum(1) > 0) & ~m.terminal)[0]                 # states the learner acted in
    pi = Q.argmax(1)
    ok = Qs[np.arange(m.nS), pi] >= Vs - 1e-6                       # tie-aware agreement with pi*
    err = np.abs(Q - Qs)
    d = np.zeros(m.nS)                                              # exact P(strand within one 200-step episode), greedy policy
    d[m.start] = 1.0
    PT = m.policy_matrix(pi).T.tocsr()
    for _ in range(200):
        d = PT @ d
    v_greedy = m.evaluate_policy(pi, tol=1e-8)[m.start]
    nm = near_mud_states(m)
    return dict(err_ref=err[ref].max(), err_vis=err[vis].max(), err_greedy_ref=np.abs(Q[ref].max(1) - Vs[ref]).max(),
                match_ref=ok[ref].mean(), match_vis=ok[vis].mean(), n_vis=len(vis), unvisited=float((N[ref].sum(1) == 0).mean()),
                v_greedy=v_greedy, strand_greedy=d[m.stranded].sum(),
                mudQ=Q[nm].astype(np.float32), mudN=N[nm].sum(1).astype(np.float32))


_CTX = {}


def _job(args):
    algo, seed, episodes, kw = args
    cfg = _CTX["cfg"]
    if algo == "mb":
        res = run_model_based(cfg, seed, episodes, **kw)
    else:
        res = run_model_free(cfg, algo, seed, episodes)
    out = metrics(res, _CTX["ref"], 25.0 * cfg["orch"].K + 50.0 if algo == "mb" else 0.0)
    out.update(ret_d=np.array(res["ret_d"]), ret_u=np.array(res["ret_u"]), strand=np.array(res["strand"]), steps=np.array(res["steps"]),
               algo=algo, seed=seed)
    return out


def run_parallel(cfg, jobs, ref_info, procs=None):
    _CTX["cfg"], _CTX["ref"] = cfg, ref_info
    ctx = get_context("fork")
    with ctx.Pool(procs) as pool:
        return pool.map(_job, jobs, chunksize=1)


def make_cfg(map_path, bmax, p, gamma, max_steps=None):
    o = Orchard.from_file(map_path)
    return dict(orch=o, B=bmax, p=p, gamma=gamma, max_steps=max_steps or max(200, 4 * bmax))
