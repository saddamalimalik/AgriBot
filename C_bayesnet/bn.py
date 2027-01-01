"""Part C: discrete Bayes net toolkit (no external inference library).

* Network       : CPTs loaded from JSON, joint tensor, parameter counts
* d-separation  : Bayes-ball / reachability algorithm + path explanation
* inference     : enumeration, variable elimination (several elimination orders)
* sampling      : prior, rejection, likelihood weighting, Gibbs (vectorised numpy where possible)
* learning      : counting with Laplace smoothing, KL divergence to the true CPTs
"""
from __future__ import annotations

import json
import string
import time
from itertools import product
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ factors
class Factor:
    def __init__(self, vars_, table):
        self.vars = list(vars_)
        self.table = np.asarray(table, dtype=float)
        assert self.table.ndim == len(self.vars)

    @property
    def size(self):
        return self.table.size

    def restrict(self, var, idx):
        if var not in self.vars:
            return self
        ax = self.vars.index(var)
        return Factor([v for v in self.vars if v != var], np.take(self.table, idx, axis=ax))

    def sum_out(self, var):
        ax = self.vars.index(var)
        return Factor([v for v in self.vars if v != var], self.table.sum(axis=ax))

    def normalize(self):
        return Factor(self.vars, self.table / self.table.sum())


def multiply(fs):
    """Product of factors (einsum over the union of their scopes)."""
    allv = []
    for f in fs:
        for v in f.vars:
            if v not in allv:
                allv.append(v)
    letters = {v: string.ascii_lowercase[i] for i, v in enumerate(allv)}
    sub = ",".join("".join(letters[v] for v in f.vars) for f in fs)
    out = "".join(letters[v] for v in allv)
    return Factor(allv, np.einsum(f"{sub}->{out}", *[f.table for f in fs]))


# ------------------------------------------------------------------ network
class BN:
    def __init__(self, spec):
        self.names = list(spec["variables"])                 # topological order as written
        self.values = spec["variables"]
        self.parents = spec["parents"]
        self.card = {v: len(self.values[v]) for v in self.names}
        self.children = {v: [c for c in self.names if v in self.parents[c]] for v in self.names}
        self.cpt = {}
        for v in self.names:
            t = np.full([self.card[p] for p in self.parents[v]] + [self.card[v]], np.nan)
            for row in spec["cpts"][v]:
                idx = tuple(self.values[p].index(x) for p, x in zip(self.parents[v], row["parents"]))
                t[idx] = [row["probs"][x] for x in self.values[v]]
            assert np.allclose(t.sum(-1), 1), f"CPT of {v} is incomplete or does not sum to 1"
            self.cpt[v] = t
        self.spec = spec

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def idx(self, var, val):
        return self.values[var].index(val)

    def factor(self, v):
        return Factor(self.parents[v] + [v], self.cpt[v])

    # --- counts -----------------------------------------------------------
    def n_params(self):
        return sum(int(np.prod([self.card[p] for p in self.parents[v]] or [1])) * (self.card[v] - 1) for v in self.names)

    def n_joint_params(self):
        return int(np.prod([self.card[v] for v in self.names])) - 1

    # --- joint --------------------------------------------------------------
    def joint(self):
        """Full joint as an ndarray with axes in self.names order."""
        if not hasattr(self, "_joint"):
            f = multiply([self.factor(v) for v in self.names])
            order = [f.vars.index(v) for v in self.names]
            self._joint = np.transpose(f.table, order)
        return self._joint

    # --- d-separation (Bayes-ball / reachability) ---------------------------
    def ancestors_of(self, Z):
        A, stack = set(), list(Z)
        while stack:
            x = stack.pop()
            if x not in A:
                A.add(x)
                stack.extend(self.parents[x])
        return A

    def reachable(self, X, Z):
        """Nodes reachable from X by an active trail given Z, with a predecessor map for path recovery."""
        Z = set(Z)
        A = self.ancestors_of(Z)
        start = (X, "up")
        pred = {start: None}
        Lq = [start]
        R = set()
        while Lq:
            node = Lq.pop(0)
            y, d = node
            if y not in Z:
                R.add(y)
            nxt = []
            if d == "up" and y not in Z:
                nxt += [(p, "up") for p in self.parents[y]] + [(c, "down") for c in self.children[y]]
            elif d == "down":
                if y not in Z:
                    nxt += [(c, "down") for c in self.children[y]]
                if y in A:
                    nxt += [(p, "up") for p in self.parents[y]]
            for m in nxt:
                if m not in pred:
                    pred[m] = node
                    Lq.append(m)
        return R, pred

    def d_separated(self, X, Y, Z):
        R, pred = self.reachable(X, Z)
        if Y not in R:
            return True, None
        # recover an active path
        node = next(n for n in pred if n[0] == Y and Y not in Z)
        path = []
        while node is not None:
            path.append(node[0])
            node = pred[node]
        return False, path[::-1]

    def explain(self, X, Y, Z):
        """All simple undirected paths X..Y with a verdict (active / blocked at node ...)."""
        Z = set(Z)
        A = self.ancestors_of(Z)
        nb = {v: set(self.parents[v]) | set(self.children[v]) for v in self.names}
        out = []

        def rec(path):
            u = path[-1]
            if u == Y:
                out.append(list(path))
                return
            for w in nb[u]:
                if w not in path:
                    rec(path + [w])

        rec([X])
        res = []
        for p in out:
            why = None
            for a, b, c in zip(p, p[1:], p[2:]):
                collider = b in self.children[a] and b in self.children[c]
                if collider:
                    if b not in A:
                        why = f"blocked at collider {b} (neither {b} nor a descendant is observed)"
                        break
                elif b in Z:
                    why = f"blocked at observed non-collider {b}"
                    break
            res.append((p, why or "ACTIVE"))
        return res

    # --- exact inference --------------------------------------------------------
    def enumerate_query(self, query, evidence):
        """Posterior over `query` (list of vars) by summing the product of CPT entries over all hidden assignments."""
        hidden = [v for v in self.names if v not in query and v not in evidence]
        out = np.zeros([self.card[q] for q in query])
        for qv in product(*[range(self.card[q]) for q in query]):
            asg = dict(evidence_idx(self, evidence))
            asg.update(dict(zip(query, qv)))
            tot = 0.0
            for hv in product(*[range(self.card[h]) for h in hidden]):
                asg.update(dict(zip(hidden, hv)))
                p = 1.0
                for v in self.names:
                    p *= self.cpt[v][tuple(asg[q] for q in self.parents[v]) + (asg[v],)]
                tot += p
            out[qv] = tot
        return out / out.sum()

    def elimination_order(self, hidden, factors, heuristic):
        """Return a list of hidden vars in elimination order (greedy for the dynamic heuristics)."""
        if heuristic == "topological":
            return [v for v in self.names if v in hidden]
        if heuristic == "reverse-topological":
            return [v for v in self.names[::-1] if v in hidden]
        scopes = [set(f.vars) for f in factors]
        order, remaining = [], set(hidden)
        while remaining:
            best, bk = None, None
            for v in sorted(remaining):
                nbrs = set().union(*[s for s in scopes if v in s]) - {v}
                if heuristic == "min-degree":
                    k = len(nbrs)
                elif heuristic == "min-size":
                    k = int(np.prod([self.card[u] for u in nbrs] or [1]))
                elif heuristic == "min-fill":
                    # edges to add between neighbours (interaction graph of current scopes)
                    adj = {u: set() for u in nbrs}
                    for s in scopes:
                        for u in s & nbrs:
                            adj[u] |= (s & nbrs) - {u}
                    k = sum(1 for a in nbrs for b in nbrs if a < b and b not in adj[a])
                else:
                    raise ValueError(heuristic)
                if bk is None or k < bk:
                    best, bk = v, k
            nb = set().union(*[s for s in scopes if best in s]) - {best}
            scopes = [s for s in scopes if best not in s] + [nb]
            order.append(best)
            remaining.discard(best)
        return order

    def variable_elimination(self, query, evidence, heuristic="min-fill"):
        """Returns (posterior ndarray over `query`, stats dict(max_factor, t_order, t_elim, order))."""
        t0 = time.perf_counter()
        factors = []
        for v in self.names:
            f = self.factor(v)
            for e, val in evidence.items():
                f = f.restrict(e, self.idx(e, val))
            factors.append(f)
        hidden = [v for v in self.names if v not in query and v not in evidence]
        t1 = time.perf_counter()
        order = self.elimination_order(hidden, factors, heuristic)
        t_order = time.perf_counter() - t1
        max_f = max(f.size for f in factors)
        for v in order:
            rel = [f for f in factors if v in f.vars]
            factors = [f for f in factors if v not in f.vars]
            prod = multiply(rel)
            max_f = max(max_f, prod.size)
            factors.append(prod.sum_out(v))
        res = multiply(factors).normalize()
        order_axes = [res.vars.index(q) for q in query]
        post = np.transpose(res.table, order_axes)
        return post, dict(max_factor=max_f, t_order=t_order, t_elim=time.perf_counter() - t0 - t_order, order=order)

    # --- sampling -----------------------------------------------------------------
    def _draw(self, v, parent_vals, u):
        """Vectorised draw of v given parent value arrays and uniforms u."""
        t = self.cpt[v]
        probs = t[tuple(parent_vals)] if self.parents[v] else np.broadcast_to(t, (len(u), t.shape[-1]))
        return (u[:, None] > np.cumsum(probs, axis=1)[:, :-1]).sum(1).astype(np.int8)

    def prior_samples(self, N, rng):
        s = {}
        for v in self.names:
            s[v] = self._draw(v, [s[p] for p in self.parents[v]], rng.random(N))
        return s

    def likelihood_weighting(self, N, evidence, rng):
        s, w = {}, np.ones(N)
        for v in self.names:
            pv = [s[p] for p in self.parents[v]]
            if v in evidence:
                k = self.idx(v, evidence[v])
                s[v] = np.full(N, k, dtype=np.int8)
                t = self.cpt[v]
                w *= t[tuple(pv) + (k,)] if pv else t[k]
            else:
                s[v] = self._draw(v, pv, rng.random(N))
        return s, w

    def gibbs_trace(self, query, evidence, N, rng, burn=200):
        """Random-scan Gibbs chain; returns array of the query variable's value after each step."""
        J = self.joint()
        shape = J.shape
        strides = [int(np.prod(shape[i + 1:])) for i in range(len(shape))]
        Jf = J.ravel().tolist()
        names = self.names
        ev = {names.index(k): self.idx(k, v) for k, v in evidence.items()}
        free = [i for i in range(len(names)) if i not in ev]
        qi = names.index(query)
        state = [ev.get(i, int(rng.integers(shape[i]))) for i in range(len(names))]
        idx = sum(s * st for s, st in zip(state, strides))
        # make sure initial state has positive probability
        while Jf[idx] == 0:
            for i in free:
                state[i] = int(rng.integers(shape[i]))
            idx = sum(s * st for s, st in zip(state, strides))
        total = N + burn
        pick = rng.integers(len(free), size=total).tolist()
        us = rng.random(total).tolist()
        fr = [(i, strides[i], shape[i]) for i in free]
        trace = [0] * total
        sq, cq = strides[qi], shape[qi]
        for t in range(total):
            i, st, c = fr[pick[t]]
            x = (idx // st) % c
            base = idx - x * st
            if c == 2:
                w0, w1 = Jf[base], Jf[base + st]
                x = 0 if us[t] * (w0 + w1) < w0 else 1
            else:
                w0, w1, w2 = Jf[base], Jf[base + st], Jf[base + 2 * st]
                r = us[t] * (w0 + w1 + w2)
                x = 0 if r < w0 else (1 if r < w0 + w1 else 2)
            idx = base + x * st
            trace[t] = (idx // sq) % cq
        return np.array(trace[burn:], dtype=np.int8)

    # --- learning -----------------------------------------------------------------
    def learn_cpts(self, data, n, alpha=1.0):
        """Maximum-likelihood counts with Laplace smoothing from the first n rows of `data`
        (dict var -> int array)."""
        out = {}
        for v in self.names:
            ps = self.parents[v]
            shape = [self.card[p] for p in ps] + [self.card[v]]
            cnt = np.zeros(shape)
            idx = tuple(data[p][:n] for p in ps) + (data[v][:n],)
            np.add.at(cnt, idx, 1)
            cnt += alpha
            out[v] = cnt / cnt.sum(-1, keepdims=True)
        return out


def evidence_idx(bn, evidence):
    return {k: bn.idx(k, v) for k, v in evidence.items()}


def kl_cpt(true, est):
    """Mean over parent configurations of KL(true || est)."""
    t = true.reshape(-1, true.shape[-1])
    e = est.reshape(-1, est.shape[-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.where(t > 0, t * np.log(t / e), 0.0).sum(1)
    return kl
