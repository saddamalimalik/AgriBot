"""Part E: the harvesting MDP on (cell, battery, harvested-bitmask) with sparse transition matrices.

State index  s = (cell * (B+1) + battery) * 2^K + mask        (cell = navigable-cell index 0..n-1)
Actions      N S E W HARVEST CHARGE
Transitions  move : cost c = 1 (free) / 2 (mud) battery, outcomes from Orchard.move_dist (slip model);
                    battery' = max(b - c, 0)
             HARVEST : battery - 1, mask |= trees adjacent to the cell (deterministic)
             CHARGE  : at dock battery := B_max, elsewhere a wasted step costing 1 battery
Terminal     stranded : battery == 0 and cell != dock                       (reward -100 on entry)
             success  : mask == full and cell == dock                        (reward +50 on entry)
             terminal states are absorbing with reward 0 (V = 0)
Reward       every step -1, +25 per newly harvested tree, -100 stranded, +50 success.
"""
from __future__ import annotations

import time
import zlib

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from common.orchard import Orchard, A_N, A_S, A_E, A_W, A_HARVEST, A_CHARGE

NA = 6


class MDP:
    def __init__(self, orch: Orchard, B_max=15, mud_success=0.6, gamma=0.95):
        self.o = orch
        self.Bmax = B_max
        self.mud_success = mud_success
        self.gamma = gamma
        self.K = orch.K
        self.M = 1 << orch.K
        self.nB = B_max + 1
        self.n = orch.n
        self.per_cell = self.nB * self.M
        self.nS = self.n * self.per_cell
        self.full = orch.full_mask
        self._build()

    # ------------------------------------------------------------ indexing
    def sidx(self, cell, b, m):
        return (cell * self.nB + b) * self.M + m

    def decode(self, s):
        m = s % self.M
        t = s // self.M
        return t // self.nB, t % self.nB, m

    @property
    def start(self):
        return self.sidx(self.o.dock, self.Bmax, 0)

    # --------------------------------------------------------------- build
    def _build(self):
        o, B, M = self.o, self.Bmax, self.M
        loc = np.arange(self.per_cell)
        b_loc, m_loc = loc // M, loc % M
        popc = np.array([bin(x).count("1") for x in range(M)])
        rows_all = [[] for _ in range(NA)]
        cols_all = [[] for _ in range(NA)]
        data_all = [[] for _ in range(NA)]
        R = np.zeros((NA, self.nS))
        term = np.zeros(self.nS, dtype=bool)
        strand_mask = np.zeros(self.nS, dtype=bool)
        for i in range(self.n):
            base = i * self.per_cell
            st = base + loc
            is_dock = i == o.dock
            t_strand = (b_loc == 0) & (not is_dock)
            t_succ = (m_loc == self.full) & is_dock
            t_loc = t_strand | t_succ
            term[st[t_loc]] = True
            strand_mask[st[t_strand]] = True
            nt = ~t_loc
            for a in range(NA):
                # terminal states: absorbing self loop
                rows_all[a].append(st[t_loc]); cols_all[a].append(st[t_loc]); data_all[a].append(np.ones(t_loc.sum()))
                if a < 4:
                    c = o.leave_cost(i)
                    outs = o.move_dist(i, a, self.mud_success)
                    nb = np.maximum(b_loc - c, 0)
                    nm = m_loc
                    gain = np.zeros(self.per_cell)
                    dests = [(p, d) for p, d in outs]
                elif a == A_HARVEST:
                    nb = np.maximum(b_loc - 1, 0)
                    nm = m_loc | o.adj_mask[i]
                    gain = (popc[nm] - popc[m_loc]).astype(float)
                    dests = [(1.0, i)]
                else:
                    nb = np.full(self.per_cell, B) if is_dock else np.maximum(b_loc - 1, 0)
                    nm = m_loc
                    gain = np.zeros(self.per_cell)
                    dests = [(1.0, i)]
                for p, d in dests:
                    d_dock = d == o.dock
                    stranded = (nb == 0) & (not d_dock)
                    success = (nm == self.full) & d_dock
                    r = -1.0 - 100.0 * stranded + 50.0 * success + 25.0 * gain
                    nxt = d * self.per_cell + nb * M + nm
                    rows_all[a].append(st[nt]); cols_all[a].append(nxt[nt]); data_all[a].append(np.full(nt.sum(), p))
                    R[a, st[nt]] += p * r[nt]
        self.P = []
        for a in range(NA):
            r = np.concatenate(rows_all[a]); c = np.concatenate(cols_all[a]); d = np.concatenate(data_all[a])
            self.P.append(sp.csr_matrix((d, (r, c)), shape=(self.nS, self.nS)))
        self.R = R
        self.terminal = term
        self.stranded = strand_mask
        self.success = term & ~strand_mask

    # ----------------------------------------------------------- planning
    def q_from_v(self, V, gamma=None):
        g = self.gamma if gamma is None else gamma
        return np.stack([self.R[a] + g * (self.P[a] @ V) for a in range(NA)])

    def value_iteration(self, tol=1e-9, max_iter=100000, V0=None, record=None):
        """Returns V, policy, iterations, seconds.  `record` : list of iteration numbers whose V is stored."""
        t0 = time.perf_counter()
        V = np.zeros(self.nS) if V0 is None else V0.copy()
        snaps = {}
        for it in range(1, max_iter + 1):
            Q = self.q_from_v(V)
            Vn = Q.max(0)
            err = np.abs(Vn - V).max()
            V = Vn
            if record and it in record:
                snaps[it] = V.copy()
            if err < tol:
                break
        pi = self.q_from_v(V).argmax(0)
        return V, pi, it, time.perf_counter() - t0, snaps

    def policy_matrix(self, pi):
        # build row-wise: stack selected rows then permute back
        blocks, order = [], []
        for a in range(NA):
            idx = np.where(pi == a)[0]
            if len(idx):
                blocks.append(self.P[a][idx]); order.append(idx)
        M = sp.vstack(blocks).tocsr()
        perm = np.concatenate(order)
        inv = np.empty_like(perm); inv[perm] = np.arange(len(perm))
        return M[inv]

    def policy_reward(self, pi):
        return self.R[pi, np.arange(self.nS)]

    def evaluate_policy(self, pi, gamma=None, exact=True, tol=1e-12):
        g = self.gamma if gamma is None else gamma
        if exact and self.nS > 80000:      # sparse LU fill-in is too slow on large state spaces -> iterate to tol
            exact = False
        Ppi = self.policy_matrix(pi)
        r = self.policy_reward(pi)
        if exact:
            A = (sp.identity(self.nS, format="csc") - g * Ppi).tocsc()
            return spla.spsolve(A, r)
        V = np.zeros(self.nS)
        while True:
            Vn = r + g * (Ppi @ V)
            if np.abs(Vn - V).max() < tol:
                return Vn
            V = Vn

    def policy_iteration(self, exact=True, max_iter=200):
        t0 = time.perf_counter()
        pi = self.q_from_v(np.zeros(self.nS)).argmax(0)
        for it in range(1, max_iter + 1):
            V = self.evaluate_policy(pi, exact=exact)
            Q = self.q_from_v(V)
            new = Q.argmax(0)
            # keep old action when it is (numerically) tied to avoid cycling
            keep = Q[pi, np.arange(self.nS)] >= Q.max(0) - 1e-9
            new = np.where(keep, pi, new)
            if np.array_equal(new, pi):
                break
            pi = new
        return V, pi, it, time.perf_counter() - t0

    # ------------------------------------------------------- stranding prob
    def reachable(self, pi, start=None):
        Ppi = self.policy_matrix(pi)
        seen = np.zeros(self.nS, dtype=bool)
        frontier = np.array([self.start if start is None else start])
        seen[frontier] = True
        while len(frontier):
            nxt = np.unique(Ppi[frontier].indices)
            nxt = nxt[~seen[nxt]]
            seen[nxt] = True
            frontier = nxt
        return seen, Ppi

    def _can_reach(self, Ppi, targets, within):
        """Boolean mask: states in `within` from which some state in `targets` is reachable (reverse BFS)."""
        PT = Ppi.T.tocsr()
        good = targets.copy()
        frontier = np.where(targets)[0]
        while len(frontier):
            prev = np.unique(PT[frontier].indices)
            prev = prev[within[prev] & ~good[prev]]
            good[prev] = True
            frontier = prev
        return good

    def stranding_probability(self, pi, start=None):
        """Exact P(stranded) from every reachable state by solving the absorbing chain (I - Q) p = b.
        States that can never reach a stranded state (e.g. a policy that idles forever on the dock) get p = 0;
        restricting the system to states that can reach stranding keeps (I - Q) non-singular."""
        seen, Ppi = self.reachable(pi, start)
        live = seen & ~self.terminal
        reach_s = self._can_reach(Ppi, self.stranded, seen)
        trans = np.where(live & reach_s)[0]
        Q = Ppi[trans][:, trans]
        b = np.asarray(Ppi[trans][:, np.where(self.stranded)[0]].sum(1)).ravel()
        A = (sp.identity(len(trans), format="csc") - Q).tocsc()
        p = spla.spsolve(A, b)
        out = np.zeros(self.nS)
        out[trans] = p
        out[self.stranded] = 1.0
        return out, seen

    def success_probability(self, pi, start=None):
        """Exact P(reach the success terminal) under pi (same absorbing-chain trick)."""
        seen, Ppi = self.reachable(pi, start)
        live = seen & ~self.terminal
        reach = self._can_reach(Ppi, self.success, seen)
        trans = np.where(live & reach)[0]
        Q = Ppi[trans][:, trans]
        b = np.asarray(Ppi[trans][:, np.where(self.success)[0]].sum(1)).ravel()
        A = (sp.identity(len(trans), format="csc") - Q).tocsc()
        p = spla.spsolve(A, b)
        out = np.zeros(self.nS)
        out[trans] = p
        out[self.success] = 1.0
        return out, seen

    def min_battery_report(self):
        """Smallest battery that lets a *deterministic* robot harvest each ripe tree and be back on the dock
        (round trip dock -> a -> dock plus one HARVEST).  Warns if B_max is below the worst tree."""
        import heapq
        o = self.o
        def dijk(src, rev):
            dist = {src: 0}; pq = [(0, src)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u]:
                    continue
                for dd in range(4):
                    v = int(o.nbr[u, dd])
                    if v == u:
                        continue
                    c = o.leave_cost(v) if rev else o.leave_cost(u)
                    if d + c < dist.get(v, 1e9):
                        dist[v] = d + c; heapq.heappush(pq, (d + c, v))
            return dist
        out = dijk(o.dock, False)       # dock -> cell
        back = dijk(o.dock, True)       # cell -> dock  (reverse graph)
        need = []
        for j in range(self.K):
            cs = [i for i in range(o.n) if o.adj_mask[i] >> j & 1]
            need.append(min(out[i] + back[i] + 1 for i in cs))
        return need


def cached_qstar(orch, B_max=15, mud_success=0.6, gamma=0.95, cache_dir=None):
    """Q*, V*, pi* for the MDP, cached on disk (used by part F)."""
    from pathlib import Path
    d = Path(cache_dir or Path(__file__).parent / "results")
    d.mkdir(exist_ok=True)
    tag = zlib.crc32("\n".join(orch.rows).encode())                 # map content, so an edited map is never confused
    f = d / f"qstar_{orch.name}_{tag:08x}_B{B_max}_p{mud_success}_g{gamma}.npz"
    m = MDP(orch, B_max, mud_success, gamma)
    if f.exists():
        z = np.load(f)
        return m, z["Q"], z["V"]
    V, pi, *_ = m.value_iteration(tol=1e-11)
    Q = m.q_from_v(V)
    np.savez(f, Q=Q, V=V)
    return m, Q, V
