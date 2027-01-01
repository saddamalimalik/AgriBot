"""AgriBot orchard world (shared by every part).

* map parsing        : Orchard.from_file / Orchard.from_lines
* motion model       : Orchard.move_dist, Orchard.transition_tensor
* sensor model       : Sensor  (trunk count + band beacon)

Coordinates are (row, col) with (0, 0) top-left.  Cells are indexed 0..n-1 in
row-major order over the *navigable* cells ('.', 'M', 'D').
"""
from __future__ import annotations

import numpy as np
from pathlib import Path

ACTIONS = ["N", "S", "E", "W", "HARVEST", "CHARGE"]
A_N, A_S, A_E, A_W, A_HARVEST, A_CHARGE = range(6)
DIRS = [(-1, 0), (1, 0), (0, 1), (0, -1)]          # N S E W
PERP = {0: (2, 3), 1: (2, 3), 2: (0, 1), 3: (0, 1)}  # perpendicular move indices

ROOT = Path(__file__).resolve().parents[1]


class Orchard:
    def __init__(self, rows, name="map", K=None):
        rows = [r.rstrip("\n") for r in rows if r.strip() != ""]
        W = len(rows[0])
        assert all(len(r) == W for r in rows), "map must be rectangular"
        self.name = name
        self.rows = rows
        self.H, self.W = len(rows), W
        self.grid = [list(r) for r in rows]
        self.dock_rc = None
        ripe = []
        for r in range(self.H):
            for c in range(W):
                ch = self.grid[r][c]
                assert ch in ".MTRD", f"bad symbol {ch!r} at {(r, c)}"
                if ch == "D":
                    self.dock_rc = (r, c)
                if ch == "R":
                    ripe.append((r, c))
        assert self.dock_rc is not None, "map has no dock"
        self.ripe_all = ripe                       # row-major order == issue order
        self.ripe = ripe if K is None else ripe[:K]
        self.K = len(self.ripe)
        # navigable cells
        self.cell_id = -np.ones((self.H, W), dtype=int)
        self.cells = []
        for r in range(self.H):
            for c in range(W):
                if self.grid[r][c] in ".MD":
                    self.cell_id[r, c] = len(self.cells)
                    self.cells.append((r, c))
        self.n = len(self.cells)
        self.dock = int(self.cell_id[self.dock_rc])
        self.is_mud = np.array([self.grid[r][c] == "M" for r, c in self.cells])
        # neighbour table nbr[i, d]; blocked / boundary -> i (stay in place)
        self.nbr = np.zeros((self.n, 4), dtype=int)
        for i, (r, c) in enumerate(self.cells):
            for d, (dr, dc) in enumerate(DIRS):
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.H and 0 <= cc < W and self.cell_id[rr, cc] >= 0:
                    self.nbr[i, d] = self.cell_id[rr, cc]
                else:
                    self.nbr[i, d] = i
        # harvestable ripe trees from each cell (bitmask over self.ripe)
        self.adj_mask = np.zeros(self.n, dtype=int)
        for j, (tr, tc) in enumerate(self.ripe):
            for dr, dc in DIRS:
                rr, cc = tr + dr, tc + dc
                if 0 <= rr < self.H and 0 <= cc < W and self.cell_id[rr, cc] >= 0:
                    self.adj_mask[self.cell_id[rr, cc]] |= 1 << j
        # number of trunks (T or R) in the 8-neighbourhood
        self.trunk_count = np.zeros(self.n, dtype=int)
        for i, (r, c) in enumerate(self.cells):
            cnt = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < self.H and 0 <= cc < W and self.grid[rr][cc] in "TR":
                        cnt += 1
            self.trunk_count[i] = cnt
        bw = max(1, W // 5)
        self.band = np.array([min(c // bw, 4) for _, c in self.cells])

    # ------------------------------------------------------------------ io
    @classmethod
    def from_file(cls, path, K=None):
        p = Path(path)
        if not p.exists() and (ROOT / p).exists():          # allow running from any folder
            p = ROOT / p
        return cls(p.read_text().splitlines(), name=p.stem, K=K)

    @property
    def full_mask(self):
        return (1 << self.K) - 1

    # --------------------------------------------------------------- costs
    def leave_cost(self, i):
        return 2 if self.is_mud[i] else 1

    # ------------------------------------------------------- motion model
    def move_dist(self, i, a, mud_success=0.6):
        """Distribution over destination cells for move action a (0..3) from cell i.
        Returns list of (prob, dest).  Blocked moves leave the robot in place."""
        if self.is_mud[i]:
            rest = 1.0 - mud_success
            p_int, p_stay, p_perp = mud_success, 0.75 * rest, 0.125 * rest   # 0.6/0.3/0.05
        else:
            p_int, p_stay, p_perp = 0.85, 0.0, 0.075
        out = [(p_int, self.nbr[i, a])]
        for pa in PERP[a]:
            out.append((p_perp, self.nbr[i, pa]))
        if p_stay > 0:
            out.append((p_stay, i))
        return out

    def transition_tensor(self, mud_success=0.6):
        """T[a, s, s'] for the six actions (HARVEST / CHARGE leave the cell unchanged)."""
        T = np.zeros((6, self.n, self.n))
        for a in range(4):
            for i in range(self.n):
                for p, j in self.move_dist(i, a, mud_success):
                    T[a, i, j] += p
        T[A_HARVEST] = np.eye(self.n)
        T[A_CHARGE] = np.eye(self.n)
        return T

    # ------------------------------------------------------------- display
    def draw(self, ax, values=None, cmap="viridis", title=None):
        """Draw map on a matplotlib axis; optional per-cell values as a heat map."""
        img = np.full((self.H, self.W), np.nan)
        if values is not None:
            for i, (r, c) in enumerate(self.cells):
                img[r, c] = values[i]
            ax.imshow(img, cmap=cmap)
        else:
            ax.imshow(np.zeros((self.H, self.W)), cmap="Greys", vmin=0, vmax=3)
        for r in range(self.H):
            for c in range(self.W):
                ch = self.grid[r][c]
                if ch in "TR":
                    ax.add_patch(plt_rect(c, r, "#2e7d32" if ch == "T" else "#d32f2f"))
                elif ch == "M" and values is None:
                    ax.add_patch(plt_rect(c, r, "#a1887f"))
                elif ch == "D":
                    ax.text(c, r, "D", ha="center", va="center", color="k", fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        if title:
            ax.set_title(title, fontsize=9)


def plt_rect(c, r, color):
    from matplotlib.patches import Rectangle
    return Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=color, edgecolor="none")


# ------------------------------------------------------------------ sensor
class Sensor:
    """o = (c, b): noisy trunk count and noisy band beacon, independent given the cell."""

    def __init__(self, orch: Orchard):
        n = orch.n
        self.orch = orch
        self.Oc = np.zeros((n, 9))
        for i in range(n):
            c = orch.trunk_count[i]
            self.Oc[i, c] += 0.8
            for cc in (c - 1, c + 1):
                if 0 <= cc <= 8:
                    self.Oc[i, cc] += 0.1
                else:
                    self.Oc[i, c] += 0.1          # fold back onto true value
        self.Ob = np.zeros((n, 5))
        for i in range(n):
            b = orch.band[i]
            self.Ob[i, b] += 0.7
            for bb in (b - 1, b + 1):
                if 0 <= bb <= 4:
                    self.Ob[i, bb] += 0.15
                else:
                    self.Ob[i, b] += 0.15        # missing neighbour's mass -> true band
        assert np.allclose(self.Oc.sum(1), 1) and np.allclose(self.Ob.sum(1), 1)
        self._cc = np.cumsum(self.Oc, 1)
        self._cb = np.cumsum(self.Ob, 1)

    def likelihood(self, o):
        """P(o | s) for every cell s as a vector."""
        return self.Oc[:, o[0]] * self.Ob[:, o[1]]

    def sample(self, cell, rng):
        c = min(int(np.searchsorted(self._cc[cell], rng.random(), side="right")), 8)
        b = min(int(np.searchsorted(self._cb[cell], rng.random(), side="right")), 4)
        return (c, b)


