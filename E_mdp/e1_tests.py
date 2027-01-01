"""E1: formal MDP facts + unit tests (every transition row sums to 1, terminals absorbing, spot-checks).

  python E_mdp/e1_tests.py [--map maps/map_S.txt] [--bmax 15]
"""
import argparse, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.orchard import Orchard, ACTIONS, A_N, A_E, A_HARVEST, A_CHARGE
from E_mdp.mdp import MDP

ARGS = dict(map="maps/map_S.txt", bmax=15)



def map_s_only(f):
    """These spot checks name concrete Map S cells; on any other map they are skipped."""
    def g(self):
        if self.o.name != "map_S":
            self.skipTest("cell coordinates are specific to Map S")
        f(self)
    g.__name__ = f.__name__
    return g


class TestMDP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = Orchard.from_file(ARGS["map"])
        cls.m = MDP(cls.o, B_max=ARGS["bmax"])

    def test_rows_sum_to_one(self):
        for a in range(6):
            rs = np.asarray(self.m.P[a].sum(1)).ravel()
            self.assertTrue(np.allclose(rs, 1.0, atol=1e-12), f"action {ACTIONS[a]}: rows sum in [{rs.min()}, {rs.max()}]")

    def test_probabilities_nonnegative(self):
        for a in range(6):
            self.assertGreaterEqual(self.m.P[a].data.min(), 0)

    def test_terminal_absorbing_zero_reward(self):
        t = np.where(self.m.terminal)[0]
        for a in range(6):
            sub = self.m.P[a][t]
            self.assertTrue(np.allclose(np.asarray(sub[np.arange(len(t)), t]).ravel(), 1.0))
            self.assertTrue(np.all(self.m.R[a, t] == 0))

    def test_state_counts(self):
        m = self.m
        self.assertEqual(m.nS, m.o.n * (m.Bmax + 1) * 2 ** m.o.K)
        self.assertEqual(int(m.stranded.sum()), (m.o.n - 1) * 2 ** m.o.K)
        self.assertEqual(int(m.success.sum()), m.Bmax + 1)

    @map_s_only
    def test_free_cell_slip_row(self):
        o, m = self.o, self.m
        c = int(o.cell_id[4, 5]); b = 10
        s = m.sidx(c, b, 0)
        row = m.P[A_N][s]
        got = {m.decode(j)[0]: p for j, p in zip(row.indices, row.data)}
        up, left, right = int(o.cell_id[3, 5]), int(o.cell_id[4, 4]), int(o.cell_id[4, 6])
        self.assertAlmostEqual(got[up], 0.85); self.assertAlmostEqual(got[left], 0.075); self.assertAlmostEqual(got[right], 0.075)
        self.assertTrue(all(m.decode(j)[1] == b - 1 for j in row.indices))     # battery cost 1

    @map_s_only
    def test_mud_cell_row(self):
        o, m = self.o, self.m
        mud = int(o.cell_id[0, 0])                                             # mud corner of Map S
        self.assertTrue(o.is_mud[mud])
        s = m.sidx(mud, 10, 0)
        row = m.P[A_E][s]
        got = {}
        for j, p in zip(row.indices, row.data):
            got[m.decode(j)[0]] = got.get(m.decode(j)[0], 0) + p
        # E: intended (0,1) 0.6 ; stay 0.3 ; perpendicular N (boundary -> stay) 0.05 and S (1,0) 0.05
        self.assertAlmostEqual(got[int(o.cell_id[0, 1])], 0.6)
        self.assertAlmostEqual(got[mud], 0.35)
        self.assertAlmostEqual(got[int(o.cell_id[1, 0])], 0.05)
        self.assertTrue(all(m.decode(j)[1] == 8 for j in row.indices))         # battery cost 2

    @map_s_only
    def test_blocked_move_costs_battery(self):
        o, m = self.o, self.m
        c = int(o.cell_id[14, 1])                                              # free cell, south is the boundary
        s = m.sidx(c, 9, 0)
        row = m.P[ACTIONS.index("S")][s]
        dests = {m.decode(j)[0] for j in row.indices}
        self.assertEqual(dests, {c, int(o.cell_id[14, 0]), int(o.cell_id[14, 2])})  # stays, or slips E/W
        self.assertTrue(all(m.decode(j)[1] == 8 for j in row.indices))

    @map_s_only
    def test_harvest_reward_and_mask(self):
        o, m = self.o, self.m
        c = int(o.cell_id[10, 1])                                              # below ripe tree (9,1)
        s = m.sidx(c, 10, 0)
        j = m.P[A_HARVEST][s].indices[0]
        self.assertEqual(m.decode(j)[2], 1 << o.ripe.index((9, 1)))
        self.assertAlmostEqual(m.R[A_HARVEST, s], -1 + 25)
        self.assertAlmostEqual(m.R[A_HARVEST, m.sidx(c, 10, 1 << o.ripe.index((9, 1)))], -1)   # second harvest pays nothing

    @map_s_only
    def test_charge_only_at_dock(self):
        o, m = self.o, self.m
        s = m.sidx(o.dock, 3, 0)
        self.assertEqual(m.decode(m.P[A_CHARGE][s].indices[0])[1], m.Bmax)
        c = int(o.cell_id[10, 1])
        self.assertEqual(m.decode(m.P[A_CHARGE][m.sidx(c, 3, 0)].indices[0])[1], 2)

    @map_s_only
    def test_stranding_reward(self):
        o, m = self.o, self.m
        c = int(o.cell_id[4, 5])                                               # not next to a ripe tree
        s = m.sidx(c, 1, 0)                                                    # battery 1: any action strands
        self.assertAlmostEqual(m.R[A_HARVEST, s], -1 - 100 + 0)
        for j in m.P[A_HARVEST][s].indices:
            self.assertTrue(m.terminal[j])

    @map_s_only
    def test_success_reward(self):
        o, m = self.o, self.m
        full = m.full
        nb = int(o.cell_id[13, 0])                                             # one step north of the dock (14,0)
        s = m.sidx(nb, 5, full)
        S_move = ACTIONS.index("S")
        # move south from (13,0): with prob .85 lands on dock -> success (+50), reward includes -1
        row = m.P[S_move][s]
        succ = sum(p for j, p in zip(row.indices, row.data) if m.success[j])
        self.assertAlmostEqual(succ, 0.85)
        self.assertAlmostEqual(m.R[S_move, s], -1 + 0.85 * 50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="maps/map_S.txt")
    ap.add_argument("--bmax", type=int, default=15)
    a, rest = ap.parse_known_args()
    ARGS.update(map=a.map, bmax=a.bmax)
    o = Orchard.from_file(a.map)
    m = MDP(o, B_max=a.bmax)
    print(f"map {o.name}: {o.n} navigable cells x {m.nB} battery levels x {m.M} harvest sets = {m.nS} states")
    print(f"terminal: stranded {int(m.stranded.sum())} (battery 0, off dock) + success {int(m.success.sum())} "
          f"(all {m.K} harvested on dock)  -> non-terminal {int((~m.terminal).sum())}")
    print(f"nnz per action matrix: {[int(P.nnz) for P in m.P]}")
    need = m.min_battery_report()
    print(f"minimum battery for a deterministic harvest-and-return of each tree {o.ripe}: {need}")
    if a.bmax < max(need):
        print(f"WARNING: B_max={a.bmax} < {max(need)}: the full harvest (+50 success) is unreachable on this map; "
              f"trees needing more battery can never be harvested.  Re-run with --bmax {max(need) + 5} for a feasible task.")
    unittest.main(argv=["e1"] + rest, verbosity=2, exit=True)


if __name__ == "__main__":
    main()
