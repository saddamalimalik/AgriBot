"""E2: value iteration vs policy iteration (exact sparse solve and iterative evaluation).

  python E_mdp/e2_vi_pi.py [--gamma 0.95] [--bmax 15]
"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from common.orchard import Orchard
from E_mdp.mdp import MDP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="maps/map_S.txt")
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--bmax", type=int, default=15)
    ap.add_argument("--mud", type=float, default=0.6)
    a = ap.parse_args()
    m = MDP(Orchard.from_file(a.map), B_max=a.bmax, mud_success=a.mud, gamma=a.gamma)
    print(f"{m.nS} states, gamma={a.gamma}, mud success {a.mud}")
    Vv, piv, itv, tv_, _ = m.value_iteration(tol=1e-11)
    Vp, pip, itp, tp = m.policy_iteration(exact=True)
    t0 = time.perf_counter()
    Vi, pii, iti, ti = m.policy_iteration(exact=False)
    Q = m.q_from_v(Vv)
    ar = np.arange(m.nS)

    def gap(pi):
        return Vv - Q[pi, ar]                                   # value lost by following pi's action for one step

    print(f"{'method':28s} {'iterations':>10s} {'seconds':>8s} {'V(start)':>10s} {'max|V-V_VI|':>12s} {'#states suboptimal action (gap>1e-6)':>38s}")
    for name, V, pi, it, t in (("value iteration", Vv, piv, itv, tv_), ("policy iteration (exact solve)", Vp, pip, itp, tp),
                               ("policy iteration (iterative)", Vi, pii, iti, ti)):
        print(f"{name:28s} {it:>10d} {t:>8.2f} {V[m.start]:>10.4f} {np.abs(V - Vv).max():>12.2e} {int((gap(pi) > 1e-6).sum()):>38d}")
    nd = int((piv != pip).sum())
    print(f"\nVI and PI policies differ as arrays in {nd} states; all of those are ties (Q gap <= 1e-6): "
          f"{bool(np.all(gap(piv)[piv != pip] <= 1e-6) and np.all(gap(pip)[piv != pip] <= 1e-6))}")
    seen, _ = m.reachable(pip)
    print(f"states reachable from the start under the PI policy: {int(seen.sum())}; differing arrays on them: {int((piv != pip)[seen].sum())}")


if __name__ == "__main__":
    main()
