"""E4: greedy-policy loss vs the bound  ||V^{pi_V} - V*||_inf <= 2*gamma*eps/(1-gamma),  eps = ||V - V*||_inf.

Proof sketch (full write-up goes in the report).  Let T be the Bellman optimality operator, T_pi the policy-evaluation
operator, pi greedy w.r.t. V so that T_pi V = T V.  Both are gamma-contractions in max-norm and V* = T V*, V^pi = T_pi V^pi:
    V* - V^pi = (T V* - T V) + (T_pi V - T_pi V^pi)
    ||V* - V^pi|| <= gamma*||V* - V|| + gamma*||V - V^pi|| <= gamma*eps + gamma*(eps + ||V* - V^pi||)
    => (1 - gamma)*||V* - V^pi|| <= 2*gamma*eps.

  python E_mdp/e4_bound.py [--gamma 0.95] [--bmax 15]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.orchard import Orchard
from E_mdp.mdp import MDP

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="maps/map_S.txt")
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--bmax", type=int, default=15)
    a = ap.parse_args()
    g = a.gamma
    m = MDP(Orchard.from_file(a.map), B_max=a.bmax, gamma=g)
    Vs, pis, it, _, _ = m.value_iteration(tol=1e-13)
    rec = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192]
    rec = [k for k in rec if k < it]
    _, _, _, _, snaps = m.value_iteration(tol=0.0, max_iter=max(rec) + 1, record=set(rec))
    eps_l, loss_l, bound_l = [], [], []
    print(f"gamma={g}  converged V* in {it} iterations")
    print(f"{'iter k':>7s} {'eps=||V_k-V*||':>16s} {'bound 2γε/(1-γ)':>16s} {'true loss':>12s}  loss<=bound")
    for k in rec:
        V = snaps[k]
        eps = np.abs(V - Vs).max()
        pi = m.q_from_v(V).argmax(0)
        Vpi = m.evaluate_policy(pi, exact=True)
        loss = np.abs(Vpi - Vs).max()
        bound = 2 * g * eps / (1 - g)
        eps_l.append(eps); loss_l.append(loss); bound_l.append(bound)
        print(f"{k:>7d} {eps:>16.4e} {bound:>16.4e} {loss:>12.4e}  {loss <= bound + 1e-9}")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.loglog(eps_l, bound_l, "r--o", label="bound 2γε/(1-γ)")
    ax.loglog(eps_l, np.maximum(loss_l, 1e-16), "b-s", label="true loss ||V^π - V*||∞")
    ax.loglog(eps_l, eps_l, "k:", label="ε")
    ax.set_xlabel("ε = ||V_k - V*||∞ (early-stopped VI)"); ax.set_ylabel("max-norm"); ax.grid(alpha=.3, which="both"); ax.legend()
    plt.tight_layout(); (HERE / "results").mkdir(exist_ok=True); plt.savefig(HERE / "results/e4_bound.png", dpi=140)
    print("saved", HERE / "results/e4_bound.png")


if __name__ == "__main__":
    main()
