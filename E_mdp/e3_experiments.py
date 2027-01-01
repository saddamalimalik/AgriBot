"""E3: gamma in {0.90,0.95,0.99} x mud success in {0.4,0.6,0.8}: policy maps at full and low battery,
exact stranding probability under pi* (absorbing Markov chain).

  python E_mdp/e3_experiments.py [--bmax 15] [--low 4]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.orchard import Orchard
from E_mdp.mdp import MDP

HERE = Path(__file__).parent
SYM = ["↑", "↓", "→", "←", "H", "C"]


def policy_map(ax, m, pi, b, mask, title):
    o = m.o
    m.o.draw(ax, None, title=title)
    for i, (r, c) in enumerate(o.cells):
        a = pi[m.sidx(i, b, mask)]
        ax.text(c, r, SYM[a], ha="center", va="center", fontsize=9, color="navy" if a < 4 else "darkred", fontweight="bold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="maps/map_S.txt")
    ap.add_argument("--bmax", type=int, default=15)
    ap.add_argument("--low", type=int, default=4, help="'low battery' level for the policy maps")
    a = ap.parse_args()
    o = Orchard.from_file(a.map)
    out = HERE / "results"; out.mkdir(exist_ok=True)
    tag = "" if a.bmax == 15 else f"_B{a.bmax}"
    rows = []
    maps = {}
    for p in (0.4, 0.6, 0.8):
        m = MDP(o, B_max=a.bmax, mud_success=p)
        for g in (0.90, 0.95, 0.99):
            m.gamma = g
            V, pi, it, secs, _ = m.value_iteration(tol=1e-9)
            ps, seen = m.stranding_probability(pi)
            pc, _ = m.success_probability(pi)
            rows.append(dict(gamma=g, mud_success=p, iters=it, V_start=round(V[m.start], 3), P_strand=round(ps[m.start], 4),
                             P_success=round(pc[m.start], 4), reachable_states=int(seen.sum())))
            print(rows[-1], flush=True)
            maps[(p, g)] = pi.copy()
    df = pd.DataFrame(rows)
    df.to_csv(out / f"e3_table{tag}.csv", index=False)
    print("\nexact stranding probability from the start state under pi*:")
    print(df.pivot(index="gamma", columns="mud_success", values="P_strand").to_string())
    print("\nexact success probability:")
    print(df.pivot(index="gamma", columns="mud_success", values="P_success").to_string())
    # policy maps (mask 0): rows = mud success (gamma .95), columns = battery full / low; plus gamma comparison at p=.6
    m = MDP(o, B_max=a.bmax)
    fig, axes = plt.subplots(3, 2, figsize=(9, 13))
    for r, p in enumerate((0.4, 0.6, 0.8)):
        for c, b in enumerate((a.bmax, a.low)):
            policy_map(axes[r, c], m, maps[(p, 0.95)], b, 0, f"mud success {p}, γ=0.95, battery {b}, nothing harvested")
    plt.tight_layout(); plt.savefig(out / f"e3_policy_maps_mud{tag}.png", dpi=130); plt.close()
    fig, axes = plt.subplots(3, 2, figsize=(9, 13))
    for r, g in enumerate((0.90, 0.95, 0.99)):
        for c, b in enumerate((a.bmax, a.low)):
            policy_map(axes[r, c], m, maps[(0.6, g)], b, 0, f"γ={g}, mud success 0.6, battery {b}, nothing harvested")
    plt.tight_layout(); plt.savefig(out / f"e3_policy_maps_gamma{tag}.png", dpi=130); plt.close()
    print("saved to", out)


if __name__ == "__main__":
    main()
