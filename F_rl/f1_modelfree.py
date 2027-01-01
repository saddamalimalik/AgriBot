"""F1: Q-learning and SARSA (decaying eps-greedy, Robbins-Monro learning rate), 20,000 episodes, 10 seeds.

  python F_rl/f1_modelfree.py [--bmax 15] [--episodes 20000] [--seeds 10]
eps_k = max(0.02, 1/(1+k/300));  alpha_n(s,a) = 0.5/(1+n/20)^0.75  (sum alpha = inf, sum alpha^2 < inf since 0.5 < 0.75 <= 1).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from F_rl.rl import make_cfg, reference, run_parallel
from F_rl.common_cli import parser, save, curve_plot, RES


def main():
    a = parser().parse_args()
    cfg = make_cfg(a.map, a.bmax, a.mud, a.gamma)
    ref = reference(cfg)
    m, Qs, Vs, _ = ref
    print(f"V*(start) = {Vs[m.start]:.3f}; evaluation set = {len(ref[3])} states reachable under pi*")
    jobs = [(al, sd, a.episodes, {}) for al in ("q", "sarsa") for sd in range(a.seeds)]
    res = run_parallel(cfg, jobs, ref, a.procs)
    save("f1.pkl", res)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for al, lab, col in (("q", "Q-learning", "tab:blue"), ("sarsa", "SARSA", "tab:orange")):
        rr = [r for r in res if r["algo"] == al]
        curve_plot(ax[0], rr, "ret_d", lab, color=col)
        curve_plot(ax[1], rr, "strand", lab, color=col)
        print(f"{lab:11s} last-1000-episode discounted return {np.mean([r['ret_d'][-1000:].mean() for r in rr]):.2f}  "
              f"stranding rate {np.mean([r['strand'][-1000:].mean() for r in rr]):.3f}")
    ax[0].axhline(Vs[m.start], color="k", ls="--", label="V*(start)")
    ax[0].set_ylabel("discounted return per episode"); ax[1].set_ylabel("stranding rate")
    for x in ax:
        x.set_xlabel("episode"); x.grid(alpha=.3)
    ax[0].legend()
    plt.tight_layout(); plt.savefig(RES / "f1_curves.png", dpi=130)
    print("saved", RES / "f1_curves.png")


if __name__ == "__main__":
    main()
