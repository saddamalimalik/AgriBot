"""F2: model-based RL: count the transitions, plan with value iteration on the estimated model every 500 episodes,
R-max style exploration: a (s,a) pair seen fewer than m times is worth V_opt = 25*K+50 (the largest possible
undiscounted return, hence a valid optimistic bound).

  python F_rl/f2_modelbased.py [--m 5] [--sweep]
--sweep first compares m in {1,3,5,10,20} on the same seeds (mean ± 95% CI).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from F_rl.rl import ci95, make_cfg, reference, run_parallel
from F_rl.common_cli import parser, save, curve_plot, RES


def main():
    ap = parser()
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    cfg = make_cfg(a.map, a.bmax, a.mud, a.gamma)
    ref = reference(cfg)
    m, Qs, Vs, _ = ref
    res = None
    if a.sweep:
        print(f"m sweep ({a.seeds} seeds, {a.episodes} episodes, mean ± 95% CI)")
        cols = [("return, last 1000", 2, lambda x: x["ret_d"][-1000:].mean()), ("strand, all", 3, lambda x: x["strand"].mean()),
                ("strand, last 1000", 3, lambda x: x["strand"][-1000:].mean()), ("greedy V(start)", 3, lambda x: x["v_greedy"]),
                ("match pi* (ref)", 3, lambda x: x["match_ref"]), ("max err (ref)", 1, lambda x: x["err_ref"])]
        print("    m | " + " | ".join(f"{n:>17s}" for n, _, _ in cols))
        for mm in (1, 3, 5, 10, 20):
            r = run_parallel(cfg, [("mb", sd, a.episodes, dict(m_thresh=mm)) for sd in range(a.seeds)], ref, a.procs)
            if mm == a.m:
                res = r                                                  # same seeds and settings: no need to run it twice
            cells = [[f(x) for x in r] for _, _, f in cols]
            print(f"  {mm:3d} | " + " | ".join(f"{f'{np.mean(c):.{d}f} ± {ci95(c):.{d}f}':>17s}" for c, (_, d, _) in zip(cells, cols)), flush=True)
    if res is None:
        res = run_parallel(cfg, [("mb", sd, a.episodes, dict(m_thresh=a.m)) for sd in range(a.seeds)], ref, a.procs)
    save("f2.pkl", res)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    curve_plot(ax[0], res, "ret_d", f"model-based (m={a.m})"); curve_plot(ax[1], res, "strand", f"model-based (m={a.m})")
    ax[0].axhline(Vs[m.start], color="k", ls="--", label="V*(start)"); ax[0].legend()
    ax[0].set_ylabel("discounted return per episode"); ax[1].set_ylabel("stranding rate")
    for x in ax:
        x.set_xlabel("episode"); x.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(RES / "f2_curves.png", dpi=130)
    print(f"m={a.m}: last-1000 return {np.mean([r['ret_d'][-1000:].mean() for r in res]):.2f}, stranding {np.mean([r['strand'][-1000:].mean() for r in res]):.3f}")


if __name__ == "__main__":
    main()
