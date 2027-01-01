"""F3: compare Q-learning, SARSA and the model-based learner against Q* (run F1 and F2 first).

  python F_rl/f3_compare.py
ref     = non-terminal states reachable from the start under pi*
visited = non-terminal states the learner acted in at least once
Agreement is tie-aware: the greedy action a counts as correct if Q*(s,a) >= V*(s) - 1e-6.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from F_rl.rl import ci95, make_cfg, reference, near_mud_states
from F_rl.common_cli import parser, load, curve_plot, RES


def main():
    a = parser().parse_args()
    ref_info = reference(make_cfg(a.map, a.bmax, a.mud, a.gamma))
    m, Qs, Vs, ref = ref_info
    res = load("f1.pkl") + load("f2.pkl")
    names = {"q": "Q-learning", "sarsa": "SARSA", "mb": "model-based"}
    rows = [("max|Q-Q*| (ref, all actions)", lambda r: r["err_ref"]), ("max|Q-Q*| (visited, all actions)", lambda r: r["err_vis"]),
            ("max|max_a Q - V*| (ref)", lambda r: r["err_greedy_ref"]),
            ("greedy = pi* (ref)", lambda r: r["match_ref"]), ("greedy = pi* (visited)", lambda r: r["match_vis"]),
            ("ref states never visited", lambda r: r["unvisited"]), ("states visited", lambda r: r["n_vis"]),
            ("stranding rate, all episodes", lambda r: r["strand"].mean()), ("stranding rate, last 1000", lambda r: r["strand"][-1000:].mean()),
            ("discounted return, last 1000", lambda r: r["ret_d"][-1000:].mean()),
            ("final greedy policy: V(start)", lambda r: r["v_greedy"]), ("final greedy policy: P(strand)*", lambda r: r["strand_greedy"])]
    print(f"V*(start) = {Vs[m.start]:.3f}   ref = {len(ref)} states   non-terminal = {int((~m.terminal).sum())}   mean ± 95% CI over seeds")
    print(f"{'':34s}" + "".join(f"{n:>20s}" for n in names.values()))
    for lab, f in rows:
        cells = []
        for k in names:
            x = [f(r) for r in res if r["algo"] == k]
            cells.append(f"{np.mean(x):.3f} ± {ci95(x):.3f}")
        print(f"{lab:34s}" + "".join(f"{c:>20s}" for c in cells))
    print("* within one 200-step episode, exact")
    # on- vs off-policy near mud at low battery: same seed, states both learners acted in >= 20 times
    nm = near_mud_states(m)
    mud_p = m.o.transition_tensor(a.mud) @ m.o.is_mud.astype(float)          # (action, cell)
    out = []
    for sd in sorted({r["seed"] for r in res if r["algo"] == "q"}):
        q, s = (next(r for r in res if r["algo"] == k and r["seed"] == sd) for k in ("q", "sarsa"))
        both = (q["mudN"] >= 20) & (s["mudN"] >= 20) & (Qs[nm].max(1) - Qs[nm].min(1) > 1)
        if both.any():
            x = nm[both]
            cell = m.decode(x)[0]
            aq, as_ = q["mudQ"][both].argmax(1), s["mudQ"][both].argmax(1)
            out.append((both.sum(), Vs[x].mean(), q["mudQ"][both].max(1).mean(), s["mudQ"][both].max(1).mean(), mud_p[aq, cell].mean(), mud_p[as_, cell].mean(),
                        (Qs[x, aq] >= Vs[x] - 1e-6).mean(), (Qs[x, as_] >= Vs[x] - 1e-6).mean()))
    if out:
        n, v, vq, vs, mq, ms, oq, os_ = np.mean(out, 0)
        print(f"\nstates on/next to mud with battery <= 5, visited >= 20 times by both, where the action matters (mean {n:.0f} per seed, {len(out)} seeds):")
        print(f"  mean V* = {v:.2f}   learned max_a Q: Q-learning {vq:.2f}, SARSA {vs:.2f}")
        print(f"  P(next cell is mud) under the greedy action: Q-learning {mq:.3f}, SARSA {ms:.3f}")
        print(f"  optimal action chosen: Q-learning {oq:.1%}, SARSA {os_:.1%}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, nm in names.items():
        rr = [r for r in res if r["algo"] == k]
        curve_plot(ax[0], rr, "ret_d", nm); curve_plot(ax[1], rr, "strand", nm)
    ax[0].set_ylabel("discounted return per episode"); ax[1].set_ylabel("stranding rate")
    for x in ax:
        x.set_xlabel("episode"); x.grid(alpha=.3); x.legend()
    plt.tight_layout(); plt.savefig(RES / "f3_compare.png", dpi=130)
    print("saved", RES / "f3_compare.png")


if __name__ == "__main__":
    main()
