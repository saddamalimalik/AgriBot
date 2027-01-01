"""D5: kidnapping.  (i) logged run 3, (ii) many simulated kidnappings with the same commands.

  python D_localization/d5_kidnap.py [--seeds 20] [--N 200] [--sims 200]

Filters: exact (restart)  exact filter, restarted from uniform when an observation has probability 0 under the belief
         exact (floor)    exact filter whose sensor fails with probability 1e-3, so no cell ever reaches mass 0
         plain PF         systematic resampling; if every weight is 0 the particles are kept unchanged
         PF + injection   random particles in proportion to the drop of the average observation likelihood
Recovery time = steps after the kidnapping until the expected error is <= 2 cells for 3 consecutive steps
(2 cells is the normal tracking error of the exact filter on runs 1 and 2).
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.orchard import Orchard
from D_localization.hmm import HMM, load_run

HERE = Path(__file__).parent
THRESH, HOLD = 2.0, 3


def recovery(err, k):
    """Number of steps after k from which err <= THRESH for HOLD consecutive steps; None if never."""
    for t in range(k + 1, len(err) - HOLD + 1):
        if all(e <= THRESH for e in err[t:t + HOLD]):
            return t - k
    return None


def simulate(h, actions, k, rng, kidnap=True):
    """Same commands as the log; at step k the robot is moved to a random cell >= 8 (Manhattan) steps away."""
    cell = int(rng.integers(h.n))
    true, obs = [cell], [h.s.sample(cell, rng)]
    for t, a in enumerate(actions, 1):
        cell = int(rng.choice(h.n, p=h.T[a, cell]))
        if kidnap and t == k:
            cell = int(rng.choice(np.where(np.abs(h.xy - h.xy[cell]).sum(1) >= 8)[0]))
        true.append(cell); obs.append(h.s.sample(cell, rng))
    return obs, true


def summary(recs):
    ok = [r for r in recs if r is not None]
    return f"recovered {len(ok)}/{len(recs)}" + (f", median {np.median(ok):.0f} steps" if ok else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="maps/map_S.txt")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--data", default=str(HERE / "data"))
    a = ap.parse_args()
    o = Orchard.from_file(a.map)
    h, hf = HMM(o), HMM(o, floor=1e-3)
    run = load_run(Path(a.data) / "run_3.csv", o)
    acts, obs, true, k = run["actions"], run["obs"], run["true"], run["kidnap"]
    errs = lambda B, tr: np.array([h.expected_error(B[t], tr[t]) for t in range(len(tr))])

    print(f"(i) logged run 3, kidnapped at t = {k}: {o.cells[true[k - 1]]} -> {o.cells[true[k]]}, observation {obs[k]}")
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for name, f, st in (("exact (restart)", h, "k-"), ("exact (floor)", hf, "k--")):
        B = f.filter(acts, obs)
        e = errs(B, true)
        r = recovery(e, k)
        print(f"  {name:16s} error t={k - 1}: {e[k - 1]:.2f}, t={k}: {e[k]:.2f}; mass on true cell t={k}: {B[k][true[k]]:.1e}, "
              f"t={k + 10}: {B[k + 10][true[k + 10]]:.1e}; recovery {r} steps; belief 0/0 at steps {f.resets}")
        ax.plot(e, st, label=name)
    for name, aug in (("plain PF", False), ("PF + injection", True)):
        E, recs, dead, lost = [], [], [], []
        for sd in range(a.seeds):
            H, _ = h.particle_filter(acts, obs, a.N, np.random.default_rng(500 + sd), augmented=aug)
            E.append(errs(H, true)); recs.append(recovery(E[-1], k))
            dead.append(k in h.dead)
            lost.append(next((t - k for t in range(k, len(true)) if H[t][true[t]] > 0), np.nan))
        E = np.mean(E, 0)
        print(f"  {name:16s} all weights zero at t={k} in {sum(dead)}/{a.seeds} seeds; first particle on the true cell after "
              f"{np.nanmedian(lost):.0f} steps (median); {summary(recs)}; mean error t<{k}: {E[10:k].mean():.2f}, t={k}..{k + 15}: {E[k:k + 16].mean():.2f}")
        ax.plot(E, label=f"{name} (N={a.N}, mean of {a.seeds} seeds)")
    ax.axvline(k, color="r", ls=":", label="kidnapping"); ax.axhline(THRESH, color="gray", ls=":")
    ax.set_xlabel("t"); ax.set_ylabel("expected localisation error (cells)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(HERE / "results/d5_kidnap.png", dpi=130)

    print(f"\n(ii) {a.sims} simulated kidnappings (random start and target cell, same commands, 40 steps left)")
    recs, pre, end, control = {}, {}, {}, []
    for i in range(a.sims):
        ob, tr = simulate(h, acts, k, np.random.default_rng(9000 + i))
        out = {"exact (restart)": h.filter(acts, ob), "exact (floor)": hf.filter(acts, ob)}
        for name, aug in (("plain PF", False), ("PF + injection", True)):
            out[name], _ = h.particle_filter(acts, ob, a.N, np.random.default_rng(i), augmented=aug)
        ob2, tr2 = simulate(h, acts, k, np.random.default_rng(9000 + i), kidnap=False)
        control.append(recovery(errs(h.filter(acts, ob2), tr2), k))
        for name, B in out.items():
            e = errs(B, tr)
            recs.setdefault(name, []).append(recovery(e, k)); pre.setdefault(name, []).append(e[10:k].mean()); end.setdefault(name, []).append(e[-10:].mean())
    for name in recs:
        print(f"  {name:16s} {summary(recs[name]):36s} mean error before kidnap {np.mean(pre[name]):.2f}, last 10 steps {np.mean(end[name]):.2f}")
    print(f"  control, exact filter without any kidnapping: criterion met in {sum(r is not None for r in control)}/{a.sims} runs")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, r in recs.items():
        ax.plot(range(41), [np.mean([x is not None and x <= t for x in r]) for t in range(41)], label=name)
    ax.set_xlabel("steps after kidnapping"); ax.set_ylabel("fraction recovered"); ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(HERE / "results/d5_recovery_sim.png", dpi=130)
    print("saved figures to", HERE / "results")


if __name__ == "__main__":
    main()
