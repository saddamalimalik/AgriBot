"""D3: particle filter (systematic resampling), N in {50,200,1000,5000,6000}: TV distance to the exact
belief vs time, averaged over 20 seeds.

  python D_localization/d3_particle.py [--seeds 20] [--runs 1 2]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.orchard import Orchard
from D_localization.hmm import HMM, load_run, tv

HERE = Path(__file__).parent
NS = [50, 200, 1000, 5000, 6000]          # the brief's four values, plus 6000 to settle the 0.1 threshold on run 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="maps/map_S.txt")
    ap.add_argument("--runs", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--data", default=str(HERE / "data"))
    a = ap.parse_args()
    o = Orchard.from_file(a.map)
    h = HMM(o)
    fig, axes = plt.subplots(1, len(a.runs), figsize=(6 * len(a.runs), 4), squeeze=False)
    for ri, k in enumerate(a.runs):
        run = load_run(Path(a.data) / f"run_{k}.csv", o)
        B = h.filter(run["actions"], run["obs"])
        print(f"\nrun {k}")
        ok = {}
        for N in NS:
            curves = []
            for sd in range(a.seeds):
                rng = np.random.default_rng(1000 * k + sd)
                H, _ = h.particle_filter(run["actions"], run["obs"], N, rng)
                curves.append([tv(H[t], B[t]) for t in range(len(B))])
            m = np.mean(curves, 0)
            axes[0, ri].plot(range(len(m)), m, label=f"N={N}")
            ok[N] = m.max() <= 0.1
            print(f"  N={N:5d}: seed-averaged TV: time mean {m.mean():.3f}   max over all steps {m.max():.3f} (t={m.argmax()})   "
                  f"max over t>=10 {m[10:].max():.3f}   steps above 0.1: {(m > 0.1).sum()}/{len(m)}")
        good = [N for N in NS if ok[N]]
        print(f"  smallest N whose seed-averaged TV stays <= 0.1 at every step: {good[0] if good else 'none of the tested N'}")
        axes[0, ri].axhline(0.1, color="k", ls=":")
        axes[0, ri].set_title(f"run {k}: TV(particle histogram, exact belief), {a.seeds} seeds")
        axes[0, ri].set_xlabel("step"); axes[0, ri].set_ylabel("total variation"); axes[0, ri].grid(alpha=.3); axes[0, ri].legend()
    out = HERE / "results"; out.mkdir(exist_ok=True)
    plt.tight_layout(); plt.savefig(out / "d3_particle_tv.png", dpi=130)
    print("saved", out / "d3_particle_tv.png")


if __name__ == "__main__":
    main()
