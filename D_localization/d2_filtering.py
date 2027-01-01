"""D2: exact forward filtering on runs 1 and 2 (any --runs): belief heat maps at steps 1,10,30,100,
expected localisation error and belief entropy vs time.

  python D_localization/d2_filtering.py [--map maps/map_S.txt] [--runs 1 2]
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
STEPS = [1, 10, 30, 100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="maps/map_S.txt")
    ap.add_argument("--runs", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--data", default=str(HERE / "data"))
    a = ap.parse_args()
    o = Orchard.from_file(a.map)
    h = HMM(o)
    out = HERE / "results"; out.mkdir(exist_ok=True)
    fig, axes = plt.subplots(len(a.runs), 4, figsize=(13, 3.4 * len(a.runs)), squeeze=False)
    fig2, ax2 = plt.subplots(1, 2, figsize=(11, 3.8))
    for ri, k in enumerate(a.runs):
        run = load_run(Path(a.data) / f"run_{k}.csv", o)
        B = h.filter(run["actions"], run["obs"])
        ts = range(len(B))                                    # t = 0 .. 100
        err = [h.expected_error(B[t], run["true"][t]) for t in ts]
        ent = [h.entropy_bits(B[t]) for t in ts]
        for ci, t in enumerate(STEPS):
            ax = axes[ri, ci]
            o.draw(ax, B[t], cmap="magma", title=f"run {k}, step {t}  (H={ent[t]:.2f} bits)")
            r, c = o.cells[run["true"][t]]
            ax.plot(c, r, "c*", ms=14, mec="k")
        ax2[0].plot(ts, err, label=f"run {k}")
        ax2[1].plot(ts, ent, label=f"run {k}")
        print(f"run {k}: expected error at steps {STEPS}: {[round(err[t], 2) for t in STEPS]}  "
              f"entropy: {[round(ent[t], 2) for t in STEPS]}   mean error over last 50 steps {np.mean(err[-50:]):.2f}   belief resets {h.resets}")
    ax2[0].set_ylabel("expected localisation error (cells)"); ax2[1].set_ylabel("belief entropy (bits)")
    for x in ax2:
        x.set_xlabel("step"); x.grid(alpha=.3); x.legend()
    fig.tight_layout(); fig.savefig(out / "d2_heatmaps.png", dpi=130)
    fig2.tight_layout(); fig2.savefig(out / "d2_error_entropy.png", dpi=130)
    print("saved figures to", out)


if __name__ == "__main__":
    main()
