"""D4: Viterbi most-likely path vs the sequence of per-step filtering maxima.

  python D_localization/d4_viterbi.py [--run 1]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.orchard import Orchard, ACTIONS
from D_localization.hmm import HMM, load_run

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="maps/map_S.txt")
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--data", default=str(HERE / "data"))
    a = ap.parse_args()
    o = Orchard.from_file(a.map)
    h = HMM(o)
    run = load_run(Path(a.data) / f"run_{a.run}.csv", o)
    acts, obs, true = run["actions"], run["obs"], run["true"]
    B = h.filter(acts, obs)
    fmax = [int(B[t].argmax()) for t in range(len(B))]
    vit, vll = h.viterbi(acts, obs)
    dis = [t for t in range(len(fmax)) if fmax[t] != vit[t]]
    print(f"run {a.run}: Viterbi vs filtering-argmax disagree at {len(dis)} of {len(fmax)} steps: {dis[:25]}{'...' if len(dis) > 25 else ''}")
    print(f"  accuracy vs truth: Viterbi {np.mean([v == t for v, t in zip(vit, true)]):.2f}   filter-argmax {np.mean([v == t for v, t in zip(fmax, true)]):.2f}")
    # infeasible consecutive transitions in the filtering-max sequence
    bad = [t for t in range(1, len(fmax)) if h.T[acts[t - 1], fmax[t - 1], fmax[t]] == 0]
    print(f"  filtering-max sequence contains {len(bad)} impossible transitions (probability 0): steps {bad[:10]}")
    fll = h.path_loglik(fmax, acts, obs)
    print(f"  log P(path, obs):  Viterbi {vll:.2f}   filtering-max sequence {fll:.2f}  (-inf = path uses an impossible move)")
    late = [t for t in dis if t >= 10]
    if late:
        # example after the burn-in: the disagreement with the biggest spatial gap
        t = max(late, key=lambda t: np.linalg.norm(h.xy[fmax[t]] - h.xy[vit[t]]))
        top = np.argsort(-B[t])[:3]
        print(f"\nexample, step {t} (action {ACTIONS[acts[t - 1]]}, obs {obs[t]}), true cell {o.cells[true[t]]}:")
        print(f"  filtering belief top-3: " + ", ".join(f"{o.cells[c]} p={B[t][c]:.3f}" for c in top))
        print(f"  filtering argmax = {o.cells[fmax[t]]}    Viterbi state at this step = {o.cells[vit[t]]}")
        print(f"  Viterbi path around it: {[o.cells[c] for c in vit[max(0, t - 2):t + 3]]}")
        print(f"  filter-max path around it: {[o.cells[c] for c in fmax[max(0, t - 2):t + 3]]}")
        print("  -> filtering answers 'where is the robot NOW given o_1..o_t' (marginal); Viterbi answers 'which "
              "whole trajectory is jointly most likely given o_1..o_T' (uses future evidence, consistent path).")
    fig, ax = plt.subplots(figsize=(5, 5))
    o.draw(ax, None, title=f"run {a.run}: true (green), Viterbi (blue), filter-argmax (red)")
    xy = lambda p: np.array([o.cells[c][::-1] for c in p])
    ax.plot(*xy(true).T, "g-o", ms=3, lw=1, label="true"); ax.plot(*xy(vit).T, "b--", lw=1.2, label="Viterbi")
    ax.plot(*xy(fmax).T, "r:", lw=1.2, label="filter argmax"); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(HERE / "results/d4_paths.png", dpi=130)


if __name__ == "__main__":
    main()
