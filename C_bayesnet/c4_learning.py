"""C4: learn CPTs by counting + Laplace smoothing from the first n rows of the field log.

  python C_bayesnet/c4_learning.py
Average KL(true || learned) over all CPT rows vs n; per-variable curves; slowest CPT.
"""
import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from C_bayesnet.bn import BN, kl_cpt

HERE = Path(__file__).parent
NS = [100, 500, 1000, 5000]


def load_log(bn, path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {v: np.array([bn.idx(v, r[v]) for r in rows]) for v in bn.names}


def main():
    bn = BN.load(HERE / "data/bayes_net.json")
    data = load_log(bn, HERE / "data/field_log.csv")
    print(f"field log: {len(data['Sun'])} rows")
    res = {v: [] for v in bn.names}
    overall = []
    for n in NS:
        est = bn.learn_cpts(data, n)
        allkl = []
        for v in bn.names:
            kl = kl_cpt(bn.cpt[v], est[v])
            res[v].append(kl.mean())
            allkl.extend(kl.tolist())
        overall.append(np.mean(allkl))
    print(f"\n{'CPT':14s} " + " ".join(f"n={n:>5d}" for n in NS) + "   ratio(n=5000 / n=100)")
    for v in bn.names:
        print(f"{v:14s} " + " ".join(f"{x:9.5f}" for x in res[v]) + f"   {res[v][-1] / res[v][0]:.3f}")
    print(f"{'AVERAGE (rows)':14s} " + " ".join(f"{x:9.5f}" for x in overall))
    worst = max(bn.names, key=lambda v: res[v][-1])
    print(f"\nslowest-to-learn CPT (largest KL at n=5000): {worst}  "
          f"(KL {res[worst][-1]:.5f}; {int(np.prod([bn.card[p] for p in bn.parents[worst]] or [1]))} parent configs, {bn.card[worst]} values)")
    # rarest parent configuration of that CPT in the log
    ps = bn.parents[worst]
    if ps:
        cnt = np.zeros([bn.card[p] for p in ps])
        np.add.at(cnt, tuple(data[p] for p in ps), 1)
        k = np.unravel_index(np.argmin(cnt), cnt.shape)
        print("   rarest parent configuration in the log:", {p: bn.values[p][i] for p, i in zip(ps, k)}, "seen", int(cnt[k]), "times")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for v in bn.names:
        ax.plot(NS, res[v], "o-", alpha=.6, label=v)
    ax.plot(NS, overall, "k-s", lw=2.5, label="average over all CPT rows")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("rows used n"); ax.set_ylabel("mean KL(true || learned)")
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7, ncol=2)
    plt.tight_layout(); plt.savefig(HERE / "results/c4_learning.png", dpi=140)
    print("saved", HERE / "results/c4_learning.png")


if __name__ == "__main__":
    main()
