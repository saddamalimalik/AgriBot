"""C3: prior / rejection / likelihood-weighting / Gibbs sampling; error vs sample count 1e2..1e6
for an easy query and a rare-evidence query (P(e) < 0.01).

  python C_bayesnet/c3_sampling.py [--seeds 10] [--nmax 1000000]
"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from C_bayesnet.bn import BN

HERE = Path(__file__).parent
QUERIES = {
    "easy: P(Ripe | Colour=red, Sugar=high, LeafSpots=yes)": ("Ripe", {"Colour": "red", "Sugar": "high", "LeafSpots": "yes"}),
    "rare: P(Ripe | Colour=green, Sugar=high, LeafSpots=yes, Firmness=soft)":
        ("Ripe", {"Colour": "green", "Sugar": "high", "LeafSpots": "yes", "Firmness": "soft"}),
}


def tv(p, q):
    return 0.5 * np.abs(p - q).sum()


def prefix_estimates(onehot_counts, checkpoints, fallback):
    """onehot_counts: (n_values, N) array of per-sample (weighted) indicator; estimate at each checkpoint."""
    cs = np.cumsum(onehot_counts, axis=1)
    est = []
    for n in checkpoints:
        c = cs[:, n - 1]
        s = c.sum()
        est.append(c / s if s > 0 else fallback)
    return est


def autocorr_time(x):
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0]
    tau, k = 1.0, 1
    while k < n and ac[k] > 0.05:
        tau += 2 * ac[k]
        k += 1
        if k > 5000:
            break
    return tau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--nmax", type=int, default=1_000_000)
    a = ap.parse_args()
    bn = BN.load(HERE / "data/bayes_net.json")
    cps = sorted(set(int(x) for x in np.logspace(2, np.log10(a.nmax), 9)))
    methods = ["prior (ignores evidence)", "rejection", "likelihood weighting", "gibbs"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, (title, (q, e)) in zip(axes, QUERIES.items()):
        exact, _ = bn.variable_elimination([q], e)
        J = bn.joint()
        idx = [slice(None)] * len(bn.names)
        for k, v in e.items():
            idx[bn.names.index(k)] = bn.idx(k, v)
        pe = J[tuple(idx)].sum()
        print(f"\n{title}\n  exact = {np.round(exact, 4)}   P(e) = {pe:.5f}")
        K = bn.card[q]
        err = {m: np.zeros((a.seeds, len(cps))) for m in methods}
        accept, ess = [], []
        gibbs_tau = []
        for sd in range(a.seeds):
            rng = np.random.default_rng(100 + sd)
            S = bn.prior_samples(a.nmax, rng)
            qv = S[q]
            ind = np.stack([(qv == k) for k in range(K)]).astype(float)
            prior_est = prefix_estimates(ind, cps, np.full(K, 1.0 / K))
            acc = np.ones(a.nmax, dtype=bool)
            for k, v in e.items():
                acc &= S[k] == bn.idx(k, v)
            accept.append(acc.mean())
            rej_est = prefix_estimates(ind * acc, cps, np.full(K, 1.0 / K))      # no accepted sample -> uniform guess
            Sw, w = bn.likelihood_weighting(a.nmax, e, rng)
            ess.append(w.sum() ** 2 / (w ** 2).sum() / a.nmax)
            lw_est = prefix_estimates(np.stack([(Sw[q] == k) * w for k in range(K)]), cps, np.full(K, 1.0 / K))
            tr = bn.gibbs_trace(q, e, a.nmax, rng)
            gi = np.stack([(tr == k) for k in range(K)]).astype(float)
            gb_est = prefix_estimates(gi, cps, np.full(K, 1.0 / K))
            gibbs_tau.append(autocorr_time((tr == int(np.argmax(exact))).astype(float)))
            for m, est in zip(methods, (prior_est, rej_est, lw_est, gb_est)):
                err[m][sd] = [tv(x, exact) for x in est]
            print(f"  seed {sd} done", flush=True)
        print(f"  rejection acceptance rate = {np.mean(accept):.5f} (expected {pe:.5f}); at N=100 expect {100 * pe:.1f} accepted samples")
        print(f"  likelihood-weighting effective sample fraction ESS/N = {np.mean(ess):.4f}")
        print(f"  Gibbs integrated autocorrelation time = {np.mean(gibbs_tau):.1f}  (ESS = N / tau)")
        print(f"  {'N':>9s} " + " ".join(f"{m[:22]:>24s}" for m in methods))
        for j, n in enumerate(cps):
            print(f"  {n:>9d} " + " ".join(f"{err[m][:, j].mean():>24.5f}" for m in methods))
        for m, mk in zip(methods, "x^os"):
            mean = err[m].mean(0)
            ax.plot(cps, mean, marker=mk, label=m)
            ax.fill_between(cps, err[m].min(0), err[m].max(0), alpha=.12)
        ax.plot(cps, 0.5 / np.sqrt(np.array(cps)), "k:", label="~1/√N reference")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sample count N"); ax.grid(alpha=.3, which="both")
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("total-variation error (band = min/max)")
    axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(HERE / "results/c3_sampling.png", dpi=140)
    print("saved", HERE / "results/c3_sampling.png")


if __name__ == "__main__":
    main()
