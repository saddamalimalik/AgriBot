"""C1: parameter counts, Bayes-ball d-separation on the 6 independence queries, numeric confirmation.

  python C_bayesnet/c1_dsep.py [--bn C_bayesnet/data/bayes_net.json]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from C_bayesnet.bn import BN

HERE = Path(__file__).parent
QUERIES = [("Sun", "Rain", []), ("Sun", "Rain", ["Colour"]), ("Rain", "Ripe", ["SoilMoisture"]),
           ("Rain", "Irrigation", ["Disease"]), ("LeafSpots", "Colour", ["Disease"]), ("Sun", "Disease", ["Firmness"])]


def numeric_dependence(bn, X, Y, Z):
    """max_z,x,y |P(x,y|z) - P(x|z)P(y|z)| computed from the full joint."""
    J = bn.joint()
    names = bn.names
    keep = [names.index(v) for v in [X, Y] + Z]
    other = tuple(i for i in range(len(names)) if i not in keep)
    P = J.sum(axis=other)                         # axes in increasing original index order
    srt = sorted(keep)
    perm = [srt.index(names.index(v)) for v in [X, Y] + Z]
    P = np.transpose(P, perm)                     # axes: X, Y, Z...
    Pz = P.sum(axis=(0, 1))
    Px_z = P.sum(axis=1) / np.where(Pz > 0, Pz, 1)
    Py_z = P.sum(axis=0) / np.where(Pz > 0, Pz, 1)
    Pxy_z = P / np.where(Pz > 0, Pz, 1)
    dev = np.abs(Pxy_z - Px_z[:, None, ...] * Py_z[None, ...])
    return float(dev.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bn", default=str(HERE / "data/bayes_net.json"))
    a = ap.parse_args()
    bn = BN.load(a.bn)
    print(f"free parameters: network = {bn.n_params()}   full joint = {bn.n_joint_params()}   "
          f"(ratio {bn.n_joint_params() / bn.n_params():.0f}x)")
    for v in bn.names:
        k = int(np.prod([bn.card[p] for p in bn.parents[v]] or [1])) * (bn.card[v] - 1)
        print(f"   {v:13s} parents={bn.parents[v]}  params={k}")
    print()
    for X, Y, Z in QUERIES:
        sep, path = bn.d_separated(X, Y, Z)
        dev = numeric_dependence(bn, X, Y, Z)
        cond = f" | {', '.join(Z)}" if Z else ""
        print(f"{X} ⊥ {Y}{cond}:  Bayes-ball says {'INDEPENDENT (d-separated)' if sep else 'DEPENDENT (active path ' + ' - '.join(path) + ')'}"
              f"   numeric max|P(x,y|z)-P(x|z)P(y|z)| = {dev:.2e}  -> {'independent' if dev < 1e-12 else 'dependent'}")
        for p, why in bn.explain(X, Y, Z):
            print(f"      path {' - '.join(p)}: {why}")
        assert sep == (dev < 1e-12)
    print("\nall 6 answers agree with the full joint")


if __name__ == "__main__":
    main()
