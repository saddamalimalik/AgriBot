"""C2: exact inference by enumeration and variable elimination (3+ orders) for the 4 queries.

  python C_bayesnet/c2_inference.py
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from C_bayesnet.bn import BN

HERE = Path(__file__).parent
QUERIES = [
    ("Ripe", {"Colour": "red", "Sugar": "high", "LeafSpots": "yes"}),
    ("Disease", {"Colour": "yellow", "Firmness": "soft"}),
    ("Rain", {"LeafSpots": "yes", "Irrigation": "off"}),
    ("Ripe", {"Colour": "green", "Sugar": "high", "LeafSpots": "yes", "Firmness": "soft"}),
]
ORDERS = ["min-fill", "min-degree", "topological", "reverse-topological"]


def main():
    bn = BN.load(HERE / "data/bayes_net.json")
    for q, e in QUERIES:
        ev = ", ".join(f"{k}={v}" for k, v in e.items())
        t0 = time.perf_counter()
        p = bn.enumerate_query([q], e)
        te = time.perf_counter() - t0
        print(f"\nP({q} | {ev})")
        print(f"  enumeration           { {k: round(float(x), 5) for k, x in zip(bn.values[q], p)} }   time {te * 1e3:.2f} ms")
        for h in ORDERS:
            runs = [bn.variable_elimination([q], e, h) for _ in range(500)]
            pv, st = runs[0]
            to, tl = (np.median([s[k] for _, s in runs]) * 1e3 for k in ("t_order", "t_elim"))
            assert np.allclose(pv, p)
            print(f"  VE {h:20s} max factor = {st['max_factor']:3d} entries   choose order {to:.3f} ms + eliminate {tl:.3f} ms   order {st['order']}")


if __name__ == "__main__":
    main()
