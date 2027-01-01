"""C5: decision network (harvest vs wait): MEU and value of perfect information of the Firmness probe.

  python C_bayesnet/c5_decision.py
"""
import sys
from itertools import product
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from C_bayesnet.bn import BN

HERE = Path(__file__).parent


def load_utility(bn):
    """U[ripe, disease, decision] with decision 0 = harvest, 1 = wait, from the instructor's JSON."""
    U = np.full((bn.card["Ripe"], bn.card["Disease"], 2), np.nan)
    for r in bn.spec["utility"]:
        U[bn.idx("Ripe", r["Ripe"]), bn.idx("Disease", r["Disease"]), ["harvest", "wait"].index(r["decision"])] = r["U"]
    assert not np.isnan(U).any()
    return U


def meu(bn, evidence):
    """(max expected utility, best action, expected utilities, P(ripe,disease | e))."""
    post, _ = bn.variable_elimination(["Ripe", "Disease"], evidence)
    eu = np.einsum("rd,rda->a", post, load_utility(bn))
    return eu.max(), ["harvest", "wait"][int(eu.argmax())], eu, post


def prob_evidence(bn, evidence):
    J = bn.joint()
    idx = [slice(None)] * len(bn.names)
    for k, v in evidence.items():
        idx[bn.names.index(k)] = bn.idx(k, v)
    return J[tuple(idx)].sum()


def vpi_firmness(bn, evidence):
    base, act, eu, _ = meu(bn, evidence)
    pe = prob_evidence(bn, evidence)
    total, detail = 0.0, []
    for f in bn.values["Firmness"]:
        e2 = dict(evidence, Firmness=f)
        pf = prob_evidence(bn, e2) / pe
        m, a, _, _ = meu(bn, e2)
        total += pf * m
        detail.append((f, pf, m, a))
    return total - base, base, act, eu, detail


def main():
    bn = BN.load(HERE / "data/bayes_net.json")
    PROBE_COST = bn.spec["probe_cost"]
    ev = {"Colour": "red", "Sugar": "high", "LeafSpots": "yes"}
    vpi, base, act, eu, detail = vpi_firmness(bn, ev)
    print(f"evidence {ev}")
    print(f"  EU(harvest)={eu[0]:.3f}  EU(wait)={eu[1]:.3f}  ->  MEU = {base:.3f} by '{act}'")
    for f, pf, m, a in detail:
        print(f"  if Firmness={f:4s} (prob {pf:.3f}): MEU = {m:.3f} -> '{a}'")
    print(f"  VPI(Firmness) = {vpi:.4f}   probe cost = {PROBE_COST}   -> probe is {'worth it' if vpi > PROBE_COST else 'NOT worth it'} (net {vpi - PROBE_COST:+.3f})")

    print("\nscan over evidence settings (Colour, Sugar, LeafSpots each observed or not):")
    rows = []
    opts = {"Colour": [None] + bn.values["Colour"], "Sugar": [None] + bn.values["Sugar"], "LeafSpots": [None] + bn.values["LeafSpots"]}
    for c, s, l in product(*opts.values()):
        e = {k: v for k, v in zip(opts, (c, s, l)) if v is not None}
        v, base, act, eu, _ = vpi_firmness(bn, e)
        rows.append((v, e, base, act))
    rows.sort(key=lambda r: -r[0])
    print(f"  {'VPI':>7s}  {'MEU now':>8s}  action   evidence")
    for v, e, base, act in rows[:8]:
        print(f"  {v:7.3f}  {base:8.3f}  {act:7s}  {e}   {'<-- VPI > cost' if v > PROBE_COST else ''}")
    good = [r for r in rows if r[0] > PROBE_COST]
    print(f"\n{len(good)} of {len(rows)} evidence settings have VPI > {PROBE_COST}; best: {good[0][1] if good else None} with VPI {good[0][0]:.3f}" if good else "none exceed the cost")


if __name__ == "__main__":
    main()
