import argparse, pickle, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
RES = HERE / "results"


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="maps/map_S.txt")
    ap.add_argument("--bmax", type=int, default=15)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--mud", type=float, default=0.6)
    ap.add_argument("--episodes", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--procs", type=int, default=None)
    return ap


def save(name, obj):
    RES.mkdir(exist_ok=True)
    (RES / name).write_bytes(pickle.dumps(obj))


def load(name):
    return pickle.loads((RES / name).read_bytes())


def smooth(x, w=200):
    x = np.asarray(x, float)
    n = len(x) // w
    return x[: n * w].reshape(n, w).mean(1)


def curve_plot(ax, results, key, label, w=200, color=None):
    from F_rl.rl import ci95
    arr = np.stack([smooth(r[key], w) for r in results])
    mean, ci = arr.mean(0), ci95(arr)
    xs = (np.arange(arr.shape[1]) + 1) * w
    line, = ax.plot(xs, mean, label=label, color=color)
    ax.fill_between(xs, mean - ci, mean + ci, alpha=0.2, color=line.get_color())
