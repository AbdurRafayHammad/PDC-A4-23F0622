"""Reads results/raw_timings.csv, computes parallel metrics, writes results/metrics.csv."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw_timings.csv")
OUT = os.path.join(ROOT, "results", "metrics.csv")


def speedup(ts, tp):     return ts / tp
def efficiency(s, p):    return s / p
def cost(p, tp):         return p * tp
def overhead(p, tp, ts): return p * tp - ts
def serial_fraction(s, p):
    return np.nan if p == 1 else (1 / s - 1 / p) / (1 - 1 / p)   # Amdahl / Karp-Flatt form


def compute():
    df = pd.read_csv(RAW)
    med = df.groupby(["workload", "n", "p"])["time_sec"].median().reset_index()
    rows = []
    for (wl, n), g in med.groupby(["workload", "n"]):
        ts = g.loc[g.p == 0, "time_sec"].iloc[0]          # serial baseline
        for _, r in g[g.p > 0].iterrows():
            p, tp = int(r.p), r.time_sec
            s = speedup(ts, tp)
            rows.append(dict(workload=wl, n=int(n), p=p, T_S=ts, T_P=tp, speedup=s,
                             efficiency=efficiency(s, p), cost=cost(p, tp),
                             overhead=overhead(p, tp, ts), serial_fraction=serial_fraction(s, p)))
    return pd.DataFrame(rows)


def isoefficiency_note(m, target=0.6):
    """Bonus: for each p, smallest measured n whose E >= target."""
    lines = [f"Problem size needed for E >= {target} (from measured sizes):"]
    for p, g in m.groupby("p"):
        ok = g[g.efficiency >= target].sort_values("n")
        lines.append(f"  p={p}: " + (f"n >= {int(ok.n.iloc[0]):,}" if len(ok) else "larger than largest measured n"))
    return "\n".join(lines)


def main():
    m = compute()
    m.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    print(m.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()
    print(isoefficiency_note(m))


if __name__ == "__main__":
    main()
