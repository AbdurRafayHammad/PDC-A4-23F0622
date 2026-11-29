"""Reads results/metrics.csv and saves plots to figures/."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
YL = {"time": "Execution time (s)", "speedup": "Speedup (T_S / T_P)",
      "eff": "Efficiency (S / p)", "ovh": "Total overhead T_o (s)"}
TT = {"time": "Execution time vs p", "speedup": "Speedup vs p",
      "eff": "Efficiency vs p", "ovh": "Total overhead vs p"}


def draw(ax, m, kind):
    for n, g in m.groupby("n"):
        g = g.sort_values("p")
        y = {"time": g.T_P, "speedup": g.speedup, "eff": g.efficiency, "ovh": g.overhead}[kind]
        ax.plot(g.p, y, marker="o", label=f"n = {n:,}")
    if kind == "speedup":
        ps = sorted(m.p.unique()); ax.plot(ps, ps, "k--", label="Ideal (S = p)")
    ax.set_xlabel("Number of processes (p)"); ax.set_ylabel(YL[kind]); ax.set_title(TT[kind])
    ax.set_xticks(sorted(m.p.unique())); ax.grid(alpha=.3); ax.legend()
    if kind == "time": ax.set_yscale("log")
    if kind == "ovh": ax.set_yscale("symlog")


def main():
    m = pd.read_csv(os.path.join(ROOT, "results", "metrics.csv"))
    os.makedirs(FIG, exist_ok=True)
    names = {"time": "1_time_vs_p", "speedup": "2_speedup_vs_p", "eff": "3_efficiency_vs_p", "ovh": "4_overhead_vs_p"}
    for k, nm in names.items():
        fig, ax = plt.subplots(figsize=(6, 4.5)); draw(ax, m, k); fig.tight_layout()
        fig.savefig(os.path.join(FIG, nm + ".png"), dpi=150); plt.close(fig)
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    for ax, k in zip(axs.flat, names): draw(ax, m, k)
    fig.suptitle("Monte-Carlo pi: parallel performance dashboard"); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "5_dashboard.png"), dpi=150); plt.close(fig)
    print("Figures saved to", FIG)


if __name__ == "__main__":
    main()
