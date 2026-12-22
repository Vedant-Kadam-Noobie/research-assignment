"""Step 3: plot the recovery curve from results/sweep.csv.

Usage:
    python scripts\\03_plot.py            # reads results/sweep.csv
    python scripts\\03_plot.py --quick    # reads results/sweep_quick.csv
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument("--quick", action="store_true")
p.add_argument("--tag", default="", help="read results/sweep_<tag>.csv")
args = p.parse_args()
tag = args.tag or ("quick" if args.quick else "")
CSV = ROOT / "results" / (f"sweep_{tag}.csv" if tag else "sweep.csv")

with open(CSV, newline="") as f:
    rows = list(csv.DictReader(f))
by_sigma = defaultdict(list)
for r in rows:
    by_sigma[float(r["sigma"])].append({k: float(v) for k, v in r.items() if v not in ("", None)})
sigmas = sorted(by_sigma)


def col(key):
    """per-sigma arrays of a column (one value per seed)"""
    return [np.array([r[key] for r in by_sigma[s]]) for s in sigmas]


# ------------------------------------------------------------ summary table
print(f"{'sigma':>6} {'n':>2} {'start RMSD':>11} {'end RMSD':>9} {'vs baseline':>12} {'R-free':>7} {'water end':>10}")
for s in sigmas:
    rs = by_sigma[s]
    m = lambda k: np.mean([r[k] for r in rs])
    print(f"{s:6.2f} {len(rs):2d} {m('start_rmsd_protein'):11.3f} {m('end_rmsd_protein'):9.3f} "
          f"{m('end_rmsd_protein_vs_baseline'):12.3f} {m('end_r_free'):7.3f} {m('end_rmsd_water'):10.3f}")

# ------------------------------------------------------------ figure
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))

# left: start vs end distance (the recovery curve)
start = col("start_rmsd_protein")
end_true = col("end_rmsd_protein")
end_base = col("end_rmsd_protein_vs_baseline")
x = [v.mean() for v in start]
for vals, label, c in [(end_true, "after refinement (vs deposited)", "C0"),
                       (end_base, "after refinement (vs baseline)", "C1")]:
    a1.errorbar(x, [v.mean() for v in vals], yerr=[v.std() for v in vals],
                marker="o", capsize=3, label=label, color=c)
    for xi, v in zip(start, vals):
        a1.scatter(xi, v, s=10, alpha=0.4, color=c)
lim = max(x) * 1.05
a1.plot([0, lim], [0, lim], "k--", lw=1, label="no improvement (end = start)")
a1.set(xlabel="protein RMSD before refinement (Å)", ylabel="protein RMSD after refinement (Å)",
       title="Recovery: how far from the truth do we end up?")
a1.legend(fontsize=8)

# right: R-free before and after
a2.errorbar(sigmas, [v.mean() for v in col("end_r_free")], yerr=[v.std() for v in col("end_r_free")],
            marker="o", capsize=3, label="R-free after")
a2.errorbar(sigmas, [np.nanmean(v) for v in col("start_r_free")], marker="s", ls=":",
            label="R-free before (scrambled)")
a2.axhline(0.146, ls="--", c="grey", lw=1, label="deposited model")
a2.set(xlabel="noise σ (Å, per axis)", ylabel="R-free", title="Fit to held-out data")
a2.legend(fontsize=8)

fig.suptitle("1DUR (2.0 Å): radius of convergence of coordinate refinement against X-ray data")
fig.tight_layout()
out = CSV.with_suffix(".png")
fig.savefig(out, dpi=130)
print("\nplot saved:", out)
