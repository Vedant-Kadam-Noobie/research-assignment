"""Step 2: the full experiment — how far can 1DUR be scrambled and still be recovered?

For every noise level sigma and every random seed:
    scramble the true structure  ->  refine against the X-ray data  ->  measure recovery

First it runs the no-noise BASELINE (refine the true structure itself). Where the baseline
ends up is the best our refinement can do, so recovery is also measured against it.

Results are appended to results/sweep.csv after every run. If the script is stopped,
just run it again: finished (sigma, seed) pairs are skipped.

Usage (from the project folder, with .venv active):
    python scripts\\02_sweep.py                 # full experiment (~1 hour on a laptop CPU)
    python scripts\\02_sweep.py --quick         # 2-minute smoke test, writes results/sweep_quick.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch

from refine import ROOT, Experiment

sys.stdout.reconfigure(encoding="utf-8")

p = argparse.ArgumentParser()
p.add_argument("--sigmas", type=float, nargs="+",
               default=[0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5], help="noise levels in Å (per axis)")
p.add_argument("--seeds", type=int, default=3, help="random scrambles per noise level")
p.add_argument("--steps", type=int, default=300)
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--geo-weight", type=float, default=0.001)
p.add_argument("--quick", action="store_true", help="tiny smoke test: 2 sigmas, 1 seed, 20 steps")
p.add_argument("--tag", default="", help="name suffix for output files, e.g. 'long' -> sweep_long.csv")
p.add_argument("--log-every", type=int, default=None, help="print RMSD every N steps inside each run")
args = p.parse_args()

if args.quick:
    args.sigmas, args.seeds, args.steps = [0.1, 0.5], 1, 20
    args.tag = args.tag or "quick"

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
suffix = f"_{args.tag}" if args.tag else ""
CSV = RESULTS / f"sweep{suffix}.csv"
BASELINE = RESULTS / f"baseline{suffix}.pt"

FIELDS = [
    "sigma", "seed",
    "start_rmsd_protein", "end_rmsd_protein",          # vs deposited (true) structure
    "end_rmsd_protein_vs_baseline",                    # vs where the unscrambled structure ends up
    "start_rmsd_water", "end_rmsd_water",
    "start_r_work", "start_r_free", "end_r_work", "end_r_free",
    "end_bond_rmsd", "seconds",
]

exp = Experiment()
print(f"1DUR: {exp.protein.sum().item()} protein/cluster atoms, {exp.is_water.sum().item()} waters, "
      f"{len(exp.Fo)} reflections")
settings = dict(steps=args.steps, lr=args.lr, geo_weight=args.geo_weight, log_every=args.log_every)
print("settings:", settings)

# ------------------------------------------------------------ baseline (sigma = 0)
if BASELINE.exists():
    baseline_pos = torch.load(BASELINE)
    print("baseline: loaded from", BASELINE.name)
else:
    print("baseline: refining the unscrambled structure ...", flush=True)
    t = time.time()
    baseline_pos = exp.refine(exp.true_pos.clone(), **settings)
    torch.save(baseline_pos, BASELINE)
    rw, rf = exp.r_factors(baseline_pos)
    print(f"baseline: protein RMSD {exp.rmsd(baseline_pos, exp.true_pos, exp.protein):.3f} Å, "
          f"R-work {rw:.3f}, R-free {rf:.3f}  ({time.time() - t:.0f} s)")

# ------------------------------------------------------------ resume support
done = set()
if CSV.exists():
    with open(CSV, newline="") as f:
        done = {(float(r["sigma"]), int(r["seed"])) for r in csv.DictReader(f)}
else:
    with open(CSV, "w", newline="") as f:
        csv.DictWriter(f, FIELDS).writeheader()

jobs = [(s, k) for s in args.sigmas for k in range(args.seeds) if (s, k) not in done]
print(f"{len(done)} runs already done, {len(jobs)} to go\n")

# ------------------------------------------------------------ the sweep
t_all = time.time()
for n, (sigma, seed) in enumerate(jobs, 1):
    t = time.time()
    pos0 = exp.scramble(sigma, seed)
    rw0, rf0 = exp.r_factors(pos0) if sigma > 0 else (None, None)
    final = exp.refine(pos0, **settings)
    rw1, rf1 = exp.r_factors(final)

    row = {
        "sigma": sigma, "seed": seed,
        "start_rmsd_protein": exp.rmsd(pos0, exp.true_pos, exp.protein),
        "end_rmsd_protein": exp.rmsd(final, exp.true_pos, exp.protein),
        "end_rmsd_protein_vs_baseline": exp.rmsd(final, baseline_pos, exp.protein),
        "start_rmsd_water": exp.rmsd(pos0, exp.true_pos, exp.is_water),
        "end_rmsd_water": exp.rmsd(final, exp.true_pos, exp.is_water),
        "start_r_work": rw0, "start_r_free": rf0, "end_r_work": rw1, "end_r_free": rf1,
        "end_bond_rmsd": exp.bond_rmsd(final),
        "seconds": round(time.time() - t, 1),
    }
    with open(CSV, "a", newline="") as f:
        csv.DictWriter(f, FIELDS).writerow(
            {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})

    elapsed = time.time() - t_all
    eta = elapsed / n * (len(jobs) - n)
    print(f"[{n:2d}/{len(jobs)}] sigma {sigma:<5} seed {seed}  "
          f"protein RMSD {row['start_rmsd_protein']:.3f} -> {row['end_rmsd_protein']:.3f} Å "
          f"(vs baseline {row['end_rmsd_protein_vs_baseline']:.3f})  "
          f"R-free {rf1:.3f}  [{row['seconds']:.0f} s, ~{eta / 60:.0f} min left]", flush=True)

print(f"\ndone. results in {CSV}")
print("next: python scripts\\03_plot.py" + (f" --tag {args.tag}" if args.tag else ""))
