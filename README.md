# Radius of convergence of X-ray refinement with SFCalculator

Scramble the atoms of a known protein structure (1DUR, 2.0 Å) with Gaussian noise of increasing size,
refine the coordinates by gradient descent against the measured structure factor amplitudes through
SFCalculator, and measure how far from the true structure the model ends up.

Requires Python 3.11 or 3.12.

## Setup

```
git clone https://github.com/Hekstra-Lab/SFcalculator_torch vendor/SFcalculator_torch
python -m venv .venv
.venv\Scripts\activate            # Windows (source .venv/bin/activate on Linux/macOS)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e vendor/SFcalculator_torch matplotlib
```

The test structure and data (`tests/data/1dur.pdb`, `tests/data/1dur.mtz`) come with the SFCalculator repo.

## Run

```
python scripts/00_sanity_check.py     # reproduce R-work / R-free of the deposited model
python scripts/01_single_run.py --sigma 0.3 --seed 0 --geo-weight 0.001   # one scramble-and-refine run
python scripts/02_sweep.py            # full sweep: 8 noise levels x 3 seeds (~25 min on a laptop CPU)
python scripts/03_plot.py             # summary table + results/sweep.png
```

Convergence check with longer refinement:
```
python scripts/02_sweep.py --tag long --steps 1500 --sigmas 0.5 0.75 1.0 --seeds 1 --log-every 100
```

## Files

| File | Purpose |
|---|---|
| `scripts/restraints.py` | Bond and angle (1-3 distance) restraints |
| `scripts/refine.py` | Load data, scramble, refine, metrics |
| `scripts/00_sanity_check.py` | Forward model check on the deposited structure |
| `scripts/01_single_run.py` | Single run with per-step plots |
| `scripts/02_sweep.py` | Noise sweep, writes `results/sweep.csv` (resumable) |
| `scripts/03_plot.py` | Plots the sweep |
