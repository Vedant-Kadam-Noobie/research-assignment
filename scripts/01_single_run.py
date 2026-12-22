"""Step 1: ONE scramble-and-recover run.

1. Load the true structure (1DUR) and its measured data.
2. Scramble every atom with Gaussian noise of size sigma (Å), using a fixed random seed.
3. Refine the coordinates with Adam to make calculated |F| match measured |F| (work set only).
4. Report RMSD to the true structure, and R-work / R-free, before and after.

Usage (from the project folder, with .venv active):
    python scripts\\01_single_run.py --sigma 0.3 --seed 0
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from SFC_Torch.Fmodel import SFcalculator

from restraints import atom_info, build_restraints, geometry_loss, geometry_rmsd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "vendor" / "SFcalculator_torch" / "tests" / "data"
RESULTS = ROOT / "results"

p = argparse.ArgumentParser()
p.add_argument("--sigma", type=float, default=0.3, help="noise size in Å")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=300, help="gradient steps")
p.add_argument("--lr", type=float, default=0.01, help="Adam step size (≈ Å per step)")
p.add_argument("--rescale-every", type=int, default=50, help="refit scale/solvent knobs every N steps")
p.add_argument("--geo-weight", type=float, default=0.0,
               help="weight of the bond/angle restraint term (0 = no restraints)")
args = p.parse_args()


# ---------------------------------------------------------------- setup
sfc = SFcalculator(str(DATA / "1dur.pdb"), mtzdata=str(DATA / "1dur.mtz"), set_experiment=True)
sfc.inspect_data()

true_pos = sfc.atom_pos_orth.detach().clone()  # ground truth, kept aside for RMSD
Fo = sfc.Fo                                    # measured amplitudes |F_obs|
work = torch.tensor(~sfc.free_flag & ~sfc.Outlier)  # dots the optimiser may use (the ~95%)
restraints = build_restraints(DATA / "1dur.pdb", true_pos)
print(f"restraints: {len(restraints['bonds'][0])} bonds, {len(restraints['angles'][0])} angle (1-3) pairs")
is_water = torch.tensor([res == "HOH" for _, res, _ in atom_info(DATA / "1dur.pdb")])
print(f"atoms: {(~is_water).sum().item()} protein/cluster, {is_water.sum().item()} water")


def forward(pos):
    """atoms -> predicted |F| for every reflection (protein + solvent, scaled)."""
    sfc.calc_fprotein(atoms_position_tensor=pos)
    sfc.calc_fsolvent()
    return sfc.calc_ftotal().abs()


def fit_scales(pos, initialize=False):
    """Refit the overall scale + solvent knobs for the given coordinates (coordinates fixed)."""
    with torch.no_grad():
        sfc.calc_fprotein(atoms_position_tensor=pos.detach().clone())
        sfc.calc_fsolvent()
    if not initialize:
        sfc.unfreeze_scales()
    sfc.get_scales_adam(lr=0.01, n_steps=50, sub_ratio=0.3, initialize=initialize)
    sfc.freeze_scales()  # while refining atoms, the gradient goes to coordinates only


def rmsd(pos, mask=None):
    sq = ((pos - true_pos) ** 2).sum(dim=1)
    if mask is not None:
        sq = sq[mask]
    return sq.mean().sqrt().item()


def rmsd_str(pos):
    return (f"RMSD all {rmsd(pos):.3f} | protein {rmsd(pos, ~is_water):.3f}"
            f" | water {rmsd(pos, is_water):.3f} Å")


def r_factors(pos):
    with torch.no_grad():
        Fc = forward(pos)
    rw, rf = sfc.get_rfactors(ftotal=Fc)
    return rw.item(), rf.item()


# ---------------------------------------------------------------- scramble
torch.manual_seed(args.seed)
pos0 = true_pos + args.sigma * torch.randn_like(true_pos)

fit_scales(pos0, initialize=True)  # fit scales to the SCRAMBLED model (no peeking at the truth)

rw0, rf0 = r_factors(pos0)
print(f"sigma={args.sigma} Å  seed={args.seed}")
print(f"BEFORE  {rmsd_str(pos0)}   R-work {rw0:.3f}   R-free {rf0:.3f}"
      f"   bond-RMSD {geometry_rmsd(pos0, restraints):.3f} Å")

# ---------------------------------------------------------------- refine
pos = pos0.clone().requires_grad_(True)
opt = torch.optim.Adam([pos], lr=args.lr)
history = {"step": [], "loss": [], "rmsd": [], "rmsd_protein": [], "rmsd_water": [],
           "r_work": [], "r_free": []}
t0 = time.time()

for step in range(args.steps + 1):
    if step > 0 and step % args.rescale_every == 0:
        fit_scales(pos)

    Fc = forward(pos)
    # least-squares loss on amplitudes, work set only, normalised so it's ~ unit-free
    data_loss = ((Fc[work] - Fo[work]) ** 2).sum() / (Fo[work] ** 2).sum()
    geo_loss = geometry_loss(pos, restraints)
    loss = data_loss + args.geo_weight * geo_loss

    if step % 10 == 0:
        rw, rf = sfc.get_rfactors(ftotal=Fc.detach())
        history["step"].append(step)
        history["loss"].append(loss.item())
        history["rmsd"].append(rmsd(pos.detach()))
        history["rmsd_protein"].append(rmsd(pos.detach(), ~is_water))
        history["rmsd_water"].append(rmsd(pos.detach(), is_water))
        history["r_work"].append(rw.item())
        history["r_free"].append(rf.item())
        if step % 50 == 0:
            print(f"  step {step:4d}  data {data_loss.item():.4f}  geo {geo_loss.item():7.2f}"
                  f"  {rmsd_str(pos.detach())}  R-work {rw.item():.3f}  R-free {rf.item():.3f}")

    if step == args.steps:
        break
    opt.zero_grad()
    loss.backward()
    opt.step()

final = pos.detach()
fit_scales(final)
rw1, rf1 = r_factors(final)
print(f"AFTER   {rmsd_str(final)}   R-work {rw1:.3f}   R-free {rf1:.3f}"
      f"   bond-RMSD {geometry_rmsd(final, restraints):.3f} Å")
print(f"({time.time() - t0:.0f} s for {args.steps} steps)")

# ---------------------------------------------------------------- plot
RESULTS.mkdir(exist_ok=True)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
a1.plot(history["step"], history["rmsd"], label="all atoms")
a1.plot(history["step"], history["rmsd_protein"], label="protein + Fe-S clusters")
a1.plot(history["step"], history["rmsd_water"], label="water")
a1.legend()
a1.set(xlabel="step", ylabel="RMSD to true structure (Å)", title="Distance from the truth")
a2.plot(history["step"], history["r_work"], label="R-work (train)")
a2.plot(history["step"], history["r_free"], label="R-free (held out)")
a2.axhline(0.153, ls="--", c="grey", lw=1, label="deposited model")
a2.set(xlabel="step", ylabel="R", title="Fit to the data")
a2.legend()
geo_tag = f"geometry restraints w={args.geo_weight}" if args.geo_weight > 0 else "no restraints"
fig.suptitle(f"1DUR scrambled with σ = {args.sigma} Å (seed {args.seed}), {geo_tag}")
fig.tight_layout()
out = RESULTS / f"single_run_sigma{args.sigma}_seed{args.seed}_geo{args.geo_weight}.png"
fig.savefig(out, dpi=120)
print("plot saved:", out)
