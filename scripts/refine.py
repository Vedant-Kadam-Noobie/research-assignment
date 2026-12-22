"""Shared pieces of the experiment: load 1DUR, scramble, refine, measure.

Used by 02_sweep.py. (01_single_run.py is the earlier, standalone version of the same loop,
kept as-is because it produced the plots for the "what didn't work" story.)
"""
from pathlib import Path

import torch
from SFC_Torch.Fmodel import SFcalculator

from restraints import atom_info, build_restraints, geometry_loss, geometry_rmsd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "vendor" / "SFcalculator_torch" / "tests" / "data"
PDB = DATA / "1dur.pdb"
MTZ = DATA / "1dur.mtz"


class Experiment:
    """Holds the calculator, the true structure and everything that stays fixed between runs."""

    def __init__(self):
        self.sfc = SFcalculator(str(PDB), mtzdata=str(MTZ), set_experiment=True)
        self.sfc.inspect_data()
        self.true_pos = self.sfc.atom_pos_orth.detach().clone()
        self.Fo = self.sfc.Fo
        self.work = torch.tensor(~self.sfc.free_flag & ~self.sfc.Outlier)  # dots used for fitting
        self.restraints = build_restraints(PDB, self.true_pos)
        self.is_water = torch.tensor([res == "HOH" for _, res, _ in atom_info(PDB)])
        self.protein = ~self.is_water

    # ------------------------------------------------------------ forward model
    def forward(self, pos):
        """atoms -> predicted |F| for every reflection (protein + solvent, scaled)."""
        self.sfc.calc_fprotein(atoms_position_tensor=pos)
        self.sfc.calc_fsolvent()
        return self.sfc.calc_ftotal().abs()

    def fit_scales(self, pos, initialize=False):
        """Refit overall scale + solvent knobs for fixed coordinates, then freeze them."""
        with torch.no_grad():
            self.sfc.calc_fprotein(atoms_position_tensor=pos.detach().clone())
            self.sfc.calc_fsolvent()
        if not initialize:
            self.sfc.unfreeze_scales()
        self.sfc.get_scales_adam(lr=0.01, n_steps=50, sub_ratio=0.3, initialize=initialize)
        self.sfc.freeze_scales()

    # ------------------------------------------------------------ metrics
    @staticmethod
    def rmsd(a, b, mask=None):
        sq = ((a - b) ** 2).sum(dim=1)
        if mask is not None:
            sq = sq[mask]
        return sq.mean().sqrt().item()

    def r_factors(self, pos):
        with torch.no_grad():
            Fc = self.forward(pos)
        rw, rf = self.sfc.get_rfactors(ftotal=Fc)
        return rw.item(), rf.item()

    # ------------------------------------------------------------ the experiment
    def scramble(self, sigma, seed):
        """Gaussian noise of size sigma (Å, per axis) on every atom, reproducible via the seed."""
        g = torch.Generator().manual_seed(seed)
        noise = torch.randn(self.true_pos.shape, generator=g, dtype=self.true_pos.dtype)
        return self.true_pos + sigma * noise

    def refine(self, pos0, steps=300, lr=0.01, geo_weight=0.001, rescale_every=50, log_every=None):
        """Gradient descent on coordinates: data loss (work set) + geometry restraints.

        If log_every is set, prints the protein RMSD to the truth every log_every steps
        (to see whether a run is still improving or has stalled).
        """
        self.fit_scales(pos0, initialize=True)  # scales fitted to the scrambled model, not the truth
        pos = pos0.clone().requires_grad_(True)
        opt = torch.optim.Adam([pos], lr=lr)
        for step in range(steps):
            if log_every and step % log_every == 0:
                print(f"      step {step:5d}  protein RMSD "
                      f"{self.rmsd(pos.detach(), self.true_pos, self.protein):.3f} Å", flush=True)
            if step > 0 and step % rescale_every == 0:
                self.fit_scales(pos)
            Fc = self.forward(pos)
            data_loss = ((Fc[self.work] - self.Fo[self.work]) ** 2).sum() / (self.Fo[self.work] ** 2).sum()
            loss = data_loss + geo_weight * geometry_loss(pos, self.restraints)
            opt.zero_grad()
            loss.backward()
            opt.step()
        final = pos.detach().clone()
        self.fit_scales(final)
        return final

    def bond_rmsd(self, pos):
        return geometry_rmsd(pos, self.restraints)
