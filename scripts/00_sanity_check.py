"""Step 0: load 1DUR, compute structure factors with SFCalculator, check R-work / R-free.

Run from the project folder:
    .venv\\Scripts\\python.exe scripts\\00_sanity_check.py
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # so "Å" prints correctly in the Windows console

import gemmi
from SFC_Torch.Fmodel import SFcalculator

DATA = Path(__file__).resolve().parent.parent / "vendor" / "SFcalculator_torch" / "tests" / "data"
PDB = str(DATA / "1dur.pdb")
MTZ = str(DATA / "1dur.mtz")

# --- What protein is this? (read the PDB header) ---
st = gemmi.read_structure(PDB)
print("Protein (PDB header):", st.info["_struct.title"] if "_struct.title" in st.info else "?")
print("Resolution (Å):      ", st.resolution or "?")
print("Space group:         ", st.spacegroup_hm)
print("Unit cell (Å, °):    ", st.cell)

# --- Build the calculator: model (PDB) + measured data (MTZ) ---
sfc = SFcalculator(PDB, mtzdata=MTZ, set_experiment=True)
sfc.inspect_data()  # sets up resolution bins, R-free split, etc.
print("Atoms:", sfc.atom_pos_orth.shape[0], "| reflections:", len(sfc.HKL_array))

# --- Forward model ---
sfc.calc_fprotein()   # F from the protein atoms (the Fourier sum)
sfc.calc_fsolvent()   # F from bulk (disordered) water, via the smooth mask
sfc.get_scales_adam(lr=0.01, n_steps=50, sub_ratio=0.3, initialize=True)  # fit overall scale/solvent params
Fmodel = sfc.calc_ftotal()  # protein + solvent, scaled: complex F per reflection

print(f"R-work: {sfc.r_work.item():.3f}   R-free: {sfc.r_free.item():.3f}")
