"""Geometry restraints: keep bond lengths and bond angles chemically sensible.

Idea: a protein's chemistry is known in advance (which atoms are bonded, and how long
those bonds should be). Real refinement programs always add this knowledge as a penalty,
so the optimiser can't fit noise by bending the molecule into impossible shapes.
In ML terms this is a regulariser / prior on the parameters (the coordinates).

We restrain two kinds of atom pairs:
  * 1-2 pairs: directly bonded atoms              (bond lengths, sd 0.02 Å)
  * 1-3 pairs: atoms bonded to a common neighbour (encodes bond angles, sd 0.04 Å)

Target distances are taken from the deposited model. For bonds and angles this is
essentially "ideal chemistry": in a well-refined structure they sit within ~0.02 Å
of textbook values. (A caveat to note in the write-up.)
"""
import gemmi
import torch

# covalent radii (Å); two atoms are "bonded" if closer than r_i + r_j + tolerance
COVALENT_RADIUS = {"C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "Fe": 1.32}
TOLERANCE = 0.45


def atom_info(pdb_path):
    """Element and residue name for every atom, in file order (same order SFCalculator uses)."""
    st = gemmi.read_structure(str(pdb_path))
    info = []
    for cra in st[0].all():  # one entry per atom: (chain, residue, atom)
        info.append((cra.atom.element.name, cra.residue.name, cra.atom.pos))
    return info


def build_restraints(pdb_path, true_pos):
    info = atom_info(pdb_path)
    assert len(info) == true_pos.shape[0], "atom count mismatch between gemmi and SFCalculator"
    # sanity check: same ordering as SFCalculator
    first = torch.tensor([info[0][2].x, info[0][2].y, info[0][2].z], dtype=true_pos.dtype)
    assert torch.allclose(first, true_pos[0], atol=1e-3), "atom ordering mismatch"

    elements = [e for e, _, _ in info]
    is_water = torch.tensor([r == "HOH" for _, r, _ in info])
    radius = torch.tensor([COVALENT_RADIUS.get(e, 0.8) for e in elements], dtype=true_pos.dtype)

    d = torch.cdist(true_pos, true_pos)
    cutoff = radius[:, None] + radius[None, :] + TOLERANCE
    bonded = (d < cutoff) & ~is_water[:, None] & ~is_water[None, :]
    bonded.fill_diagonal_(False)

    # 1-2 pairs (bonds)
    i12, j12 = torch.triu(bonded, diagonal=1).nonzero(as_tuple=True)

    # 1-3 pairs (angles): bonded to a common atom, but not bonded to each other
    two_step = (bonded.float() @ bonded.float()) > 0
    two_step = two_step & ~bonded
    two_step.fill_diagonal_(False)
    i13, j13 = torch.triu(two_step, diagonal=1).nonzero(as_tuple=True)

    return {
        "bonds": (i12, j12, d[i12, j12], 0.02),
        "angles": (i13, j13, d[i13, j13], 0.04),
    }


def geometry_loss(pos, restraints):
    """Mean squared deviation in units of sd (a chi-squared per restraint), bonds + angles."""
    total, n = 0.0, 0
    for i, j, d0, sd in restraints.values():
        dist = (pos[i] - pos[j]).norm(dim=1)
        total = total + (((dist - d0) / sd) ** 2).sum()
        n += len(i)
    return total / n


def geometry_rmsd(pos, restraints):
    """RMS deviation of bond lengths (Å) — the standard 'is the geometry sane?' number."""
    i, j, d0, _ = restraints["bonds"]
    return ((pos[i] - pos[j]).norm(dim=1) - d0).pow(2).mean().sqrt().item()
