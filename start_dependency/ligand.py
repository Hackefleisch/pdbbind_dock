"""
start_dependency.ligand
-----------------------
Putting Josephine Eboh's poses on **this project's RMSD convention**: the symmetry-corrected,
in-place, heavy-atom ligand RMSD against the **crystal** ligand
(:mod:`docking.ligand_rmsd`), instead of the name-matched RMSD against the relaxed holo complex
that her Rosetta protocol reported.

Three things are needed and all three check out:

1. **The crystal ligand.** Five of her six complexes are in `data/pdbbind_cleaned/`; `6c3e` is
   not, because the project's preparation drops complexes worse than 2.5 Å and 6c3e is 2.60 Å,
   so its crystal ligand is read from the raw download `data/pdbbind_2020plus/6c3e/`. The SDF
   used is copied into `data/start_dependency/inputs/<pdb>/crystal_ligand.sdf` at import, so the
   RMSDs can be recomputed later without the PDBbind tree.
2. **A common coordinate frame.** Her relaxed references sit 0.06–0.55 Å from the crystal
   ligand (symmetry-corrected, in place), so her structures were built in the crystal frame and
   an in-place comparison is meaningful. The numbers are reported by
   :func:`reference_check` and recorded in the import manifest.
3. **An atom correspondence.** Her ligand topology comes from the Rosetta ``LIG.params`` bond
   list and the element column of ``LIG.pdb``; it is matched onto the crystal ligand's
   heavy-atom graph by subgraph isomorphism. Any one isomorphism is enough, because
   :class:`~docking.ligand_rmsd.LigandSymmetry` then minimises over the full automorphism group.
   All six match with no unmapped atoms.

The ligand heavy-atom coordinates of every pose are extracted once (her pose PDBs are not
copied) and stored per complex × variant as ``data/start_dependency/ligand_xyz/<pdb>_<variant>.npz``,
already ordered to match the crystal reference — about 20 MB for all 59 100 structures, so the
RMSDs are re-derivable from the import alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

from docking.ligand_rmsd import LigandSymmetry
from docking_analysis.constants import PDBBIND_CLEANED_DIR, PDBBIND_RAW_DIR

from .data import LIGAND_XYZ_DIR

RDLogger.DisableLog("rdApp.*")

LIGAND_RESNAME = "UNK"   # her ligand residue, chain X, as written by Rosetta


@dataclass
class CrystalRef:
    """The crystal ligand of one complex as an RMSD reference for her poses."""

    pdb: str
    sym: LigandSymmetry
    ref: np.ndarray                 # (n_heavy, 3), in sym.heavy_idx order
    name_to_pos: dict[str, int]     # her PDB atom name -> position in that order
    source: Path                    # the SDF the reference came from

    @property
    def n_heavy(self) -> int:
        return self.sym.n_heavy

    def rmsd(self, xyz: np.ndarray) -> np.ndarray:
        """Symmetry-corrected in-place RMSD of poses ``(N, n_heavy, 3)`` to the crystal ligand."""
        return self.sym.rmsd_many(np.asarray(xyz, dtype=np.float64), self.ref)


# --------------------------------------------------------------------------- her ligand
def crystal_sdf_path(pdb: str) -> Path:
    """Where this project's crystal ligand for one of her complexes lives."""
    cleaned = PDBBIND_CLEANED_DIR / pdb / f"{pdb}_ligand.sdf"
    if cleaned.exists():
        return cleaned
    raw = PDBBIND_RAW_DIR / pdb / f"{pdb}_ligand.sdf"      # 6c3e: dropped by the 2.5 A filter
    if raw.exists():
        return raw
    raise FileNotFoundError(f"no crystal ligand SDF for {pdb} ({cleaned} / {raw})")


def her_input_dir(source_root: Path, pdb: str) -> Path:
    """Her docking-input directory: 4j1p was done first, from ``structures/``."""
    return source_root / "structures" if pdb == "4j1p" else source_root / "structures_2" / pdb


def _parse_lig_pdb(path: Path) -> list[tuple[str, str]]:
    """``(atom name, element)`` in file order, from her ``LIG.pdb``."""
    out = []
    for line in path.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            out.append((line[12:16].strip(), line[76:78].strip().capitalize()))
    return out


def _parse_params_bonds(path: Path) -> list[tuple[str, str]]:
    """Bonds as atom-name pairs, from the ``BOND`` / ``BOND_TYPE`` records of ``LIG.params``."""
    out = []
    for line in path.read_text().splitlines():
        if line.startswith("BOND"):
            f = line.split()
            if len(f) >= 3:
                out.append((f[1], f[2]))
    return out


def _heavy_graph_from_mol(mol: Chem.Mol, heavy_idx: np.ndarray) -> Chem.Mol:
    """The element-labelled heavy-atom graph of a molecule, in ``heavy_idx`` order."""
    pos = {int(h): i for i, h in enumerate(heavy_idx)}
    rw = Chem.RWMol()
    for h in heavy_idx:
        a = Chem.Atom(mol.GetAtomWithIdx(int(h)).GetAtomicNum())
        a.SetNoImplicit(True)
        rw.AddAtom(a)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in pos and j in pos and rw.GetBondBetweenAtoms(pos[i], pos[j]) is None:
            rw.AddBond(pos[i], pos[j], Chem.BondType.SINGLE)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out


def _her_heavy_graph(input_dir: Path) -> tuple[Chem.Mol, list[str]]:
    """Her ligand's heavy-atom graph and the atom names in its order."""
    atoms = _parse_lig_pdb(input_dir / "LIG.pdb")
    heavy = [(i, n) for i, (n, e) in enumerate(atoms) if e != "H"]
    pos = {i: k for k, (i, _) in enumerate(heavy)}
    index_of = {n: i for i, (n, _) in enumerate(atoms)}
    rw = Chem.RWMol()
    for i, _ in heavy:
        a = Chem.Atom(atoms[i][1])
        a.SetNoImplicit(True)
        rw.AddAtom(a)
    for n1, n2 in _parse_params_bonds(input_dir / "LIG.params"):
        i, j = index_of.get(n1), index_of.get(n2)
        if i in pos and j in pos and rw.GetBondBetweenAtoms(pos[i], pos[j]) is None:
            rw.AddBond(pos[i], pos[j], Chem.BondType.SINGLE)
    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    return mol, [n for _, n in heavy]


def crystal_reference(pdb: str, source_root: Path) -> CrystalRef:
    """Build the crystal-ligand reference and the atom-name map for one of her complexes."""
    sdf = crystal_sdf_path(pdb)
    mol = Chem.MolFromMolFile(str(sdf), removeHs=True, sanitize=False)
    if mol is None:
        raise ValueError(f"RDKit could not read {sdf}")
    sym = LigandSymmetry(mol)
    conf = mol.GetConformer()
    ref = np.array([list(conf.GetAtomPosition(int(i))) for i in sym.heavy_idx], dtype=np.float64)

    her_mol, her_names = _her_heavy_graph(her_input_dir(source_root, pdb))
    if her_mol.GetNumAtoms() != sym.n_heavy:
        raise ValueError(f"{pdb}: her ligand has {her_mol.GetNumAtoms()} heavy atoms, "
                         f"the crystal ligand {sym.n_heavy}")
    crystal_graph = _heavy_graph_from_mol(mol, sym.heavy_idx)
    match = crystal_graph.GetSubstructMatch(her_mol, useChirality=False)
    if not match:
        raise ValueError(f"{pdb}: her ligand graph does not match the crystal ligand graph")
    return CrystalRef(pdb=pdb, sym=sym, ref=ref,
                      name_to_pos={her_names[i]: int(match[i]) for i in range(len(her_names))},
                      source=sdf)


# --------------------------------------------------------------------------- coordinates
def ligand_xyz_from_pdb(path: Path | str, name_to_pos: dict[str, int], n_heavy: int) -> np.ndarray:
    """Ligand heavy-atom coordinates ``(n_heavy, 3)`` of one of her structures.

    Only the ``UNK`` residue lines are read; every other line of the ~172 kB file is skipped.
    """
    xyz = np.full((n_heavy, 3), np.nan)
    with open(path, "r") as fh:
        for line in fh:
            if line[17:20] != LIGAND_RESNAME or not line.startswith(("ATOM", "HETATM")):
                continue
            pos = name_to_pos.get(line[12:16].strip())
            if pos is not None:
                xyz[pos] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    if np.isnan(xyz).any():
        raise ValueError(f"ligand heavy atoms missing from {path}")
    return xyz


def reference_check(ref: CrystalRef, source_root: Path) -> dict:
    """How far her relaxed reference sits from the crystal ligand — the frame sanity check."""
    relax = her_input_dir(source_root, ref.pdb) / "relax.pdb"
    xyz = ligand_xyz_from_pdb(relax, ref.name_to_pos, ref.n_heavy)
    return {
        "pdb": ref.pdb,
        "crystal_ligand": str(ref.source),
        "n_heavy": ref.n_heavy,
        "n_automorphisms": ref.sym.n_automorphisms,
        "relaxed_vs_crystal_rmsd": round(float(ref.sym.rmsd(xyz, ref.ref)), 4),
        "relaxed_vs_crystal_rmsd_name_matched": round(
            float(LigandSymmetry.plain_rmsd(xyz, ref.ref)), 4),
    }


# --------------------------------------------------------------------------- storage
def ligand_xyz_path(pdb: str, variant: str, directory: Path = LIGAND_XYZ_DIR) -> Path:
    return directory / f"{pdb}_{variant}.npz"


def save_ligand_xyz(pdb: str, variant: str, start_ids, start_xyz,
                    pose_ids, pose_perturb, pose_xyz,
                    directory: Path = LIGAND_XYZ_DIR) -> Path:
    """Store the extracted coordinates, already in crystal heavy-atom order.

    A pose is identified by ``(pose_id, perturb)``, never by ``pose_id`` alone: she ran both
    directions from the same starting structures, so ``relax_0860_0001`` names one pose in
    ``perturb/`` and a different one in ``no perturb/``.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = ligand_xyz_path(pdb, variant, directory)
    np.savez_compressed(
        path,
        start_ids=np.asarray(list(start_ids), dtype=object),
        start_xyz=np.asarray(start_xyz, dtype=np.float32),
        pose_ids=np.asarray(list(pose_ids), dtype=object),
        pose_perturb=np.asarray(list(pose_perturb), dtype=bool),
        pose_xyz=np.asarray(pose_xyz, dtype=np.float32),
    )
    return path


def load_ligand_xyz(pdb: str, variant: str, directory: Path = LIGAND_XYZ_DIR) -> dict:
    """``{start_ids, start_xyz, pose_ids, pose_perturb, pose_xyz}`` for one complex × variant.

    ``pose_ids`` and ``pose_perturb`` together key a pose, in the row order of
    ``poses.parquet`` for that complex × variant.
    """
    with np.load(ligand_xyz_path(pdb, variant, directory), allow_pickle=True) as z:
        return {
            "start_ids": [str(x) for x in z["start_ids"]],
            "start_xyz": z["start_xyz"],
            "pose_ids": [str(x) for x in z["pose_ids"]],
            "pose_perturb": z["pose_perturb"],
            "pose_xyz": z["pose_xyz"],
        }
