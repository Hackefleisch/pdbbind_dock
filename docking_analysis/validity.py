"""
docking_analysis.validity
-------------------------
**Physical validity of the poses the protocol returns** (Track 1, appendix material).

The success tables of :mod:`docking_analysis.benchmark` score a pose by its RMSD to the
crystal ligand alone. The PoseBusters benchmark set — one of the three sets docked here —
exists because that is not sufficient: a pose can sit within 2 Å and still be chemically or
sterically impossible. This module runs the published **PoseBusters** check battery
(``posebusters`` 0.6.5, ``redock`` configuration) over the pose each docking run actually
returns, so the paper can state the validity of its own output instead of assuming it.

Scope and conventions
~~~~~~~~~~~~~~~~~~~~~
* **One pose per docking run**: the best-ranked pose by the ranking score (default
  ``idelta_score``), for all six receptor state × protocol combinations of every complete
  complex of every set. That is the pose a user of the protocol would take.
* **Heavy atoms only, on both sides.** Hydrogens are stripped from the docked ligand and
  from the crystal reference before the checks. The project is heavy-atom by design (the
  inputs carry no hydrogens, the hit definition is a heavy-atom RMSD), the PDBbind reference
  SDFs carry hydrogens while the PoseBusters and Astex ones do not, and leaving that
  difference in place would make the identity checks incomparable between sets.
* **The receptor is the pose's own receptor**: the full complex is reconstructed from the
  stored diff and the ligand (``HETATM``/``UNK``) removed, so the repacked interface side
  chains of that trajectory are what the intermolecular checks see. Retained cofactors stay
  in the receptor file; waters were removed at preparation, so the water checks are vacuous.
* ``redock`` also reports PoseBusters' own ``RMSD ≤ 2Å``. It is kept as an **independent
  cross-check** of the symmetry-corrected RMSD of :mod:`docking.ligand_rmsd` and is *not*
  part of the ``pb_valid`` flag, which covers the 18 chemistry/geometry/clash checks only.

Usage::

    uv run python -m docking_analysis.validity [--sets pdbbind posebuster astex]
        [--score idelta_score] [--workers N] [--limit N] [--report-only]

Writes ``data/docking_stats/validity/{poses.parquet, summary.csv, config.json}`` and the
tables ``data/figures/benchmark/validity.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import DATA_DIR, EXTRACT_DIR, H5_DIRS, OUTPUT_DIR, PDBBIND_CLEANED_DIR

SET_LABELS = {"pdbbind": "PDBbind", "posebuster": "PoseBusters", "astex": "Astex Diverse"}
PROTOCOL_ORDER = [f"{s}_docking_{m}" for m in ("std", "perturb")
                  for s in ("crystal", "relax", "apo_relax")]
VALIDITY_DIR = EXTRACT_DIR / "validity"

PB_SET_DIRS = {
    "posebuster": DATA_DIR / "posebusters_paper_data" / "posebusters_benchmark_set",
    "astex":      DATA_DIR / "posebusters_paper_data" / "astex_diverse_set",
}

#: the 18 checks that make up ``pb_valid`` -- everything in the ``redock`` battery except the
#: RMSD to the crystal ligand, which is a *correctness* and not a *validity* statement.
PB_CHECKS = [
    "sanitization", "inchi_convertible", "all_atoms_connected", "no_radicals",
    "molecular_formula", "molecular_bonds", "double_bond_stereochemistry",
    "tetrahedral_chirality", "bond_lengths", "bond_angles", "internal_steric_clash",
    "aromatic_ring_flatness", "non-aromatic_ring_non-flatness", "double_bond_flatness",
    "internal_energy", "protein-ligand_maximum_distance", "minimum_distance_to_protein",
    "volume_overlap_with_protein",
]
COFACTOR_CHECKS = ["minimum_distance_to_organic_cofactors",
                   "minimum_distance_to_inorganic_cofactors",
                   "volume_overlap_with_organic_cofactors",
                   "volume_overlap_with_inorganic_cofactors"]


def reference_ligand(set_name: str, pdb: str) -> Path:
    """Path of the crystal ligand SDF used as the validity reference."""
    if set_name == "pdbbind":
        return PDBBIND_CLEANED_DIR / pdb / f"{pdb}_ligand.sdf"
    return PB_SET_DIRS[set_name] / pdb / f"{pdb}_ligand.sdf"


def _norm(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("≤", "<=").replace("å", "a")


# --------------------------------------------------------------------------- workers
_W: dict = {}


def _init_worker() -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    from rdkit import RDLogger
    from posebusters import PoseBusters
    RDLogger.DisableLog("rdApp.*")
    _W["buster"] = PoseBusters(config="redock", max_workers=0)
    _W["tmp"] = Path(tempfile.mkdtemp(prefix="pb_validity_"))


def _write_heavy_sdf(mol, path: Path) -> None:
    """Write *mol* as a heavy-atom SDF with explicit bond orders.

    The molecule must be **kekulised before the hydrogens are removed**. These ligands carry
    aromatic N-H systems whose kekulisation depends on the explicit proton; stripping the
    hydrogens first (or writing with ``SetKekulize(False)``, which emits aromatic bond orders)
    leaves a molecule RDKit cannot kekulise on read, and PoseBusters then reports a
    ``sanitization`` failure that is an artefact of this writer rather than a property of the
    pose. Checked on the Astex sample: 3 of 8 complexes were affected.

    A molecule that genuinely does not sanitise falls through to a best-effort write, so the
    check battery reports the real failure.
    """
    from rdkit import Chem
    m = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(m)
        Chem.Kekulize(m, clearAromaticFlags=True)
        heavy = Chem.RemoveHs(m, sanitize=False)
        with Chem.SDWriter(str(path)) as w:
            w.write(heavy)
        return
    except Exception:
        pass
    heavy = Chem.RemoveHs(Chem.Mol(mol), sanitize=False)
    with Chem.SDWriter(str(path)) as w:
        w.SetKekulize(False)
        w.write(heavy)


def _check_complex(task: tuple[str, str, str]) -> list[dict]:
    """All six returned poses of one complex, with their PoseBusters report."""
    from rdkit import Chem
    from docking.result import Result

    set_name, pdb, score_col = task
    tmp: Path = _W["tmp"]
    rows: list[dict] = []
    try:
        res = Result(str(H5_DIRS[set_name] / f"{pdb}.h5"), pdb,
                     load_structure=True, autocorrect=True)
        df = res.docking_df

        ref_src = reference_ligand(set_name, pdb)
        ref_mol = Chem.MolFromMolFile(str(ref_src), sanitize=False, removeHs=False)
        if ref_mol is None:
            raise ValueError(f"reference ligand unreadable: {ref_src}")
        ref_path = tmp / "ref.sdf"
        _write_heavy_sdf(ref_mol, ref_path)

        for protocol, g in df.groupby("type", sort=False):
            row = {"set": set_name, "pdb": pdb, "protocol": protocol, "n_poses": len(g)}
            try:
                idx = int(g[score_col].idxmin())
                row.update(pose_index=idx,
                           score=float(df.at[idx, score_col]),
                           rmsd_to_crystal=float(df.at[idx, "rmsd_to_crystal"]))

                pred_path = tmp / "pred.sdf"
                _write_heavy_sdf(res.docked_mol(idx), pred_path)

                rec_path = tmp / "rec.pdb"
                block = res.docked_pdb(idx)
                keep = [ln for ln in block.split("\n")
                        if not (ln.startswith("HETATM") and ln[17:20] == "UNK")]
                rec_path.write_text("\n".join(keep))

                rep = _W["buster"].bust(mol_pred=str(pred_path), mol_true=str(ref_path),
                                        mol_cond=str(rec_path), full_report=False)
                rec = rep.iloc[0].to_dict()
                row.update({_norm(k): v for k, v in rec.items()})
            except Exception as exc:                        # one pose failed
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    except Exception as exc:                                 # whole complex failed
        rows.append({"set": set_name, "pdb": pdb, "protocol": None,
                     "error": f"{type(exc).__name__}: {exc}"})
    return rows


# --------------------------------------------------------------------------- driver
def complete_ids(set_name: str) -> list[str]:
    cx = pd.read_parquet(EXTRACT_DIR / f"{set_name}_full" / "complexes.parquet")
    ok = cx["complete"].fillna(False).astype(bool)
    return sorted(cx.loc[ok, "pdb"].astype(str))


def run(sets: list[str], score_col: str, workers: int, limit: int | None,
        out_dir: Path) -> pd.DataFrame:
    from multiprocessing import Pool

    tasks = []
    for s in sets:
        ids = complete_ids(s)
        if limit:
            ids = ids[:limit]
        tasks += [(s, p, score_col) for p in ids]
    print(f"[validity] {len(tasks)} complexes -> {len(tasks) * 6} poses, {workers} workers",
          flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows: list[dict] = []
    with Pool(workers, initializer=_init_worker) as pool:
        for i, res in enumerate(pool.imap_unordered(_check_complex, tasks, chunksize=4), 1):
            rows += res
            if i % 250 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"[validity] {i}/{len(tasks)} complexes  {el/60:.1f} min  "
                      f"({el/i:.2f} s/complex, eta {(len(tasks)-i)*el/i/60:.0f} min)", flush=True)

    df = pd.DataFrame(rows)
    for c in PB_CHECKS + COFACTOR_CHECKS + ["rmsd_<=_2a"]:
        if c in df.columns:
            df[c] = df[c].astype("boolean")
    present = [c for c in PB_CHECKS if c in df.columns]
    df["pb_valid"] = df[present].fillna(True).all(axis=1) & df["error"].isna() \
        if "error" in df.columns else df[present].fillna(True).all(axis=1)
    df.to_parquet(out_dir / "poses.parquet", index=False)
    print(f"[validity] written: {out_dir / 'poses.parquet'}  ({len(df)} rows, "
          f"{(time.time()-t0)/60:.1f} min)", flush=True)
    return df


# --------------------------------------------------------------------------- report
def summarise(df: pd.DataFrame, cutoff: float = 2.0) -> pd.DataFrame:
    present = [c for c in PB_CHECKS if c in df.columns]
    rows = []
    for (s, proto), g in df[df["protocol"].notna()].groupby(["set", "protocol"]):
        hit = g["rmsd_to_crystal"] <= cutoff
        row = {"set": s, "protocol": proto, "complexes": len(g),
               "top1": 100 * hit.mean(),
               "pb_valid": 100 * g["pb_valid"].mean(),
               "top1_and_valid": 100 * (hit & g["pb_valid"]).mean(),
               "valid_given_hit": 100 * g.loc[hit, "pb_valid"].mean() if hit.any() else np.nan,
               "valid_given_miss": 100 * g.loc[~hit, "pb_valid"].mean() if (~hit).any() else np.nan}
        for c in present:
            row[c] = 100 * g[c].fillna(True).mean()
        if "rmsd_<=_2a" in g.columns:
            row["pb_rmsd_agree"] = 100 * (g["rmsd_<=_2a"].fillna(False) == hit).mean()
        rows.append(row)
    out = pd.DataFrame(rows)
    out["_o"] = out["protocol"].map({p: i for i, p in enumerate(PROTOCOL_ORDER)})
    return out.sort_values(["_o", "set"]).drop(columns="_o").reset_index(drop=True)


def report(df: pd.DataFrame, out_md: Path, cutoff: float = 2.0) -> None:
    s = summarise(df, cutoff)
    present = [c for c in PB_CHECKS if c in df.columns]
    L: list[str] = ["# Physical validity of the returned poses (PoseBusters)", "",
                    "One pose per docking run — the best-ranked by the ranking score — checked with the",
                    "published PoseBusters battery (`posebusters` 0.6.5, `redock` configuration), heavy atoms",
                    "only on both sides. `pb_valid` = all 18 chemistry / geometry / clash checks pass; it does",
                    "**not** include the RMSD, which is reported separately as `top1`.", ""]

    L += ["## Validity against correctness, per receptor state × protocol", "",
          "| set | protocol | complexes | top1 (%) | pb_valid (%) | top1 & valid (%) | valid \\| hit (%) | valid \\| miss (%) |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        L.append(f"| {SET_LABELS.get(r['set'], r['set'])} | `{r['protocol']}` | {r['complexes']:.0f} | "
                 f"{r['top1']:.1f} | {r['pb_valid']:.1f} | {r['top1_and_valid']:.1f} | "
                 f"{r['valid_given_hit']:.1f} | {r['valid_given_miss']:.1f} |")
    L += ["", "`valid | hit` and `valid | miss` are the validity rates among the runs whose returned pose is,",
          "and is not, within the RMSD cutoff. If the two agree, physical validity carries no information",
          "about pose correctness that the RMSD does not already carry.", ""]

    L += ["## Pass rate per check (%)", ""]
    hdr = "| set | protocol | " + " | ".join(c.replace("_", " ") for c in present) + " |"
    L += [hdr, "|" + "---|" * (len(present) + 2)]
    for _, r in s.iterrows():
        L.append(f"| {SET_LABELS.get(r['set'], r['set'])} | `{r['protocol']}` | "
                 + " | ".join(f"{r[c]:.1f}" for c in present) + " |")
    if "pb_rmsd_agree" in s.columns:
        L += ["", "## Cross-check of the RMSD definition", "",
              "Agreement between PoseBusters' own `RMSD ≤ 2Å` verdict and this project's",
              "symmetry-corrected in-place `rmsd_to_crystal ≤ 2 Å` on the same poses:", "",
              "| set | protocol | agreement (%) |", "|---|---|---|"]
        for _, r in s.iterrows():
            L.append(f"| {SET_LABELS.get(r['set'], r['set'])} | `{r['protocol']}` | {r['pb_rmsd_agree']:.1f} |")

    err = df[df.get("error").notna()] if "error" in df.columns else df.iloc[:0]
    L += ["", f"Rows with an error: **{len(err)}** of {len(df)}."]
    if len(err):
        top = err["error"].str.slice(0, 60).value_counts().head(8)
        L += ["", "| error | n |", "|---|---|"] + [f"| `{k}` | {v} |" for k, v in top.items()]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(L) + "\n")
    print(f"[validity] written: {out_md}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--sets", nargs="+", default=list(SET_LABELS), choices=list(SET_LABELS))
    ap.add_argument("--score", default="idelta_score", help="ranking score that picks the pose")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None, help="first N complexes per set (timing)")
    ap.add_argument("--cutoff", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=VALIDITY_DIR)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)

    if a.report_only:
        df = pd.read_parquet(a.out / "poses.parquet")
    else:
        df = run(a.sets, a.score, a.workers, a.limit, a.out)
        summarise(df, a.cutoff).to_csv(a.out / "summary.csv", index=False)
        (a.out / "config.json").write_text(json.dumps(
            {"sets": a.sets, "score": a.score, "cutoff": a.cutoff, "limit": a.limit,
             "config": "redock", "heavy_atoms_only": True,
             "pb_checks": PB_CHECKS}, indent=2))
    report(df, OUTPUT_DIR / "benchmark" / "validity.md", a.cutoff)


if __name__ == "__main__":
    main()
