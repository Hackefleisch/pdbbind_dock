"""
start_dependency.data
---------------------
The experimental design of Josephine Eboh's starting-position study, the reader for her raw
Rosetta score tables, and the loaders for the imported tidy tables.

Design
~~~~~~
Six complexes (``3sff 4j1p 4w54 5bvw 5jga 6c3e``) × two **variants**, which differ only in how
the 1 000 candidate starting points were generated from the relaxed holo complex:

``high_res``
    ``transform_perturb.xml`` — ``Transform`` with ``cycles=500`` and ``initial_perturb="5.0"``,
    followed by ``HighResDocker`` + ``FinalMinimizer``. The starts are energy-minimised
    (median total score −342 … −1381 REU).
``no_high_res``
    ``transform_perturb_no_high_res.xml`` — the same ``Transform`` with ``cycles=1``, **no**
    high-resolution stage. The starts are unminimised and clash (median total score
    +1741 … +7194 REU).

From each variant 10–16 starts were picked to span the range of ligand RMSD to the relaxed
reference, and each selected start was docked twice with ``-nstruct 150``:

``perturb``
    ``transform_perturb.xml`` — ``Transform`` ``cycles=500``, ``initial_perturb="5.0"``.
``no_perturb``
    ``transform.xml`` — identical but **without** ``initial_perturb``, so the trajectory starts
    from the ligand exactly where the starting structure put it.

RMSD convention
~~~~~~~~~~~~~~~
**The headline RMSD is this project's**: ``rmsd_to_crystal``, the symmetry-corrected, in-place,
heavy-atom ligand RMSD against the **crystal** ligand, recomputed at import by
:mod:`start_dependency.ligand` from the ligand coordinates of every one of her structures, with
the same code (:mod:`docking.ligand_rmsd`) that corrects the main docking tables. A hit is
``rmsd_to_crystal <= 2`` Å, exactly as in Track 1.

Her own Rosetta protocol reported something else, and it is kept alongside so that her results
can be reproduced and the difference accounted for:

``rmsd_to_relax``
    her label — a Rosetta ``RMSDMetric`` (``rmsd_all_heavy``, chain X, ``use_native=1``): in
    place, all heavy atoms, **matched by atom name** (no symmetry correction), against the
    **relaxed holo complex**. Her criterion was ``rmsd_to_relax < 2``.
``ligand_rms_no_super_X``
    the automorphic (symmetry-corrected) in-place RMSD against the same relaxed native, written
    by ``InterfaceScoreCalculator``.

The two references are close — her relaxed ligands sit 0.06–0.55 Å from the crystal ligands, so
her structures were built in the crystal frame — but they are not the same quantity.
:func:`summarise` reports all three success rates (``success_rate``, ``success_rate_relax``,
``success_rate_relax_sym``) so that the step from her number to the aligned one is visible.

Tables written by :mod:`start_dependency.import_source` under ``<START_DEPENDENCY_DIR>``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``starts.parquet``
    12 000 rows — one per generated starting point (``pdb``, ``variant``, ``start``, ``docked``,
    the recomputed ``rmsd_to_crystal``, and every score column of the Rosetta score file).
``poses.parquet``
    47 100 rows — one per docked pose (``pdb``, ``variant``, ``perturb``, ``start``, ``pose``,
    ``pose_index``, the recomputed ``rmsd_to_crystal``, ``start_rmsd`` (of its starting pose, to
    the crystal), ``start_rmsd_relax``, and every score column).
``ligand_xyz/<pdb>_<variant>.npz``
    the ligand heavy-atom coordinates of all 59 100 structures, ordered to match the crystal
    reference, so ``rmsd_to_crystal`` is re-derivable without her pose PDBs (~20 MB).

``start_dependency/success_rates.csv`` (tracked package data) is the 314-row per-run summary
derived from them by :func:`summarise`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from docking_analysis.constants import START_DEPENDENCY_DIR

# --------------------------------------------------------------------------- design
PDB_IDS = ["3sff", "4j1p", "4w54", "5bvw", "5jga", "6c3e"]
VARIANTS = ["high_res", "no_high_res"]
DIRECTIONS = ["perturb", "no_perturb"]

#: ``(pdb, variant) -> folder name in Josephine's project directory``.
#: Established twice over: by ``docking_folders_high_res`` / ``_low_res`` and the legend of her
#: ``scripts/splt.py``, and independently by the md5 of each
#: ``<folder>/starting_points/score.sc`` against ``backup/<pdb>_<variant>/starting_points/score.sc``,
#: the only place where her folders carry the complex name. Both agree on all twelve.
SOURCE_FOLDERS: dict[tuple[str, str], str] = {
    ("3sff", "high_res"): "Docking1",  ("3sff", "no_high_res"): "Docking2",
    ("4j1p", "high_res"): "Docking3",  ("4j1p", "no_high_res"): "Docking",
    ("4w54", "high_res"): "Docking4",  ("4w54", "no_high_res"): "Docking5",
    ("5bvw", "high_res"): "Docking6",  ("5bvw", "no_high_res"): "Docking7",
    ("5jga", "high_res"): "Docking8",  ("5jga", "no_high_res"): "Docking9",
    ("6c3e", "high_res"): "Docking10", ("6c3e", "no_high_res"): "Docking11",
}

#: the protocol each stage ran, as package data under ``start_dependency/protocols/``
PROTOCOL_OF = {
    ("starts", "high_res"):    "transform_perturb.xml",
    ("starts", "no_high_res"): "transform_perturb_no_high_res.xml",
    ("dock", "perturb"):       "transform_perturb.xml",
    ("dock", "no_perturb"):    "transform.xml",
}

N_STARTS_GENERATED = 1000   # -nstruct 1000 per complex x variant
N_POSES_PER_RUN = 150       # -nstruct 150 per start x direction

SUCCESS_RMSD = 2.0          # this project's hit: rmsd_to_crystal <= 2 A (as in Track 1)
HER_SUCCESS_RMSD = 2.0      # her criterion: rmsd_to_relax < 2 A (strict, and a different RMSD)

#: the RMSD bins she sorted the generated starts into
RMSD_BINS = [0, 2, 4, 6, 8, 10, float("inf")]
RMSD_BIN_LABELS = ["0-2", "2-4", "4-6", "6-8", "8-10", "10+"]

# --------------------------------------------------------------------------- paths
PACKAGE_DIR = Path(__file__).resolve().parent
PROTOCOLS_DIR = PACKAGE_DIR / "protocols"
SUCCESS_RATES_PATH = PACKAGE_DIR / "success_rates.csv"   # tracked package data, 314 rows
RUNS_PATH = SUCCESS_RATES_PATH                           # alias: one row per docking run

STARTS_PATH = START_DEPENDENCY_DIR / "starts.parquet"
POSES_PATH = START_DEPENDENCY_DIR / "poses.parquet"
MANIFEST_PATH = START_DEPENDENCY_DIR / "manifest.json"
INPUTS_DIR = START_DEPENDENCY_DIR / "inputs"                       # <pdb>/relax.pdb, LIG.params, ...
START_STRUCTURES_DIR = START_DEPENDENCY_DIR / "starting_structures"  # <pdb>_<variant>/<start>.pdb
LIGAND_XYZ_DIR = START_DEPENDENCY_DIR / "ligand_xyz"               # <pdb>_<variant>.npz, crystal order


# --------------------------------------------------------------------------- raw reader
def read_score_table(path: Path | str) -> pd.DataFrame:
    """Read one of Josephine's ``scores.csv`` files.

    She produced them from the Rosetta score file with ``cat score.sc | tr -s ' ' ','``, so the
    first line is the ``SEQUENCE:`` line, every data row starts with a literal ``SCORE:`` field
    and trailing separators leave empty columns behind. Returns the numeric score columns plus
    ``description``.
    """
    df = pd.read_csv(path, skiprows=1)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df.drop(columns=[c for c in ("SCORE:", "SEQUENCE:") if c in df.columns])
    df = df[pd.to_numeric(df["rmsd_to_relax"], errors="coerce").notna()]
    for col in df.columns:
        if col != "description":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- loaders
def load_starts(path: Path | str = STARTS_PATH) -> pd.DataFrame:
    """The 12 000 generated starting points (one row each)."""
    return pd.read_parquet(path)


def load_poses(path: Path | str = POSES_PATH) -> pd.DataFrame:
    """The 47 100 docked poses (one row each)."""
    return pd.read_parquet(path)


def load_runs(path: Path | str = SUCCESS_RATES_PATH) -> pd.DataFrame:
    """The per-run summary, one row per complex × variant × start × direction."""
    return pd.read_csv(path)


def rmsd_bin(rmsd: pd.Series) -> pd.Series:
    """Her starting-RMSD bins (``0-2`` … ``10+``) for a series of RMSD values."""
    return pd.cut(rmsd, bins=RMSD_BINS, labels=RMSD_BIN_LABELS, right=False)


# --------------------------------------------------------------------------- summary
def summarise(poses: pd.DataFrame, starts: pd.DataFrame) -> pd.DataFrame:
    """One row per docking run (complex × variant × start × direction).

    Everything named plainly (``success_rate``, ``start_rmsd``, ``best_rmsd``,
    ``rmsd_of_best_*``) is on **this project's convention**: symmetry-corrected, in place,
    against the crystal ligand, hit at ``<= 2`` Å.

    Two of her own numbers are carried along for provenance and for the step-by-step comparison
    in the report: ``success_rate_relax`` is exactly her published figure (``rmsd_to_relax < 2``,
    name-matched, relaxed reference) and reproduces her ``analysis/success_rates.csv``;
    ``success_rate_relax_sym`` applies symmetry correction but keeps her relaxed reference.
    """
    start_info = (
        starts.set_index(["pdb", "variant", "start"])[
            ["rmsd_to_crystal", "rmsd_to_relax", "total_score"]]
        .rename(columns={"rmsd_to_crystal": "start_rmsd",
                         "rmsd_to_relax": "start_rmsd_relax",
                         "total_score": "start_total_score"})
    )

    rows = []
    keys = ["pdb", "variant", "perturb", "start"]
    for (pdb, variant, perturb, start), g in poses.groupby(keys, sort=True):
        info = start_info.loc[(pdb, variant, start)]
        best_score = g.loc[g["total_score"].idxmin()]
        best_idelta = g.loc[g["interface_delta_X"].idxmin()]
        rows.append({
            "pdb": pdb,
            "variant": variant,
            "direction": "perturb" if perturb else "no_perturb",
            "start": start,
            "start_rmsd": float(info["start_rmsd"]),
            "start_rmsd_bin": str(rmsd_bin(pd.Series([info["start_rmsd"]])).iloc[0]),
            "start_rmsd_relax": float(info["start_rmsd_relax"]),
            "start_total_score": float(info["start_total_score"]),
            "n_poses": int(len(g)),
            "n_success": int((g["rmsd_to_crystal"] <= SUCCESS_RMSD).sum()),
            "success_rate": float(100 * (g["rmsd_to_crystal"] <= SUCCESS_RMSD).mean()),
            "success_rate_relax": float(100 * (g["rmsd_to_relax"] < HER_SUCCESS_RMSD).mean()),
            "success_rate_relax_sym": float(
                100 * (g["ligand_rms_no_super_X"] < HER_SUCCESS_RMSD).mean()),
            "best_rmsd": float(g["rmsd_to_crystal"].min()),
            "median_rmsd": float(g["rmsd_to_crystal"].median()),
            "rmsd_of_best_total_score": float(best_score["rmsd_to_crystal"]),
            "rmsd_of_best_interface_delta": float(best_idelta["rmsd_to_crystal"]),
            "best_total_score": float(best_score["total_score"]),
            "best_interface_delta": float(best_idelta["interface_delta_X"]),
        })
    out = pd.DataFrame(rows)
    return out.sort_values(["pdb", "variant", "start_rmsd", "direction"]).reset_index(drop=True)
