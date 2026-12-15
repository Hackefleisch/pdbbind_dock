"""
start_dependency.import_source
------------------------------
Reduce Josephine Eboh's project folder to what this repository needs, and verify it.

Her folder is ~27 GB, almost all of it the 47 100 docked pose PDBs and the 12 000 generated
starting structures. Every number she reported is already in the Rosetta score files, so the
import keeps the score tables, the docking inputs, and the 157 starting structures that were
actually docked, and leaves the pose PDBs behind.

It does read all 59 100 of those PDBs once, to pull out the **ligand heavy-atom coordinates**.
That is what makes her runs comparable with the rest of the project: her protocol reported a
name-matched RMSD against the relaxed holo complex, and from the coordinates the import
recomputes ``rmsd_to_crystal`` — symmetry-corrected, in place, against the crystal ligand, with
:mod:`docking.ligand_rmsd`, exactly as Track 1 does (see :mod:`start_dependency.ligand`). The
coordinates are stored, so this stays re-derivable without her folder. Total: about 86 MB.

What is written (under ``<START_DEPENDENCY_DIR>`` = ``data/start_dependency/``)::

    starts.parquet            12 000 rows, one per generated starting point
    poses.parquet             47 100 rows, one per docked pose
    ligand_xyz/<pdb>_<variant>.npz   ligand heavy-atom coordinates of all 59 100 structures,
                              ordered to match the crystal reference
    inputs/<pdb>/             relax.pdb (her native), LIG.params, LIG.pdb, LIG_conformers.pdb,
                              ligand.conf.sdf, ligand.sdf, and crystal_ligand.sdf (the RMSD
                              reference, from this project's PDBbind tree)
    starting_structures/<pdb>_<variant>/<start>.pdb    the 157 docked starts
    source/                   her own output, unmodified: success_rates/ (the twelve
                              analysis/success_rates.csv), figures/ (her cross-complex
                              scatter plots), pymol_pictures/, the project report and the
                              presentation
    manifest.json             source paths, the folder mapping with checksums, the crystal
                              references and their frame check, counts, the verification result

and the per-run summary is refreshed as tracked package data in
``start_dependency/success_rates.csv``.

Verification: every one of the 314 success rates recomputed from the score tables **on her own
convention** must equal the value in her ``analysis/success_rates.csv``, and every starting RMSD
must equal the one in her ``starting_points/scores.csv``. The import fails if they do not. This
is the provenance check, deliberately independent of the recomputed crystal RMSDs.

Usage::

    uv run python -m start_dependency.import_source [--source DIR] [--workers N]
                                                    [--no-structures] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from docking_analysis.constants import START_DEPENDENCY_DIR

from .data import (
    DIRECTIONS,
    HER_SUCCESS_RMSD,
    INPUTS_DIR,
    LIGAND_XYZ_DIR,
    MANIFEST_PATH,
    N_POSES_PER_RUN,
    N_STARTS_GENERATED,
    POSES_PATH,
    PROTOCOL_OF,
    SOURCE_FOLDERS,
    START_STRUCTURES_DIR,
    STARTS_PATH,
    SUCCESS_RATES_PATH,
    SUCCESS_RMSD,
    read_score_table,
    summarise,
)
from .ligand import (
    crystal_reference,
    her_input_dir,
    ligand_xyz_from_pdb,
    reference_check,
    save_ligand_xyz,
)

DEFAULT_SOURCE = Path.home() / "Projects" / "docking_start_dependency"

#: ``inputs/<pdb>/<name>`` <- the file in her tree. 4j1p was done first, from ``structures/``;
#: the other five from ``structures_2/<pdb>/`` after she reorganised.
INPUT_FILES = ["relax.pdb", "LIG.params", "LIG.pdb", "LIG_conformers.pdb", "ligand.conf.sdf", "ligand.sdf"]


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _direction_dir(run_dir: Path, direction: str) -> Path:
    """Her ``no perturb`` folder is spelled with a space in two of the twelve runs."""
    if direction == "perturb":
        return run_dir / "perturb"
    for name in ("no_perturb", "no perturb"):
        if (run_dir / name).is_dir():
            return run_dir / name
    raise FileNotFoundError(f"no 'no perturb' directory in {run_dir}")


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


def _extract_batch(args) -> tuple[list, np.ndarray]:
    """Ligand heavy-atom coordinates of a batch of her structures (runs in a worker)."""
    keys, paths, name_to_pos, n_heavy = args
    xyz = np.empty((len(keys), n_heavy, 3), dtype=np.float32)
    for i, path in enumerate(paths):
        xyz[i] = ligand_xyz_from_pdb(path, name_to_pos, n_heavy)
    return keys, xyz


def _start_pdb_paths(src: Path, folder: str) -> dict[str, Path]:
    """``start id -> path`` over her six RMSD bins of generated starting structures."""
    out = {}
    for path in (src / folder / "starting_points").glob("*/*.pdb"):
        out[path.stem] = path
    return out


def extract_ligand_xyz(src: Path, pdb: str, variant: str, ref, starts: pd.DataFrame,
                       poses: pd.DataFrame, pool: ProcessPoolExecutor,
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Ligand coordinates of every generated start and every docked pose, in crystal order.

    Her pose PDBs are read once here and are not copied; the coordinates are what the import
    keeps. Returns arrays aligned with the rows of ``starts`` and ``poses``.

    A pose is keyed by ``(perturb, pose id)``: she ran both directions from the same starting
    structures and Rosetta named the outputs the same way, so ``relax_0860_0001`` exists once in
    ``perturb/`` and once in ``no perturb/`` as two different poses.
    """
    folder = SOURCE_FOLDERS[(pdb, variant)]
    run_dir = src / folder
    name_to_pos, n_heavy = ref.name_to_pos, ref.n_heavy

    batches = []
    start_paths = _start_pdb_paths(src, folder)
    missing = [s for s in starts["start"] if s not in start_paths]
    if missing:
        raise FileNotFoundError(f"{folder}: {len(missing)} starting structures missing, "
                                f"e.g. {missing[:3]}")
    ids = list(starts["start"])
    batches.append(([("start", s) for s in ids], [start_paths[s] for s in ids],
                    name_to_pos, n_heavy))

    for direction in DIRECTIONS:
        dir_path = _direction_dir(run_dir, direction)
        perturb = direction == "perturb"
        sub = poses[poses["perturb"] == perturb]
        for start, g in sub.groupby("start", sort=True):
            pose_ids = list(g["pose"])
            batches.append(([(perturb, p) for p in pose_ids],
                            [dir_path / start / f"{p}.pdb" for p in pose_ids],
                            name_to_pos, n_heavy))

    collected: dict = {}
    for batch_keys, batch_xyz in pool.map(_extract_batch, batches):
        collected.update(zip(batch_keys, batch_xyz))
    expected = len(starts) + len(poses)
    if len(collected) != expected:
        raise AssertionError(f"{pdb}_{variant}: {len(collected)} unique structures extracted, "
                             f"expected {expected}")

    start_xyz = np.stack([collected[("start", s)] for s in starts["start"]])
    pose_xyz = np.stack([collected[(bool(p), i)]
                         for p, i in zip(poses["perturb"], poses["pose"])])
    return start_xyz, pose_xyz


def _source_input_dir(src: Path, pdb: str) -> tuple[Path, dict[str, str]]:
    """Where her docking inputs for one complex live, and how the file names map."""
    if pdb == "4j1p":
        return src / "structures", {
            "relax.pdb": "relax.pdb", "LIG.params": "LIG.params", "LIG.pdb": "LIG.pdb",
            "LIG_conformers.pdb": "LIG_conformers.pdb", "ligand.conf.sdf": "ligand.conf.sdf",
            "ligand.sdf": "relax.sdf",
        }
    return src / "structures_2" / pdb, {
        "relax.pdb": "relax.pdb", "LIG.params": "LIG.params", "LIG.pdb": "LIG.pdb",
        "LIG_conformers.pdb": "LIG_conformers.pdb", "ligand.conf.sdf": "ligand.conf.sdf",
        "ligand.sdf": f"{pdb}_lig.sdf",
    }


# --------------------------------------------------------------------------- score tables
def read_run(src: Path, pdb: str, variant: str) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Read one complex × variant: its 1 000 starting points and its docked poses."""
    run_dir = src / SOURCE_FOLDERS[(pdb, variant)]

    starts = read_score_table(run_dir / "starting_points" / "scores.csv")
    starts.insert(0, "variant", variant)
    starts.insert(0, "pdb", pdb)
    starts = starts.rename(columns={"description": "start"})

    start_rmsd = dict(zip(starts["start"], starts["rmsd_to_relax"]))

    pose_frames, problems = [], []
    docked: set[str] = set()
    for direction in DIRECTIONS:
        dir_path = _direction_dir(run_dir, direction)
        for start_dir in sorted(p for p in dir_path.iterdir() if p.is_dir()):
            start = start_dir.name
            scores = start_dir / "scores.csv"
            if not scores.exists():
                problems.append({"run": f"{pdb}_{variant}", "direction": direction,
                                 "start": start, "problem": "no scores.csv"})
                continue
            df = read_score_table(scores)
            if len(df) != N_POSES_PER_RUN:
                problems.append({"run": f"{pdb}_{variant}", "direction": direction, "start": start,
                                 "problem": f"{len(df)} poses, expected {N_POSES_PER_RUN}"})
            df = df.rename(columns={"description": "pose"})
            df.insert(0, "start", start)
            df.insert(0, "perturb", direction == "perturb")
            df.insert(0, "variant", variant)
            df.insert(0, "pdb", pdb)
            df["pose_index"] = df["pose"].str.rsplit("_", n=1).str[-1].astype(int)
            df["start_rmsd_relax"] = start_rmsd.get(start)   # her reference; the crystal one is added later
            pose_frames.append(df)
            docked.add(start)

    starts["docked"] = starts["start"].isin(docked)
    poses = pd.concat(pose_frames, ignore_index=True)
    return starts, poses, problems


def verify(src: Path, runs: pd.DataFrame) -> list[dict]:
    """Compare every recomputed success rate with the value in her own analysis table.

    This is the provenance check, so it uses **her** definition — ``success_rate_relax``
    (``rmsd_to_relax < 2``, name-matched, relaxed reference) and ``start_rmsd_relax`` — not the
    crystal-referenced numbers the import reports as its headline.
    """
    mismatches = []
    indexed = runs.set_index(["pdb", "variant", "direction", "start"])
    for (pdb, variant), folder in SOURCE_FOLDERS.items():
        hers = pd.read_csv(src / folder / "analysis" / "success_rates.csv", skiprows=1)
        hers.columns = [c.strip() for c in hers.columns]
        for _, row in hers.iterrows():
            start = str(row["description"]).strip()
            for col, direction in [("perturb success rate", "perturb"),
                                   ("no perturb success rate", "no_perturb")]:
                key = (pdb, variant, direction, start)
                if key not in indexed.index:
                    mismatches.append({"run": f"{pdb}_{variant}", "start": start,
                                       "direction": direction, "problem": "missing from import"})
                    continue
                mine = float(indexed.loc[key, "success_rate_relax"])
                theirs = float(str(row[col]).strip().rstrip("%"))
                if abs(mine - theirs) > 0.01:
                    mismatches.append({"run": f"{pdb}_{variant}", "start": start, "direction": direction,
                                       "problem": f"success rate {mine:.2f}% vs {theirs:.2f}% in her table"})
                start_rmsd = float(indexed.loc[key, "start_rmsd_relax"])
                if abs(start_rmsd - float(row["starting RMSD"])) > 1e-6:
                    mismatches.append({"run": f"{pdb}_{variant}", "start": start, "direction": direction,
                                       "problem": f"starting RMSD {start_rmsd} vs {row['starting RMSD']}"})
    return mismatches


# --------------------------------------------------------------------------- file copying
def copy_inputs(src: Path, out: Path, refs: dict) -> dict[str, dict[str, str]]:
    """Her docking inputs, plus the crystal ligand each RMSD is measured against."""
    record: dict[str, dict[str, str]] = {}
    for pdb in sorted({p for p, _ in SOURCE_FOLDERS}):
        src_dir, names = _source_input_dir(src, pdb)
        dst_dir = out / pdb
        dst_dir.mkdir(parents=True, exist_ok=True)
        record[pdb] = {}
        for target in INPUT_FILES:
            source_file = src_dir / names[target]
            if not source_file.exists():
                raise FileNotFoundError(source_file)
            shutil.copy2(source_file, dst_dir / target)
            record[pdb][target] = str(source_file.relative_to(src))
        shutil.copy2(refs[pdb].source, dst_dir / "crystal_ligand.sdf")
        record[pdb]["crystal_ligand.sdf"] = str(refs[pdb].source)
    return record


def copy_start_structures(src: Path, out: Path, starts: pd.DataFrame) -> int:
    """The 157 starting structures that were docked, from her binned ``starting_points/``."""
    n = 0
    for (pdb, variant), folder in SOURCE_FOLDERS.items():
        wanted = starts.loc[(starts.pdb == pdb) & (starts.variant == variant) & starts.docked, "start"]
        dst_dir = out / f"{pdb}_{variant}"
        dst_dir.mkdir(parents=True, exist_ok=True)
        for start in wanted:
            hits = list((src / folder / "starting_points").glob(f"*/{start}.pdb"))
            if not hits:
                raise FileNotFoundError(f"{folder}/starting_points/*/{start}.pdb")
            shutil.copy2(hits[0], dst_dir / f"{start}.pdb")
            n += 1
    return n


def copy_source_material(src: Path, out: Path) -> list[str]:
    """Her own output, kept unmodified: the analysis tables, the figures and the write-ups."""
    copied = []
    rates = out / "success_rates"
    rates.mkdir(parents=True, exist_ok=True)
    for (pdb, variant), folder in SOURCE_FOLDERS.items():
        shutil.copy2(src / folder / "analysis" / "success_rates.csv", rates / f"{pdb}_{variant}.csv")
        copied.append(f"success_rates/{pdb}_{variant}.csv")

    for src_dir, dst_name in [("full plots", "figures"), ("Pymol_pictures", "pymol_pictures")]:
        if (src / src_dir).is_dir():
            shutil.copytree(src / src_dir, out / dst_name, dirs_exist_ok=True)
            copied.append(f"{dst_name}/ <- {src_dir}/")

    for src_name, dst_name in [("WPP Josephine Eboh.pdf", "WPP_Josephine_Eboh.pdf"),
                               ("presentation.pdf", "presentation.pdf")]:
        if (src / src_name).exists():
            shutil.copy2(src / src_name, out / dst_name)
            copied.append(dst_name)
    return copied


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                    help=f"Josephine's project folder (default: {DEFAULT_SOURCE})")
    ap.add_argument("--out", type=Path, default=START_DEPENDENCY_DIR)
    ap.add_argument("--no-structures", action="store_true",
                    help="only the score tables; skip the docking inputs, starts and source material")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4),
                    help="processes reading her pose PDBs for the ligand coordinates")
    ap.add_argument("--force", action="store_true", help="overwrite an existing import")
    args = ap.parse_args(argv)

    src: Path = args.source.expanduser()
    out: Path = args.out
    if not src.is_dir():
        print(f"source folder not found: {src}", file=sys.stderr)
        return 2
    if STARTS_PATH.exists() and not args.force:
        print(f"{STARTS_PATH} exists; pass --force to re-import", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)

    print("  crystal-ligand references (this project's RMSD convention):")
    refs, ref_checks = {}, []
    for pdb in sorted({p for p, _ in SOURCE_FOLDERS}):
        refs[pdb] = crystal_reference(pdb, src)
        check = reference_check(refs[pdb], src)
        ref_checks.append(check)
        print(f"    {pdb}: {check['n_heavy']:2d} heavy atoms, {check['n_automorphisms']:5d} "
              f"automorphisms, her relaxed reference sits "
              f"{check['relaxed_vs_crystal_rmsd']:.3f} A from the crystal ligand "
              f"({Path(check['crystal_ligand']).parent.parent.name}/)")

    all_starts, all_poses, problems = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        for (pdb, variant), folder in SOURCE_FOLDERS.items():
            starts, poses, probs = read_run(src, pdb, variant)
            ref = refs[pdb]
            start_xyz, pose_xyz = extract_ligand_xyz(src, pdb, variant, ref, starts, poses, pool)
            starts["rmsd_to_crystal"] = ref.rmsd(start_xyz)
            poses["rmsd_to_crystal"] = ref.rmsd(pose_xyz)
            poses["start_rmsd"] = poses["start"].map(
                dict(zip(starts["start"], starts["rmsd_to_crystal"])))
            save_ligand_xyz(pdb, variant, starts["start"], start_xyz,
                            poses["pose"], poses["perturb"], pose_xyz, LIGAND_XYZ_DIR)
            hits = 100 * (poses["rmsd_to_crystal"] <= SUCCESS_RMSD).mean()
            print(f"  {pdb}_{variant:12s} ({folder:9s}): {len(starts):5d} starts, "
                  f"{int(starts.docked.sum()):3d} docked, {len(poses):6d} poses, "
                  f"{hits:5.2f} % within {SUCCESS_RMSD:g} A of the crystal ligand")
            if len(starts) != N_STARTS_GENERATED:
                probs.append({"run": f"{pdb}_{variant}", "problem": f"{len(starts)} starting points"})
            all_starts.append(starts)
            all_poses.append(poses)
            problems += probs

    starts = pd.concat(all_starts, ignore_index=True)
    poses = pd.concat(all_poses, ignore_index=True)
    runs = summarise(poses, starts)

    print(f"\n  totals: {len(starts):,} starting points, {len(poses):,} poses, {len(runs)} docking runs")
    if problems:
        print("  problems:")
        for p in problems:
            print(f"    {p}")

    print("\n  verifying against her analysis/success_rates.csv ...")
    mismatches = verify(src, runs)
    if mismatches:
        print(f"  FAILED: {len(mismatches)} mismatches", file=sys.stderr)
        for m in mismatches[:20]:
            print(f"    {m}", file=sys.stderr)
        return 1
    print(f"  all {len(runs)} of her success rates and starting RMSDs reproduce exactly")
    aligned = 100 * (poses["rmsd_to_crystal"] <= SUCCESS_RMSD).mean()
    hers = 100 * (poses["rmsd_to_relax"] < HER_SUCCESS_RMSD).mean()
    print(f"  pose-level hit rate: {hers:.2f} % on her convention, "
          f"{aligned:.2f} % on this project's (crystal reference, symmetry-corrected)")

    starts.to_parquet(STARTS_PATH, index=False)
    poses.to_parquet(POSES_PATH, index=False)
    runs.to_csv(SUCCESS_RATES_PATH, index=False, float_format="%.6g")
    print(f"\n  wrote {STARTS_PATH}  ({STARTS_PATH.stat().st_size / 1e6:.1f} MB)")
    print(f"  wrote {POSES_PATH}  ({POSES_PATH.stat().st_size / 1e6:.1f} MB)")
    print(f"  wrote {SUCCESS_RATES_PATH}  ({len(runs)} rows, tracked)")

    inputs_record: dict = {}
    n_structures = 0
    source_material: list[str] = []
    if not args.no_structures:
        inputs_record = copy_inputs(src, INPUTS_DIR, refs)
        n_structures = copy_start_structures(src, START_STRUCTURES_DIR, starts)
        source_material = copy_source_material(src, out / "source")
        print(f"  copied docking inputs for {len(inputs_record)} complexes, "
              f"{n_structures} starting structures, {len(source_material)} source items")

    manifest = {
        "imported": date.today().isoformat(),
        "source": str(src),
        "note": ("Reduced copy of Josephine Eboh's starting-position study. Her pose PDBs "
                 "(~27 GB) were not copied: the score tables hold every number she reported, "
                 "and the ligand heavy-atom coordinates extracted from them are kept in "
                 "ligand_xyz/, so the crystal-referenced RMSDs stay re-derivable."),
        "design": {
            "complexes": sorted({p for p, _ in SOURCE_FOLDERS}),
            "variants": {
                "high_res": "starting points from transform_perturb.xml (Transform cycles=500 + HighResDocker + FinalMinimizer)",
                "no_high_res": "starting points from transform_perturb_no_high_res.xml (Transform cycles=1, no high-resolution stage)",
            },
            "directions": {
                "perturb": "docked with transform_perturb.xml (initial_perturb=5.0)",
                "no_perturb": "docked with transform.xml (no initial_perturb)",
            },
            "protocols": {f"{k[0]}:{k[1]}": v for k, v in PROTOCOL_OF.items()},
            "n_starts_generated": N_STARTS_GENERATED,
            "n_poses_per_run": N_POSES_PER_RUN,
            "success_criterion": "rmsd_to_crystal <= 2 A (symmetry-corrected, in place, all heavy atoms, vs the crystal ligand) - this project's convention",
            "her_success_criterion": "rmsd_to_relax < 2 A (in place, all heavy atoms, by atom name, vs the relaxed holo complex) - kept as success_rate_relax",
        },
        "folder_mapping": [
            {"pdb": pdb, "variant": variant, "source_folder": folder,
             "starting_points_score_md5": _md5(src / folder / "starting_points" / "score.sc")}
            for (pdb, variant), folder in SOURCE_FOLDERS.items()
        ],
        "counts": {
            "starting_points": int(len(starts)),
            "docked_starts": int(starts.docked.sum()),
            "poses": int(len(poses)),
            "runs": int(len(runs)),
            "starting_structures_copied": n_structures,
        },
        "score_columns": [c for c in poses.columns if c not in
                          ("pdb", "variant", "perturb", "start", "pose", "pose_index", "start_rmsd")],
        "inputs": inputs_record,
        "source_material": source_material,
        "problems": problems,
        "crystal_references": ref_checks,
        "verification": ("all 314 success rates and starting RMSDs on her own convention "
                         "reproduce her analysis/success_rates.csv exactly"),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"  wrote {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
