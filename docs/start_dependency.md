# Starting-position dependence of RosettaLigand

**Source:** [`start_dependency/`](../start_dependency/) — `data.py` (design, reader, loaders),
`import_source.py` (reduction of the original project folder), `report.py` (tables, figures),
`protocols/` (the four Rosetta input files she ran).
**Study and data:** Josephine Eboh, Feb–Mar 2025. **Import and this page:** 2026-12-08.

The experiment asks one question that the main benchmark cannot: RosettaLigand is given a
starting position for the ligand, so **how much of the outcome is decided before the search
begins?** It is the only part of the project that varies the starting position systematically,
and the only one that isolates the `initial_perturb` option of the `Transform` mover.

---

## 1. Design

Six complexes — `3sff`, `4j1p`, `4w54`, `5bvw`, `5jga`, `6c3e` — each in two **variants** that
differ only in how 1 000 candidate starting positions were generated from the relaxed holo
complex (`-nstruct 1000`, the relaxed complex as both input and native):

| variant | protocol | `Transform` | high-resolution stage | resulting starts |
|---|---|---|---|---|
| `high_res` | `transform_perturb.xml` | `cycles=500`, `initial_perturb=5.0` | `HighResDocker` + `FinalMinimizer` | energy-minimised; median total score −339 … −1 382 REU |
| `no_high_res` | `transform_perturb_no_high_res.xml` | `cycles=1`, `initial_perturb=5.0` | none | unminimised and clashing; median total score +629 … +13 452 REU |

From each of the twelve sets, 10–16 starts were selected to span the range of ligand RMSD to
the relaxed reference (she binned all 1 000 into 0–2, 2–4, 4–6, 6–8, 8–10 and 10+ Å and picked
from each bin). Every selected start was then docked twice, `-nstruct 150` each, with the
relaxed holo complex as the native:

| direction | protocol | difference |
|---|---|---|
| `perturb` | `transform_perturb.xml` | `Transform` translates the ligand by up to 5 Å before the Monte-Carlo search |
| `no_perturb` | `transform.xml` | identical, but **no** initial translation — the search starts where the structure put the ligand |

Both docking protocols run the full `Transform` → `HighResDocker` → `FinalMinimizer` →
`InterfaceScoreCalculator` sequence; `transform.xml` and `transform_perturb.xml` differ by the
single attribute `initial_perturb="5.0"`.

**Totals:** 12 000 generated starting points, 157 of them docked, 47 100 docked poses, 314
docking runs (complex × variant × start × direction), 59 100 Rosetta trajectories in all.

## 2. RMSD convention — aligned with the rest of the paper

Her Rosetta protocol reported `rmsd_to_relax`, a `RMSDMetric` with `rmsd_type="rmsd_all_heavy"`,
`residue_selector` = chain X, `use_native=1`: in place, all ligand heavy atoms, **matched by
atom name** (no symmetry correction), against the **relaxed holo complex**. That is not the
quantity the rest of this project reports, so it is **not** what these tables use.

**The headline RMSD here is `rmsd_to_crystal`** — symmetry-corrected, in place, all heavy atoms,
against the **crystal ligand**, computed with [`docking/ligand_rmsd.py`](../docking/ligand_rmsd.py),
the same code that corrects the main docking tables. A hit is `rmsd_to_crystal` ≤ 2 Å, exactly as
in Track 1. It is recomputed at import by [`start_dependency/ligand.py`](../start_dependency/ligand.py)
from the ligand coordinates of every one of her 59 100 structures. Three things had to hold, and
all three do (recorded in `manifest.json` under `crystal_references`):

| requirement | status |
|---|---|
| **a crystal ligand per complex** | five of her six are in `data/pdbbind_cleaned/`; `6c3e` is not, because this project's preparation drops complexes worse than 2.5 Å and 6c3e is 2.60 Å, so its crystal ligand comes from the raw download `data/pdbbind_2020plus/6c3e/`. The SDF actually used is copied to `data/start_dependency/inputs/<pdb>/crystal_ligand.sdf`. |
| **one coordinate frame** | her relaxed references sit **0.06–0.55 Å** from the crystal ligands (3sff 0.545, 5jga 0.367, 5bvw 0.239, 6c3e 0.107, 4w54 0.097, 4j1p 0.063), so her structures were built in the crystal frame and an in-place comparison is meaningful. |
| **an atom correspondence** | her ligand topology (the `LIG.params` bond list plus the element column of `LIG.pdb`) is matched onto the crystal ligand’s heavy-atom graph by subgraph isomorphism. All six match with no unmapped atom. Any one isomorphism suffices, because `LigandSymmetry` then minimises over the full automorphism group (2–4 automorphisms per ligand here). |

Her own figures are kept alongside, so her published results stay reproducible and the step
between the two conventions is visible — pose-level hit rate over all 47 100 poses:

| her definition (name-matched, vs relaxed) | + symmetry correction (still vs relaxed) | + crystal reference (**used here**) |
|---|---|---|
| 5.54 % | 6.25 % | 6.21 % |

Neither change moves the study: symmetry correction adds ~0.7 points, and moving the reference
from her relaxed complex to the crystal ligand takes a little of that back. The per-run columns
are `success_rate` (aligned), `success_rate_relax` (hers, and what the import verifies against
her files) and `success_rate_relax_sym` (the middle step).

**One asymmetry remains, by design.** The reference is the crystal ligand, but she docked into
the *relaxed* receptor, so a perfect reproduction of her relaxed pose scores 0.06–0.55 Å rather
than 0. This is exactly the situation of the `relax` and `apo_relax` receptor states of the main
benchmark, which are also scored against the crystal ligand.

## 3. What was imported, and what was left behind

Her project folder (`~/Projects/docking_start_dependency`, 27 GB) is almost entirely pose PDBs.
Everything she reported is already in the Rosetta score files, so `start_dependency.import_source`
keeps the score tables, the docking inputs and the 157 starting structures that were actually
docked, and leaves the 47 100 pose PDBs and the 11 843 undocked starting structures where they
are — 86 MB in total.

It does read all 59 100 of those PDBs once, for the **ligand heavy-atom coordinates**, which are
what section 2 needs and are kept, so `rmsd_to_crystal` stays re-derivable without her folder.

```
data/start_dependency/                       (git-ignored)
  starts.parquet          12 000 rows — one per generated starting point, all score terms
                          plus the recomputed rmsd_to_crystal
  poses.parquet           47 100 rows — one per docked pose, all score terms plus
                          rmsd_to_crystal and the RMSD of its starting pose
  ligand_xyz/<pdb>_<variant>.npz   ligand heavy-atom coordinates of all 59 100 structures,
                          ordered to match the crystal reference (13 MB)
  inputs/<pdb>/           relax.pdb (her native), LIG.params, LIG.pdb, LIG_conformers.pdb,
                          ligand.conf.sdf, ligand.sdf, crystal_ligand.sdf (the RMSD reference)
  starting_structures/<pdb>_<variant>/<start>.pdb      the 157 docked starts
  source/                 her own output, unmodified: success_rates/ (the twelve
                          analysis/success_rates.csv), figures/ (her cross-complex scatter
                          plots), pymol_pictures/, the project report, the presentation
  manifest.json           source paths, the folder mapping with checksums, the crystal
                          references and their frame check, counts, verification

start_dependency/success_rates.csv           (tracked, 314 rows)
```

Her working directories are named `Docking`, `Docking1` … `Docking11` and carry no complex name.
The mapping was established twice over and the two agree on all twelve:

| complex | `high_res` | `no_high_res` |
|---|---|---|
| 3sff | `Docking1` | `Docking2` |
| 4j1p | `Docking3` | `Docking` |
| 4w54 | `Docking4` | `Docking5` |
| 5bvw | `Docking6` | `Docking7` |
| 5jga | `Docking8` | `Docking9` |
| 6c3e | `Docking10` | `Docking11` |

- the folder lists and legend of her own `scripts/splt.py`, and the per-complex docking commands
  in `scripts/auto scripts/auto*.py`, which name the input structure directory;
- independently, the md5 of each `<folder>/starting_points/score.sc` against the copy in
  `backup/<pdb>_<variant>/`, the only place in her tree where the folders carry the complex name.

**Verification.** The import recomputes all 314 success rates and starting RMSDs **on her own
convention** and compares them with her `analysis/success_rates.csv`. All 314 agree exactly; the
import fails if any does not. This is the provenance check and is deliberately independent of
the recomputed crystal RMSDs, which have nothing in her files to be checked against.

A pose is keyed by `(pose id, direction)`, never by pose id alone: she ran both directions from
the same starting structures and Rosetta named the outputs identically, so `relax_0860_0001`
exists once under `perturb/` and once under `no perturb/` as two different poses. The import
asserts that it extracted as many distinct structures as there are rows.

## 4. Results

All numbers on the aligned convention of section 2 (symmetry-corrected, against the crystal
ligand, hit ≤ 2 Å). Tables and figures: `data/figures/start_dependency/`
(`start_dependency_tables.md`, `success_vs_start_rmsd.png`, `sampling_vs_ranking.png`,
`pose_rmsd_distributions.png`).

### 4.1 The outcome is largely decided by the starting position

Pooled over the six complexes, minimised starts, no perturbation:

| starting RMSD (Å) | 0–2 | 2–4 | 4–6 | 6–8 | 8–10 | 10+ |
|---|---|---|---|---|---|---|
| poses within 2 Å | 56.2 % | 6.0 % | 1.0 % | 0.0 % | 0.0 % | 0.0 % |
| runs with ≥ 1 correct pose | 8/8 | 9/11 | 5/13 | 0/13 | 0/18 | 0/17 |

Beyond 6 Å, 150 trajectories from a minimised start produce **no** correct pose at all — 48 runs,
7 200 trajectories, zero. The Spearman correlation between the RMSD of a *docked pose* and the
RMSD of its *starting pose* is **0.947** for this set: the search mostly refines where it was
put, rather than searching the site. 72.5 % of these 80 runs return zero correct poses.

### 4.2 The 5 Å perturbation trades near-range accuracy for long-range reach

Paired per start (perturb minus no-perturb success rate, percentage points):

| starting RMSD (Å) | starts | median Δ | perturbation better | worse |
|---|---|---|---|---|
| 0–2 | 15 | −27.3 pp | 0 % | **100 %** |
| 2–4 | 24 | −3.3 pp | 25 % | 71 % |
| 4–6 | 31 | +0.7 pp | 52 % | 32 % |
| 6+ | 87 | 0.0 pp | 40 % | 12 % (tied at zero in 48 %) |

Beyond 6 Å the perturbation is the only thing that finds the site at all: minimised starts give
0 % success without it, and 1.1 % (6–8 Å), 0.6 % (8–10 Å) and 0.1 % (10+ Å) with it, with at
least one correct pose in 6/13, 7/18 and 2/17 runs respectively. The correlation between pose
RMSD and starting RMSD falls from 0.947 to 0.609 when the perturbation is switched on.

### 4.3 Clashing starting structures beat minimised ones at long range

The two variants differ only in whether the starting structures were minimised. Matched by
starting-RMSD bin, without perturbation:

| starting RMSD (Å) | 0–2 | 2–4 | 4–6 | 6–8 | 8–10 | 10+ |
|---|---|---|---|---|---|---|
| minimised starts | 56.2 % | 6.0 % | 1.0 % | 0.0 % | 0.0 % | 0.0 % |
| clashing starts | 48.3 % | 20.3 % | 5.2 % | 3.7 % | 1.6 % | 0.3 % |

Across all 77 clashing-start runs without perturbation, only 16.9 % return no correct pose,
against 72.5 % for minimised starts.

***Interpretation (not measured here):*** a minimised start sits in a local energy minimum, and
the Monte-Carlo search has to climb out of it; a clashing start does not, so the same search
moves further. The study does not test this mechanism — it measures the outcome, not the
trajectory.

### 4.4 Sampling against ranking, on the same runs

Share of the 314 runs in which a pose within 2 Å was sampled at all, and the share in which the
best-scoring pose is that close:

| variant | direction | runs | sampled | best total score | best interface delta |
|---|---|---|---|---|---|
| `high_res` | `no_perturb` | 80 | 27.5 % | 17.5 % | 22.5 % |
| `high_res` | `perturb` | 80 | 50.0 % | 23.8 % | 32.5 % |
| `no_high_res` | `no_perturb` | 77 | 83.1 % | 41.6 % | 48.1 % |
| `no_high_res` | `perturb` | 77 | 90.9 % | 54.5 % | 58.4 % |

The gap between "sampled" and "ranked first" is the same failure the main benchmark reports
(Track 1) and that Track 2 tries to repair, and it is now measured on the same RMSD definition:
in the clashing-start, perturbed set a correct pose is present in 90.9 % of the runs but the
total score picks it in 54.5 %.

## 5. Caveats

- **Six complexes.** They were not drawn from any benchmark set and no selection rule is
  recorded, so the absolute rates carry no claim of generality.
- **The receptor is her relaxed one, the RMSD reference is the crystal ligand** (section 2), so
  a perfect reproduction of her relaxed pose scores 0.06–0.55 Å rather than 0. The same holds
  for the `relax` and `apo_relax` states of the main benchmark.
- **The starts were selected, not sampled.** Within each RMSD bin the specific starts were
  picked by hand, and the bins are unevenly filled (15 starts below 2 Å against 25 above 10 Å).
- **`-nstruct 150` per run.** A success rate of 0.67 % is a single pose; the per-start rates in
  the tails are not precise.
- **No repeat runs**, so run-to-run variance is not measured.
- This study used her own Rosetta build and input preparation, not the PyRosetta 2025.47 build
  and the `docking/` engine of the main project. The protocols are the RosettaLigand
  Transform/MCM scripts; the project's `docking_std.xml` / `docking_perturb.xml` are close but
  not identical.

## 6. Reproducing

```bash
# 1. reduce her project folder (needs ~/Projects/docking_start_dependency and, for the
#    crystal references, data/pdbbind_cleaned/ + data/pdbbind_2020plus/6c3e/); ~15 s
uv run python -m start_dependency.import_source [--source DIR] [--workers N] [--force]

# 2. tables and figures -> data/figures/start_dependency/ ; a few seconds
uv run python -m start_dependency.report
```

To re-run the docking itself, `data/start_dependency/inputs/<pdb>/` holds the native and the
ligand parameters, `data/start_dependency/starting_structures/` the 157 inputs, and
`start_dependency/protocols/` the four Rosetta input files. One docking run was

```bash
rosetta_scripts @start_dependency/protocols/options \
  -nstruct 150 \
  -in:file:s          data/start_dependency/starting_structures/<pdb>_<variant>/<start>.pdb \
  -in:file:extra_res_fa data/start_dependency/inputs/<pdb>/LIG.params \
  -in:file:native       data/start_dependency/inputs/<pdb>/relax.pdb \
  -parser:protocol    start_dependency/protocols/transform_perturb.xml   # or transform.xml
```

and the starting points were generated with the same command at `-nstruct 1000`, with
`inputs/<pdb>/relax.pdb` as both input and native, and `transform_perturb.xml` (`high_res`) or
`transform_perturb_no_high_res.xml` (`no_high_res`).
