# Paper 1 — fact sheet

> **Purpose.** A single, self-contained list of the established facts of this project, written so
> that the manuscript can be drafted from it without reopening the code. Every number here was
> taken from, or recomputed against, the data in this repository on **2026-12-08**; the source of
> each block is named so that it can be re-derived.
>
> **Reading rules.**
> - Plain statements are **facts**: measured values, code settings, counts.
> - Lines marked ***(interpretation)*** are readings of those facts, not measurements. They are
>   kept separate on purpose and should be worded as interpretation in the manuscript too.
> - Lines marked **[unverified]** come from outside this repository and could not be checked here.
> - Nothing in this document is a plan. Open questions are collected in §11 and are not claims.
>
> Companion documents: [dataset_preparation.md](dataset_preparation.md),
> [ranking.md](ranking.md), [degeneracy.md](degeneracy.md), [affinity.md](affinity.md),
> [basins.md](basins.md), and the running checklist
> [PAPER1_STORY_INVENTORY.md](PAPER1_STORY_INVENTORY.md).

---

## 0. The project in one paragraph

Protein–ligand complexes from three benchmarks were re-docked with RosettaLigand (PyRosetta).
Every complex was docked 1,800 times — three receptor states × two start modes × 300 trajectories
— and every pose was stored together with its decomposed Rosetta energy terms, so that the
resulting corpus of 21.5 million scored poses can be used to ask three separate questions: how
well RosettaLigand **samples** near-native poses, how well its score **ranks** them, and whether
its energy terms **predict binding affinity**.

### Headline numbers

| Quantity | Value |
|---|---|
| Complexes docked (complete runs): PDBbind / PoseBusters / Astex | 11,444 / 388 / 84 |
| Poses per complex; total scored poses | 1,800; 21.46 M (20.61 + 0.70 + 0.15 M) |
| Columns stored per pose | 57: total score, interface delta, 2 RMSDs, timing, 26 raw + 26 raw interface-delta terms (25 of the 26 are real Rosetta terms — see §2.5) |
| Total compute, three sets | **79,915 core-hours = 9.1 core-years** (74.6 % of it receptor preparation) |
| Stored size | 418 GB (400.6 + 14.1 + 3.3), ≈ 35 MB per complex |
| Complexes with exact Kd or Ki labels | 6,708 (IC50 separately: 4,579) |
| Sampling: a pose ≤ 2 Å exists among 300 (perturbed start) | 95 / 95 / 88 % by receptor state |
| Ranking: the best-scored pose is a hit | 66 / 72 / 53 % |
| Best gain from reweighting / tree / MLP on the ranking | +1.5 / +0.4 / +0.8 points of Top-1 |
| Affinity: MAE in pK, constant / interface delta / ligand size / reweighted | 1.56 / 1.49 / 1.46 / 1.45 |

---

## 1. Dataset and filtering

*Attribution: filtering designed and implemented by Paul Eisenhuth with input from Chris Jurich
(stated by PE; the repository records no per-filter authorship).*
Reference implementation [`scripts/filter_pdbbind.py`](../scripts/filter_pdbbind.py); rationale in
[dataset_preparation.md](dataset_preparation.md).

### 1.1 Sources

| Set | Source | Entries |
|---|---|---|
| PDBbind v2020 | PDBbind+ "special data package": the v2020 complexes still present in v2024, re-processed by the v2024 workflow; index `INDEX_general_PL.2020R1.lst`. **[CITE]** — the exact package name, the download date and the citation are not recorded anywhere in the repository and must be recovered before submission | 19,037 |
| PoseBusters benchmark set | Zenodo [10.5281/zenodo.8278563](https://zenodo.org/records/8278563), `posebusters_paper_data.zip` (CC BY 4.0) | 428 |
| Astex Diverse set | same archive | 85 |

Only PDBbind was filtered. PoseBusters and Astex were docked as distributed, so that the
published composition of those benchmarks is preserved.

### 1.2 What was removed and why

Four stages; stages 1–3 reject, stage 4 writes. Every threshold is defined once at the top of the
script. **All counts below are from a fresh `--dry-run` executed on 2026-12-08 against the current
index**, so they are internally consistent and reproducible with one command. A complex that
matches several filters is attributed to the first one hit.

**Stage 1 — index annotations and resolution** (no structure I/O): 19,037 → **12,736**
(6,301 removed).

Listed **in the order the code applies them**, which is what the attribution rule refers to:

| # | Filter | Rule | Reason | Removed |
|---|---|---|---|---|
| 1 | Peptide ligand | ligand name ends in `mer`, or flagged `peptide (xmer)` | out of scope for small-molecule docking | 1,995 |
| 2 | Covalent | annotation contains `covalent` | covalent binding is not modelled by the protocol | 633 |
| 3 | Incomplete ligand | annotation contains `incomplete ligand` | partial coordinates unusable | 515 |
| 4 | Redundant | annotation contains `redundant` | PDBbind's own de-duplication flag | 179 |
| 5 | Resolution | crystal resolution > 2.5 Å | coordinates unreliable at lower resolution | 2,881 |
| 6 | NMR / no resolution | resolution field non-numeric | no single defined geometry | 98 |

**Stage 2 — ligand filters** (RDKit, read from the SDF with `sanitize=False, removeHs=False`;
the MOL2 files are not used because they raise frequent kekulisation errors): 12,736 → **12,137**
(599 removed). `QED.qed()` is the first call that forces RDKit to perceive the molecule, so
kekulisation and valence failures surface there.

| # | Filter | Rule | Reason | Removed |
|---|---|---|---|---|
| 1 | Parse failure | molecule does not load at all | cannot be processed | 0 |
| 2 | Drug-likeness | `QED ≤ 0.1` | removes pathological / non-drug-like ligands | 343 |
| 3 | Kekulé / valence | `QED.qed()` raises `KekulizeException` / `AtomValenceException` | structure cannot be perceived reliably | 3 |
| 4 | Heavy-atom count | `< 8` or `> 500` | excludes tiny fragments and oversized ligands | 109 |
| 5 | Element whitelist | anything outside `{C, S, O, N, Cl, P, F, Br, I, H}` | rare elements, following the Leak-Proof PDBBind rule (elements in < 0.1 % of entries ≈ 19 complexes) **[CITE]**; **boron and iron dropped in addition**, because RosettaLigand does not handle those well inside a ligand | 144 |

**Stage 3 — structure cleaning and filters**: 12,137 → **11,519** (618 removed). Protein atoms are
loaded into a `cKDTree`; every atom within **7.0 Å** of a ligand atom forms the contact shell.
`TER` records are counted while parsing so that the ligand/cofactor block (after the *last* `TER`)
can be told apart from HETATM groups embedded inside a protein chain (a lower `TER` count marks a
modified residue).

| # | Filter | Rule | Reason | Removed |
|---|---|---|---|---|
| 1 | Protein size | > 1,000 residues across the contacting chains | caps docking cost and memory | 207 |
| 2 | Co-ligand | a non-water, non-retained ligand touches the binding ligand | avoids ambiguous multi-ligand pockets | 88 |
| 3 | Modified residue | a non-canonical residue (`MSE`, `LLP`, `KCX`, `OCS`, `CAS`, …) touches the ligand | rejected rather than repaired — Rosetta's `clean_pdb` could convert e.g. MSE→MET, but repairing was judged out of scope | 323 |

**Chain selection.** Only protein chains with an atom in the contact shell are kept.
**Retained cofactors.** Metal ions and small cofactors present in > 0.1 % of PDBbind entries are
kept when they lie in the contact shell: `ZN, MG, MN, CA, NA, K, FE, NI, CO, FE2`. Water (`HOH`)
is always removed.

**Stage 4 — write.** Protein PDB with `TER` records, `ATOM` records of the selected chains
**excluding hydrogens**, plus the retained-cofactor `HETATM` records; the ligand SDF is copied
verbatim. `index.txt` carries one line `<pdb>;<chains>;<cofactors>` per complex.

### 1.3 The heavy-atom design decision

Hydrogen positions are not resolved in these experimental structures, and the available
bond-order / protonation sources (PDBbind, RCSB, SDF, MOL2, the CCD) disagree with one another.
Rather than trust one of them, the pipeline keeps **heavy-atom positions only** and lets the
docking pipeline place hydrogens (§2.1), and works with **kekulé structures only** (SDFs carry no
aromaticity flags). The method is therefore assessed end-to-end on its ability to reproduce
heavy-atom positions.

### 1.4 Result

**19,037 index entries → 7,518 removed → 11,519 pass the filters**, and
**11,460 complexes were docked** (`data/pdbbind_cleaned/index.txt`).

The two numbers differ for a reason that must be stated in the methods section:

- PDBbind has updated the index since the original run (19,037 entries today against 19,535
  then), so a fresh run shifts the per-stage numbers slightly. The original development run ended
  at **11,518** kept; today's run gives **11,519**.
- **58 further ids were removed after a first failed docking run** (§4), leaving the 11,460
  actually docked: 11,518 − 58 = 11,460.

### 1.5 Affinity labels and splits

- Labels are parsed from the PDBbind index: 19,037 entries, 18,767 with an exact (`=`) relation.
  Among the 11,444 complete docked complexes: **Kd 3,579, Ki 3,129, IC50 4,579**. Headline label
  set = Kd + Ki = **6,708 complexes**; IC50 is kept separate because it is assay-dependent.
  pK distributions: Kd mean 5.9 (sd 1.8), Ki 6.8 (2.1), IC50 6.6 (1.6).
- **Overlap between the benchmark sets** *(measured 2026-12-08)*: **43 of the 84 complete Astex
  complexes are also in the docked PDBbind set** (47 of them appear in the full PDBbind index), so
  they are removed from training and validation in every split of Tracks 2 and 3. **PoseBusters
  has zero overlap** with the PDBbind index and needs no exclusion.
- `docking_analysis/splits.csv` carries four published split assignments for 19,443 PDBbind ids:
  PLINDER, HAC (its `test` = the 290-id CASF-2016 core set, `val` = the 300-id CASF validation
  set), CleanSplit and LP-PDBBind. Tracks 2 and 3 report all three non-random splits
  (LP-PDBBind, HAC, CleanSplit); the random split by complex is not used anywhere.
- Ligands of the complete PDBbind set: median 26 heavy atoms (IQR 20–32, range 8–96).

---

## 2. Methods — preparation and docking

*Attribution: docking engine, HDF5 storage layer and HPC execution by Paul Eisenhuth;
ligand reprotonation ported from Rosetta C++ written by Rocco Moretti.*

All docking used **PyRosetta 2025.47** (`pyrosetta-2025.47+release.8bb54e8a6d`, Rosetta commit
`8bb54e8a6d`, GitHub tag `v2025.47-dev62202`) with the init flags
`-in:auto_setup_metals -ex1 -ex2 -restore_pre_talaris_2013_behavior true`.

### 2.1 Ligand handling and reprotonation (Rocco Moretti)

[`docking/load_ligand.py`](../docking/load_ligand.py). The cleaned inputs carry heavy atoms only
(§1.3), so hydrogens and formal charges have to be re-derived. `reprotonate_mol()` is a Python
port of Rosetta's C++ `reprotonate_rdmol`, **written by Rocco Moretti**; the port preserves the 3D
coordinates of the heavy atoms and generates coordinates for the new hydrogens. Steps:

1. Remove existing hydrogens (`RemoveHs(sanitize=False)`).
2. Soft sanitise: `ClearComputedProps`, `Chem.Cleanup`, `UpdatePropertyCache(strict=False)`,
   `GetSymmSSSR` (ring perception).
3. **Remove excess protons**: for every atom with a positive formal charge, drop explicit, then
   implicit hydrogens until the charge is neutralised.
4. **Apply charge transforms** at physiological pH — a SMARTS list applied in the same order as
   the C++ `PH_TRANSFORMS`: singly/doubly connected negative oxygen → 0; negative sulfur → 0;
   oxygen next to a double-bonded O/S → −1; sulfur next to a double-bonded O/S → −1; neutral
   non-conjugated nitrogen → +1 (the SMARTS is deliberately specific so that conjugated systems
   are excluded); amidine / guanidine nitrogen → +1; the nitro-group ylide oxygen → −1.
5. Full `SanitizeMol`, then `AddHs(addCoords=True)` so that hydrogen coordinates follow from the
   heavy-atom geometry.

The protonated molecule is then converted into a Rosetta `MutableResidueType`
(`rdkit_to_mutable_res`): atoms with element and formal charge, bonds mapped to Rosetta bond
names, then `rename_atoms`, `rosetta_retype_fullatom`, `rosetta_recharge_fullatom`,
`find_bonds_in_rings`; the neighbour atom and radius are chosen as the heavy atom with the
shortest neighbour distance, and `assign_internal_coordinates` / `autodetermine_chi_bonds`
complete the residue type. The ligand is appended to the pose by jump as chain **X**.

### 2.2 Conformer generation

`generate_conformers()`, RDKit **ETKDGv3**, fixed seed **12345**, `clearConfs=False`, followed by
`AlignMolConformers`. The number generated depends on the rotatable-bond count of the
de-hydrogenated molecule (logic adapted from Jean-Paul Ebejer's 2012 RDKit UGM presentation):

| Rotatable bonds | Generated | Total in the library |
|---|---|---|
| < 8 | 49 | 50 |
| 8–12 | 199 | 200 |
| > 12 | 299 | 300 |

**The input (crystal) conformer is kept** and loaded into the Rosetta rotamer library together
with the generated ones (`add_confs_to_res`). This must be disclosed: it is a leak relative to
the PoseBusters baselines, which start from an RDKit conformer. If kekulisation fails, 100
conformers are embedded as a fallback — strictly 99, since the code then subtracts one "because
the initial conformation will be kept", so the library again holds 100.

### 2.3 Receptor states

Three starting structures per complex, all derived from the same holo crystal structure:

| State | Definition |
|---|---|
| `crystal` | the cleaned input complex, **not relaxed** |
| `relax` | lowest-total-score of **10 FastRelax** runs of the complex with the ligand in place |
| `apo_relax` | lowest-total-score of **10 FastRelax** runs with the ligand first moved **500 Å** away by a `RigidBodyTransMover`, then moved back afterwards |

FastRelax keeps backbone coordinate constraints on throughout (`AtomCoordinateCstMover`,
`cst_sidechain=False`, `ambiguous_hnq=True`, `ramp_down_constraints(False)`).

**Wording rule: `apo_relax` is a holo-derived receptor relaxed without its ligand, never an "apo"
structure.** It is a proxy for pocket collapse, not an unbound experimental structure. Its
placed-back ligand is displaced: median **1.12 Å** from the crystal pose, **39.5 %** of PDBbind
complexes beyond 2 Å — so the `apo_relax · std` runs do not start exactly at the crystal
placement either. For comparison, during FastRelax of the holo complex the ligand stays within a
median **0.26 Å** of the crystal pose (2.4 % beyond 2 Å).

### 2.4 Docking protocols

Two RosettaScripts protocols, identical except for one attribute
([`docking/xml_protocols/`](../docking/xml_protocols/)). Mover chain:
`Transform → HighResDocker → FinalMinimizer → InterfaceScoreCalculator`.

| Component | Setting |
|---|---|
| `Transform` | chain X, box 20 Å, `move_distance` 0.1 Å, `angle` 5°, 500 cycles, 1 repeat, temperature 5 |
| **Start mode** | `std`: no initial perturbation — starts at the input ligand placement. `perturb`: `initial_perturb="5.0"` — initial random translation of up to 5 Å |
| Scoring grid | `ClassicGrid` `vdw`, weight 1.0, width 30 |
| `HighResDocker` | 1 cycle, repack every cycle, `ligand_soft_rep` score function, docking movemap |
| `FinalMinimizer` | `hard_rep` score function, final movemap (side chains within 6 Å + backbone within 7 Å, **Cα restraints 0.3**, extension window 3) |
| `InterfaceScoreCalculator` | chain X, `hard_rep`, `compute_grid_scores=0` |
| Ligand minimisation | `minimize_ligand="10"` in the docking ligand area |

**Score functions.** `ligand_soft_rep` during HighResDocker and `hard_rep` (= Rosetta's `ligand`
weights) for final minimisation and all reported scoring, both reweighted to `fa_elec 0.42`,
`hbond_bb_sc 1.3`, `hbond_sc 1.3`, `rama 0.2`; `hard_rep` additionally sets `fa_intra_rep 0.004`.
`runner.py` adds `coordinate_constraint` weight **0.5** to the score function it uses outside the
protocols. The whole project runs with `-restore_pre_talaris_2013_behavior true`.

**Sampling budget.** 300 trajectories per receptor state × start mode = **1,800 docked poses per
complex**, plus 1 crystal row + 10 `relax` seeds + 10 `apo_relax` seeds.

### 2.5 What is stored per pose

**57 float columns**: 5 meta — `total_score`, `idelta_score` (Rosetta interface delta for chain
X), `rmsd_to_crystal`, `rmsd_to_input`, `prepare_time` — then `raw_<term>` and `raw_delta_<term>`
for each of the 26 entries the runner finds with a non-zero weight.

> **A quirk worth stating once in the methods.** Only **25** of those 26 are real Rosetta terms.
> The runner enumerates `ScoreType(i)` for `i < n_score_types` and keeps every entry whose weight
> passes `abs(weight) > 1e-100`; one enumeration slot has no name and an uninitialised weight, so
> it is kept as the pseudo-term **`???`** (weight read as 9.75e+199). It is present in every H5
> file checked (30/30 sampled, all 57 columns) and is **dropped by the extraction**, so the
> parquet tables carry 25 raw + 25 raw-delta columns and no analysis ever sees it. It is also the
> cause of the five `KeyError: 'raw_???'` docking failures of §4.2, where the term set at
> construction time did not match the column list already stored in a resumed file.

The seven non-zero interface-delta terms —
`raw_delta_{fa_atr, fa_rep, fa_sol, fa_elec, fa_pair, hbond_bb_sc, hbond_sc}` — are the feature
set of Tracks 2 and 3; `idelta_score` is their weighted sum with the default weights (verified to
1e-4 across the extraction). Raw terms are stored *before* weighting (the interface value is
divided by its weight on write), so any reweighting is possible after the fact.

### 2.6 RMSD definition, and two corrections applied on access

**Decided 2026-10-15: the stored data is final, there is no re-docking, and the docking code is
left unchanged. Both corrections are applied when the files are read.**

1. **`total_score` as stored includes the coordinate-constraint energy**
   (0.5 × `raw_coordinate_constraint`) for seed rows *and* docked poses, because `runner.py`
   removes the FastRelax restraints only *after* scoring the seeds, and Rosetta's FinalMinimizer
   keeps the Cα restraints it adds unless the XML sets `remove_constraints="true"`. Verified two
   ways on 300 random files: `total_score` equals Σ wᵢ·rawᵢ only with the constraint term included
   (residual 4e-4 against up to 220 REU without it), and rescoring the stored structures without
   constraints reproduces `total_score − 0.5·raw_coordinate_constraint`. Magnitudes (raw units,
   ×0.5 = REU): seeds median ≈ 65, up to 310; docked poses median 1–4, 90th percentile 2–12, max
   440. Without the term the chosen lowest-score reference seed would differ in 29 % of
   complexes. **`idelta_score` is not affected.**
2. **Stored RMSDs are Rosetta `RMSDMetric` values**: in place (no superposition — correct here,
   because translation *is* docking error), all heavy atoms, matched by atom name, and **not
   symmetry-corrected**. [`docking/ligand_rmsd.py`](../docking/ligand_rmsd.py) supplies the
   symmetry-corrected in-place RMSD through heavy-atom graph automorphisms (element labels only),
   validated against Rosetta's `automorphic_rmsd` to 1e-3 Å and ≈ 1000× faster. **81.7 %** of the
   complete PDBbind ligands have more than one automorphism; the correction lowers the mean RMSD
   by 0.03–0.3 Å depending on symmetry (for the small symmetric ligand `184l`, 208 of 1,800 poses
   move below the 2 Å cutoff).

`Result(autocorrect=True)` — the default, and what the extraction uses — rewrites exactly these
three columns and keeps the stored values as `total_score_legacy`, `rmsd_to_crystal_legacy`,
`rmsd_to_input_legacy`. Everything else is as stored. The docking reference of a receptor state is
always the lowest *stored* total, as it was during the docking run.

**Hit definition used everywhere in this paper: symmetry-corrected, in-place, heavy-atom
`rmsd_to_crystal` ≤ 2 Å.**

---

## 3. Compute and storage

*Attribution: Paul Eisenhuth (engine, HDF5 layer, SLURM execution).*

### 3.1 Execution model

One complex per SLURM array task (`scripts/run_all.slurm` array 0–11459, `run_posebuster.slurm`
0–427, `run_astex.slurm` 0–84). Resource request per task: **1 CPU, 10 GB RAM, 3 days**. Results
are written incrementally and flushed after every batch, so **re-submitting a task resumes its
file**: finished seeds and poses are kept and only the remainder is computed. Cluster:
`/data/horse/ws/paei790f-pdbbind_dock` (TU Dresden workspace).

### 3.2 Measured compute cost

From `prepare_time` aggregated per complex in `complexes.parquet` (single-core wall time; the
figure the manuscript should quote, since the repository previously carried this as an open item):

| Set | Complexes | Preparation (21 seeds) | Docking (1,800 poses) | Total | Sum |
|---|---|---|---|---|---|
| PDBbind | 11,444 | median 2.45 h (IQR 1.32–5.27) | median 1.36 h (IQR 1.07–1.75) | median 3.94 h, max 83.0 h | **74,123 h** |
| PoseBusters | 388 | median 4.63 h (IQR 1.39–12.83) | median 1.61 h | median 6.50 h, max 89.3 h | **4,545 h** |
| Astex | 84 | median 8.62 h (IQR 3.01–17.36) | median 1.69 h | median 10.57 h, max 91.5 h | **1,247 h** |

**Total: 79,915 core-hours = 9.1 core-years.** Preparation accounts for **74.6 %** of it and
docking for 25.4 %. Per unit of work: **2.60 s per docked pose** (median; 5–95 % 1.1–7.1 s; mean
3.39 s), and **7.7 / 6.7 min per `relax` / `apo_relax` FastRelax seed** (median; 5–95 %
1.2–60.7 min). Per-protocol pose cost is flat (median 2.1–3.1 s), with the unrelaxed `crystal`
receptor the most expensive and `relax · std` the cheapest.

***(interpretation)*** The cost is dominated by receptor preparation, not by docking: 20 FastRelax
runs per complex cost three times as much as 1,800 docking trajectories. A study that reuses one
prepared receptor per target would spend a quarter of this budget.

### 3.3 Storage and the compression scheme

One HDF5 file per complex. Layout:

- scalars: `ligand_sdf` (mol block), `atmname_to_idx`, `scfx_weights` (JSON);
- `poses/` group: the 21 reference structures as **zlib-compressed full PDB text**, their result
  matrix and `row_names`;
- top level: `pdb_strings` — one entry per docked pose, `results` — the float matrix,
  `protocol` — `<state>_docking_<std|perturb>`.

**The compression idea.** A docked pose differs from the receptor state it started from only in
the ligand and the repacked interface side chains, so a full PDB per pose is almost entirely
redundant. Each pose is therefore stored as a **line diff against its reference structure**: the
pose is rendered to PDB text, compared line by line with the stored reference, and only the
changed lines are kept as a JSON map `{line index: new line}`, zlib-compressed. On top of that,
every dataset is chunked (50 rows) and gzip-compressed at level 4, with the HDF5 `shuffle` filter
on the float matrix.

Measured on a random sample of 25 PDBbind complexes (45,000 poses):

| Quantity | Value |
|---|---|
| Reference PDB per complex | median 383 kB (range 185–953 kB) |
| Lines that change per docked pose | median **18.5 %** of the file (range 8–36 %) |
| Stored bytes per docked pose | median 16.7 kB (mean 17.3 kB) |
| Stored bytes per pose, float matrix | 228 B (57 × float32) before gzip+shuffle |
| File composition | pose diffs 90.6 %, the 21 reference PDBs 5.2 %, floats 1.2 % |
| Against writing a full PDB per pose (plain text) | **21.2× smaller** |
| Against writing a full PDB per pose (each zlib-compressed) | **4.8× smaller** |

So the diff encoding alone buys about **5×**, and general-purpose compression the rest. On disk:

| Set | Size | Files | Per complex |
|---|---|---|---|
| `pdbbind_h5/` | 400.6 GB | 11,460 | 35.0 MB |
| `posebuster_h5/` | 14.1 GB | 428 | 32.8 MB |
| `astex_h5/` | 3.3 GB | 85 | 39.3 MB |

Every pose structure is fully recoverable from its diff, which is how the symmetry-corrected
RMSDs (§2.6) and the pairwise ligand-RMSD matrices (§8.4) were computed years-of-CPU after the
fact, without re-docking.

**Analysis extraction.** `docking_analysis.extract` reads all H5 files through
`Result(autocorrect=True)` into parquet (`docked`, `seeds`, `complexes`, `manifest.json`),
3.2 GB for PDBbind, ~27 min with 20 workers. Every analysis in this paper runs on these tables,
not on the H5 files.

---

## 4. Completion and failures

### 4.1 How many succeeded

| Set | Inputs | H5 files | **Complete (6 × 300 poses)** | Incomplete | Listed in `failed_pdb_ids/` |
|---|---|---|---|---|---|
| PDBbind | 11,460 | 11,460 | **11,444** (99.86 %) | 16 | 74 = 58 removed before the final run + 16 incomplete |
| PoseBusters | 428 | 428 | **388** (90.65 %) | 40 | 40 |
| Astex Diverse | 85 | 85 | **84** (98.82 %) | 1 | 1 |

Docked poses: 20,610,600 (PDBbind) + 701,350 (PoseBusters) + 151,200 (Astex) = **21.46 M**; seed
rows 240,639 + 8,299 + 1,785.

How far the incomplete files got: of the 16 incomplete PDBbind files, one has no docked pose and
the rest hold 600–1,200 of 1,800; of the 40 incomplete PoseBusters files, 37 have no docked pose
at all; the single Astex failure (`1TZ8_DES`) has none.

**A discrepancy in the inventory is resolved here.** `PAPER1_STORY_INVENTORY.md` §0.1 flagged
"390 expected complete vs 388 extracted → 2 unexplained". There is no discrepancy: 428 − 40 = 388.
The apparent gap was an id-naming artefact — `failed_pdb_ids/posebuster.txt` lists `7PA4_C` and
`8BPL_CP`, while the extraction indexes those two files as `7PA4` and `8BPL`, because their
ligand SDF could not be read and the ligand code was never resolved.

### 4.2 Why the failures happened

Classified from the first exception in each of the 57 SLURM error logs kept in
`data/failed_logs/` (the trailing `UnboundLocalError` in each log is an artefact of the
`finally: r.close()` block when the `Runner` constructor never returned, not the cause):

| n | Class | Detail |
|---|---|---|
| **24** | Rosetta `UtilityExitException` | 16 × `PoseFromSFRBuilder.cc:1821` "Unrecognized residue" — a ligand or cofactor three-letter code that Rosetta's chemical database does not know (`ZNS`, `XO7`, `UP0`, `UIK`, `RF6`, `Q2Q`, `NUC`, `MYO`, `KZF`, `K8O`, …); 5 × `Conformation.cc:1933` "too many tries in fill_missing_atoms"; 2 × `FullatomDisulfideEnergyContainer.cc:618`; 1 × `ResidueTypeSet.cc:980` |
| **19** | `IndexError: list index out of range` in the diff encoder (`dock()`, the `line != orig_stringarr[i]` comparison) | the docked pose rendered to **more PDB lines than its reference structure**, so the line-by-line diff ran past the end of the reference. A limitation of the storage scheme of §3.3, not of the docking |
| **5** | `KeyError: 'raw_???'` | the unnamed pseudo-term of §2.5: the set of "active" score terms built at construction time did not match the column list already stored in the file being resumed |
| **5** | `OSError: Can't synchronously write data (bad heap index)` | HDF5 write failure on the cluster filesystem |
| **1** | `OSError: Unable to synchronously open file (bad object header version number)` | one corrupted H5 file (`6qri`) |
| **2** | `OSError: File error: Bad input file … _ligand.sdf` | unreadable ligand SDF (PoseBusters `7PA4`, `8BPL`) |
| **1** | unclassified | — |

***(interpretation)*** Three of the six classes are environmental or implementation issues rather
than chemistry (the diff-encoder overrun, the fixed column list, the two HDF5 I/O classes: 30 of
57); the genuinely chemical failures are the unrecognised residue codes and the structure-building
failures. Failure-reason counts previously quoted from Confluence (valence error after
reprotonation 21, Rosetta internal 26, atom naming 11, PDB-header differences 15) **cannot be
reproduced from these logs and should not be quoted**.

---

## 5. Track 1 — how well does RosettaLigand dock?

*Attribution: Paul Eisenhuth and Luca Friebe.*
Source: `docking_analysis.benchmark` on the full extraction; tables in
`data/figures/benchmark/success_tables_rmsd_to_crystal_2A.md`. Values re-verified against the
CSVs on 2026-12-08.

### 5.1 How success is measured, and what each column means

The unit of evaluation is a **docking run**: one complex × one receptor state × one protocol =
**exactly 300 poses**. (Verified on the extraction: every one of the 11,444 / 388 / 84 complete
complexes has exactly 300 poses in each of its six combinations.) A pose is a **hit** when its
symmetry-corrected, in-place heavy-atom RMSD to the crystal ligand is ≤ 2 Å (§2.6). Every column
below is first computed inside one run and then summarised over the complexes of a benchmark set.

| Column | What it is | Computed as | The question it answers |
|---|---|---|---|
| `complexes` | how many complexes contribute | complete runs only | — |
| `poses_hit` | **pose-level hit rate** | all hits of the set ÷ all poses of the set | How often does a *single trajectory* land on the right answer? |
| `median_hit_frac` | the **typical** run's hit rate | median over complexes of (hits ÷ 300) | How dense are hits in a typical run? |
| `any_hit` | **sampling success** | % of complexes with ≥ 1 hit among their 300 | Did the sampler find the answer *at all*? (no score involved) |
| `top1`, `top5`, `top10` | **ranking success** | % of complexes whose k best-*scoring* poses include a hit | Does the score put the answer on top? |
| `N=k` | **estimated sampling success at a smaller budget** | mean over complexes of 1 − (1 − p)^k, with p = hits ÷ 300 | With k trajectories instead of 300, how often would at least one hit have been found? (an estimate under an independence model — see the two limits below) |

**What `poses_hit` means.** It is the share of *individual docking trajectories* that end within
2 Å — one number for the whole set, pooled over complexes. Because every complete run has exactly
300 poses, this pooled rate is identical to the unweighted average of the per-complex hit
fractions, so no complex is over-weighted (checked: 4.2720 % pooled against 4.2720 % averaged for
`apo_relax · perturb`).

In concrete terms, the headline setting's 4.3 % means that **of the 300 trajectories run for a
complex, 12.8 end correctly, on average**. The distribution behind that average is wide and
right-skewed: median 7 hits, lower quartile 2, upper quartile 19, maximum 171, and 11.5 % of
complexes with no hit at all. That skew is why `median_hit_frac` (2.3 %) sits well below
`poses_hit` (4.3 %) — the mean is pulled up by a minority of easy complexes.

Three things follow, and they are the reason the column is in the tables at all:

- It **is** the Top-1 that picking a pose at random would achieve, which is the chance baseline
  the score is measured against in §5.3 (4.3 % = one pose in 23).
- It is **not** a success rate of the method. A docking run has 300 chances, not one; the
  per-run statement is `any_hit` (88.5 %), never `poses_hit` (4.3 %).
- It is **not** by itself a quality comparison across protocols. `std` starts at the crystal
  placement, so its high value (66 %) measures mostly how often a trajectory *stays* put, not how
  often it *finds* the pose — §5.5 treats that separately.

**What `N=k` means.** Every run here used 300 trajectories, so "would 50 have been enough?" cannot
be answered by re-running — it is estimated. For each complex, take p = its observed hit fraction,
treat trajectories as independent draws with that probability, and the chance that at least one of
k draws is a hit is 1 − (1 − p)^k. The column is the average of that quantity over the complexes
of the set. Worked example: a complex with the headline median of 7 hits in 300 has p = 0.0233, so
k = 10 → 21 %, k = 50 → 69 %, k = 150 → 97 %.

Two limits travel with any use of it:

1. ***(interpretation)*** **Independence is assumed and is probably optimistic.** Trajectories of
   one run share a start, a receptor and a rotamer library; if their outcomes are positively
   correlated, the true curve rises more slowly than the formula. This was not measured.
2. **At k = 300 the column is structurally below the measured `any_hit`, and the two must not be
   compared.** A complex with ≥ 1 hit counts as a full success in `any_hit` but contributes only
   1 − (1 − p)^300 < 1 here, while a complex with no hit contributes 0 to both. The resulting gap
   (84.1 against 88.5 for `apo_relax · perturb`) is an artefact of plugging the observed p back
   into the formula, not evidence about trajectory correlation. **The column is for reading
   downward from 300, not for validating the 300.**

Ranking score throughout: **the Rosetta interface delta** (§5.4 gives the comparison with the
total score). §5.2 carries `poses_hit`, `median_hit_frac`, `any_hit` and `top1/5/10`; the `N=k`
values are tabulated in §5.3. All columns for both ranking scores are in
`data/figures/benchmark/success_tables_rmsd_to_crystal_2A.md`.

### 5.2 The six settings (PDBbind / PoseBusters / Astex)

**Perturbed start** (`initial_perturb = 5.0`) — the benchmark condition:

| Receptor state | poses_hit | median_hit_frac | any_hit | top1 | top5 | top10 |
|---|---|---|---|---|---|---|
| `crystal` | 5.7 / 7.0 / 8.0 | 4.0 / 5.0 / 6.3 | 95.3 / 96.1 / 97.6 | 65.9 / 67.3 / 81.0 | 81.3 / 83.8 / 89.3 | 86.1 / 87.9 / 95.2 |
| `relax` | 5.7 / 7.0 / 8.0 | 4.0 / 4.7 / 5.7 | 95.4 / 95.1 / 98.8 | 72.0 / 72.9 / 85.7 | 84.6 / 83.5 / 91.7 | 88.4 / 88.1 / 94.0 |
| **`apo_relax`** | 4.3 / 5.3 / 6.1 | 2.3 / 3.3 / 4.0 | **88.5 / 88.4 / 94.0** | **53.1 / 57.5 / 64.3** | 69.7 / 71.9 / 79.8 | 75.6 / 77.3 / 88.1 |

**Standard start** (no perturbation — a re-docking positive control, since the ligand begins at,
or for `apo_relax` near, the crystal placement):

| Receptor state | poses_hit | median_hit_frac | any_hit | top1 | top5 | top10 |
|---|---|---|---|---|---|---|
| `crystal` | 66.1 / 69.3 / 73.0 | 72.0 / 73.7 / 80.7 | 99.7 / 99.7 / 100.0 | 86.0 / 89.4 / 96.4 | 94.0 / 96.6 / 97.6 | 96.1 / 97.9 / 98.8 |
| `relax` | 66.1 / 67.6 / 72.1 | 72.7 / 74.2 / 76.7 | 99.4 / 100.0 / 100.0 | 88.7 / 90.7 / 95.2 | 94.4 / 96.1 / 100.0 | 96.0 / 97.7 / 100.0 |
| `apo_relax` | 35.8 / 40.2 / 47.5 | 27.7 / 37.8 / 44.5 | 95.8 / 97.4 / 100.0 | 73.5 / 80.4 / 85.7 | 85.0 / 89.9 / 96.4 | 88.7 / 94.1 / 100.0 |

**Headline setting of the paper: `apo_relax · perturb`** — the hardest scenario (receptor relaxed
without its ligand, start displaced by up to 5 Å) and the one in which the ranking problem is
clearest. `relax · perturb` is the realistic holo setting.

### 5.3 The sampling / ranking gap — the central result of Track 1

| Setting | any_hit (sampling) | top1 (ranking) | **Gap** |
|---|---|---|---|
| `relax · perturb`, PDBbind | 95.4 % | 72.0 % | **23.4 points** |
| `apo_relax · perturb`, PDBbind | 88.5 % | 53.1 % | **35.4 points** |
| `apo_relax · perturb`, PoseBusters | 88.4 % | 57.5 % | 30.9 points |
| `apo_relax · perturb`, Astex | 94.0 % | 64.3 % | 29.7 points |

Top-5 closes about half of the gap. For scale, picking a pose at random would give a Top-1 of the
pose-level hit rate: **4.3 %** on `apo_relax · perturb` (one pose in 23) and **5.7 %** on
`relax · perturb` (one in 18). The score is therefore far better than chance, but unreliable.

**Sampling budget (the `N=k` columns).** Estimated sampling success had the run used k
trajectories instead of 300, PDBbind, definition and limits in §5.1. The last column is the
*measured* `any_hit` at 300 and is shown only to make the structural gap of §5.1 point 2 visible —
it is not a validation of the estimate.

| Setting | N=10 | N=50 | N=150 | N=300 (estimate) | measured `any_hit` |
|---|---|---|---|---|---|
| `crystal · std` | 95.5 | 98.7 | 99.3 | 99.5 | 99.7 |
| `relax · std` | 94.8 | 98.1 | 98.9 | 99.2 | 99.4 |
| `apo_relax · std` | 74.3 | 88.3 | 93.0 | 94.6 | 95.8 |
| `crystal · perturb` | 37.3 | 73.9 | 88.4 | 92.7 | 95.3 |
| `relax · perturb` | 37.5 | 74.2 | 88.7 | 92.9 | 95.4 |
| **`apo_relax · perturb`** | **29.2** | **62.0** | **78.1** | **84.1** | **88.5** |

For the headline setting on the other two sets: PoseBusters 33.8 / 65.7 / 79.4 / 84.4 (measured
88.4), Astex 38.8 / 74.6 / 88.6 / 92.2 (measured 94.0).

Read from this table: with perturbed starts the budget still buys success at 300 — going from 150
to 300 adds 4.2 points on `relax · perturb` and 5.9 on `apo_relax · perturb` — whereas from the
unperturbed start 10 trajectories already reach 95 % and the rest is nearly flat.

### 5.4 Interface delta against total score as the ranker (Top-1, interface delta / total score)

| Setting | PDBbind | PoseBusters | Astex |
|---|---|---|---|
| `crystal · std` | 86.0 / 73.0 | 89.4 / 82.5 | 96.4 / 71.4 |
| `relax · std` | 88.7 / 90.2 | 90.7 / 92.5 | 95.2 / 97.6 |
| `apo_relax · std` | 73.5 / 71.8 | 80.4 / 78.9 | 85.7 / 85.7 |
| `crystal · perturb` | 65.9 / 29.3 | 67.3 / 36.6 | 81.0 / 25.0 |
| `relax · perturb` | 72.0 / 70.4 | 72.9 / 72.4 | 85.7 / 83.3 |
| `apo_relax · perturb` | 53.1 / 49.9 | 57.5 / 55.7 | 64.3 / 65.5 |

On relaxed receptors the two scores are close — within two points in four of the six
relaxed-receptor cells, and at most 3.2 points apart (`apo_relax · perturb`, PDBbind: 53.1 against
49.9). On the unrelaxed crystal receptor the total score collapses (29.3 against 65.9 on
`crystal · perturb`), because the unrelaxed protein's own internal energy dominates it.
**Interface delta is therefore the default ranker**, and the choice makes the evaluation
independent of the receptor's structural quality.

### 5.5 Findings and readings

- **The sampler is strong.** A pose ≤ 2 Å is among 300 samples for ≈ 95 % of complexes from the
  crystal or relaxed receptor and for ≈ 88 % from the ligand-away receptor. PoseBusters and Astex
  behave like PDBbind, so the numbers are not a PDBbind artefact.
- ***(interpretation)* Relaxation before docking is not necessary.** The crystal receptor samples
  as well as the relaxed one (any-hit 95.3 vs 95.4 %) and ranks 4.7–6.1 points lower with
  interface delta (65.9 vs 72.0 % on PDBbind, 67.3 vs 72.9 % on PoseBusters, 81.0 vs 85.7 % on
  Astex). Relaxation is required only if the total score is to be used.
- **A third of the `std` trajectories leave the correct placement** (two thirds for `apo_relax`).
  In the `std` runs the ligand starts at — for `apo_relax`, near — the crystal placement, yet only
  66.1 / 66.1 / 35.8 % of poses end within 2 Å. Three measured facts bound the reading
  *(re-measured 2026-12-08 on all complete PDBbind runs)*:

  | `std` run | crystal | relax | apo_relax |
  |---|---|---|---|
  | pose-level hit rate | 66.1 % | 66.1 % | 35.8 % |
  | median RMSD of the poses that left | 3.47 Å | 3.46 Å | 4.09 Å |
  | of those, share beyond 5 Å | 19.9 % | 19.8 % | 32.9 % |
  | (equivalently, share of **all** poses that are > 5 Å) | 6.7 % | 6.7 % | 21.1 % |
  | per complex, non-hits minus hits in mean interface delta | +5.11 REU | +6.05 REU | +4.26 REU |
  | complexes where the non-hits are better on average | 1.7 % | 1.5 % | 2.5 % |
  | complexes where the best non-hit outscores the best hit | 14.3 % | 11.2 % | 23.4 % |

  (the last three rows are over the complexes that have both hits and non-hits: 10,905 / 10,872 /
  10,879). And the crystal placement *is* a full-atom minimum: during FastRelax of the holo
  complex the ligand moves a median 0.26 Å (§2.3).

  The last row accounts for the Top-1 loss of those settings almost exactly: 14.3 % against a
  14.0-point loss for `crystal · std`, 11.2 % against 11.3, and for `apo_relax · std`
  23.4 % of the 10,879 plus the 4.2 % of complexes with no hit at all ≈ the 26.5-point loss.

  ***(interpretation)*** The Transform random walk under the coarse grid score pushes the ligand
  into a neighbouring basin *before* any full-atom optimisation, and the high-resolution stage
  then settles into the nearest basin rather than returning: "hard to leave a basin, easy to be
  pushed into one". The poses that leave are mostly near-misses and score clearly worse, so the
  sampler, not the score, is responsible for most of the departure; the energy function's own
  failure is the narrower 11–23 % in the last row.
- **The holo receptor carries a bias that relaxing without the ligand removes.** The pose-level
  hit rate falls from 66 % (`relax · std`) to 36 % (`apo_relax · std`). Part of that drop is
  mechanical and must be reported with the number: the placed-back `apo_relax` reference ligand is
  displaced by a median 1.12 Å (> 2 Å in 39.5 % of complexes).
- ***(interpretation)*** `apo_relax · perturb` ranks much worse than it samples because, with the
  start noisy and the receptor bias removed, the sampler produces many more distinct states with
  comparable energetic profiles. Any-hit falls only moderately (95 → 88 %) while Top-1 falls hard
  (72 → 53 %). Track 2 (§7) quantifies what those states are.

### 5.6 Caveats that must travel with every Track 1 claim

- This is **re-docking into the known pocket**, with a start within 5 Å of the crystal placement
  (Perturb) or at it (Standard). **Nothing here is blind docking**, and a comparison with
  deep-learning or blind-docking methods must say so.
- The **crystal conformer is in the rotamer library** (§2.2).
- All three receptor states are **holo-derived**; `apo_relax` is not an apo structure.
- Success rates are per docking run with the symmetry-corrected RMSD; thesis-era numbers (150
  poses per protocol, uncorrected RMSD) are superseded and must not be quoted.

---

## 6. The starting position and the perturbation (Josephine Eboh)

*Attribution: Josephine Eboh, an independent student project, Feb–Mar 2025, run with her own
Rosetta build and input preparation — not with the `docking/` engine of §2. Her project folder
(`~/Projects/docking_start_dependency`, 27 GB) was reduced to its score tables, docking inputs
and the 157 docked starting structures and imported into this repository on 2026-12-08
(`start_dependency/`, documented in [start_dependency.md](start_dependency.md)). **Every number
below was recomputed here from her Rosetta score files.***

### 6.1 Design

Six complexes (`3sff 4j1p 4w54 5bvw 5jga 6c3e`), each with 1,000 candidate starting positions
generated from the relaxed holo complex in two ways:

| variant | starting-point protocol | resulting starts |
|---|---|---|
| `high_res` | `Transform cycles=500, initial_perturb=5.0` + `HighResDocker` + `FinalMinimizer` | minimised, median total score −339 … −1,382 REU |
| `no_high_res` | `Transform cycles=1, initial_perturb=5.0`, no high-resolution stage | clashing, median total score +629 … +13,452 REU |

10–16 starts per set, spanning 1.4–17.6 Å, were each docked twice at `-nstruct 150`: `perturb`
(`transform_perturb.xml`, `initial_perturb="5.0"`) and `no_perturb` (`transform.xml`, identical
but without that one attribute). **12,000 starts, 157 docked, 47,100 poses, 314 runs.**

**The RMSD is §2.6's, not hers.** Her Rosetta protocol reported `rmsd_to_relax` — in place, all
heavy atoms, **matched by atom name**, against the **relaxed holo complex** — which is not this
paper's quantity. The import therefore recomputes **`rmsd_to_crystal`**: symmetry-corrected, in
place, against the **crystal ligand**, with the same code as §2.6, from the ligand coordinates of
all 59 100 of her structures; a hit is ≤ 2 Å as in §5. Crystal ligands come from
`data/pdbbind_cleaned/` for five complexes and from the raw PDBbind tree for 6c3e, which the
preparation of §1 drops at 2.60 Å against its 2.5 Å cut. Her relaxed references sit 0.06–0.55 Å
from the crystal ligands, so her structures were built in the crystal frame and the in-place
comparison is valid; her ligand topology maps onto the crystal heavy-atom graph with no unmapped
atom in all six complexes.

Pose-level hit rate over all 47 100 poses, by convention: **5.54 %** (hers) → **6.25 %** (adding
symmetry correction, still against her relaxed reference) → **6.21 %** (this paper's, against the
crystal ligand). Neither step moves the study; her own figures are kept as `success_rate_relax`.

One asymmetry remains by construction: she docked into her relaxed receptor while the reference
is the crystal ligand, so a perfect reproduction of her relaxed pose scores 0.06–0.55 Å rather
than 0 — the same situation as the `relax` and `apo_relax` states of §5.

Verification on import: all 314 success rates and starting RMSDs recomputed **on her own
convention** equal her `analysis/success_rates.csv` exactly.

### 6.2 Findings

1. **Success collapses as the starting RMSD grows.** Pooled over the six complexes, minimised
   starts, no perturbation: **56.2 %** of poses correct from a 0–2 Å start, 6.0 % (2–4 Å), 1.0 %
   (4–6 Å), and **0 % beyond 6 Å** — not one correct pose in 48 runs × 150 trajectories. 72.5 %
   of all 80 runs in this set return no correct pose at all. The Spearman correlation between the
   RMSD of a docked pose and the RMSD of its starting pose is **0.947**: the run refines where it
   was put rather than searching the site.
   *(Per complex, 4j1p: 7.3 % at 1.9 Å, 5.3 % at 3.1 Å, 0 % at every start ≥ 5.7 Å.)*
2. **The initial perturbation trades near-range accuracy for long-range reach.** Paired per start
   (perturb minus no-perturb, percentage points): below 2 Å it is worse in **all 15** starts
   (median −27.3 pp); 2–4 Å median −3.3 pp, worse in 71 %; 4–6 Å median +0.7 pp, better in 52 %;
   beyond 6 Å it is the only thing that reaches the site at all — 1.1 % (6–8 Å), 0.6 % (8–10 Å),
   0.1 % (10+ Å) against 0 % without it, with ≥ 1 correct pose in 6/13, 7/18 and 2/17 runs. The
   pose-RMSD / start-RMSD correlation falls from 0.947 to 0.609 when it is switched on.
3. **Unminimised, clashing starts beat minimised ones at every distance above 2 Å.** Matched by
   starting-RMSD bin, no perturbation — minimised vs clashing: 56.2 / 48.3 % (0–2 Å), 6.0 /
   **20.3 %** (2–4 Å), 1.0 / 5.2 % (4–6 Å), 0 / 3.7 % (6–8 Å), 0 / 1.6 % (8–10 Å), 0 / 0.3 %
   (10+ Å). Runs returning no correct pose: 72.5 % of minimised against 16.9 % of clashing.
4. **The sampling/ranking gap of §5 reappears on these runs**, now on the same RMSD definition.
   Share of the 314 runs in which a correct pose was sampled at all, against the share in which
   it is ranked first:

   | variant | direction | runs | sampled | best total score | best interface delta |
   |---|---|---|---|---|---|
   | `high_res` | `no_perturb` | 80 | 27.5 % | 17.5 % | 22.5 % |
   | `high_res` | `perturb` | 80 | 50.0 % | 23.8 % | 32.5 % |
   | `no_high_res` | `no_perturb` | 77 | 83.1 % | 41.6 % | 48.1 % |
   | `no_high_res` | `perturb` | 77 | 90.9 % | 54.5 % | 58.4 % |

### 6.3 Caveats

Six complexes with no recorded selection rule; the starts within each RMSD bin were picked by
hand and the bins are unevenly filled (15 starts below 2 Å against 25 above 10 Å); 150 poses per
run, so a rate of 0.67 % is one pose; no repeat runs, so run-to-run variance is unmeasured; her
receptor is her own relaxed structure while the RMSD reference is the crystal ligand, so a
perfect reproduction of her relaxed pose scores 0.06–0.55 Å rather than 0.

### 6.4 Relation to the benchmark

Findings 1–2 are the controlled version of the `std` vs `perturb` comparison of §5.2 (a ≤ 5 Å
displacement turns a 66 % pose-level hit rate into 5.7 %): §5.2 compares two protocols at one
starting position, §6.2 resolves the same effect against the starting distance. Finding 4
reproduces the sampling/ranking gap of §5 on a completely separate set of runs.
***(interpretation)*** Finding 3 and
the `std` result of §5.5 are the same mechanism seen from two sides: a fully optimised start is a
local minimum the run rarely leaves, a clashing start is pushed by the optimiser and lands in the
correct basin more often, and the perturbation's harm at close starts comes from leaving the
basin rather than from clashes. The sampler is therefore **not ergodic**: what it returns depends
on where it was started, so pose counts are catchments of the start distribution and not
Boltzmann populations — a constraint that §8.4 runs into directly.

---

## 7. Track 2 — can the ranking be fixed?

*Attribution: models and the original ML study by Luca Friebe
([lucafrb/rosettaligand-vs-posebuster](https://github.com/lucafrb/rosettaligand-vs-posebuster),
branch `test_new_architecture`), ported and re-run by Paul Eisenhuth; the degeneracy, oracle and
failure-decomposition analyses by Paul Eisenhuth.*
Documents: [ranking.md](ranking.md), [degeneracy.md](degeneracy.md).

### 7.1 Setup (fixed 2026-10-20)

| Element | Decision |
|---|---|
| Features | the **seven non-zero raw interface-delta terms**, and nothing else |
| Label | hit ⇔ symmetry-corrected `rmsd_to_crystal` ≤ 2 Å |
| Training pool | `relax · perturb` + `apo_relax · perturb` of the PDBbind training complexes; not the crystal state (unrelaxed structures may carry signals that are not about ranking) and not the std runs (they only add near-identical positives) |
| Training bucket | one per **complex × receptor state** — poses are never compared across complexes |
| Headline | Δ Success@k to the unmodified interface delta on **`apo_relax · perturb`** |
| Splits | LP-PDBBind, HAC (test = CASF-2016 core), CleanSplit; the 43 Astex entries that are PDBbind complexes are removed from train and val in every split |
| Intervals | percentile bootstrap over runs (2,000 resamples); the headline is the **paired** Δ on the same runs |

Split sizes (complete PDBbind complexes): LP-PDBBind train 5,882 / val 1,566 / test 3,572;
HAC train 10,992 / val 178 / test 271; CleanSplit test 151.

### 7.2 Provenance and validation of the port

Luca's repository holds four pipelines; `ranking/` (an MLP) and `reweighting/` (a bias-free linear
layer on the same features, same loss) were ported, his classification and regression pipelines
were not. Facts established during the port, which matter for reading his thesis numbers:

- His 25 requested features are the interface-delta terms and reduce to the seven non-zero ones
  (his saved models have 7 inputs), so the constraint-energy problem of §2.6 does not affect his
  feature set.
- His labels were the **stored, uncorrected `rmsd_to_input`** — which approximates the crystal
  ligand only for the `relax` state.
- His split was a random `StratifiedGroupKFold` by complex, and his "PDBbind" numbers are its
  validation fold.
- All of PDBbind was in his training set although **43 of the 84 Astex entries are PDBbind
  complexes**.
- **The port reproduces his numbers.** Run with his own settings
  (`--split random --rmsd-col rmsd_to_input_legacy --no-exclude-overlap`) it reproduces the
  numbers of his `ML_pipeline_description.md` **to within one complex**; his Rosetta baseline
  came out at PoseBusters Success@1/@5 = 70.9 / 83.2 against his 70.88 / 83.25. That validated
  the pipeline before the setup was changed.
- On corrected labels and a leakage-aware split, his reported **+2–4 points shrank to about +1
  point**: the gain on a random split by complex is protein-specific and does not transfer.

### 7.3 The four approaches

- **`reweighted`** — the physics-side baseline, not ML. Score = Σ_t w_t x_t on the raw terms with
  **w_t ≥ 0** (clamped after every step), no scaling, no bias, so the learned vector *is* a Rosetta
  weight set. Listwise InfoNCE loss (τ = 0.5); Adam lr 1e-4, one bucket per step, 50 epochs, best
  epoch by validation Success@1 then @5. Two starts reported as two baselines: **random**
  (U(0,1)) and **Rosetta** (so epoch 0 *is* the unmodified ranking, and training has to beat it).
- **`ranker`** — Luca's MLP `7 → 64 → 32 → 16 → 1` (ReLU) on robust-scaled features (delta
  `fa_rep` capped at 50, median/IQR fitted on the training poses, clipped to ±10), his
  `BCEWithLogits + InfoNCE` loss, Adam lr 1e-5, same selection rule.
- **`tree`** — LightGBM `LGBMRanker`, `lambdarank`, query groups = the buckets, 31 leaves, lr
  0.05, min 100 poses per leaf, up to 2,000 trees with early stopping on validation NDCG@1 (which
  for binary labels equals Success@1).
- **`unmodified`** — the Rosetta interface delta, the reference every row is differenced against.

### 7.4 Result: the ranking is not repaired

Paired Δ Success@k to the unmodified interface delta, `apo_relax · perturb`, PDBbind test
complexes, [95 % bootstrap interval]:

| approach | LP-PDBBind (n = 3,572) Δ@1 | Δ@5 | Δ@10 | HAC (n = 271) Δ@1 | CleanSplit (n = 151) Δ@1 |
|---|---|---|---|---|---|
| unmodified (absolute) | 59.5 | 76.2 | 81.9 | 59.0 | 49.7 |
| tree (LambdaRank) | +0.4 [−0.6, +1.5] | −0.4 [−1.3, +0.5] | +0.1 [−0.6, +0.9] | −0.4 [−5.2, +4.1] | +0.7 [−4.6, +6.0] |
| reweighted, random start | **+1.5 [+0.6, +2.4]** | +1.3 [+0.5, +2.0] | +0.8 [+0.2, +1.5] | −1.8 [−4.4, +0.4] | −0.7 [−4.6, +3.3] |
| reweighted, Rosetta start | **+1.5 [+0.6, +2.3]** | +1.1 [+0.4, +1.9] | +0.9 [+0.3, +1.5] | −0.7 [−3.3, +1.8] | −0.7 [−4.6, +3.3] |
| ranker (MLP) | +0.8 [−0.2, +1.6] | +1.2 [+0.4, +1.9] | +0.9 [+0.3, +1.5] | −0.7 [−4.1, +2.6] | +2.6 [−2.0, +7.3] |

- **The best gain is about 1.5 points of Top-1.** Over all approaches and splits the Δ Success@1
  lies between −1.8 and +2.6. The reweighting is the only approach whose **Δ@1** interval excludes
  zero, and only on the largest split; it does not reproduce on HAC or CleanSplit, whose test sets
  are too small to resolve ±2 points.
- **On `relax · perturb` nothing moves** (−3.0 to +3.3, intervals including zero except the tree's
  small losses on LP-PDBBind).
- **Success@5 and @10 move more than Success@1, but still only by a few points** — on LP-PDBBind
  by a point or two (ranker +1.2 / +0.9, reweighters +1.3 / +0.8), on the small splits by up to
  +4.6 (ranker Δ@10 on CleanSplit; tree +4.0, reweighters +3.3). On PoseBusters the reweighters
  **and** the ranker gain +1.3 to +3.6 at k = 5 and +2.6 to +3.4 at k = 10, with intervals
  excluding zero for every split, while no approach moves Success@1 there.
  ***(interpretation)*** The learned scorers push some hits a few ranks up the list without
  putting them first.
- **The tree is no better than the linear reweighting**, so non-linear interactions of the seven
  terms do not carry the missing information either.

### 7.5 The learned weight set

Normalised to `fa_atr` = 0.8:

| | fa_rep | fa_sol | fa_elec | fa_pair | hbond_bb_sc | hbond_sc |
|---|---|---|---|---|---|---|
| Rosetta default | 0.40 | 0.60 | 0.42 | 0.80 | 1.30 | 1.30 |
| learned, LP-PDBBind · **random** start | 0.51 | 0.33 | 0.34 | 0.04 | 1.28 | 1.07 |
| learned, LP-PDBBind · **Rosetta** start | 0.50 | 0.33 | 0.33 | 0.14 | 1.29 | 1.08 |

Five of six runs converge to the same vector, from both starts and on every split: repulsion up
(0.40 → 0.50), **solvation roughly halved** (0.60 → 0.33), **electrostatics down by about a fifth**
(0.42 → 0.33–0.34), the pair potential switched off (0.80 → ≈ 0), the backbone H-bond term
unchanged and the side-chain H-bond term slightly down (1.30 → ≈ 1.07). The exception, HAC ·
random, was selected at epoch 1 on a 176-complex validation set and still carries its random
`fa_pair`. Tree gain importance is dominated by `fa_atr`, `fa_elec` and `fa_rep`; `fa_pair`
contributes nothing.

The overall scale shrank in every run (learned `fa_atr` 0.35–0.42 instead of 0.80): with the
InfoNCE temperature fixed at 0.5 the optimiser uses the scale to sharpen the softmax, which is why
a run with `fa_atr` pinned at 0.8 gains nothing where the free run gains +1.5. That is a
better-conditioned optimisation, not a different model.

***(interpretation)*** That the optimum is reached from a random start within a few epochs and
still buys so little says the **linear information in the seven terms is nearly exhausted by the
Rosetta defaults**.

### 7.6 Why it fails — the ceiling of the term set

A logistic regression is fitted **per complex, on the very poses it is then evaluated on** —
strictly more freedom than any global reweighting, Rosetta's own weights included. It is the
practical stand-in for the ceiling of a *linear* scorer on these terms.

> **Hedge to keep.** The logistic regression maximises the likelihood, not Success@1, so it is
> not literally the maximum. The exact Top-1 ceiling of a linear scorer per run — does *any*
> weight vector put a hit first? — is a linear-programming feasibility question that **was not
> computed**; it would be at least as high as the in-sample oracle. And 7 weights fitted on 300
> poses can overfit slightly. Word it as "a per-complex linear scorer fitted on the evaluated
> poses reaches X", not as a proven bound, and note it bounds *linear* scorers only.

All percentages below are over the runs with **≥ 2 hits** (an oracle needs at least two positives;
953 one-hit runs and 2,372 no-hit runs are excluded). This is why the Success@1 figures here are
higher than the 53.1 % of §5.2 and the 59.5 % of §7.4, which are over *all* runs.

| `apo_relax · perturb`, runs with ≥ 2 hits (n = 9,174) | AUC (median) | Success@1 |
|---|---|---|
| unmodified interface delta | 0.909 | 62.6 % |
| per-complex oracle, cross-validated | 0.938 | 58.2 % |
| per-complex oracle, in-sample | 0.973 | **66.4 %** |

On the LP-PDBBind test runs with ≥ 2 hits (n = 3,048) the in-sample oracle reaches **67.9 %**
against 66.3 % unmodified — and the trained approaches of §7.4 already sit at 66.5–67.7 %.
***(interpretation)*** **The global models have essentially reached what per-complex linear
weights achieve**, so there is nothing left for a better-fitted global weight vector to win. One
run in three has a cross-validated oracle AUC below 0.9, one in ten below 0.8.

**And it is not energy degeneracy.** Defining a decoy as *degenerate* when its distance to the
nearest correct pose in z-scored seven-term space is below the run's median correct–correct
distance:

| `apo_relax · perturb`, PDBbind | value |
|---|---|
| incorrect poses that are degenerate | 10.2 % |
| degenerate **and** > 5 Å (energy-degenerate decoys) | 5.0 % |
| … and also scoring at least as well as their nearest correct pose | 1.3 % |
| runs whose best-scoring pose is **degenerate** (any RMSD) | 4.3 % |
| runs whose best-scoring pose is degenerate **and** > 5 Å | 1.3 % |
| **Top-1 failures that are degenerate** | **11 %** |
| Top-1 failures that are 2–5 Å near-misses | 60 % |
| typical winning decoy | 2.6–2.7 thresholds away in energy space, scoring 2.6–2.8 REU **better** |

The expected "dense band of energetically identical but arbitrarily wrong poses" is **not** in the
data: correct–correct and incorrect–incorrect nearest-neighbour distances peak at 0.3–0.4 z-units
while incorrect→correct distances peak at 1.5–2. Robust to the Mahalanobis metric; using the
whole-complex `raw_*` totals instead gives slightly more degeneracy and a *weaker* oracle.

### 7.7 Why it fails — the term-balance decomposition

*(Recomputed and verified 2026-12-08; method in `scripts/poster_figures.py`, `_decoy_contributions`.)*

A run is a **Top-1 failure** when its best-scored pose is > 2 Å although at least one pose ≤ 2 Å
exists. On `apo_relax · perturb`, PDBbind complete complexes: 10,127 runs have a hit, and
**4,054 of them are Top-1 failures**. For each, take the wrong winner and the best-scored *correct*
pose of the same run, and decompose the margin into the seven terms weighted by Rosetta's defaults
(the seven contributions sum exactly to the margin; verified to 5e-6).

| Term | favours the wrong pose | favours the correct pose | median contribution |
|---|---|---|---|
| `fa_atr` (attraction) | 58.0 % | 42.0 % | −0.48 REU |
| `fa_rep` (repulsion) | 49.4 % | 50.6 % | +0.01 REU |
| `fa_sol` (solvation) | 51.6 % | 48.4 % | −0.09 REU |
| `fa_elec` (electrostatics) | 63.8 % | 36.2 % | −0.27 REU |
| `fa_pair` | 21.5 % | 15.1 % | 0.00 REU |
| `hbond_bb_sc` | 53.8 % | 44.4 % | −0.01 REU |
| `hbond_sc` | 67.7 % | 31.9 % | −0.57 REU |

(Rows do not sum to 100 % because a term can contribute exactly zero: `fa_pair` does so in 63.4 %
of the failures, the H-bond terms in 1.8 % and 0.4 %.)

- **Every term is on both sides in roughly half of the failures.**
- The margin is a median **1.79 REU** (IQR 0.79–3.21); 31 % of winners win by less than 1 REU,
  and **42.3 % of them sit more than 5 Å from the crystal ligand** — confident wrong minima, not
  near-ties.
- **Only 21 of the 4,054 failures (0.52 %) have no term favouring the correct pose**, i.e. are
  unfixable by *any* non-negative reweighting. Nearly every individual failure is fixable — but
  the required fixes point in opposite directions. The two dominant patterns (k-means, k = 4, on
  the per-term contributions) are mirror images: *more contacts bought with more desolvation*
  against *fewer contacts with much less desolvation*.
- The per-complex optimal weights of §7.6 agree in sign only for `fa_atr`, `fa_rep` and `fa_elec`;
  for `fa_sol`, `fa_pair` and **both** H-bond terms the optimal direction is a coin flip across
  complexes (positive in 43–51 % of runs).

***(interpretation) — the reading of the failure.*** A single weighted sum of these seven terms
cannot separate correct from incorrect poses, because the terms trade against each other in
opposite directions in different failures. Raising a weight to fix one class of failure breaks
the mirror-image class, within a complex as well as between complexes. That is why: the global
models gain ~1.5 points, a non-linear tree gains nothing extra, weights chosen per complex gain
only two points, and cross-validated per-complex weights are *worse* than the defaults. The
limitation is the **term set**, not the models: these seven numbers do not contain the
information that distinguishes the correct basin from the best competing wrong minimum — not in
a linear combination, and, judging by the LambdaRank tree, not in a non-linear one either.

### 7.8 Example complexes

| | pdb | ligand heavy atoms | hits | AUC (interface delta) | first-hit rank: unmodified / oracle in-sample |
|---|---|---|---|---|---|
| hard | `4nhx` | 10 | 13 | 0.388 | 23 / 16 |
| median | `4tjw` | 22 | 13 | 0.991 | 0 / 0 |
| easy | `6udi` | 49 | 12 | 1.000 | 0 / 0 |

For `4nhx`, a ten-heavy-atom fragment, the seven terms rank the correct poses *below* the decoys,
and the best possible weights **for that one complex** still leave the first hit at rank 16.

---

## 8. Track 3 — can the energy predict affinity?

*Attribution: Paul Eisenhuth, sole author of this track.*
Documents: [affinity.md](affinity.md), [basins.md](basins.md).

### 8.1 Setup

| Element | Decision |
|---|---|
| Labels | pK of the **exact** (`=`) Kd and Ki values, 6,708 complexes (IC50 separately, 4,579) |
| Features | the same seven raw interface-delta terms, plus the ligand heavy-atom count as the size reference |
| Pools | one docking run / perturb + std of one state / the relaxed holo complex / the unrelaxed crystal complex |
| Aggregations | `best` (lowest interface delta — the headline, the pose a user would take), `mean10`, filtered `mean` (interface delta ≤ 0), `best_hit` (oracle) |
| Splits | the same three as Track 2; point fits on train, conformal slack calibrated on val, evaluation on test, plus the CASF-2016 core complexes outside train + val |
| Predictors | constant (training median) · calibrated interface delta · ligand size · free-sign reweighting · non-negative reweighting · reweighting + size; three term sets (all / without `fa_pair` / enthalpic) |
| Fits | `l1` median regression (matches the MAE, the headline) and `l2` least squares (for the r tables) |
| **Metric** | **MAE in pK against the constant predictor**, with paired ΔMAE and bootstrap intervals; a **95 % lower bound per complex** (split conformal + a τ = 0.05 quantile model); Pearson r only as the CASF-comparable secondary column |
| Headline cell | Kd + Ki · `apo_relax · perturb` · best pose · LP-PDBBind test (n = 1,874) · `l1` |

Split sizes (Kd + Ki; train / val / test / CASF core outside train+val): LP-PDBBind
3,672 / 811 / 1,874 / 109; HAC 6,331 / 103 / 271 / 271; CleanSplit 4,658 / 513 / 151 / 267.

### 8.2 Result: nothing predicts in absolute terms

MAE in pK, `l1` fits:

| predictor | LP-PDBBind (n = 1,874) | HAC / CASF core (n = 271) | CleanSplit (n = 151) |
|---|---|---|---|
| constant (training median) | 1.56 [1.51, 1.61] | 1.74 [1.60, 1.89] | 1.85 [1.65, 2.07] |
| interface delta, calibrated | 1.49 [1.44, 1.54] | 1.50 [1.37, 1.63] | 1.62 [1.44, 1.80] |
| ligand heavy-atom count | 1.46 [1.41, 1.51] | 1.50 [1.37, 1.63] | 1.51 [1.35, 1.68] |
| reweighted (free sign) | 1.46 [1.41, 1.51] | 1.39 [1.27, 1.51] | 1.50 [1.33, 1.67] |
| reweighted (non-negative) | 1.45 [1.41, 1.50] | 1.38 [1.26, 1.51] | 1.50 [1.33, 1.67] |
| reweighted + ligand size | 1.45 [1.40, 1.50] | 1.37 [1.25, 1.49] | 1.45 [1.29, 1.62] |

- **On LP-PDBBind every predictor lies within 0.11 pK of knowing nothing.** The calibrated
  interface delta gains 0.06 pK over the constant, the best reweighting 0.10, the heavy-atom count
  0.10. A residual of 1.5 pK is a factor of ≈ 30 in Kd, or ≈ 2.0 kcal/mol (1 pK unit = RT ln 10 =
  1.36 kcal/mol at 298 K).
- The gap to the constant is larger on HAC and CleanSplit (0.25–0.35 pK) because their test
  distributions differ from the training median — **not** because the models are better there.
- **Reweighting helps a little and consistently**: ΔMAE −0.03 to −0.04 pK on LP-PDBBind, −0.11 to
  −0.12 on HAC and CleanSplit, intervals excluding zero in all but one case.
- **Ligand size matches the energy on LP-PDBBind** (1.46 vs 1.45–1.46) and is beaten by it on the
  CASF core (size 1.50 vs reweighted 1.39).
- Pearson r of the `l2` fits (CASF-comparable): unmodified 0.308, size 0.418, reweighted 0.374,
  reweighted + size 0.426 on LP-PDBBind; on the CASF core 0.520 / 0.535 / 0.625 / 0.629. Without
  any split, over all 6,708 labelled complexes, the unmodified best-pose r is 0.43–0.45
  (Kd only 0.36–0.39).

**The pose is not the limit; the energy function is.** The best *hit* (oracle, correct by
construction) predicts **worse** than the best-scoring pose (1.54 vs 1.49); the relaxed holo
complex with the default weights is worse than the constant (1.60); the unrelaxed crystal complex
gives 1.57. The reweighting takes all three to 1.46–1.47.

**A usable lower bound does not exist at this accuracy.** The conformal slack is 2.4 pK for the
energy models and 2.0 for the size, so a complex predicted at pK 6.5 is certified only above
pK 4. On LP-PDBBind the bounds certify a 10 µM binder (pK ≥ 5) for 9–14 % of complexes and a 1 µM
binder for 2–3 %, against the 80 % and 66 % that actually are such binders. Coverage is 94–96 %
on LP-PDBBind and conservative (96–99 %) on the small splits.

**Learned affinity weights** (non-negative, `l1`, normalised to `fa_atr` = 0.8): `fa_pair` → 0 on
every split, `fa_rep` → 0 on LP-PDBBind and HAC (0.11 on CleanSplit), `fa_sol` 0.24–0.33,
`fa_elec` ≈ 0.2, the H-bond terms 0.3–0.4 — **with one documented exception: CleanSplit drops
`hbond_bb_sc`** (0.07, against 0.39 / 0.36 on the other two splits).
***(interpretation)*** The affinity fit reduces the function to a contact count, where the
pose-ranking fit of §7.5 kept the hydrogen bonds. The calibration slope, −0.208 pK per REU, puts
one REU of interface delta at **0.28 kcal/mol** of binding free energy (nominally ~1).

**Term ablation.** Dropping `fa_pair` changes nothing (its weight is zero in every fit). Dropping
`fa_sol` as well costs ≤ 0.01 pK, but the non-negative enthalpic fit puts every weight except
`fa_atr` at zero on all three splits — it becomes a pure contact count.

### 8.3 Diagnostic — the missed tails are regression to the mean

The predictions spread 45–56 % as much as the labels and move 0.15–0.24 pK per pK of label. The
lowest label decile (pK < 3.91) is predicted at 4.8–5.5 and the highest (pK > 8.74) at 6.4–6.7,
with an MAE of 1.8–2.4 and 2.8–3.0 pK in the tails against 0.9–1.0 in the four middle deciles
(where the constant predictor itself reaches 0.66). ***(interpretation)*** This is the regression
to the mean of a weak predictor, not a calibration error: no loss or calibration change moves it,
and a slope of 0.6 would need r ≈ 0.8.

### 8.4 Does the ensemble of poses carry more than its best member?

**Motivation.** Affinity is a free energy and depends on the whole bound ensemble — the depth of
the native basin times its volume — not on one minimum. The 300 poses of a run sample the
landscape the scoring function defines around the site, so the hypothesis was that strong binders
show a deep, well-populated, narrow funnel while weak binders scatter over shallow minima. Three
tests were run, all on the existing poses.

**(a) The distribution of the pose energies: null.** For each run, the gap from the best pose to
the 10th / median pose, the number of poses within 2 / 5 REU of the minimum, the hit fraction and
the log-sum-exp free energies at kT = 1 / 3 REU all correlate with pK at |ρ| 0.1–0.4 — but as
strongly with the heavy-atom count, and after conditioning on size and the minimum energy the
**partial correlations lie within ±0.07**. The signs are opposite to the hypothesis (strong
binders have *larger* gaps and *fewer* poses near the minimum), because every spread statistic
scales with |E_min| and ligand size. At matched minimum energy, weak and strong binders have the
same distribution, and strong ones have a *lower* hit fraction (0.02 vs 0.04–0.05: they are the
large ligands that `apo_relax · perturb` re-docks less often).

**(b) Geometric basins.** `affinity.basins` computes, for every perturb run of all three sets
(35,748 runs, 0 errors, 30 min on 22 workers), the full **pairwise symmetry-corrected in-place
ligand RMSD** of the 300 poses (44,850 pairs per run, stored as float16) and a greedy leader
clustering on the energy-sorted poses: the best pose founds basin 0, every following pose joins
the first founder within the cutoff or founds a new basin, so the minimum defines the basin.

Medians over the PDBbind runs, across the three receptor states *(verified 2026-12-08 against
`data/affinity/basins/summary.csv` and `basins_c3_4/summary.csv`)*:

| Cutoff | Basins per run | Basins that are a single pose | Population of the best basin |
|---|---|---|---|
| 1 Å | 267–272 | 91–92 % | 2–4 poses |
| 2 Å | 187–193 | 76 % | 6–10 poses |
| 3 Å | 101–105 | 58 % | 20–28 poses |
| 4 Å | 52–54 | 43 % | 45–57 poses |

**The 1 Å cutoff sits at the resolution limit of 300 trajectories** (populations of 0 or 1), so
populations and widths only exist for most runs from 2 Å upwards.
Descriptively: the native basin exists in 86–95 % of runs and is **not** the best basin in 24–40 %
of those (median index 3–4, 1.5–1.9 REU above the minimum); the largest basin is native in only
42–75 %; the share of runs whose best basin is native reproduces the benchmark's Success@1
**exactly** (53.1 / 65.9 / 72.0 %). The best basin's population is a *pose-correctness* signal
(median 4 when the best pose is a hit, 1 when it is not, ρ 0.55).

**(c) The basin statistics against pK: one weak positive, and it is about fragmentation.** The
surviving signal is **how many basins a run falls into**, strongest at a 3 Å cutoff. It is worth
**−0.026 / −0.044 / −0.053 pK** of MAE beyond reweighting + size on LP-PDBBind / CASF core /
CleanSplit — 2–4 % of the error — and nothing at 1 Å.

Partial Spearman ρ with pK on `apo_relax · perturb`, given heavy-atom count + minimum energy, and
additionally given hit count *(re-verified 2026-12-08 against `basin_test*/correlations.csv`;
this corrects a figure carried over from basins.md §9.5)*:

| statistic | 1 Å | 2 Å | **3 Å** | 4 Å |
|---|---|---|---|---|
| number of basins | −0.055 / −0.024 | −0.119 / −0.129 | **−0.178 / −0.172** | −0.172 / −0.161 |
| effective number of basins (`n_eff`) | −0.055 / −0.027 | −0.132 / −0.147 | **−0.188 / −0.181** | −0.179 / −0.168 |
| population entropy | −0.047 / −0.009 | −0.106 / −0.112 | **−0.144 / −0.153** | −0.140 / −0.135 |
| population of the best basin | 0.008 / −0.024 | 0.059 / 0.041 | 0.090 / 0.087 | 0.089 / 0.080 |
| population of the largest basin | 0.041 / 0.005 | 0.075 / 0.073 | 0.092 / 0.093 | 0.099 / 0.085 |
| width of the best basin | −0.006 / −0.009 | 0.057 / 0.059 | −0.000 / 0.016 | −0.042 / −0.029 |
| population of the **native** basin (oracle) | 0.009 / −0.034 | 0.026 / 0.011 | 0.038 / 0.023 | 0.049 / 0.035 |
| width of the **native** basin (oracle) | −0.010 / −0.013 | 0.030 / 0.030 | 0.023 / 0.028 | 0.033 / 0.037 |

Read carefully, the three statistics that survive are **the same quantity in three forms** — the
basin count, its entropy-based effective version, and the entropy itself are all measures of how
fragmented the run is, and `n_eff` is in fact marginally the strongest (−0.188 at 3 Å). The
genuine **population and width** statistics stay within ±0.10 at every cutoff, including the
oracle versions that are told which basin is native. (A blanket "within ±0.08" holds only at
1–2 Å and only if the entropy is excluded; at 3 Å the entropy reaches −0.15.)

The **native basin as an oracle adds nothing** (ΔMAE +0.004): strong binders do not fill their
native basin more densely. The population-weighted log-sum-exp estimator is *worse* than the
minimum (+0.028 pK).

***(interpretation)*** The population picture is null in geometric form, as §6.2 predicts it must
be: a 5 Å-perturbed start followed by minimisation measures **which basin a start falls into**,
not how often a thermal ensemble visits it. The one surviving signal — a *less fragmented* run at
matched size and energy — plausibly reflects pocket enclosure or ligand rigidity rather than a
populated funnel.

### 8.5 Threshold classifiers — the one consistent improvement

One L2-logistic classifier per threshold t = 3 … 10 predicts P(pK ≥ t) from the same features;
the eight probabilities are made monotone (running minimum), anchored at pK 2 and 11 and
interpolated into a predictive distribution per complex. Its **median** is the point prediction
(the MAE-optimal read-out of a distribution), its 5th percentile a probabilistic 95 % lower bound.

| test set | reweighted + size | threshold classifiers (median) | ΔMAE [95 % CI] | + 3 Å basin count |
|---|---|---|---|---|
| LP-PDBBind (n = 1,874) | 1.448 | 1.433 | −0.015 [−0.023, −0.007] | 1.424 |
| CASF-2016 core (n = 271) | 1.370 | 1.356 | −0.014 [−0.037, +0.007] | 1.308 |
| CleanSplit (n = 151) | 1.454 | 1.412 | −0.042 [−0.077, −0.008] | 1.365 |
| CASF core outside LP-PDBBind train+val (n = 109) | 1.429 | 1.363 | −0.066 [−0.105, −0.027] | 1.337 |

Ablations locate the gain: classifiers on the interface delta alone (1.494) or the size alone
(1.451) equal their linear calibrations, so the non-linear link adds nothing; free slopes and the
proportional-odds model agree to 0.001, so threshold-specific weights add nothing either. What
remains is the ordinal likelihood fitting the direction of the features to separate thresholds
rather than to minimise absolute error. **The ordinal fit and the basin count stack.**

**Where the energy discriminates** — test AUC of P(pK ≥ t), terms + size:

| threshold t | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|
| LP-PDBBind | 0.87 | 0.83 | 0.78 | 0.71 | 0.64 | 0.66 | 0.68 | 0.67 |
| CASF-2016 core | 0.90 | 0.85 | 0.83 | 0.79 | 0.81 | 0.83 | 0.80 | 0.80 |
| CleanSplit | 0.89 | 0.87 | 0.84 | 0.80 | 0.86 | 0.82 | 0.86 | 0.82 |

The raw interface delta without any fit sits at 0.78 / 0.60 / 0.63 at t = 3 / 7 / 10, the raw atom
count at 0.83 / 0.65 / 0.70. ***(interpretation)*** The energy separates weak from very weak
binders (mostly small ligands) and little else: telling a µM from a nM binder is near chance
(0.64 at pK 7), and the raw interface delta trails the raw atom count at every threshold.

### 8.6 The size-matched pair test — what the benchmark can measure at all

Source: `affinity.matched_pairs` (2026-12-18); tables in
`data/figures/affinity/matched_pairs.md`, documented in [affinity.md](affinity.md) §10.

Every approach above is reported against a ligand-size baseline, and on the headline cell that
baseline is as good as anything built from the energy. This test asks whether anything else is
being measured at all. All seven interface terms are **extensive** — they grow with the number of
atoms in contact — so ligand size cannot be separated from interaction quality *inside* the
feature vector: over the seven terms, a term's correlation with pK is almost exactly its
correlation with ligand size (ρ = 0.93, r = 0.96), and the three terms that are not size-coupled
(`fa_elec`, `fa_pair`, `hbond_bb_sc`) are exactly the three that carry no signal. A partial
correlation assumes the size contribution is linear and subtractable, which is the assumption in
doubt; **matching removes the size axis from the data instead, and assumes nothing.**

The question has a chance baseline of 50 %: *given two complexes whose ligands have the same
heavy-atom count, one of which binds more tightly, does the score order them correctly?* No
calibration enters it, and the mean affinity of a size class cannot help, because both members of
a pair share it. Protein identity is deliberately **not** matched — the models never see the
receptor sequence, so the only confound needing removal is the one that is in the features.
Intervals are bootstrapped over **complexes**, not pairs: a complex belongs to many pairs, so
under a resample a pair's weight is the product of its two members' counts.

Accuracy in %, pairs differing by more than 1 pK (tenfold in Kd; median |ΔpK| of the matched
pairs 2.24):

| | LP-PDBBind test, all pairs | LP-PDBBind test, **matched** | CASF core, all pairs | CASF core, **matched** |
|---|---|---|---|---|
| pairs | 1,225,069 | 39,274 | 27,386 | 759 |
| ligand size | 67.7 [65.9, 69.6] | **50.0** | 74.2 [70.3, 77.9] | **50.0** |
| interface delta | 62.2 [60.3, 63.8] | 52.0 [49.6, 54.4] | 72.1 [67.9, 76.0] | 63.9 [56.1, 71.9] |
| reweighting | 65.3 [63.3, 67.2] | 52.1 [49.6, 54.5] | 78.2 [74.9, 81.2] | 65.2 [57.3, 73.1] |
| reweighting + size | 67.8 [65.9, 69.6] | 52.7 [50.3, 55.1] | 77.9 [74.5, 80.9] | 64.2 [55.2, 72.5] |

**On the broad test set the best model scores 67.8 % and counting heavy atoms scores 67.7 %.** At
matched size everything falls to 52–53 %, and the unmodified interface delta's interval includes
chance. CleanSplit test (n = 151) and the CASF core outside LP-PDBBind train+val (n = 109) sit
between, at 54.9–62.4 % matched (the reweighting reaches 62.4 % on CleanSplit, 59.2 % on the CASF
subset; adding the size to it costs 3–5 points there).

**How dominant the shortcut is in the data** — all 22,463,687 pairs of the 6,708 labelled
complexes, no split. `size_concordance` = the pairwise accuracy reached by learning nothing but
the heavy-atom count:

| | share of all pairs | size_concordance |
|---|---|---|
| all pairs | 100 % | **65.6 %** |
| identical heavy-atom count | **2.87 %** | 50.0 % |
| within 1 / 2 / 3 / 5 atoms | 8.5 / 14.1 / 19.5 / 29.9 % | 51.1 / 51.9 / 52.6 / 54.1 % |

Roughly **97 % of the pairwise signal rewards ligand size and under 3 % is neutral to it**. The
contrast does exist in the data — 78 % of the pK variance survives at fixed atom count — but it
carries almost no weight in any loss summed over pairs.

**The CASF contrast, and three controls that do not explain it** (LP-PDBBind test set, matched,
ΔpK > 1): not sample size — 40 random 271-complex subsets give a mean of 51.8 % (range
46.4–57.6) for the interface delta, and the CASF value of 63.9 % lies outside that range; not
resolution, which runs the other way (0–1.8 Å: 45.4 % [42.3, 48.2], below chance and unexplained;
2.0–2.5 Å: 62.2 %); not publication era (51–54 % in every band; Kd 53.9 %, Ki 49.2 %).

***(interpretation)*** What distinguishes the CASF-2016 core is its construction — about five
ligands per target chosen to span at least four log units — so its matched-size pairs are largely
within target and deliberately spread in potency. That is the design under which the energy
discriminates and the atom count cannot.

### 8.7 Outlook — affinity as the objective makes structural correctness optional

*Marked as outlook: a reading of the results above plus a prerequisite, not a plan and not a
result.*

Using assay data for a structure-based model looks like it requires solving the pose problem
first, since a measurement has no structure attached. Two measured facts say it does not:

- **The correct pose is not the better predictor.** On the headline cell the best *hit* — the
  oracle pose perfect ranking would select — gives MAE 1.536 and r 0.280 (n = 1,718, the
  complexes that have a hit) against 1.492 and r 0.308 for the lowest-energy pose over all 1,874.
  Solving Track 2's ranking failure would buy nothing for affinity.
- **A meaningful structure is among the samples anyway.** A pose within 2 Å is present in 88.5 %
  of `apo_relax · perturb` runs while the score puts it first in only 53.1 % (§5.3).

***(interpretation)*** If affinity is the training objective, structural correctness need not be a
quality gate: generate an ensemble, aggregate over it, lose nothing measurable, and the structural
correctness question no longer has to be answered per compound before assay data can be used.

Two measured limits travel with that reading: **fixed aggregations gain nothing** (mean over
negative-interface-delta poses 1.519, mean of the best ten 1.511, both worse than the best pose's
1.492; the distribution statistics of §8.4 carry partial ρ within ±0.07 given size and minimum) —
a *learned* set-level model is a different object and is untested here; and **the shortcut
survives the ensemble**, since a run's energy distribution shifts with ligand size exactly as its
minimum does. The ensemble question and the dataset question are independent, and §8.6 says the
dataset is the binding constraint on both.

**The question this opens, which this project cannot answer:** *can docking discard non-binders,
or does it force every ligand into a position that looks good?* PDBbind contains no non-binders —
every complex here is a crystallised binder and the sampler was never asked to fail. The protocol
optimises each ligand into the pocket and reports the best of 300 trajectories, with no mechanism
for returning "this does not bind". If the best-pose energy is systematically good for true
non-binders too, an affinity model trained on docked ensembles would be overconfident in exactly
the screening regime that matters. Measuring this on complexes with measured inactives is a
prerequisite for the ensemble proposal, not a detail of it.

### 8.8 Caveats for Track 3

- PDBbind's label noise (different assays and laboratories) bounds the attainable MAE above zero,
  but **not at 1.5 pK**. Inter-laboratory reproducibility of published pK values is about 0.5 pK
  ≈ 0.7 kcal/mol **[CITE needed]**.
- **The split decides the number**, so cross-paper comparisons need the same split. HAC and
  CleanSplit test sets are small (271 / 151, intervals ±0.13–0.2 pK) and their calibration sets
  smaller (103 / 513).
- **The ligand-size baseline is a property of PDBbind**, and §8.6 measures how far it reaches:
  every docked ligand is a co-crystallised binder that fills its pocket, so a bigger ligand has
  more contacts and a stronger energy. The relation is not a local "bigger binds better" law —
  ligand efficiency falls from 0.68 kcal/mol per heavy atom below 10 atoms to 0.19 above 50, the
  correlation with pK drops from +0.44 over the full range to +0.22 within the drug-like range of
  18–38 atoms, and at matched size the larger ligand is the stronger binder only 50–53 % of the
  time. It is the fragment-to-drug composition axis of the set, and it dominates the pairwise
  signal (97 % of pairs, §8.6).
- Inequalities (`<`, `>`, `~`) are dropped; one set of exact labels only.
- The stored `idelta_score` of five relax reference seeds (`2f5t`, `3cr5`, `3gk4`, `5er4`, `3cr4`)
  and one crystal row is corrupt (values down to −4.6e8 with sane terms); the seed pools therefore
  recompute the interface delta from the terms.

---

## 9. Cross-cutting caveats and wording rules

1. **Never call `apo_relax` "apo".** It is a holo-derived receptor relaxed without its ligand.
2. **Nothing here is blind docking.** Standard starts at the crystal placement, Perturb is
   pocket-centred within 5 Å, and the crystal conformer is in the rotamer library. Any comparison
   with deep-learning or blind-docking methods must state all three.
3. **Thesis-era numbers are not quoted** (150 poses per protocol, pre-fix ligand handling,
   uncorrected RMSD). This includes the thesis sampling table, its ML-head numbers, its
   PoseBusters-validity ranking, and the legacy affinity correlations.
4. **Success rates are per docking run**, with the symmetry-corrected, in-place RMSD, hit ≤ 2 Å.
5. **The interface delta is the ranking score throughout** (§5.4).
6. All stored energies keep their legacy semantics; the two corrections of §2.6 are applied on
   access. `runner.py` and the XMLs were deliberately **not** "fixed", because the data will not
   be re-docked.
7. **§6 is on the same RMSD as the rest of the paper** (symmetry-corrected, against the crystal
   ligand, hit ≤ 2 Å), recomputed at import — Josephine's own published figures used a
   name-matched RMSD against her relaxed complex and are kept only as `success_rate_relax`. Her
   runs are still a separate study with its own receptor preparation, so say which study a
   number comes from; do not present a §6 rate as a §5 benchmark cell.

---

## 10. Attribution (as stated by PE, 2026-12-08)

| Area | Contributor |
|---|---|
| PDBbind filtering and dataset preparation | Paul Eisenhuth, supported by **Chris Jurich** |
| Ligand reprotonation logic (ported from Rosetta C++ `reprotonate_rdmol`) | **Rocco Moretti** |
| Docking engine, HDF5 storage and compression scheme, HPC execution | **Paul Eisenhuth** |
| Benchmark analysis (sampling vs. ranking) | **Luca Friebe and Paul Eisenhuth** |
| Starting-position and perturbation study | **Josephine Eboh** (independent project; her data imported and re-analysed here by Paul Eisenhuth) |
| ML ranking models (MLP ranker, reweighting layer, loss) | **Luca Friebe**; ported, re-run on corrected labels and leakage-aware splits by Paul Eisenhuth |
| Degeneracy, per-complex oracle, failure decomposition | **Paul Eisenhuth** |
| Affinity track in full (reweighting, diagnostics, basins, threshold classifiers) | **Paul Eisenhuth** |

The planning documents also name **Chris, Rocco and Jens** in the prospective author list without
assigning them roles beyond the two attributions above; do not invent one. Author order and the
contribution statement are an explicitly open writing decision.

---

## 11. What the data does not contain

Listed so that the manuscript does not over-claim. These are **not** plans.

- **No PoseBusters validity results.** The `posebusters` package is a declared dependency and
  ligands/receptors are reconstructable from the H5 files, but the suite has not been run on these
  poses. Any statement about physical validity, or about this method's position among
  PoseBusters-reported methods, is currently unsupported.
- **No blind or random-start docking.** Every start is within 5 Å of the crystal placement, so
  there is no "docking power" number that is not re-docking.
- **No true apo receptors.** `apo_relax` is the proxy, and pocket recovery from an unbound
  experimental structure is not answered.
- **No cross-docking, no ensemble docking, no ligand-series evaluation** on an external affinity
  set.
- **No thermal sampling.** No state of any trajectory is Boltzmann-distributed in the full-atom
  score; Transform returns the best pose of a 500-step walk on a grid score, followed by one
  HighResDocker cycle and minimisation.
- **No per-target affinity evaluation.** The complexes carry no protein identifier in the
  extraction, so a within-target MAE was not computed. (The ligand-size baseline itself *is* now
  tested directly, by the size-matched pair test of §8.6, which needs no protein identifier.)
- **No non-binders anywhere in the corpus.** Every complex is a crystallised binder with a
  measured affinity; nothing here says what the protocol or the energy does with a compound that
  does not bind, so no statement about screening, enrichment or false-positive rate is supported
  (§8.7).
- **Track 1 figures** (success-vs-N, any-hit vs Top-1, rank-of-first-hit density) are not
  generated; the tables exist.
- **Josephine's study has no pose files here.** Her score tables, the ligand heavy-atom
  coordinates of all 59,100 structures, the docking inputs and the 157 docked starting
  structures were imported (§6); the 47,100 docked pose PDBs and the 11,843 undocked starting
  structures stayed in her project folder. Any ligand-geometry quantity is still recomputable
  from the stored coordinates, but nothing about the receptor is.
- **Her six complexes are not a sample.** No selection rule is recorded for the complexes or for
  the starts within each RMSD bin, so §6 supports statements about *mechanism*, not about rates
  that generalise to a benchmark set.
- Data deposition (repository, DOI, licence) and the distribution of the exact PyRosetta 2025.47
  build are undecided.
- **Citations that are still missing** and must be resolved before submission: the exact PDBbind+
  package name, download date and citation (§1.1); the PDBbind v2020 citation; the Leak-Proof
  PDBBind reference behind the rare-element rule (§1.2); the PoseBusters paper's baseline numbers
  and their exact conditions; the CASF-2016 scoring-power numbers of classical functions; and the
  ≈ 0.5 pK inter-laboratory reproducibility figure (§8.8).
- **Not computed, so not claimable as a bound:** the exact Top-1 ceiling of a linear scorer per
  run (the LP feasibility question of §7.6).

---

## 12. How to re-derive every number

| Section | Command / file |
|---|---|
| §1.2, §1.4 filtering counts | `uv run scripts/filter_pdbbind.py --dry-run` (~8 min) |
| §1.5 labels | `affinity.data.load_labels`; `data/affinity/labels.csv` |
| §1.5 splits, §2.3, §2.6 ligand symmetry | `data/docking_stats/<set>_full/complexes.parquet`; `docking_analysis/splits.csv` |
| §2.x protocol settings | `docking/runner.py`, `docking/load_ligand.py`, `docking/xml_protocols/*.xml` |
| §3.2 compute | `complexes.parquet` columns `seed_prepare_time_total_s`, `dock_time_total_s`; per-pose `prepare_time` in `docked.parquet` |
| §3.3 storage | `du` on `data/*_h5/`; per-dataset byte sums via `h5py` on a sample |
| §4 completion / failures | `complexes.parquet` (`complete`, `error`), `docking_analysis/failed_pdb_ids/`, `data/failed_logs/*.err` |
| §5 benchmark tables | `uv run python -m docking_analysis.benchmark` → `data/figures/benchmark/success_*.csv` (all columns, both ranking scores: `success_tables_rmsd_to_crystal_2A.md`) |
| §5.1 hit-count distribution | `per_complex_protocol_pdbbind_rmsd_to_crystal_idelta_score_2A.parquet` in the same folder, columns `n_hit` / `hit_frac` |
| §6 starting position | `uv run python -m start_dependency.import_source` (from her folder, verifies) then `start_dependency.report` → `data/figures/start_dependency/start_dependency_tables.md`; per-run summary `start_dependency/success_rates.csv` |
| §7.4, §7.5 ranking | `uv run python -m ranking.train …`; `data/figures/ranking/ranking_results.csv` |
| §7.6 oracle / degeneracy | `uv run python -m ranking.degeneracy[_report]`; `data/ranking/degeneracy/summary.csv`, `data/figures/degeneracy/oracle_gap.csv` |
| §7.7 term balance | `_decoy_contributions()` in `scripts/poster_figures.py` |
| §8.2, §8.3 affinity | `uv run python -m affinity.train` / `.report` / `.diagnostics`; `data/affinity/results.csv` |
| §8.4 basins | `uv run python -m affinity.basins` then `affinity.basin_test`; `data/affinity/basins*/summary.csv` |
| §8.5 threshold classifiers | `uv run python -m affinity.ordinal`; `data/figures/affinity/ordinal.md` |
| §8.6 size-matched pairs | `uv run python -m affinity.matched_pairs`; `data/affinity/matched_pairs/{results,shortcut}.csv`, `data/figures/affinity/matched_pairs.md` |
| §8.7 pose aggregations | `data/affinity/results.csv`, rows with `aggregation` in `best / best_hit / mean10 / mean` |
