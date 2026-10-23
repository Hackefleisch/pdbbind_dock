# Track 3, A.3 step 2a — the basins of a docking run (`affinity/basins.py`)

> Methods-level documentation of `affinity/basins.py`: the question, the definitions, the outputs
> and the descriptive results. Source files: [`affinity/basins.py`](../affinity/basins.py),
> [`docking/ligand_rmsd.py`](../docking/ligand_rmsd.py) (`LigandSymmetry.pairwise_rmsd`),
> [`docking/result.py`](../docking/result.py) (`Result.docked_ligand_xyz`). Paper context:
> [PAPER1_STORY_INVENTORY.md](PAPER1_STORY_INVENTORY.md), story S7 and Appendix A.3 step 2a
> (item 1 of step 2, decided 2026-10-22; all of A.3 is Paper 1 material). Written 2026-10-22.
> Companion of [affinity.md](affinity.md) (S7, step 1), whose §8 motivates it, and of
> [degeneracy.md](degeneracy.md) (S6), which shares the unit of analysis.

## 0. Headline

**At 1 Å the perturb runs are almost completely fragmented: a typical PDBbind run of 300 poses
falls into 267–272 basins, 91–92 % of them single poses, and the basin of the best-scoring pose
holds a median of 2–4 poses (1 % of the run). At 2 Å a run has 187–193 basins (76 % singletons)
and the best basin 6–10 poses (2–3 %).** The 5 Å-perturbed starts rarely end in the same minimum:
the minimised landscape is rugged at the 1 Å scale, and 300 trajectories do not populate 1 Å
basins — the population of a 1 Å basin is almost always 0 or 1, so the 1 Å cutoff of the decision
sits at the resolution limit of the sampling, and 2 Å is the cutoff at which populations (~10)
and widths exist for most runs. The native basin exists in 86–95 % of the PDBbind runs (99.9 % of
the runs with a hit at 1 Å); when it is not the best basin (24–40 % of the runs that have one) it
sits at median index 3–4 and 1.5–1.9 REU above the minimum — the correct minimum is usually a
few REU away from the wrong one, as S6 found in energy space. The largest basin is the best basin
in only 29–54 % of the runs and native in 42–75 %. Population is a *pose-correctness* signal: on
PDBbind `apo_relax` · `perturb` at 1 Å the best basin has a median population of 4 when the best
pose is a hit and 1 when it is not (Spearman ρ 0.55 with the hit flag), and runs with many hits
have far fewer basins (ρ −0.77 between the number of basins and the number of hits); the number
of basins also grows with the ligand size (ρ 0.45). The share of runs whose best basin is native
reproduces the benchmark's Success@1 exactly (53.1 / 65.9 / 72.0 % for `apo_relax` / `crystal` /
`relax` · `perturb` on PDBbind). Whether any of this carries affinity information beyond the
minimum and the ligand size was tested on 2026-10-23 at 1, 2, 3 and 4 Å (§9): **a weak positive
carried by the number of basins, strongest at 3 Å** (partial ρ −0.18 with pK given size,
minimum and hit count; −0.026 / −0.044 / −0.053 pK of MAE beyond the reweighting + size on the
three splits, 2–4 % of the error; 2 Å: −0.010 to −0.024; 1 Å: nothing), and nothing from the
population or width of the best or the native basin or from the basin-weighted free energies —
the population-weighted estimator is worse than the minimum at every cutoff.

## 1. Question and setup

A.3 step 2 asks whether the **distribution** of the sampled poses carries information about the
affinity that the single best pose does not. [affinity.md](affinity.md) §8 showed that the
distribution of the pose *energies* does not (every spread statistic is a scale effect of the
minimum and the ligand size) and named what a second attempt has to change: measure basin width
geometrically, treat the populations as catchments of the perturbed starts, and report the gain
beyond the minimum and the size. Item 1 of step 2 — the pose representation — offered "a reduced
coordinate from the clustering"; step 2a is that choice made discrete and taken to its descriptive
end. Every docking run is reduced to its **basins**: groups of poses within a cutoff RMSD of a
founder, the founder being the lowest-scoring pose of the group. The basins carry the three
quantities the ensemble question needs — population (the catchment of the start distribution),
depth (the founder's score) and width (the RMSD spread of the members) — and the native flag.

| Element | Decision (2026-10-22) |
|---|---|
| Unit of analysis | one **docking run** = one complex × one protocol, 300 poses. The perturb run of each receptor state (`crystal`, `relax`, `apo_relax` · `perturb`); all three sets; complete complexes only (11,444 / 388 / 84). The std runs start at the crystal placement and are not clustered (`--protocols` can add them) |
| Coordinates | the heavy-atom coordinates of the ligand of every pose, reconstructed from the line diffs of the HDF5 file against the docking reference seed (`Result.docked_ligand_xyz`) — the same coordinates the symmetry-corrected `rmsd_to_crystal` of the extraction is computed from |
| Distance | the symmetry-corrected, **in-place** heavy-atom RMSD between every pair of poses of the run (`LigandSymmetry.pairwise_rmsd`; 44,850 pairs per run), the same definition as `rmsd_to_crystal`. Stored as float16 (`rmsd/<set>.h5`) so that other cutoffs or clusterings need no recomputation |
| Order | the interface delta (`idelta_score`, lower is better): the ranking score of the track and the score behind the affinity headline's "best pose". `--score total` orders by the constraint-free total instead |
| Clustering | greedy **leader** clustering on the ordered poses: the best pose founds basin 0; every following pose joins the first founder (in score order) within the cutoff, or founds the next basin. The founder is the basin's minimum, so "the minimum defines the basin" |
| Cutoffs | **1 Å** (the first test of the decision) and **2 Å** (the hit cutoff and the legacy grid's value, the reference), both from the same matrix; **3 Å and 4 Å** added on 2026-10-23 by re-clustering the stored matrices (`--from-matrices`, → `basins_c3_4/`, §9.6) |
| Hit / native | a pose is a hit when its symmetry-corrected `rmsd_to_crystal` ≤ 2 Å; a basin is **native** when its founder is a hit; the **native basin** of a run is the lowest native basin |
| The test | the basin statistics against pK (S7's to-do: population / width of the best and the native basin, basins within a few REU of the minimum, basin-weighted log-sum-exp estimators = Paper 2's S2 / S3, through the partial-correlation protocol of affinity.md §8.2 and as features of the affinity grid) — `affinity.basin_test`, §9; the go / no-go for step 2b |

## 2. Definitions

### 2.1 Pairwise symmetry-corrected RMSD

For a run with poses $x_1 \dots x_N$ (each $n$ heavy atoms × 3) and the automorphism group
$\{P_m\}$ of the ligand's heavy-atom graph (element labels only, as in `docking.ligand_rmsd`),

$$d_{ij} = \min_m \sqrt{\tfrac{1}{n}\,\lVert P_m x_i - x_j \rVert^2}.$$

`LigandSymmetry.pairwise_rmsd` computes all $N^2$ distances per automorphism from one Gram matrix,
$\lVert P_m x_i - x_j\rVert^2 = \lVert x_i\rVert^2 + \lVert x_j\rVert^2 - 2\langle P_m x_i, x_j\rangle$
(a permutation of the atoms leaves the norm unchanged), and takes the minimum over $m$. The
matrix is symmetric because the automorphisms form a group. It agrees with the per-pair `rmsd`
to 1e-12 Å and costs 0.01 s per run for a typical ligand (median 4 automorphisms) and 6.5 s for
a ligand at the cap of 10,000 automorphisms (21 PDBbind ligands). The stored float16 copy is
exact to 0.001 Å below 2 Å and to 0.008 Å at 16 Å.

### 2.2 Leader clustering

Sort the poses by the score (stable; poses without coordinates are left out and get basin −1).
The first pose founds basin 0. Every following pose is compared with the founders in founder
order and joins the **first** founder whose distance is ≤ the cutoff; if there is none, it founds
the next basin. Consequences:

- the founder of a basin is its lowest-scoring pose, and basins are numbered by their founder's
  score: basin 0 is the basin of the best pose of the run;
- every member lies within the cutoff of its founder (`d_founder` ≤ cutoff), but two members
  can be up to twice the cutoff apart; a pose within the cutoff of several founders joins the
  lowest-scoring one, not the nearest one;
- the clustering is a function of the order and the matrix only — no seed, no iteration;
- a run's best basin is native if and only if its best pose is a hit, so the share of runs
  with a native best basin equals the benchmark's Success@1 of the score (§6 checks this).

### 2.3 Basin statistics (`basins.parquet`, one row per run × cutoff × basin)

| Column | Definition |
|---|---|
| `basin` | basin index (0 = the basin of the best pose) |
| `founder_seq_id`, `founder_rank` | the founder pose and its score rank in the run (0 = best) |
| `population`, `population_frac` | members including the founder, and their share of the clustered poses |
| `founder_score`, `founder_total`, `gap` | the founder's score (interface delta) and constraint-free total; `gap` = founder score − run minimum (0 for basin 0) |
| `founder_rmsd_to_crystal`, `native` | the founder's RMSD to the crystal ligand; `native` = it is ≤ 2 Å |
| `n_hits`, `min_rmsd_to_crystal` | hits among the members; the members' lowest RMSD to the crystal ligand |
| `width_mean`, `width_max` | mean / maximum RMSD of the members to the founder (the founder excluded; NaN for a singleton) |
| `width_pair_mean` | mean pairwise RMSD among the members (NaN for a singleton) |
| `mean_score` | mean score of the members |

### 2.4 Run statistics (`runs.parquet`, one row per run × cutoff)

`n_basins`, `n_singletons`, `n_basins_within2` / `within5` (basins whose founder lies within 2 / 5
REU of the run minimum), `n_native_basins`, `n_basins_with_hit`, `n_hits`, `e_min`; the best basin
(`best_rmsd_to_crystal`, `best_hit`, `best_population[_frac]`, `best_width_mean`, `best_width_max`,
`best_n_hits`); the native basin (`native_basin` = its index or −1, `native_gap`,
`native_population[_frac]`, `native_width_mean`, `native_founder_rank`, `native_hits_frac` = the
share of the run's hits that lie in it); the population distribution (`pop_entropy` =
−Σ p ln p over the basins, `n_eff` = exp of it); the largest basin (`largest_basin`,
`largest_population`, `largest_is_best`, `largest_native`); the ligand (`n_automorphisms`,
`automorphisms_capped`, `n_heavy`).

### 2.5 Pose columns (`poses.parquet`, one row per pose)

`score`, `total`, `rmsd_to_crystal`, `rank` (score rank in the run), `hit`, `valid` (coordinates
available), `d_best` (RMSD to the best pose of the run), `d_nearest` (RMSD to the nearest other
pose), and per cutoff `c` the columns `basin_<c>`, `founder_<c>`, `d_founder_<c>`.

## 3. Data and counts

`affinity.basins` reads the HDF5 files of the complete complexes of every set directly (the
coordinates are not in the extraction tables); the scores and the symmetry-corrected
`rmsd_to_crystal` come from the same auto-corrected reader as the extraction, and match
`docked.parquet` exactly (§8).

| Set | Complete complexes | Runs (3 perturb protocols) | Poses | Basin rows (1 Å + 2 Å) |
|---|---|---|---|---|
| PDBbind | 11,444 | 34,332 | 10,299,600 | 15.3 M |
| PoseBusters | 388 | 1,164 | 349,200 | 0.5 M |
| Astex Diverse | 84 | 252 | 75,600 | 0.1 M |
| **Total** | 11,916 | **35,748** | **10,724,400** | **15,964,106** |

Every complete complex of every set was processed (0 errors, no pose without coordinates). On
PDBbind `apo_relax` · `perturb` alone there are 3,005,733 basins at 1 Å (91.5 % singletons;
population quantiles: median 1, 90 % ≤ 1, 99 % ≤ 4, max 71) and 2,181,222 at 2 Å (76.5 %
singletons; median 1, 90 % ≤ 3, 99 % ≤ 9, max 148). Native basins are 2.0 % of the 1 Å basins
and 0.65 % of the 2 Å basins; at 2 Å a native basin has a median population of 6 against 1 for a
non-native one and is slightly narrower (mean RMSD to the founder 1.38 vs 1.58 Å).

## 4. Outputs

All under `data/affinity/basins/` (`--score total` → `basins_total/`):

| File | Content |
|---|---|
| `poses.parquet` | one row per pose of every clustered run (§2.5) |
| `basins.parquet` | one row per basin per cutoff (§2.3) |
| `runs.parquet` | one row per run per cutoff (§2.4) |
| `rmsd/<set>.h5` | dataset `<pdb>/<protocol>`: the condensed upper triangle (scipy `squareform` order) of the run's pairwise RMSD matrix, float16, pose order = `seq_id`; `affinity.basins.load_rmsd_matrix(set, pdb, protocol)` returns the square float32 matrix |
| `summary.csv` / `summary.md` | the medians [IQR] and percentages per set × protocol × cutoff (§6) |
| `config.json` | the call, counts, errors, git hash, elapsed time |
| `basins.log` | the console output of the run |
| `../basins_c3_4/` | the same tables (no matrices) re-clustered at 3 and 4 Å from the stored matrices (`--from-matrices`), 475 M |

## 5. How to run

```bash
uv run python -m affinity.basins                                   # three perturb protocols, three sets, 1 and 2 Å
uv run python -m affinity.basins --limit 20 --out-dir /tmp/basins  # smoke test
uv run python -m affinity.basins --score total                     # founders by the constraint-free total
uv run python -m affinity.basins --cutoffs 1 1.5 2 --no-matrices   # other cutoffs, without the matrix store
uv run python -m affinity.basins --from-matrices --cutoffs 3 4     # re-cluster the stored run at other cutoffs -> basins_c3_4/ (1 min)
```

The full run (three sets, three perturb protocols, two cutoffs, matrices stored) took 29.7 min
with 22 workers on a 12-core / 24-thread machine (6.8 files per second; run of 2026-10-23, git
`8ccb9ef`). The module pins every worker to one BLAS thread (`OMP_NUM_THREADS` etc. and
`threadpoolctl`), without which the Gram products of the large automorphism groups spawn a thread
pool per worker and the machine is oversubscribed (2.5 files per second). Loading and
decompressing the structures dominates; the pairwise RMSD costs 0.01–0.1 s per run, 6.5 s for a
ligand at the automorphism cap. The output is 4.0 G: the matrices 3.2 G (`rmsd/pdbbind.h5` 3.10 G,
`posebuster.h5` 0.11 G, `astex.h5` 0.02 G), `basins.parquet` 0.55 G, `poses.parquet` 0.42 G,
`runs.parquet` 4 M. Start a full run detached from the terminal session (`setsid nohup … &`);
a run bound to an interactive session dies with it.

## 6. Results

### 6.1 Cross-check with the benchmark

The share of runs whose best basin is native must equal the benchmark's Success@1 of the
interface delta (`data/figures/benchmark/success_<state>_docking_perturb_…_idelta_score_2A.csv`),
and the share of runs with at least one hit its `any_hit`. Both agree to the second decimal on
every set × receptor state (PDBbind: 53.07 / 65.89 / 71.98 % and 88.49 / 95.33 / 95.45 % for
`apo_relax` / `crystal` / `relax`; PoseBusters 57.47 / 67.27 / 72.94; Astex 64.29 / 80.95 / 85.71).

### 6.2 Summary tables (`summary.md`)

Number of basins per docking run:

| set | protocol | cutoff (Å) | runs | basins per run, median [IQR] | singletons per run, median | % of basins singletons | basins within 2 REU of the minimum, median (q75) | within 5 REU | effective number of basins, median [IQR] |
|---|---|---|---|---|---|---|---|---|---|
| pdbbind | `crystal_docking_perturb` | 1 | 11,444 | 267 [243, 283] | 244 | 91 | 2 (6) | 16 (46) | 250.2 [213.0, 274.8] |
| pdbbind | `crystal_docking_perturb` | 2 | 11,444 | 187 [145, 228] | 137 | 76 | 2 (4) | 9 (29) | 142.7 [93.6, 197.1] |
| pdbbind | `relax_docking_perturb` | 1 | 11,444 | 267 [243, 283] | 244 | 91 | 2 (5) | 11 (42) | 250.5 [212.2, 275.6] |
| pdbbind | `relax_docking_perturb` | 2 | 11,444 | 187 [145, 228] | 136 | 76 | 1 (4) | 7 (25) | 143.0 [93.1, 196.9] |
| pdbbind | `apo_relax_docking_perturb` | 1 | 11,444 | 272 [249, 286] | 251 | 92 | 3 (7) | 25 (60) | 258.9 [224.8, 280.7] |
| pdbbind | `apo_relax_docking_perturb` | 2 | 11,444 | 193 [150, 233] | 141 | 76 | 2 (6) | 16 (39) | 153.1 [101.0, 206.4] |
| posebuster | `crystal_docking_perturb` | 1 | 388 | 268 [240, 286] | 245 | 91 | 2 (5) | 12 (39) | 251.0 [208.8, 280.2] |
| posebuster | `crystal_docking_perturb` | 2 | 388 | 181 [132, 227] | 131 | 76 | 2 (4) | 6 (24) | 135.5 [77.4, 193.5] |
| posebuster | `relax_docking_perturb` | 1 | 388 | 268 [239, 285] | 246 | 91 | 2 (5) | 8 (36) | 252.8 [208.1, 277.8] |
| posebuster | `relax_docking_perturb` | 2 | 388 | 180 [134, 228] | 128 | 76 | 1 (3) | 4 (23) | 136.8 [84.1, 196.5] |
| posebuster | `apo_relax_docking_perturb` | 1 | 388 | 272 [245, 288] | 251 | 92 | 3 (6) | 20 (52) | 259.4 [220.1, 283.3] |
| posebuster | `apo_relax_docking_perturb` | 2 | 388 | 186 [142, 233] | 134 | 77 | 2 (5) | 13 (33) | 143.2 [93.8, 205.5] |
| astex | `crystal_docking_perturb` | 1 | 84 | 252 [227, 274] | 220 | 88 | 1 (4) | 8 (28) | 226.8 [188.3, 261.9] |
| astex | `crystal_docking_perturb` | 2 | 84 | 162 [121, 199] | 114 | 71 | 1 (2) | 4 (13) | 106.9 [69.8, 160.2] |
| astex | `relax_docking_perturb` | 1 | 84 | 248 [224, 271] | 218 | 88 | 1 (2) | 6 (20) | 223.0 [182.5, 260.4] |
| astex | `relax_docking_perturb` | 2 | 84 | 158 [123, 200] | 108 | 71 | 1 (2) | 4 (10) | 101.1 [69.4, 157.4] |
| astex | `apo_relax_docking_perturb` | 1 | 84 | 256 [235, 275] | 231 | 89 | 2 (5) | 18 (39) | 233.2 [199.9, 264.8] |
| astex | `apo_relax_docking_perturb` | 2 | 84 | 167 [124, 204] | 112 | 71 | 1 (3) | 11 (25) | 118.5 [75.8, 166.8] |

The basin of the best-scoring pose (`native` = its founder is within 2 Å of the crystal ligand; the share of runs whose best basin is native equals the benchmark's Success@1 of the score):

| set | protocol | cutoff (Å) | best basin: population, median [IQR] | share of the run, median | width (mean RMSD to the founder), median [IQR] | width (max), median | % runs best basin native | % runs largest basin = best | % runs largest basin native | largest basin population, median (q75) |
|---|---|---|---|---|---|---|---|---|---|---|
| pdbbind | `crystal_docking_perturb` | 1 | 3 [1, 8] | 1 % | 0.49 [0.30, 0.67] | 0.79 | 65.9 | 43.2 | 59.6 | 6 (10) |
| pdbbind | `crystal_docking_perturb` | 2 | 10 [4, 22] | 3 % | 1.24 [0.88, 1.50] | 1.92 | 65.9 | 50.8 | 57.6 | 14 (26) |
| pdbbind | `relax_docking_perturb` | 1 | 4 [2, 8] | 1 % | 0.48 [0.31, 0.66] | 0.79 | 72.0 | 47.6 | 61.8 | 6 (10) |
| pdbbind | `relax_docking_perturb` | 2 | 10 [4, 22] | 3 % | 1.22 [0.87, 1.48] | 1.92 | 72.0 | 53.9 | 58.8 | 14 (26) |
| pdbbind | `apo_relax_docking_perturb` | 1 | 2 [1, 5] | 1 % | 0.54 [0.34, 0.72] | 0.81 | 53.1 | 29.4 | 41.9 | 4 (7) |
| pdbbind | `apo_relax_docking_perturb` | 2 | 6 [2, 16] | 2 % | 1.35 [1.04, 1.58] | 1.92 | 53.1 | 37.2 | 42.4 | 12 (21) |
| posebuster | `crystal_docking_perturb` | 1 | 3 [1, 9] | 1 % | 0.44 [0.27, 0.66] | 0.77 | 67.3 | 46.4 | 64.4 | 6 (10) |
| posebuster | `crystal_docking_perturb` | 2 | 12 [4, 27] | 4 % | 1.32 [0.92, 1.53] | 1.94 | 67.3 | 53.4 | 62.9 | 16 (32) |
| posebuster | `relax_docking_perturb` | 1 | 4 [2, 9] | 1 % | 0.47 [0.28, 0.66] | 0.84 | 72.9 | 51.3 | 68.0 | 6 (11) |
| posebuster | `relax_docking_perturb` | 2 | 12 [5, 30] | 4 % | 1.25 [0.91, 1.47] | 1.94 | 72.9 | 59.5 | 65.2 | 16 (31) |
| posebuster | `apo_relax_docking_perturb` | 1 | 2 [1, 6] | 1 % | 0.54 [0.34, 0.74] | 0.81 | 57.5 | 34.3 | 46.6 | 4 (8) |
| posebuster | `apo_relax_docking_perturb` | 2 | 8 [3, 20] | 3 % | 1.38 [1.08, 1.57] | 1.94 | 57.5 | 44.8 | 50.5 | 13 (23) |
| astex | `crystal_docking_perturb` | 1 | 6 [2, 12] | 2 % | 0.48 [0.29, 0.62] | 0.77 | 81.0 | 54.8 | 75.0 | 7 (13) |
| astex | `crystal_docking_perturb` | 2 | 18 [7, 34] | 6 % | 1.21 [0.85, 1.45] | 1.94 | 81.0 | 65.5 | 70.2 | 20 (36) |
| astex | `relax_docking_perturb` | 1 | 5 [3, 13] | 2 % | 0.48 [0.32, 0.66] | 0.86 | 85.7 | 50.0 | 67.9 | 7 (16) |
| astex | `relax_docking_perturb` | 2 | 16 [9, 34] | 5 % | 1.22 [0.93, 1.43] | 1.96 | 85.7 | 70.2 | 69.0 | 20 (38) |
| astex | `apo_relax_docking_perturb` | 1 | 3 [1, 7] | 1 % | 0.56 [0.41, 0.78] | 0.90 | 64.3 | 38.1 | 54.8 | 6 (11) |
| astex | `apo_relax_docking_perturb` | 2 | 11 [5, 24] | 4 % | 1.31 [1.07, 1.49] | 1.94 | 64.3 | 46.4 | 51.2 | 18 (31) |

The native basin (the lowest basin whose founder is a hit):

| set | protocol | cutoff (Å) | % runs with a native basin | % of the runs with a hit | native basins per run, median | % native basin is not the best (of runs with one) | its index, median (q75) | its gap to the minimum (REU), median [IQR] | native basin population, median (q75) | its width, median | share of the run's hits in it, median |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pdbbind | `crystal_docking_perturb` | 1 | 95.3 | 99.9 | 5 | 30.8 | 3 (11) | 1.57 [0.71, 2.93] | 4 (9) | 0.49 | 0.42 |
| pdbbind | `crystal_docking_perturb` | 2 | 93.9 | 98.5 | 1 | 29.8 | 3 (9) | 1.64 [0.74, 3.06] | 12 (25) | 1.22 | 1.00 |
| pdbbind | `relax_docking_perturb` | 1 | 95.4 | 99.9 | 5 | 24.5 | 3 (10) | 1.47 [0.67, 2.73] | 4 (9) | 0.49 | 0.43 |
| pdbbind | `relax_docking_perturb` | 2 | 94.3 | 98.8 | 1 | 23.7 | 3 (8) | 1.52 [0.69, 2.80] | 13 (25) | 1.20 | 1.00 |
| pdbbind | `apo_relax_docking_perturb` | 1 | 88.4 | 99.9 | 4 | 40.0 | 4 (14) | 1.81 [0.80, 3.25] | 3 (6) | 0.55 | 0.40 |
| pdbbind | `apo_relax_docking_perturb` | 2 | 86.3 | 97.5 | 1 | 38.5 | 4 (12) | 1.86 [0.82, 3.32] | 9 (20) | 1.32 | 1.00 |
| posebuster | `crystal_docking_perturb` | 1 | 96.1 | 100.0 | 6 | 30.0 | 3 (11) | 1.57 [0.85, 2.58] | 5 (10) | 0.46 | 0.35 |
| posebuster | `crystal_docking_perturb` | 2 | 94.8 | 98.7 | 1 | 29.1 | 2 (7) | 1.69 [0.91, 2.57] | 16 (33) | 1.30 | 0.99 |
| posebuster | `relax_docking_perturb` | 1 | 95.1 | 100.0 | 6 | 23.3 | 4 (9) | 1.72 [1.10, 2.50] | 5 (11) | 0.48 | 0.42 |
| posebuster | `relax_docking_perturb` | 2 | 94.3 | 99.2 | 1 | 22.7 | 3 (7) | 1.73 [1.11, 2.61] | 15 (33) | 1.22 | 1.00 |
| posebuster | `apo_relax_docking_perturb` | 1 | 87.9 | 99.4 | 5 | 34.6 | 4 (15) | 1.80 [0.94, 3.55] | 3 (7) | 0.55 | 0.33 |
| posebuster | `apo_relax_docking_perturb` | 2 | 86.1 | 97.4 | 1 | 33.2 | 3 (12) | 2.20 [1.06, 3.51] | 12 (25) | 1.35 | 0.97 |
| astex | `crystal_docking_perturb` | 1 | 97.6 | 100.0 | 6 | 17.1 | 3 (5) | 1.34 [0.74, 1.73] | 6 (13) | 0.55 | 0.37 |
| astex | `crystal_docking_perturb` | 2 | 97.6 | 100.0 | 1 | 17.1 | 2 (5) | 1.48 [0.76, 1.73] | 19 (37) | 1.24 | 1.00 |
| astex | `relax_docking_perturb` | 1 | 98.8 | 100.0 | 7 | 13.3 | 4 (10) | 1.95 [1.38, 2.38] | 5 (15) | 0.48 | 0.36 |
| astex | `relax_docking_perturb` | 2 | 97.6 | 98.8 | 1 | 12.2 | 2 (8) | 2.00 [1.30, 2.52] | 17 (39) | 1.22 | 1.00 |
| astex | `apo_relax_docking_perturb` | 1 | 94.0 | 100.0 | 5 | 31.6 | 3 (9) | 1.93 [0.55, 3.74] | 3 (10) | 0.55 | 0.39 |
| astex | `apo_relax_docking_perturb` | 2 | 92.9 | 98.7 | 1 | 30.8 | 2 (6) | 1.77 [0.53, 3.63] | 13 (31) | 1.30 | 0.97 |

### 6.3 Dependence on size and on sampling success (PDBbind, `apo_relax` · `perturb`, 1 Å)

| Quantity | Value |
|---|---|
| Spearman ρ (number of basins, heavy atoms) | 0.45 |
| median number of basins for ≤ 15 / 15–20 / 20–25 / 25–30 / 30–40 / > 40 heavy atoms | 242 / 258 / 267 / 274 / 281 / 287 |
| Spearman ρ (number of basins, number of hits) | −0.77 |
| median number of basins when the best pose is a hit / is not | 264 / 280 |
| median population of the best basin when the best pose is a hit / is not | 4 / 1 |
| Spearman ρ (population of the best basin, best pose is a hit) | 0.55 |
| Spearman ρ (population of the best basin, heavy atoms) | −0.13 |
| runs whose best basin is a singleton | 41.3 % |
| runs where the native basin is not the best and lies ≤ 2 / ≤ 5 REU above the minimum | 19.2 % / 31.8 % |
| runs consisting only of singletons | 0.6 % |

## 7. Reading

**The sampled landscape is rugged at the 1 Å scale.** A perturb trajectory starts up to 5 Å
from the crystal placement with a random orientation and a resampled conformer, walks 500
Monte-Carlo steps at T = 5 on the softened grid score, takes the best pose it visited through one
high-resolution cycle and minimises. The end points of 300 such trajectories almost never coincide
within 1 Å: 92 % of the 1 Å basins are single poses, and even the best-scoring pose has company
in its basin in only 59 % of the `apo_relax` runs. The energy landscape the sampler reports is a
field of hundreds of shallow local minima, not a handful of funnels. This has three consequences
for the ensemble question:

1. **Resolution.** With 300 trajectories a 1 Å basin cannot be *populated*; the population is a
   Bernoulli outcome, not a count. At 2 Å the best and the native basin hold ~10 poses, which is
   a count with ~30 % Poisson error. The test of the basin statistics (next step) should run on
   both cutoffs, with 2 Å expected to be the usable one; the stored matrices allow 1.5 Å or a
   nearest-founder assignment without recomputation.
2. **Width is often undefined.** The width of a singleton is NaN: at 1 Å the best basin has a
   width in 59–75 % of the runs, at 2 Å in 83–92 %. A width-weighted estimator (Paper 2's S3)
   needs a fallback for singletons or the 2 Å cutoff.
3. **Everything scales with size and with sampling success.** The number of basins grows with
   the heavy-atom count (ρ 0.45; 242 for the smallest ligands, 287 for the largest) and shrinks
   with the number of hits (ρ −0.77), because hits cluster and misses do not. As in
   affinity.md §8.3, any basin statistic has to be tested for its gain *beyond* the minimum and
   the size, and its correlation with the hit count means it will also track the ranking quality
   of the run.

**Population is a pose-correctness signal, as expected from consensus docking.** The best basin
is four times larger when the best pose is correct (median 4 vs 1 at 1 Å), and runs that re-dock
well have fewer, larger basins. Picking the largest basin instead of the best score would be
worse (largest basin native in 42 % of the `apo_relax` runs against Success@1 of 53 %), but the
population is information the interface delta does not contain and could complement it in the
ranking track; this is noted for S6 / T2 and not pursued here. It is also the kind of signal that
could *confound* an affinity test: a per-complex population statistic will partly measure how
well the complex docks, which S7's diagnostics showed to be unrelated to pK (hit fraction, partial
ρ 0.03).

**The native minimum is near the wrong one.** When the native basin is not the best (24–40 % of
the runs with one), its founder is the 3rd–4th basin and 1.5–1.9 REU above the minimum (IQR
0.7–3.3); a fifth to a third of all runs have the native basin within 2 / 5 REU of a wrong
minimum. This is the geometric counterpart of S6's finding that the winning decoys score 2.8 REU
better than their nearest correct pose: the correct basin is there, close in energy, and the score
does not single it out.

**What the populations measure.** The starts of the perturb protocol lie within 5 Å of the
crystal placement, so a basin's population is the catchment of that neighbourhood, biased towards
the native region for weak and strong binders alike; the unbiased catchments need Appendix B
run A with recorded starts. On the existing data the populations are what they are: a descriptive
map of where 300 perturbed starts end, with the native basin holding 3–13 of them.

**The test (S7's to-do)** — done in §9: population and width of the best and the native basin,
the number of basins within 2 / 5 REU of the minimum, the population entropy and the
basin-weighted log-sum-exp estimators per labelled complex, through the partial-correlation
protocol of affinity.md §8.2 and as additional features in the affinity grid.

## 8. Validation

Checks performed on 2026-10-22 (smoke test on four complexes per set) and 2026-10-23 (the full run):

- `LigandSymmetry.pairwise_rmsd` against the per-pair `LigandSymmetry.rmsd` on every pair of a
  run: identical to 3e-15 Å; symmetric to 3e-15 Å; zero diagonal. The stored float16 matrix
  differs from the float64 one by at most 0.0074 Å (relative 5e-4).
- `leader_clusters` against a plain double loop over the ordered poses and the founders: identical
  labels at both cutoffs (13gs · `apo_relax` · `perturb`: 286 basins at 1 Å, 239 at 2 Å).
- `score`, `total` and `rmsd_to_crystal` of `poses.parquet` against `docked.parquet` of the
  extraction, matched on (pdb, protocol, seq_id): identical.
- Invariants over all runs of the smoke test: populations sum to 300; founder scores increase
  with the basin index; every founder has `d_founder` = 0 and every member `d_founder` ≤ cutoff;
  `width_mean` ≤ cutoff; `best_hit` ⟺ `best_rmsd_to_crystal` ≤ 2 Å ⟺ `native_basin` = 0.
- The refactoring of `docking/result.py` (the coordinate accessors) leaves the extraction tables
  of five files from the three sets byte-identical (`extract_one` before / after).
- Full run (2026-10-23): the share of runs with a native best basin and the share of runs with a
  hit equal the benchmark's Success@1 and `any_hit` on every set × receptor state (§6.1); all
  35,748 runs clustered, no pose without coordinates, 0 errors.
- Re-clustering from the stored float16 matrices (`--from-matrices`) at 1 and 2 Å against the
  stored tables on 9 complexes (54 runs): populations of the best, the largest and the native
  basin identical; the number of basins identical in 50 runs and one lower in 4 (a pose within
  the float16 rounding of 0.01 Å of the cutoff changes side, and the renumbering shifts the ids
  of the later basins: 1.5–1.8 % of the pose labels); widths within 0.0003 Å.

## 9. The test: the basin statistics against pK (2026-10-23, `affinity.basin_test`)

Source: `affinity/basin_test.py` → `data/affinity/basin_test/` (`basin_features.parquet`,
`correlations.csv`, `matched.csv`, `grid_results.csv`, `grid_predictions.parquet`) and the tables
in `data/figures/affinity/basin_test.md`. Run with `uv run python -m affinity.basin_test` (2 min).

### 9.1 Setup

Per labelled complete PDBbind complex (Kd + Ki exact, 6,708), per perturb pool and cutoff (1 Å,
2 Å), the statistics of §2.4 as features: the **prediction-time group** (`n_basins`,
`n_singletons`, `n_eff`, `pop_entropy`, basins within 2 / 5 REU of the minimum, population /
share / width (mean, max) / singleton flag of the best basin, population of the largest basin
and whether it is the best), the **basin-weighted log-sum-exp estimators** over the founders'
interface deltas at kT = 1 and 3 REU (unweighted over the distinct minima; weight = population,
Paper 2's S2; weight = ln(1 + population); weight = width, S3; the width of a singleton is set to
cutoff / 2, close to the median width of the populated basins), and the **oracle group** that
needs the crystal pose (population, width, gap and index of the native basin, the number of
native basins; a run without a native basin gets population 0, the largest founder gap and the
index beyond the last basin). Two evaluations:

1. the partial-correlation protocol of affinity.md §8.2 on all 6,708 complexes: Spearman ρ with
   pK, with the heavy-atom count, with the run minimum `e_min` and with the hit count, and the
   partial ρ with pK after regressing both on the heavy-atom count, on heavy atoms + `e_min`, and
   on those + `n_hits` (the pose-correctness confounder);
2. the affinity grid of S7 on the three splits (train → l1 / l2 point fit, val → conformal
   slack, test and CASF core → evaluation, 2,000 bootstrap resamples): the constant, the
   calibrated interface delta, the size and the reweighting + size as references, then the basin
   group alone and added to each reference, the number of basins alone added to the reweighting +
   size, each LSE estimator calibrated alone (as a replacement for the minimum), and the oracle
   group added to the reweighting + size. The question is the paired ΔMAE to **reweighted +
   size**: the gain beyond the seven terms and the ligand size.

### 9.2 Correlation protocol — `apo_relax` · `perturb`, 2 Å (n = 6,708)

| statistic | ρ pK | ρ heavy atoms | ρ e_min | ρ n_hits | partial ρ given heavy | partial ρ given heavy, e_min | partial ρ given heavy, e_min, n_hits |
|---|---|---|---|---|---|---|---|
| n_basins | 0.216 | 0.789 | -0.085 | -0.821 | -0.207 | -0.119 | -0.129 |
| n_singletons | 0.233 | 0.806 | -0.110 | -0.801 | -0.221 | -0.134 | -0.137 |
| n_eff | 0.194 | 0.763 | -0.054 | -0.844 | -0.226 | -0.132 | -0.147 |
| n_basins_within2 | -0.275 | -0.195 | 0.677 | -0.212 | -0.203 | -0.047 | -0.042 |
| n_basins_within5 | -0.327 | -0.193 | 0.784 | -0.289 | -0.271 | -0.096 | -0.091 |
| best_population | -0.040 | -0.456 | -0.176 | 0.800 | 0.158 | 0.059 | 0.041 |
| best_width_mean | -0.163 | -0.349 | 0.291 | 0.131 | -0.003 | 0.057 | 0.059 |
| best_width_max | -0.107 | -0.452 | 0.037 | 0.549 | 0.131 | 0.081 | 0.068 |
| best_singleton | -0.006 | 0.277 | 0.168 | -0.454 | -0.164 | -0.085 | -0.075 |
| largest_population | -0.116 | -0.623 | -0.055 | 0.877 | 0.168 | 0.075 | 0.073 |
| S_basin_kT3 | 0.303 | 0.095 | -0.765 | 0.405 | 0.284 | 0.081 | 0.073 |
| S_pop_kT3 | 0.394 | 0.648 | -0.662 | -0.387 | 0.152 | -0.010 | -0.002 |
| S_logpop_kT3 | 0.367 | 0.314 | -0.807 | 0.163 | 0.258 | 0.046 | 0.044 |
| S_width_kT3 | 0.325 | 0.163 | -0.793 | 0.356 | 0.275 | 0.060 | 0.051 |
| F_basin_kT3 | -0.382 | -0.545 | 0.800 | 0.191 | -0.169 | 0.081 | 0.073 |
| F_pop_kT3 | -0.290 | -0.101 | 0.852 | -0.405 | -0.268 | -0.010 | -0.002 |
| native_population | -0.089 | -0.517 | -0.146 | 0.953 | 0.128 | 0.026 | 0.011 |
| native_width_mean | -0.182 | -0.404 | 0.231 | 0.314 | -0.009 | 0.030 | 0.030 |
| native_gap | -0.142 | 0.047 | 0.456 | -0.530 | -0.153 | -0.052 | -0.039 |
| native_basin | -0.161 | 0.048 | 0.495 | -0.538 | -0.198 | -0.078 | -0.064 |
| n_native_basins | -0.109 | -0.419 | -0.001 | 0.630 | 0.086 | 0.026 | 0.015 |
| n_hits | -0.107 | -0.562 | -0.112 | 1.000 | 0.130 | 0.033 | -0.014 |
| e_min | -0.425 | -0.407 | 1.000 | -0.112 | -0.284 | 0.030 | -0.015 |
| n_heavy | 0.453 | 1.000 | -0.407 | -0.562 | -0.048 | -0.032 | -0.006 |

The same at 1 Å:

| statistic | ρ pK | ρ heavy atoms | ρ e_min | ρ n_hits | partial ρ given heavy | partial ρ given heavy, e_min | partial ρ given heavy, e_min, n_hits |
|---|---|---|---|---|---|---|---|
| n_basins | 0.031 | 0.485 | 0.194 | -0.784 | -0.161 | -0.055 | -0.024 |
| n_singletons | 0.040 | 0.499 | 0.180 | -0.776 | -0.171 | -0.063 | -0.040 |
| n_eff | 0.022 | 0.469 | 0.210 | -0.791 | -0.166 | -0.055 | -0.027 |
| n_basins_within2 | -0.297 | -0.284 | 0.682 | -0.081 | -0.178 | -0.028 | -0.026 |
| n_basins_within5 | -0.364 | -0.323 | 0.802 | -0.138 | -0.244 | -0.073 | -0.070 |
| best_population | 0.063 | -0.173 | -0.356 | 0.608 | 0.127 | 0.008 | -0.024 |
| best_width_mean | -0.154 | -0.299 | 0.169 | 0.236 | -0.036 | -0.006 | -0.009 |
| best_width_max | -0.092 | -0.309 | -0.038 | 0.480 | 0.047 | 0.002 | -0.021 |
| best_singleton | -0.065 | 0.147 | 0.327 | -0.500 | -0.156 | -0.024 | -0.007 |
| largest_population | 0.022 | -0.345 | -0.269 | 0.751 | 0.154 | 0.041 | 0.005 |
| S_basin_kT3 | 0.368 | 0.297 | -0.818 | 0.202 | 0.268 | 0.050 | 0.047 |
| S_pop_kT3 | 0.387 | 0.481 | -0.714 | -0.160 | 0.216 | 0.035 | 0.041 |
| S_logpop_kT3 | 0.389 | 0.386 | -0.802 | 0.057 | 0.255 | 0.045 | 0.046 |
| S_width_kT3 | 0.379 | 0.332 | -0.821 | 0.158 | 0.265 | 0.044 | 0.042 |
| F_basin_kT3 | -0.339 | -0.371 | 0.812 | -0.003 | -0.196 | 0.050 | 0.047 |
| F_pop_kT3 | -0.308 | -0.215 | 0.848 | -0.273 | -0.233 | 0.035 | 0.041 |
| native_population | 0.026 | -0.283 | -0.314 | 0.785 | 0.131 | 0.009 | -0.034 |
| native_width_mean | -0.173 | -0.331 | 0.190 | 0.302 | -0.046 | -0.010 | -0.013 |
| native_gap | -0.142 | 0.053 | 0.452 | -0.536 | -0.153 | -0.056 | -0.044 |
| native_basin | -0.166 | 0.040 | 0.497 | -0.538 | -0.196 | -0.079 | -0.064 |
| n_native_basins | -0.160 | -0.616 | 0.025 | 0.904 | 0.121 | 0.057 | 0.043 |
| n_hits | -0.107 | -0.562 | -0.112 | 1.000 | 0.130 | 0.033 | -0.014 |
| e_min | -0.425 | -0.407 | 1.000 | -0.112 | -0.284 | 0.030 | -0.015 |
| n_heavy | 0.453 | 1.000 | -0.407 | -0.562 | -0.048 | -0.032 | -0.006 |

(`native_hits_frac` is constant where defined and is left out; the full tables for the three
pools are in `basin_test.md`.)

### 9.3 Affinity grid — LP-PDBBind test complexes, `apo_relax` · `perturb`, 2 Å, l1 fits

| predictor | n | MAE [95 % CI] | ΔMAE vs unmodified | ΔMAE vs reweighted + size | ΔMAE vs constant | r | conformal LB: slack | coverage % | ≥ pK 5 % | ≥ pK 6 % |
|---|---|---|---|---|---|---|---|---|---|---|
| constant (training median / mean) | 1874 | 1.56 [1.51, 1.61] | +0.06 [+0.03, +0.10] | +0.11 [+0.06, +0.15] | — | nan | 2.40 | 91.5 | 0.0 | 0.0 |
| unmodified (interface delta, calibrated) | 1874 | 1.49 [1.44, 1.54] | — | +0.04 [+0.02, +0.07] | -0.06 [-0.10, -0.03] | 0.308 | 2.38 | 93.7 | 9.3 | 2.2 |
| ligand size (heavy atoms) | 1874 | 1.46 [1.41, 1.51] | -0.03 [-0.07, +0.00] | +0.01 [-0.01, +0.03] | -0.10 [-0.13, -0.06] | 0.418 | 2.00 | 93.8 | 8.3 | 1.5 |
| reweighted + size (reference of the gain) | 1874 | 1.45 [1.40, 1.50] | -0.04 [-0.07, -0.02] | — | -0.11 [-0.15, -0.06] | 0.429 | 2.07 | 95.0 | 13.6 | 2.7 |
| basin statistics alone | 1874 | 1.50 [1.45, 1.56] | +0.01 [-0.02, +0.04] | +0.05 [+0.03, +0.08] | -0.05 [-0.09, -0.01] | 0.350 | 2.32 | 95.2 | 10.1 | 2.7 |
| interface delta + basin statistics | 1874 | 1.48 [1.43, 1.54] | -0.01 [-0.03, +0.02] | +0.03 [+0.02, +0.05] | -0.07 [-0.11, -0.03] | 0.368 | 2.30 | 95.9 | 10.5 | 3.0 |
| size + basin statistics | 1874 | 1.43 [1.38, 1.47] | -0.07 [-0.09, -0.04] | -0.02 [-0.04, -0.01] | -0.13 [-0.17, -0.09] | 0.437 | 2.17 | 94.8 | 12.6 | 2.5 |
| reweighted + size + basin statistics | 1874 | 1.43 [1.39, 1.48] | -0.06 [-0.09, -0.03] | -0.02 [-0.03, -0.01] | -0.12 [-0.16, -0.08] | 0.439 | 2.09 | 94.7 | 14.6 | 3.0 |
| size + number of basins | 1874 | 1.45 [1.41, 1.50] | -0.04 [-0.07, -0.01] | +0.00 [-0.02, +0.03] | -0.10 [-0.14, -0.07] | 0.417 | 1.92 | 92.6 | 11.5 | 3.0 |
| reweighted + size + number of basins | 1874 | 1.44 [1.39, 1.49] | -0.05 [-0.08, -0.03] | -0.01 [-0.02, -0.00] | -0.12 [-0.16, -0.08] | 0.431 | 2.07 | 94.9 | 14.0 | 2.8 |
| LSE over basins, unweighted, kT = 1 REU, calibrated alone | 1874 | 1.49 [1.44, 1.54] | -0.00 [-0.01, +0.00] | +0.04 [+0.01, +0.06] | -0.07 [-0.11, -0.03] | 0.318 | 2.34 | 93.4 | 9.0 | 2.4 |
| LSE over basins, unweighted, kT = 3 REU, calibrated alone | 1874 | 1.47 [1.42, 1.52] | -0.02 [-0.04, -0.00] | +0.02 [-0.01, +0.05] | -0.09 [-0.12, -0.05] | 0.342 | 2.32 | 92.7 | 7.5 | 0.5 |
| LSE over basins, weight = population (S2), kT = 1 REU, calibrated alone | 1874 | 1.51 [1.46, 1.56] | +0.02 [+0.01, +0.03] | +0.06 [+0.03, +0.09] | -0.05 [-0.08, -0.01] | 0.268 | 2.41 | 93.0 | 8.2 | 1.5 |
| LSE over basins, weight = population (S2), kT = 3 REU, calibrated alone | 1874 | 1.52 [1.47, 1.57] | +0.03 [+0.01, +0.05] | +0.07 [+0.03, +0.11] | -0.04 [-0.06, -0.01] | 0.204 | 2.35 | 90.7 | 4.9 | 0.5 |
| LSE over basins, weight = ln(1 + population), kT = 3 REU, calibrated alone | 1874 | 1.48 [1.44, 1.53] | -0.01 [-0.03, +0.01] | +0.03 [+0.00, +0.06] | -0.07 [-0.10, -0.04] | 0.301 | 2.35 | 92.3 | 6.5 | 0.9 |
| LSE over basins, weight = width (S3), kT = 1 REU, calibrated alone | 1874 | 1.49 [1.44, 1.54] | -0.00 [-0.01, +0.00] | +0.04 [+0.01, +0.07] | -0.07 [-0.10, -0.03] | 0.317 | 2.34 | 93.4 | 9.2 | 2.3 |
| LSE over basins, weight = width (S3), kT = 3 REU, calibrated alone | 1874 | 1.47 [1.43, 1.52] | -0.02 [-0.04, +0.01] | +0.03 [-0.00, +0.05] | -0.08 [-0.11, -0.05] | 0.332 | 2.30 | 92.5 | 5.9 | 0.3 |
| reweighted + size + the four LSE estimators (kT = 3) | 1874 | 1.45 [1.40, 1.49] | -0.05 [-0.07, -0.02] | -0.00 [-0.01, +0.01] | -0.11 [-0.15, -0.07] | 0.425 | 2.13 | 95.1 | 13.7 | 2.6 |
| ORACLE: native-basin statistics alone | 1874 | 1.51 [1.47, 1.56] | +0.02 [-0.01, +0.06] | +0.07 [+0.03, +0.10] | -0.04 [-0.07, -0.01] | 0.221 | 2.44 | 92.7 | 6.2 | 0.1 |
| ORACLE: reweighted + size + native-basin statistics | 1874 | 1.45 [1.40, 1.50] | -0.04 [-0.06, -0.01] | +0.00 [+0.00, +0.01] | -0.10 [-0.15, -0.06] | 0.426 | 2.05 | 95.0 | 14.4 | 2.8 |
| ORACLE: reweighted + size + basin + native-basin statistics | 1874 | 1.43 [1.38, 1.48] | -0.06 [-0.09, -0.04] | -0.02 [-0.03, -0.01] | -0.13 [-0.17, -0.09] | 0.443 | 2.12 | 95.0 | 14.0 | 2.9 |

The same cell at 1 Å:

| predictor | n | MAE [95 % CI] | ΔMAE vs unmodified | ΔMAE vs reweighted + size | ΔMAE vs constant | r | conformal LB: slack | coverage % | ≥ pK 5 % | ≥ pK 6 % |
|---|---|---|---|---|---|---|---|---|---|---|
| constant (training median / mean) | 1874 | 1.56 [1.51, 1.61] | +0.06 [+0.03, +0.10] | +0.11 [+0.06, +0.15] | — | nan | 2.40 | 91.5 | 0.0 | 0.0 |
| unmodified (interface delta, calibrated) | 1874 | 1.49 [1.44, 1.54] | — | +0.04 [+0.02, +0.07] | -0.06 [-0.10, -0.03] | 0.308 | 2.38 | 93.7 | 9.3 | 2.2 |
| ligand size (heavy atoms) | 1874 | 1.46 [1.41, 1.51] | -0.03 [-0.07, +0.00] | +0.01 [-0.01, +0.03] | -0.10 [-0.13, -0.06] | 0.418 | 2.00 | 93.8 | 8.3 | 1.5 |
| reweighted + size (reference of the gain) | 1874 | 1.45 [1.40, 1.50] | -0.04 [-0.07, -0.02] | — | -0.11 [-0.15, -0.06] | 0.429 | 2.07 | 95.0 | 13.6 | 2.7 |
| basin statistics alone | 1874 | 1.52 [1.47, 1.57] | +0.02 [-0.00, +0.05] | +0.07 [+0.04, +0.09] | -0.04 [-0.08, -0.00] | 0.335 | 2.39 | 95.5 | 9.3 | 2.1 |
| interface delta + basin statistics | 1874 | 1.50 [1.45, 1.56] | +0.01 [-0.01, +0.03] | +0.05 [+0.03, +0.07] | -0.05 [-0.10, -0.01] | 0.363 | 2.32 | 95.6 | 10.8 | 3.7 |
| size + basin statistics | 1874 | 1.45 [1.40, 1.50] | -0.04 [-0.07, -0.02] | +0.00 [-0.01, +0.02] | -0.11 [-0.15, -0.06] | 0.410 | 2.14 | 94.6 | 13.0 | 2.2 |
| reweighted + size + basin statistics | 1874 | 1.46 [1.41, 1.51] | -0.03 [-0.06, -0.00] | +0.01 [+0.00, +0.02] | -0.10 [-0.14, -0.05] | 0.419 | 2.13 | 95.0 | 13.9 | 2.6 |
| size + number of basins | 1874 | 1.46 [1.41, 1.51] | -0.03 [-0.07, +0.00] | +0.01 [-0.01, +0.03] | -0.10 [-0.13, -0.06] | 0.403 | 1.93 | 92.7 | 11.2 | 2.1 |
| reweighted + size + number of basins | 1874 | 1.45 [1.40, 1.50] | -0.04 [-0.07, -0.02] | +0.00 [+0.00, +0.00] | -0.11 [-0.15, -0.06] | 0.429 | 2.07 | 95.0 | 13.6 | 2.7 |
| LSE over basins, unweighted, kT = 1 REU, calibrated alone | 1874 | 1.49 [1.44, 1.54] | -0.00 [-0.01, +0.00] | +0.04 [+0.02, +0.07] | -0.06 [-0.10, -0.03] | 0.311 | 2.32 | 93.0 | 9.3 | 2.5 |
| LSE over basins, unweighted, kT = 3 REU, calibrated alone | 1874 | 1.48 [1.44, 1.53] | -0.01 [-0.03, +0.01] | +0.04 [+0.00, +0.07] | -0.07 [-0.10, -0.05] | 0.298 | 2.34 | 91.7 | 4.4 | 0.2 |
| LSE over basins, weight = population (S2), kT = 1 REU, calibrated alone | 1874 | 1.51 [1.46, 1.56] | +0.02 [+0.01, +0.02] | +0.06 [+0.03, +0.09] | -0.05 [-0.08, -0.01] | 0.273 | 2.46 | 93.4 | 7.7 | 1.7 |
| LSE over basins, weight = population (S2), kT = 3 REU, calibrated alone | 1874 | 1.52 [1.47, 1.57] | +0.03 [+0.00, +0.04] | +0.07 [+0.03, +0.10] | -0.04 [-0.07, -0.01] | 0.220 | 2.35 | 90.8 | 5.1 | 0.6 |
| LSE over basins, weight = ln(1 + population), kT = 3 REU, calibrated alone | 1874 | 1.49 [1.45, 1.54] | +0.00 [-0.02, +0.02] | +0.05 [+0.01, +0.08] | -0.06 [-0.09, -0.03] | 0.266 | 2.39 | 91.6 | 5.3 | 0.5 |
| LSE over basins, weight = width (S3), kT = 1 REU, calibrated alone | 1874 | 1.50 [1.45, 1.55] | +0.01 [-0.00, +0.01] | +0.05 [+0.02, +0.07] | -0.06 [-0.09, -0.02] | 0.302 | 2.32 | 93.0 | 8.8 | 2.4 |
| LSE over basins, weight = width (S3), kT = 3 REU, calibrated alone | 1874 | 1.50 [1.45, 1.54] | +0.00 [-0.02, +0.03] | +0.05 [+0.01, +0.08] | -0.06 [-0.09, -0.03] | 0.273 | 2.35 | 91.6 | 3.8 | 0.2 |
| reweighted + size + the four LSE estimators (kT = 3) | 1874 | 1.46 [1.42, 1.51] | -0.03 [-0.05, -0.00] | +0.01 [+0.01, +0.02] | -0.09 [-0.14, -0.05] | 0.412 | 2.09 | 94.8 | 15.0 | 3.0 |
| ORACLE: native-basin statistics alone | 1874 | 1.47 [1.42, 1.52] | -0.02 [-0.06, +0.02] | +0.02 [-0.02, +0.06] | -0.09 [-0.11, -0.06] | 0.276 | 2.49 | 92.8 | 0.1 | 0.0 |
| ORACLE: reweighted + size + native-basin statistics | 1874 | 1.45 [1.40, 1.50] | -0.04 [-0.07, -0.02] | -0.00 [-0.00, +0.00] | -0.11 [-0.15, -0.07] | 0.430 | 2.07 | 95.0 | 13.6 | 2.7 |
| ORACLE: reweighted + size + basin + native-basin statistics | 1874 | 1.46 [1.41, 1.51] | -0.04 [-0.06, -0.01] | +0.01 [-0.00, +0.02] | -0.10 [-0.14, -0.06] | 0.419 | 2.14 | 95.1 | 13.4 | 2.5 |

### 9.4 The gain beyond the reweighting + size across splits, pools and cutoffs (l1, test complexes)

ΔMAE in pK, paired on the same bootstrap resamples, negative = better than the reweighting + size;
the last two columns are the LSE estimators calibrated alone against the calibrated minimum:

| split | pool | cutoff (Å) | n | reweighted + size (MAE) | + basin statistics | + number of basins | ORACLE + native-basin statistics | LSE over basins alone vs unmodified | S2 (population) alone vs unmodified |
|---|---|---|---|---|---|---|---|---|---|
| lppdbbind | `apo_relax_docking_perturb` | 1 | 1874 | 1.448 | +0.012 [+0.002, +0.021] | +0.000 [+0.000, +0.000] | -0.001 [-0.004, +0.002] | -0.008 [-0.030, +0.013] | +0.025 [+0.005, +0.045] |
| lppdbbind | `crystal_docking_perturb` | 1 | 1874 | 1.457 | -0.008 [-0.018, +0.001] | -0.002 [-0.003, -0.001] | +0.003 [-0.004, +0.009] | -0.014 [-0.035, +0.006] | +0.024 [+0.006, +0.042] |
| lppdbbind | `relax_docking_perturb` | 1 | 1874 | 1.448 | -0.004 [-0.012, +0.004] | -0.000 [-0.001, +0.001] | +0.004 [-0.001, +0.008] | -0.011 [-0.032, +0.008] | +0.023 [+0.005, +0.042] |
| hac | `apo_relax_docking_perturb` | 1 | 271 | 1.370 | +0.011 [-0.010, +0.032] | -0.002 [-0.008, +0.003] | +0.001 [-0.011, +0.012] | +0.110 [+0.053, +0.166] | +0.144 [+0.095, +0.191] |
| hac | `crystal_docking_perturb` | 1 | 271 | 1.385 | +0.005 [-0.021, +0.033] | +0.000 [-0.003, +0.003] | -0.001 [-0.017, +0.015] | +0.079 [+0.023, +0.136] | +0.097 [+0.054, +0.145] |
| hac | `relax_docking_perturb` | 1 | 271 | 1.368 | +0.001 [-0.024, +0.025] | +0.000 [-0.007, +0.008] | -0.001 [-0.011, +0.009] | +0.091 [+0.035, +0.145] | +0.105 [+0.059, +0.147] |
| cleansplit | `apo_relax_docking_perturb` | 1 | 151 | 1.454 | +0.019 [-0.021, +0.058] | -0.003 [-0.024, +0.020] | +0.012 [-0.007, +0.031] | +0.035 [-0.036, +0.105] | +0.102 [+0.045, +0.164] |
| cleansplit | `crystal_docking_perturb` | 1 | 151 | 1.447 | +0.019 [-0.021, +0.061] | +0.000 [-0.015, +0.018] | +0.008 [-0.009, +0.026] | +0.013 [-0.054, +0.080] | +0.067 [+0.011, +0.124] |
| cleansplit | `relax_docking_perturb` | 1 | 151 | 1.431 | +0.023 [-0.016, +0.062] | +0.004 [-0.015, +0.026] | +0.012 [-0.001, +0.025] | +0.043 [-0.027, +0.109] | +0.078 [+0.020, +0.134] |
| lppdbbind | `apo_relax_docking_perturb` | 2 | 1874 | 1.448 | -0.016 [-0.026, -0.006] | -0.010 [-0.016, -0.004] | +0.004 [+0.002, +0.006] | -0.023 [-0.045, -0.002] | +0.028 [+0.007, +0.048] |
| lppdbbind | `crystal_docking_perturb` | 2 | 1874 | 1.457 | -0.025 [-0.036, -0.014] | -0.013 [-0.021, -0.006] | +0.008 [+0.001, +0.017] | -0.029 [-0.049, -0.009] | +0.027 [+0.008, +0.046] |
| lppdbbind | `relax_docking_perturb` | 2 | 1874 | 1.448 | -0.031 [-0.041, -0.020] | -0.010 [-0.016, -0.004] | +0.006 [+0.001, +0.012] | -0.025 [-0.045, -0.006] | +0.024 [+0.005, +0.043] |
| hac | `apo_relax_docking_perturb` | 2 | 271 | 1.370 | -0.032 [-0.058, -0.006] | -0.022 [-0.040, -0.004] | -0.006 [-0.014, +0.002] | +0.076 [+0.018, +0.131] | +0.141 [+0.094, +0.187] |
| hac | `crystal_docking_perturb` | 2 | 271 | 1.385 | -0.025 [-0.054, +0.005] | -0.018 [-0.036, +0.001] | -0.002 [-0.009, +0.006] | +0.049 [-0.006, +0.104] | +0.090 [+0.046, +0.135] |
| hac | `relax_docking_perturb` | 2 | 271 | 1.368 | -0.030 [-0.061, +0.003] | -0.017 [-0.036, +0.003] | +0.000 [-0.012, +0.013] | +0.061 [+0.006, +0.115] | +0.095 [+0.051, +0.137] |
| cleansplit | `apo_relax_docking_perturb` | 2 | 151 | 1.454 | -0.039 [-0.075, -0.001] | -0.024 [-0.052, +0.005] | +0.009 [-0.009, +0.029] | -0.020 [-0.093, +0.048] | +0.118 [+0.055, +0.184] |
| cleansplit | `crystal_docking_perturb` | 2 | 151 | 1.447 | +0.005 [-0.033, +0.047] | -0.015 [-0.040, +0.016] | +0.004 [-0.011, +0.021] | -0.021 [-0.084, +0.045] | +0.084 [+0.023, +0.142] |
| cleansplit | `relax_docking_perturb` | 2 | 151 | 1.431 | -0.013 [-0.051, +0.027] | -0.009 [-0.036, +0.022] | +0.008 [-0.013, +0.029] | +0.002 [-0.065, +0.065] | +0.088 [+0.027, +0.149] |

Pearson r of the l2 fits (the CASF-comparable number), `apo_relax` · `perturb`, 2 Å:

| split | n | unmodified (interface delta, calibrated) | ligand size (heavy atoms) | reweighted + size (reference of the gain) | reweighted + size + number of basins | reweighted + size + basin statistics |
|---|---|---|---|---|---|---|
| lppdbbind | 1874 | 0.308 | 0.418 | 0.426 | 0.428 | 0.431 |
| hac | 271 | 0.520 | 0.535 | 0.629 | 0.643 | 0.655 |
| cleansplit | 151 | 0.493 | 0.639 | 0.652 | 0.661 | 0.675 |

### 9.5 Reading

**A weak positive at 2 Å, carried by the number of basins; nothing at 1 Å; nothing from the
population or width of any basin, from the native basin, or from the basin-weighted free
energies.**

- **Number of basins.** At 2 Å the count of distinct minima has a partial ρ with pK of −0.12 to
  −0.15 given size and minimum (−0.13 to −0.18 given also the hit count, −0.11 to −0.13 given the
  seven terms and the size) on all three pools: at matched size, minimum and terms, runs that
  collapse into *fewer* 2 Å basins belong to stronger binders. Its raw ρ with pK is +0.22 only
  because it rises with the ligand size (ρ 0.79 with the heavy-atom count), and the matched
  table shows the same: within quintiles of `e_min` the strong binders, being larger, have more
  basins, not fewer. Added to the reweighting + size it lowers the MAE by 0.010 [0.004, 0.016]
  pK on LP-PDBBind, 0.022 [0.004, 0.040] on the CASF core and 0.024 [−0.005, 0.052] on
  CleanSplit; the whole basin group by 0.016 / 0.032 / 0.039 (all three CIs exclude zero on
  LP-PDBBind, two of three on the other splits), with the gain on the `relax` and `crystal`
  pools of the same size. Pearson r rises by 0.005 (LP-PDBBind) to 0.026 (CASF core). At 1 Å
  the group adds nothing or hurts (+0.012 [+0.002, +0.021]) and the coefficient of the number of
  basins is zero: when every pose is its own basin the count carries no information.
- **Population and width.** `best_population`, `best_width_*`, `largest_population` and the
  population entropy have partial ρ within ±0.08 at both cutoffs; the hit-count control changes
  nothing. The population hypothesis of affinity.md §8 is null in geometric form too.
- **The native basin (oracle).** Adding the native basin's population, width, gap and index to
  the reweighting + size changes the MAE by +0.004 [+0.002, +0.006] (LP-PDBBind), −0.006
  (CASF core), +0.009 (CleanSplit): knowing which basin is native and how it is populated adds
  nothing. Whether strong binders fill their native basin more densely is answered on these
  samples: they do not (partial ρ of `native_population` 0.01–0.03).
- **Log-sum-exp over basins.** Every estimator tracks `e_min` (ρ 0.80–0.99) and has partial ρ
  within ±0.08. Calibrated alone, the population-weighted S2 is *worse* than the minimum
  (+0.028 [+0.007, +0.048] pK on LP-PDBBind, +0.11 to +0.28 on the small splits), the unweighted
  and the width-weighted versions marginally better than the minimum on LP-PDBBind (−0.023
  [−0.045, −0.002], −0.017 [−0.039, +0.005]) and worse elsewhere; added to the reweighting + size
  the four estimators give −0.003 [−0.012, +0.007]. Population weighting penalises the deep
  minima of large ligands, which are the strong binders — the catchment bias predicted in
  affinity.md §8.3.
- **Lower bounds.** The conformal slack of the reweighting + size moves from 2.07 to 2.09 pK
  with the basin group and the share certified above pK 5 from 13.6 to 14.6 %: no practical
  change.

**What the signal is.** The count of 2 Å basins is the only statistic that survives the
conditioning, and its sign is the opposite of a population argument: not a well-populated
native basin but a *less fragmented run* at matched size and energy. The plausible reading is
geometric — an enclosed, well-defined pocket leaves 300 perturbed starts fewer distinct 2 Å
placements than an open or shallow one, and enclosure goes with affinity — but the data here
cannot separate that from other causes, and the effect is 0.01–0.04 pK, 1–3 % of the MAE.

**Consequences.** (i) Step 2b's premise on the existing samples is not supported: a fitted
density over the same poses would have to recover an effect that the discrete statistics put at
≤ 0.04 pK, and the population-type weights that a density would produce make the estimate worse,
not better. (ii) The cutoff trend (nothing at 1 Å, a small effect at 2 Å, where the basins first
have populations) is the argument for the planned extension to 3–4 Å: the stored matrices make
it a re-clustering plus this test (about 40 minutes). (iii) The number of basins at 2 Å is a
cheap descriptor that could join the terms in S7's reweighting; its value is small.

### 9.6 Cutoffs 3 and 4 Å (2026-10-23)

The runs were re-clustered at 3 and 4 Å from the stored matrices (`uv run python -m
affinity.basins --from-matrices --cutoffs 3 4` → `data/affinity/basins_c3_4/`, 1.1 min for the
35,748 runs; the re-clustering reproduces the stored 1 and 2 Å tables up to a float16 boundary
effect, §8) and the test was run on them (`--basins-dir data/affinity/basins_c3_4 --cutoffs 3 4`
→ `data/affinity/basin_test_c3_4/`, `data/figures/affinity/basin_test_c3_4.md`). The native
flag keeps its definition (founder within 2 Å of the crystal ligand), so at 3–4 Å a hit can join a
basin whose founder is not a hit and fewer runs have a native basin.

Descriptive statistics per run, PDBbind `apo_relax` · `perturb`, all four cutoffs:

| cutoff (Å) | basins per run | singletons per run | % runs with a singleton best basin | best basin population | best basin width (Å) | largest basin population | % largest = best | % largest native | % runs with a native basin | % native basin not the best (of those) | basins within 5 REU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 272 [249, 286] | 251 [217, 275] | 41 | 2 [1, 5] | 0.54 | 4 [3, 7] | 29.4 | 41.9 | 88.4 | 40.0 | 25 [7, 60] |
| 2 | 193 [150, 233] | 141 [96, 192] | 17 | 6 [2, 16] | 1.35 | 12 [7, 21] | 37.2 | 42.4 | 86.3 | 38.5 | 16 [4, 39] |
| 3 | 105 [73, 139] | 54 [32, 84] | 5 | 20 [8, 41] | 2.17 | 28 [17, 47] | 50.2 | 45.9 | 73.9 | 28.1 | 10 [3, 23] |
| 4 | 54 [36, 75] | 21 [12, 33] | 1 | 45 [21, 78] | 2.93 | 54 [34, 84] | 63.5 | 49.9 | 64.7 | 18.0 | 7 [2, 14] |

Partial ρ with pK given heavy atoms and `e_min`, `apo_relax` · `perturb`, per cutoff:

| statistic | 1 Å | 2 Å | 3 Å | 4 Å |
|---|---|---|---|---|
| n_basins | -0.055 | -0.119 | -0.178 | -0.172 |
| n_singletons | -0.063 | -0.134 | -0.171 | -0.135 |
| n_eff | -0.055 | -0.132 | -0.188 | -0.179 |
| n_basins_within5 | -0.073 | -0.096 | -0.111 | -0.104 |
| best_population | 0.008 | 0.059 | 0.090 | 0.089 |
| best_width_mean | -0.006 | 0.057 | -0.000 | -0.042 |
| largest_population | 0.041 | 0.075 | 0.092 | 0.099 |
| S_basin_kT3 | 0.050 | 0.081 | 0.098 | 0.089 |
| S_pop_kT3 | 0.035 | -0.010 | -0.061 | -0.080 |
| S_width_kT3 | 0.044 | 0.060 | 0.088 | 0.089 |
| native_population | 0.009 | 0.026 | 0.038 | 0.049 |
| native_gap | -0.056 | -0.052 | -0.013 | 0.013 |
| native_basin | -0.079 | -0.078 | -0.074 | -0.069 |

The number of basins on the three pools, partial ρ given heavy atoms, `e_min` and `n_hits`:

| pool (n_basins, partial ρ given heavy, e_min, n_hits) | 1 Å | 2 Å | 3 Å | 4 Å |
|---|---|---|---|---|
| apo_relax_docking_perturb | -0.024 | -0.129 | -0.172 | -0.161 |
| crystal_docking_perturb | -0.040 | -0.149 | -0.188 | -0.170 |
| relax_docking_perturb | -0.051 | -0.157 | -0.184 | -0.170 |

ΔMAE beyond the reweighting + size (l1, test complexes, paired bootstrap), and the LSE estimators
calibrated alone against the calibrated minimum:

| split | pool | cutoff (Å) | n | reweighted + size (MAE) | + number of basins | + basin group | ORACLE + native-basin statistics | LSE over basins alone vs unmodified | S3 (width) alone vs unmodified | S2 (population) alone vs unmodified |
|---|---|---|---|---|---|---|---|---|---|---|
| lppdbbind | `apo_relax_docking_perturb` | 1 | 1874 | 1.448 | +0.000 [+0.000, +0.000] | +0.012 [+0.002, +0.021] | -0.001 [-0.004, +0.002] | -0.008 [-0.030, +0.013] | +0.004 [-0.019, +0.026] | +0.025 [+0.005, +0.045] |
| lppdbbind | `apo_relax_docking_perturb` | 2 | 1874 | 1.448 | -0.010 [-0.016, -0.004] | -0.016 [-0.026, -0.006] | +0.004 [+0.002, +0.006] | -0.023 [-0.045, -0.002] | -0.017 [-0.039, +0.005] | +0.028 [+0.007, +0.048] |
| lppdbbind | `apo_relax_docking_perturb` | 3 | 1874 | 1.448 | -0.026 [-0.035, -0.017] | -0.015 [-0.027, -0.003] | +0.005 [-0.001, +0.011] | -0.029 [-0.051, -0.007] | -0.029 [-0.052, -0.007] | +0.029 [+0.010, +0.048] |
| lppdbbind | `apo_relax_docking_perturb` | 4 | 1874 | 1.448 | -0.024 [-0.033, -0.016] | -0.010 [-0.021, +0.002] | +0.006 [-0.002, +0.014] | -0.037 [-0.057, -0.017] | -0.037 [-0.057, -0.016] | +0.027 [+0.011, +0.043] |
| lppdbbind | `crystal_docking_perturb` | 1 | 1874 | 1.457 | -0.002 [-0.003, -0.001] | -0.008 [-0.018, +0.001] | +0.003 [-0.004, +0.009] | -0.014 [-0.035, +0.006] | -0.008 [-0.031, +0.014] | +0.024 [+0.006, +0.042] |
| lppdbbind | `crystal_docking_perturb` | 2 | 1874 | 1.457 | -0.013 [-0.021, -0.006] | -0.025 [-0.036, -0.014] | +0.008 [+0.001, +0.017] | -0.029 [-0.049, -0.009] | -0.024 [-0.045, -0.003] | +0.027 [+0.008, +0.046] |
| lppdbbind | `crystal_docking_perturb` | 3 | 1874 | 1.457 | -0.023 [-0.034, -0.013] | -0.002 [-0.015, +0.011] | +0.008 [+0.001, +0.015] | -0.029 [-0.049, -0.010] | -0.028 [-0.048, -0.007] | +0.030 [+0.013, +0.048] |
| lppdbbind | `crystal_docking_perturb` | 4 | 1874 | 1.457 | -0.015 [-0.025, -0.006] | +0.011 [-0.003, +0.023] | +0.008 [-0.001, +0.016] | -0.037 [-0.054, -0.020] | -0.038 [-0.056, -0.019] | +0.025 [+0.009, +0.040] |
| lppdbbind | `relax_docking_perturb` | 1 | 1874 | 1.448 | -0.000 [-0.001, +0.001] | -0.004 [-0.012, +0.004] | +0.004 [-0.001, +0.008] | -0.011 [-0.032, +0.008] | -0.000 [-0.023, +0.022] | +0.023 [+0.005, +0.042] |
| lppdbbind | `relax_docking_perturb` | 2 | 1874 | 1.448 | -0.010 [-0.016, -0.004] | -0.031 [-0.041, -0.020] | +0.006 [+0.001, +0.012] | -0.025 [-0.045, -0.006] | -0.020 [-0.041, +0.000] | +0.024 [+0.005, +0.043] |
| lppdbbind | `relax_docking_perturb` | 3 | 1874 | 1.448 | -0.022 [-0.030, -0.013] | -0.014 [-0.025, -0.002] | +0.009 [+0.003, +0.015] | -0.030 [-0.047, -0.012] | -0.026 [-0.045, -0.007] | +0.029 [+0.012, +0.046] |
| lppdbbind | `relax_docking_perturb` | 4 | 1874 | 1.448 | -0.022 [-0.030, -0.014] | -0.001 [-0.012, +0.010] | +0.006 [-0.000, +0.012] | -0.034 [-0.049, -0.019] | -0.031 [-0.047, -0.014] | +0.029 [+0.015, +0.043] |
| hac | `apo_relax_docking_perturb` | 1 | 271 | 1.370 | -0.002 [-0.008, +0.003] | +0.011 [-0.010, +0.032] | +0.001 [-0.011, +0.012] | +0.110 [+0.053, +0.166] | +0.122 [+0.063, +0.180] | +0.144 [+0.095, +0.191] |
| hac | `apo_relax_docking_perturb` | 2 | 271 | 1.370 | -0.022 [-0.040, -0.004] | -0.032 [-0.058, -0.006] | -0.006 [-0.014, +0.002] | +0.076 [+0.018, +0.131] | +0.085 [+0.027, +0.142] | +0.141 [+0.094, +0.187] |
| hac | `apo_relax_docking_perturb` | 3 | 271 | 1.370 | -0.044 [-0.066, -0.024] | -0.034 [-0.061, -0.007] | -0.006 [-0.019, +0.007] | +0.051 [-0.004, +0.104] | +0.049 [-0.005, +0.104] | +0.122 [+0.078, +0.167] |
| hac | `apo_relax_docking_perturb` | 4 | 271 | 1.370 | -0.036 [-0.058, -0.014] | -0.025 [-0.051, +0.000] | -0.011 [-0.027, +0.005] | +0.025 [-0.023, +0.072] | +0.024 [-0.026, +0.074] | +0.101 [+0.063, +0.142] |
| hac | `crystal_docking_perturb` | 1 | 271 | 1.385 | +0.000 [-0.003, +0.003] | +0.005 [-0.021, +0.033] | -0.001 [-0.017, +0.015] | +0.079 [+0.023, +0.136] | +0.100 [+0.041, +0.161] | +0.097 [+0.054, +0.145] |
| hac | `crystal_docking_perturb` | 2 | 271 | 1.385 | -0.018 [-0.036, +0.001] | -0.025 [-0.054, +0.005] | -0.002 [-0.009, +0.006] | +0.049 [-0.006, +0.104] | +0.068 [+0.010, +0.124] | +0.090 [+0.046, +0.135] |
| hac | `crystal_docking_perturb` | 3 | 271 | 1.385 | -0.040 [-0.065, -0.015] | -0.027 [-0.056, -0.000] | -0.007 [-0.022, +0.009] | +0.031 [-0.020, +0.081] | +0.040 [-0.013, +0.092] | +0.077 [+0.038, +0.118] |
| hac | `crystal_docking_perturb` | 4 | 271 | 1.385 | -0.026 [-0.050, -0.002] | -0.021 [-0.050, +0.006] | -0.014 [-0.029, +0.002] | +0.021 [-0.022, +0.063] | +0.027 [-0.018, +0.073] | +0.061 [+0.027, +0.097] |
| hac | `relax_docking_perturb` | 1 | 271 | 1.368 | +0.000 [-0.007, +0.008] | +0.001 [-0.024, +0.025] | -0.001 [-0.011, +0.009] | +0.091 [+0.035, +0.145] | +0.115 [+0.053, +0.176] | +0.105 [+0.059, +0.147] |
| hac | `relax_docking_perturb` | 2 | 271 | 1.368 | -0.017 [-0.036, +0.003] | -0.030 [-0.061, +0.003] | +0.000 [-0.012, +0.013] | +0.061 [+0.006, +0.115] | +0.073 [+0.014, +0.130] | +0.095 [+0.051, +0.137] |
| hac | `relax_docking_perturb` | 3 | 271 | 1.368 | -0.044 [-0.066, -0.021] | -0.038 [-0.067, -0.009] | -0.004 [-0.016, +0.009] | +0.039 [-0.009, +0.087] | +0.043 [-0.007, +0.094] | +0.078 [+0.039, +0.119] |
| hac | `relax_docking_perturb` | 4 | 271 | 1.368 | -0.026 [-0.047, -0.004] | -0.026 [-0.053, +0.002] | -0.010 [-0.023, +0.004] | +0.017 [-0.023, +0.057] | +0.023 [-0.020, +0.067] | +0.062 [+0.027, +0.100] |
| cleansplit | `apo_relax_docking_perturb` | 1 | 151 | 1.454 | -0.003 [-0.024, +0.020] | +0.019 [-0.021, +0.058] | +0.012 [-0.007, +0.031] | +0.035 [-0.036, +0.105] | +0.043 [-0.032, +0.116] | +0.102 [+0.045, +0.164] |
| cleansplit | `apo_relax_docking_perturb` | 2 | 151 | 1.454 | -0.024 [-0.052, +0.005] | -0.039 [-0.075, -0.001] | +0.009 [-0.009, +0.029] | -0.020 [-0.093, +0.048] | -0.008 [-0.084, +0.066] | +0.118 [+0.055, +0.184] |
| cleansplit | `apo_relax_docking_perturb` | 3 | 151 | 1.456 | -0.053 [-0.084, -0.023] | -0.054 [-0.094, -0.011] | +0.005 [-0.016, +0.027] | -0.031 [-0.099, +0.036] | -0.038 [-0.109, +0.031] | +0.105 [+0.045, +0.167] |
| cleansplit | `apo_relax_docking_perturb` | 4 | 151 | 1.456 | -0.049 [-0.087, -0.011] | -0.047 [-0.086, -0.008] | -0.011 [-0.036, +0.014] | -0.036 [-0.097, +0.024] | -0.045 [-0.108, +0.018] | +0.090 [+0.040, +0.144] |
| cleansplit | `crystal_docking_perturb` | 1 | 151 | 1.447 | +0.000 [-0.015, +0.018] | +0.019 [-0.021, +0.061] | +0.008 [-0.009, +0.026] | +0.013 [-0.054, +0.080] | +0.028 [-0.046, +0.102] | +0.067 [+0.011, +0.124] |
| cleansplit | `crystal_docking_perturb` | 2 | 151 | 1.447 | -0.015 [-0.040, +0.016] | +0.005 [-0.033, +0.047] | +0.004 [-0.011, +0.021] | -0.021 [-0.084, +0.045] | +0.003 [-0.065, +0.071] | +0.084 [+0.023, +0.142] |
| cleansplit | `crystal_docking_perturb` | 3 | 151 | 1.449 | -0.036 [-0.068, -0.004] | -0.022 [-0.058, +0.015] | +0.003 [-0.018, +0.025] | -0.025 [-0.087, +0.037] | -0.018 [-0.084, +0.046] | +0.078 [+0.026, +0.134] |
| cleansplit | `crystal_docking_perturb` | 4 | 151 | 1.449 | -0.038 [-0.073, -0.003] | -0.021 [-0.059, +0.018] | -0.008 [-0.032, +0.016] | -0.014 [-0.070, +0.042] | -0.012 [-0.070, +0.047] | +0.064 [+0.017, +0.116] |
| cleansplit | `relax_docking_perturb` | 1 | 151 | 1.431 | +0.004 [-0.015, +0.026] | +0.023 [-0.016, +0.062] | +0.012 [-0.001, +0.025] | +0.043 [-0.027, +0.109] | +0.061 [-0.014, +0.134] | +0.078 [+0.020, +0.134] |
| cleansplit | `relax_docking_perturb` | 2 | 151 | 1.431 | -0.009 [-0.036, +0.022] | -0.013 [-0.051, +0.027] | +0.008 [-0.013, +0.029] | +0.002 [-0.065, +0.065] | +0.017 [-0.056, +0.086] | +0.088 [+0.027, +0.149] |
| cleansplit | `relax_docking_perturb` | 3 | 151 | 1.431 | -0.037 [-0.065, -0.007] | -0.026 [-0.059, +0.010] | -0.005 [-0.023, +0.014] | -0.005 [-0.063, +0.051] | -0.001 [-0.062, +0.059] | +0.080 [+0.024, +0.139] |
| cleansplit | `relax_docking_perturb` | 4 | 151 | 1.431 | -0.037 [-0.067, -0.006] | -0.023 [-0.056, +0.011] | -0.012 [-0.033, +0.011] | -0.014 [-0.064, +0.036] | -0.010 [-0.062, +0.042] | +0.060 [+0.011, +0.115] |

Pearson r of the l2 fits and the conformal certified share, `apo_relax` · `perturb`:

| split | cutoff (Å) | reweighted + size | + number of basins | + basin group | certified ≥ pK 5 (conformal, l2): reweighted + size / + number of basins |
|---|---|---|---|---|---|
| lppdbbind | 1 | 0.426 | 0.426 | 0.410 | 14.2 / 14.2 % |
| lppdbbind | 2 | 0.426 | 0.428 | 0.431 | 14.2 / 13.7 % |
| lppdbbind | 3 | 0.426 | 0.441 | 0.431 | 14.2 / 14.0 % |
| lppdbbind | 4 | 0.426 | 0.441 | 0.427 | 14.2 / 14.7 % |
| hac | 1 | 0.629 | 0.627 | 0.629 | 5.9 / 4.8 % |
| hac | 2 | 0.629 | 0.643 | 0.655 | 5.9 / 5.2 % |
| hac | 3 | 0.629 | 0.661 | 0.659 | 5.9 / 6.3 % |
| hac | 4 | 0.629 | 0.656 | 0.654 | 5.9 / 7.4 % |
| cleansplit | 1 | 0.652 | 0.649 | 0.646 | 7.9 / 6.6 % |
| cleansplit | 2 | 0.652 | 0.661 | 0.675 | 7.9 / 6.6 % |
| cleansplit | 3 | 0.651 | 0.677 | 0.674 | 7.3 / 10.6 % |
| cleansplit | 4 | 0.651 | 0.675 | 0.673 | 7.3 / 9.9 % |

**Reading.** The number of basins is the signal at every cutoff where basins exist, and it is
strongest at 3 Å: partial ρ −0.17 to −0.19 given size, minimum and hit count on all three pools
(2 Å: −0.13 to −0.16; 4 Å: −0.16 to −0.17; 1 Å: ≤ 0.05), and added to the reweighting + size it
lowers the MAE by 0.026 [0.017, 0.035] pK on LP-PDBBind, 0.044 [0.024, 0.066] on the CASF core
and 0.053 [0.023, 0.084] on CleanSplit (4 Å: 0.024 / 0.036 / 0.049; 2 Å: 0.010 / 0.022 /
0.024), with Pearson r up by 0.015 (LP-PDBBind) to 0.032 (CASF core). The full basin group adds
less than the count alone at 3–4 Å (−0.015 / −0.034 / −0.054 at 3 Å): the other statistics are
noise that the l1 fit has to average out. The unweighted log-sum-exp over the distinct minima
calibrated alone improves on the calibrated minimum on LP-PDBBind by 0.029 (3 Å) and 0.037
(4 Å) [−0.057, −0.017] — a soft count of the low-lying minima — but is worse than the minimum on
the CASF core and null on CleanSplit; the width-weighted S3 behaves the same; the
population-weighted S2 is worse than the minimum at every cutoff on every split (+0.03 to
+0.14). The oracle native-basin statistics are null at every cutoff (−0.014 to +0.012), the
best basin's population and width stay within ±0.09 of partial ρ, and the conformal certified
share does not improve (12–14 % against 14 % for the reweighting + size on LP-PDBBind). So the
cutoff extension sharpens the one finding without changing its nature: a less fragmented run at
matched size, minimum and terms belongs to a stronger binder, worth 2–4 % of the MAE at 3 Å,
and nothing in the population, width or native-basin picture carries affinity information.
