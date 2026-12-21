# Track 3 — score vs. affinity: the interface delta and its reweighting against pK (`affinity/`)

> Methods-level documentation of the `affinity` package: the question, the fixed setup, the
> approaches, the evaluation and the results. Source files:
> [`affinity/data.py`](../affinity/data.py), [`affinity/models.py`](../affinity/models.py),
> [`affinity/evaluate.py`](../affinity/evaluate.py), [`affinity/train.py`](../affinity/train.py),
> [`affinity/report.py`](../affinity/report.py),
> [`affinity/matched_pairs.py`](../affinity/matched_pairs.py). Paper context:
> [PAPER1_STORY_INVENTORY.md](PAPER1_STORY_INVENTORY.md), story S7 and Appendix A.3 (step 1).
> Written 2026-10-21, when the legacy grid of the zip era was replaced (git history before that
> date); revised 2026-10-22 from correlation to absolute prediction (MAE against the constant
> predictor, 95 % lower bounds, median-regression fits, term ablation). Companion of
> [ranking.md](ranking.md) (S5) and [degeneracy.md](degeneracy.md) (S6).

## 0. Headline

**Binding affinity cannot be calculated from the Rosetta interface delta of a docked pose. On
the leakage-controlled LP-PDBBind split the calibrated interface delta of the best `apo_relax`
· `perturb` pose predicts pK with a mean absolute error of 1.49 [1.44, 1.54], the constant
predictor (the training median) with 1.56 [1.51, 1.61], and the ligand's heavy-atom count with
1.46.** A median-regression reweighting of the seven terms reaches 1.45–1.46 (ΔMAE −0.03 to
−0.04 to the calibrated score, −0.10 to the constant), the same as the size alone; adding the
terms to the size gains 0.01 pK. A 95 % lower bound per complex has to sit 2.4 pK below the
prediction (2.0 for the size), so a 10 µM binder (pK ≥ 5) can be certified for 9–14 % of the
test complexes and a 1 µM binder for 2–3 %; the constant predictor certifies pK ≥ 3.7 for every
complex and nothing above it. On the CASF-2016 core set (HAC test, n = 271) the numbers are
1.74 / 1.50 / 1.50 / 1.39 (constant / unmodified / size / reweighted): there the energy beats the
size, and the reweighting gains 0.11 pK. The pose is not the limit: the best *hit* (oracle)
predicts worse than the best-scoring pose (1.54 vs 1.49), the relaxed holo complex with the
default weights is worse than the constant (1.60), and the reweighting repairs both (1.47). The
term ablation costs nothing for `fa_pair` and at most 0.01 pK for the enthalpic set, but the
non-negative enthalpic fit degenerates to `fa_atr` alone — a contact count. The learned weights
are the same on every split: `fa_rep` and `fa_pair` off, `fa_sol` and `fa_elec` at a third to a
half of their default, the hydrogen-bond terms at a quarter (§6.8).
Two diagnostics (§8) explain the figures: the missed tails are the regression to the mean of a
weak predictor, and the distribution of the pose energies around the minimum carries no
affinity signal beyond the minimum and the ligand size.

**The size-matched pair test (§10) shows that the ligand-size baseline is not one approach among
several but the limit of what this benchmark can measure.** Asked which of two complexes binds
more tightly, the best model is right for 67.8 % of all LP-PDBBind test pairs and the heavy-atom
count alone for 67.7 % — the model *is* the shortcut. Restricted to pairs whose ligands have the
same number of heavy atoms, every approach falls to 52–53 % against a chance baseline of 50 %, on
pairs that differ by a factor of 170 in Kd. Over the labelled set, 97 % of the pairwise signal
rewards ligand size and under 3 % is neutral to it. On the CASF-2016 core — the one evaluation set
built to balance potency within a target — the same models reach 64–65 % at matched size. The
conclusion (§11) is that the dataset has to change before the method does.

![affinity headline figure](../data/figures/affinity/headline_scatter.png)

![affinity lower-bound figure](../data/figures/affinity/lower_bound.png)

`data/figures/affinity/headline_scatter.png` — predicted vs experimental pK on the headline cell
for the calibrated interface delta, the reweighted terms and the heavy-atom count;
`lower_bound.png` — the share of test complexes whose 95 % conformal lower bound lies above a
pK threshold, against the share whose experimental pK does; `pools.png` the MAE per pool ×
aggregation; `weights.png` the learned non-negative weights per split against the defaults.
Regenerate with `uv run python -m affinity.report`.

## 1. Question and setup

**Can the binding affinity be predicted from the Rosetta interface delta of a docked pose, and
how much does a linear reweighting of its interface terms add?** This is step 1 of Appendix A.3:
the single-pose baseline that step 2 (the sampled-density free energy, not implemented, open
Paper 1 / Paper 2 decision) would have to beat. The question is absolute prediction, not
ranking or enrichment (decided 2026-10-22): the headline metric is the **MAE in pK** against
the **constant predictor** (the null: the training median), every approach also gets a **95 %
lower bound per complex**, and the paired ΔMAE to the calibrated interface delta on the same
complexes says whether reweighting helps. Pearson r is kept as a secondary column because the
CASF scoring power is reported that way.

| Element | Decision (2026-10-21) |
|---|---|
| Labels | pK = −log10(value / M) of the **exact** (`=`) binding data of `INDEX_general_PL.2020R1.lst`; inequalities (`<`, `<=`, `>`, `~`) are dropped. **Headline `kdki`: Kd and Ki pooled** (6,708 of the 11,444 complete complexes; Kd 3,579, Ki 3,129); **IC50 separately** (4,579; trained and tested on IC50 complexes only, it is assay-dependent); the Kd and the Ki half of the headline test set are also reported |
| Features | the **seven raw interface-delta terms** of the aggregated pose (`raw_delta_{fa_atr, fa_rep, fa_sol, fa_elec, fa_pair, hbond_bb_sc, hbond_sc}`; `idelta_score` is their weighted sum with the default weights, verified to 1e-4 on the extraction), plus the ligand heavy-atom count `ligand_n_heavy` as the size reference |
| Pools | which poses of a complex are aggregated: **one docking run** (complex × protocol, 300 poses; headline `apo_relax` · `perturb` as in S5, `relax` · `perturb` as the realistic holo setting), the **perturb + std runs of one receptor state** (600 poses — the "with Standard poses" ablation), the **relaxed holo complex** the docking started from (`relax_ref`, the native pose after FastRelax) and the **crystal complex** as prepared (`crystal`, unrelaxed) |
| Aggregations | `best` — the pose with the lowest interface delta, the pose a user would take (**headline**); `mean10` — mean of the terms over the 10 lowest-interface-delta poses; `mean` — mean over the poses with a non-positive interface delta (the legacy grid's filtered mean; the plain mean over all 300 poses is dominated by clashing poses and correlates ≈ 0 with pK); `best_hit` — oracle, the lowest-interface-delta pose among the hits (`rmsd_to_crystal` ≤ 2 Å), i.e. the score when the pose is right |
| Splits | **the same three non-random PDBbind splits as S5** (`docking_analysis/splits.csv`): LP-PDBBind (headline; built for leakage-controlled affinity prediction, largest test set), HAC (test = the CASF-2016 core set, the standard scoring-power benchmark), CleanSplit. Point models are fitted on the **training** complexes, the conformal slack is calibrated on the **validation** complexes (the models have no hyper-parameters, so val is free for calibration), evaluation on the test complexes. The CASF-2016 core complexes outside a split's training and validation sets are its external test (for HAC that is its test set). The Astex overlap exclusion of S5 is irrelevant here (no external set is evaluated) |
| Predictors | `constant` (the null) · `unmodified` · `size` · `reweighted` (free sign) · `non-negative` · `reweighted + size`; the three reweightings are fitted once per **term set** (all seven terms / without `fa_pair` / enthalpic only, i.e. without `fa_pair` and `fa_sol`), always a full refit; every point predictor is fitted with both **losses** (`l1` median regression = the loss matching the MAE, the headline; `l2` least squares for the r tables) — §3 |
| Metrics | **MAE in pK** on the test complexes (headline), RMSE, Pearson r (the CASF "scoring power", secondary), Spearman ρ; percentile-bootstrap 95 % intervals over the evaluation complexes (2,000 resamples) and the **paired ΔMAE to the calibrated interface delta and to the constant predictor** on the same resamples. **95 % lower bounds** per complex: the one-sided split-conformal bound (point prediction minus a slack calibrated on the validation complexes) and the τ = 0.05 quantile-regression model, each judged by its coverage on the test complexes, its mean slack and the share of complexes it certifies above pK 5 / 6 — §4 |
| Headline cell | Kd + Ki · `apo_relax_docking_perturb` · best pose · LP-PDBBind test complexes (n = 1,874), `l1` fits with all seven terms |

What the rewrite lifted from the legacy grid (inventory S7): exact Kd only → Kd + Ki with IC50
separate; random 80/20 split → the three leakage-aware splits plus the CASF core; no intervals →
bootstrap intervals and paired differences; non-negative weights with an MAE loss trained by
gradient descent → exact median regression and least squares, free-sign and non-negative;
relax + apo_relax perturb poses only → six pools including the std runs and the native
structures; uncorrected RMSDs and totals → the corrected extraction; correlation only → MAE
against the constant predictor with calibrated lower bounds. Not carried over: the RMSD
clustering (plain RMSD, cluster-representative aggregation) — it belongs to the ensemble
question of A.3 step 2.

## 2. Data

- **Labels** (`load_labels`): every line of the PDBbind index is parsed into measure, relation,
  value and pK; 19,037 entries, 18,767 exact. Among the complete docked complexes: Kd 3,579 ·
  Ki 3,129 · IC50 4,579 exact (`labels.csv`). pK distributions: Kd mean 5.9 (sd 1.8), Ki 6.8
  (2.1), IC50 6.6 (1.6).
- **Feature table** (`build_features` → `data/affinity/features.parquet`, ~40 s): one row per
  complete complex × pool × aggregation with the aggregated interface delta, RMSD, the seven
  terms, `n_poses`, `n_agg` (poses the aggregation used) and `n_hits`. The seed pools recompute
  the interface delta from the terms with the default weights: the stored `idelta_score` of five
  relax reference seeds (2f5t, 3cr5, 3gk4, 5er4, 3cr4) and one crystal row is corrupt (values down
  to −4.6e8 with sane terms), which made the Pearson r of the native pose meaningless until fixed.
- **Split counts** (Kd + Ki; train / validation = calibration / test / CASF core outside train +
  val): LP-PDBBind 3,672 / 811 / 1,874 / 109; HAC 6,331 / 103 / 271 / 271 (= core); CleanSplit
  4,658 / 513 / 151 / 267. IC50: LP-PDBBind 2,116 / 727 / 1,669; the HAC and CleanSplit test sets
  contain no IC50 complex, so IC50 is evaluated on LP-PDBBind only.
- The unmodified score is also correlated with pK on **all** labelled complete complexes per
  pool × aggregation × label set, with no split and no fit (`baseline_all.csv`, table 8 of the
  report) — the numbers comparable with the legacy grid's r ≈ 0.39 / 0.38 / 0.42.

## 3. Predictors (`affinity.models`)

Every predictor maps a per-complex feature vector to a predicted pK; nothing is tuned and
nothing is random, so one fit per cell and the bootstrap over complexes gives the intervals.

- **`constant`** — no feature: the training median (`l1`) or mean (`l2`). The null. With a
  label spread of ≈ 1.9 pK it predicts every complex to within 1.5 pK on average, and every other
  row is judged by its paired ΔMAE to this one.
- **`unmodified`** — pK ≈ a · `idelta_score` + b, the interface delta calibrated to pK. The
  reference. Pearson r is invariant to a and b; MAE and RMSE need them, and without them the
  interface delta would predict pK ≈ 11 for a typical −15 REU (the fitted slope is ≈ 0.2 pK per
  REU, i.e. one REU of interface delta is worth ≈ 0.28 kcal/mol of binding free energy).
- **`size`** — pK ≈ a · `ligand_n_heavy` + b. Affinity grows with ligand size in PDBbind, and so
  does every contact term, so this is the reference any energy-based score has to beat (see the
  caveat in §7: this holds for the co-crystallised binders of PDBbind, not for diverse ligand
  sets).
- **`reweighted`** (free sign) — pK ≈ b − Σ_t w_t x_t over the raw terms of the term set. The
  energy weights w = −coef; a positive w means a more negative term favours binding. Reported
  normalised to fa_atr = 0.8 like the ranking weights of S5.
- **`non-negative`** — the same with w_t ≥ 0, so the vector is a Rosetta weight set
  (`weights_nonneg_<split>.wts`, the `l1` fit with all terms).
- **`reweighted + size`** — the free-sign fit plus `ligand_n_heavy`: does the energy add to the
  size?

**Term sets** (the three reweightings, full refit per set): `all` — the seven interface terms;
`no_pair` — without `fa_pair`, a knowledge-based potential of mean force over everything,
configurations included; `enthalpic` — without `fa_pair` and `fa_sol`, the implicit-solvent
free energy, leaving `fa_atr`, `fa_rep`, `fa_elec` and the two H-bond terms. The ablation is
the single-pose answer to the question whether an ensemble estimator (A.3 step 2) should
start from an enthalpy-only energy: `fa_sol` is a potential of mean force over water the
sampler never touches (the MM/GBSA precedent keeps it), `fa_pair` is the term that also
averages over configurations.

**Losses**: `l2` — ordinary least squares, NNLS on the centred data for the non-negative model;
`l1` — median regression (quantile regression at τ = 0.5, the loss that matches the MAE), by
IRLS for the free-sign models and as a linear programme for the non-negative one. The
**lower-bound model** is the same linear form fitted at τ = 0.05: a linear predictor of the
5th percentile of pK given the features.

## 4. Evaluation (`affinity.evaluate`)

Per cell (label set × split × pool × aggregation) every predictor is fitted on the training
complexes, the conformal slack is calibrated on the validation complexes, and the point
predictions and the bounds are evaluated on the test complexes of the split, on the Kd and the
Ki half of the headline test set, and on the CASF-2016 core complexes outside the training and
validation sets. Evaluation or calibration sets with fewer than 20 complexes are skipped.

- **Point metrics:** MAE (headline), RMSE, Pearson r with percentile-bootstrap 95 % intervals
  over complexes (2,000 resamples, seed 0), Spearman ρ as a point estimate; the paired ΔMAE and
  Δr to the calibrated interface delta and the paired ΔMAE to the constant predictor on the
  same resamples.
- **95 % lower bounds per complex:** `conformal` — L = prediction − s, with s the
  ⌈(m + 1)(1 − α)⌉-th smallest signed residual (prediction − pK) on the m validation complexes
  (one-sided split conformal: P(pK ≥ L) ≥ 95 % for exchangeable complexes, no model
  assumption); `QR` — the τ = 0.05 quantile-regression model. Each bound is judged by its
  **coverage** on the test complexes (share with pK ≥ L, nominal 95 %, with its bootstrap
  interval), its mean **slack** (prediction − L: how much has to be given away to be 95 % safe)
  and the share of complexes it **certifies** above pK 5 and pK 6 (a 10 µM / 1 µM binder
  certified at 95 %) — the use case of a lower bound.

## 5. How to run

```bash
uv run python -m affinity.train                 # feature cache + the default grid (6 pools, both losses, three term sets), ~15 min
uv run python -m affinity.train --pool all      # all ten pools (adds the crystal-receptor and the std runs)
uv run python -m affinity.train --loss l1 --terms all   # a smaller grid
uv run python -m affinity.report                # tables + figures -> data/figures/affinity/
uv run python -m affinity.diagnostics           # §8: decile table + pose-energy-distribution statistics -> diagnostics.md
```

`affinity.train` writes `data/affinity/{features.parquet, labels.csv, baseline_all.csv,
results.csv, weights.csv, weights_nonneg_<split>.wts, predictions.parquet, results.json,
results.md, train.log}`; `affinity.report` writes `data/figures/affinity/affinity_tables.md`
(ten tables), `affinity_results.csv`, `headline_scatter.png`, `lower_bound.png`, `pools.png`,
`weights.png`.

## 6. Results (run of 2026-10-22)

The default grid: 2 label sets × 3 splits × (4 run pools × 4 aggregations + 2 reference
structures) = 108 cells × 2 losses × 12 predictors, 4,680 result rows (`data/affinity/results.csv`,
collected with the per-complex predictions, bounds and fitted weights in
`data/figures/affinity/affinity_tables.md`, ten tables; 8.5 min on one core). Cells below: MAE
in pK [95 % bootstrap interval] on the evaluation complexes of the `l1` (median-regression) fits;
`ΔMAE` the paired difference to the calibrated interface delta or to the constant predictor on
the same complexes, negative = better.

### 6.1 Headline cell — Kd + Ki, `apo_relax` · `perturb`, best pose, LP-PDBBind test complexes

| predictor | n | MAE [95 % CI] | ΔMAE vs unmodified [95 % CI] | ΔMAE vs constant [95 % CI] | RMSE | r | conformal LB: slack | coverage % | ≥ pK 5 % | ≥ pK 6 % | QR LB: slack | coverage % | ≥ pK 5 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constant (training median / mean) | 1874 | 1.56 [1.51, 1.61] | +0.06 [+0.03, +0.10] | — | 1.90 | nan | 2.40 | 91.5 | 0.0 | 0.0 | 3.10 | 95.9 | 0.0 |
| unmodified (interface delta, calibrated) | 1874 | 1.49 [1.44, 1.54] | — | -0.06 [-0.10, -0.03] | 1.84 | 0.308 | 2.38 | 93.7 | 9.3 | 2.2 | 2.75 | 96.5 | 4.5 |
| ligand size (heavy atoms) | 1874 | 1.46 [1.41, 1.51] | -0.03 [-0.07, +0.00] | -0.10 [-0.13, -0.06] | 1.79 | 0.418 | 2.00 | 93.8 | 8.3 | 1.5 | 2.72 | 97.8 | 0.5 |
| reweighted (free sign) | 1874 | 1.46 [1.41, 1.51] | -0.03 [-0.05, -0.01] | -0.10 [-0.13, -0.06] | 1.81 | 0.372 | 2.35 | 95.1 | 10.0 | 2.4 | 2.58 | 96.9 | 6.0 |
| reweighted (non-negative) | 1874 | 1.45 [1.41, 1.50] | -0.04 [-0.06, -0.02] | -0.10 [-0.14, -0.06] | 1.80 | 0.373 | 2.35 | 95.5 | 10.5 | 2.4 | 2.60 | 97.0 | 5.8 |
| reweighted (free sign) + ligand size | 1874 | 1.45 [1.40, 1.50] | -0.04 [-0.07, -0.02] | -0.11 [-0.15, -0.06] | 1.80 | 0.429 | 2.07 | 95.0 | 13.6 | 2.7 | 2.36 | 96.9 | 9.0 |
| reweighted (free sign), without fa_pair | 1874 | 1.46 [1.41, 1.51] | -0.03 [-0.05, -0.01] | -0.10 [-0.13, -0.06] | 1.81 | 0.372 | 2.35 | 95.1 | 10.0 | 2.4 | 2.58 | 97.0 | 6.2 |
| reweighted (free sign), enthalpic (no fa_pair, no fa_sol) | 1874 | 1.47 [1.42, 1.52] | -0.02 [-0.05, +0.00] | -0.08 [-0.13, -0.05] | 1.82 | 0.371 | 2.36 | 95.7 | 8.5 | 2.4 | 2.59 | 97.2 | 4.7 |
| reweighted (non-negative), without fa_pair | 1874 | 1.45 [1.41, 1.50] | -0.04 [-0.06, -0.02] | -0.10 [-0.14, -0.06] | 1.80 | 0.373 | 2.35 | 95.5 | 10.5 | 2.4 | 2.60 | 97.0 | 5.8 |
| reweighted (non-negative), enthalpic (no fa_pair, no fa_sol) | 1874 | 1.47 [1.42, 1.52] | -0.02 [-0.05, -0.00] | -0.09 [-0.13, -0.05] | 1.82 | 0.370 | 2.42 | 95.9 | 7.8 | 2.5 | 2.63 | 97.1 | 4.1 |
| reweighted (free sign) + ligand size, without fa_pair | 1874 | 1.45 [1.40, 1.50] | -0.04 [-0.07, -0.02] | -0.11 [-0.15, -0.07] | 1.80 | 0.430 | 2.08 | 95.0 | 13.7 | 2.7 | 2.36 | 97.0 | 9.1 |
| reweighted (free sign) + ligand size, enthalpic (no fa_pair, no fa_sol) | 1874 | 1.46 [1.41, 1.51] | -0.04 [-0.07, -0.00] | -0.10 [-0.14, -0.06] | 1.80 | 0.424 | 2.12 | 94.9 | 11.6 | 3.0 | 2.44 | 97.1 | 5.1 |

### 6.2 Headline cell across the splits, and the lower bounds

| predictor | LP-PDBBind (n = 1,874) MAE [95 % CI] | LP-PDBBind ΔMAE vs unmodified [95 % CI] | HAC (n = 271) MAE [95 % CI] | HAC ΔMAE vs unmodified [95 % CI] | CleanSplit (n = 151) MAE [95 % CI] | CleanSplit ΔMAE vs unmodified [95 % CI] |
|---|---|---|---|---|---|---|
| constant (training median / mean) | 1.56 [1.51, 1.61] | +0.06 [+0.03, +0.10] | 1.74 [1.60, 1.89] | +0.25 [+0.16, +0.33] | 1.85 [1.65, 2.07] | +0.23 [+0.12, +0.35] |
| unmodified (interface delta, calibrated) | 1.49 [1.44, 1.54] | — | 1.50 [1.37, 1.63] | — | 1.62 [1.44, 1.80] | — |
| ligand size (heavy atoms) | 1.46 [1.41, 1.51] | -0.03 [-0.07, +0.00] | 1.50 [1.37, 1.63] | +0.00 [-0.10, +0.10] | 1.51 [1.35, 1.68] | -0.11 [-0.23, +0.01] |
| reweighted (free sign) | 1.46 [1.41, 1.51] | -0.03 [-0.05, -0.01] | 1.39 [1.27, 1.51] | -0.11 [-0.17, -0.05] | 1.50 [1.33, 1.67] | -0.12 [-0.19, -0.05] |
| reweighted (non-negative) | 1.45 [1.41, 1.50] | -0.04 [-0.06, -0.02] | 1.38 [1.26, 1.51] | -0.11 [-0.17, -0.05] | 1.50 [1.33, 1.67] | -0.12 [-0.19, -0.05] |
| reweighted (free sign) + ligand size | 1.45 [1.40, 1.50] | -0.04 [-0.07, -0.02] | 1.37 [1.25, 1.49] | -0.13 [-0.20, -0.06] | 1.45 [1.29, 1.62] | -0.16 [-0.25, -0.08] |

Conformal 95 % lower bound (slack calibrated on the validation complexes: 811 / 103 / 513):

| predictor | LP-PDBBind slack (pK) | LP-PDBBind coverage % [95 % CI] | LP-PDBBind ≥ pK 5 % | HAC slack (pK) | HAC coverage % [95 % CI] | HAC ≥ pK 5 % | CleanSplit slack (pK) | CleanSplit coverage % [95 % CI] | CleanSplit ≥ pK 5 % |
|---|---|---|---|---|---|---|---|---|---|
| constant (training median / mean) | 2.40 | 91.5 [90.3, 92.7] | 0.0 | 3.34 | 93.7 [90.8, 96.7] | 0.0 | 3.26 | 91.4 [86.8, 95.4] | 0.0 |
| unmodified (interface delta, calibrated) | 2.38 | 93.7 [92.6, 94.8] | 9.3 | 2.91 | 94.1 [91.1, 96.7] | 5.5 | 2.68 | 92.7 [88.7, 96.7] | 5.3 |
| ligand size (heavy atoms) | 2.00 | 93.8 [92.7, 94.9] | 8.3 | 3.53 | 99.3 [98.2, 100.0] | 0.7 | 2.74 | 96.7 [94.0, 99.3] | 4.0 |
| reweighted (free sign) | 2.35 | 95.1 [94.1, 96.1] | 10.0 | 3.05 | 98.5 [97.0, 99.6] | 4.8 | 2.60 | 96.0 [92.7, 98.7] | 7.9 |
| reweighted (non-negative) | 2.35 | 95.5 [94.5, 96.4] | 10.5 | 3.05 | 98.5 [97.0, 99.6] | 4.8 | 2.59 | 96.0 [92.7, 98.7] | 7.9 |
| reweighted (free sign) + ligand size | 2.07 | 95.0 [94.0, 95.9] | 13.6 | 2.98 | 98.2 [96.3, 99.6] | 6.3 | 2.50 | 96.7 [93.4, 99.3] | 8.6 |

Quantile-regression (τ = 0.05) lower bound:

| predictor | LP-PDBBind slack (pK) | LP-PDBBind coverage % [95 % CI] | LP-PDBBind ≥ pK 5 % | HAC slack (pK) | HAC coverage % [95 % CI] | HAC ≥ pK 5 % | CleanSplit slack (pK) | CleanSplit coverage % [95 % CI] | CleanSplit ≥ pK 5 % |
|---|---|---|---|---|---|---|---|---|---|
| constant (training median / mean) | 3.10 | 95.9 [94.9, 96.7] | 0.0 | 3.29 | 93.7 [90.8, 96.7] | 0.0 | 3.22 | 90.1 [85.4, 94.7] | 0.0 |
| unmodified (interface delta, calibrated) | 2.75 | 96.5 [95.6, 97.3] | 4.5 | 2.80 | 93.4 [90.4, 96.3] | 8.1 | 2.75 | 93.4 [89.4, 97.4] | 5.3 |
| ligand size (heavy atoms) | 2.72 | 97.8 [97.1, 98.5] | 0.5 | 2.81 | 95.9 [93.4, 98.2] | 1.8 | 2.82 | 94.7 [91.4, 98.0] | 2.0 |
| reweighted (free sign) | 2.58 | 96.9 [96.1, 97.7] | 6.0 | 2.62 | 96.7 [94.5, 98.5] | 11.1 | 2.60 | 98.0 [95.4, 100.0] | 8.6 |
| reweighted (non-negative) | 2.60 | 97.0 [96.1, 97.7] | 5.8 | 2.60 | 96.7 [94.5, 98.5] | 10.3 | 2.61 | 97.4 [94.7, 100.0] | 7.9 |
| reweighted (free sign) + ligand size | 2.36 | 96.9 [96.1, 97.5] | 9.0 | 2.49 | 95.9 [93.4, 98.2] | 12.9 | 2.47 | 96.7 [93.4, 99.3] | 11.3 |

### 6.3 Term ablation — all seven terms / without fa_pair / enthalpic only, full refit

| predictor | LP-PDBBind (n = 1,874) MAE [95 % CI] | LP-PDBBind ΔMAE vs unmodified [95 % CI] | HAC (n = 271) MAE [95 % CI] | HAC ΔMAE vs unmodified [95 % CI] | CleanSplit (n = 151) MAE [95 % CI] | CleanSplit ΔMAE vs unmodified [95 % CI] |
|---|---|---|---|---|---|---|
| constant (training median / mean) | 1.56 [1.51, 1.61] | +0.06 [+0.03, +0.10] | 1.74 [1.60, 1.89] | +0.25 [+0.16, +0.33] | 1.85 [1.65, 2.07] | +0.23 [+0.12, +0.35] |
| unmodified (interface delta, calibrated) | 1.49 [1.44, 1.54] | — | 1.50 [1.37, 1.63] | — | 1.62 [1.44, 1.80] | — |
| reweighted (free sign) | 1.46 [1.41, 1.51] | -0.03 [-0.05, -0.01] | 1.39 [1.27, 1.51] | -0.11 [-0.17, -0.05] | 1.50 [1.33, 1.67] | -0.12 [-0.19, -0.05] |
| reweighted (free sign), without fa_pair | 1.46 [1.41, 1.51] | -0.03 [-0.05, -0.01] | 1.38 [1.26, 1.51] | -0.11 [-0.17, -0.05] | 1.50 [1.33, 1.67] | -0.12 [-0.19, -0.05] |
| reweighted (free sign), enthalpic (no fa_pair, no fa_sol) | 1.47 [1.42, 1.52] | -0.02 [-0.05, +0.00] | 1.38 [1.26, 1.51] | -0.11 [-0.19, -0.04] | 1.48 [1.31, 1.65] | -0.14 [-0.23, -0.04] |
| reweighted (non-negative) | 1.45 [1.41, 1.50] | -0.04 [-0.06, -0.02] | 1.38 [1.26, 1.51] | -0.11 [-0.17, -0.05] | 1.50 [1.33, 1.67] | -0.12 [-0.19, -0.05] |
| reweighted (non-negative), without fa_pair | 1.45 [1.41, 1.50] | -0.04 [-0.06, -0.02] | 1.38 [1.26, 1.51] | -0.11 [-0.17, -0.05] | 1.50 [1.33, 1.67] | -0.12 [-0.19, -0.05] |
| reweighted (non-negative), enthalpic (no fa_pair, no fa_sol) | 1.47 [1.42, 1.52] | -0.02 [-0.05, -0.00] | 1.38 [1.26, 1.51] | -0.11 [-0.19, -0.04] | 1.49 [1.32, 1.67] | -0.13 [-0.22, -0.03] |
| reweighted (free sign) + ligand size | 1.45 [1.40, 1.50] | -0.04 [-0.07, -0.02] | 1.37 [1.25, 1.49] | -0.13 [-0.20, -0.06] | 1.45 [1.29, 1.62] | -0.16 [-0.25, -0.08] |
| reweighted (free sign) + ligand size, without fa_pair | 1.45 [1.40, 1.50] | -0.04 [-0.07, -0.02] | 1.37 [1.25, 1.49] | -0.13 [-0.20, -0.06] | 1.46 [1.29, 1.62] | -0.16 [-0.25, -0.08] |
| reweighted (free sign) + ligand size, enthalpic (no fa_pair, no fa_sol) | 1.46 [1.41, 1.51] | -0.04 [-0.07, -0.00] | 1.38 [1.25, 1.50] | -0.12 [-0.21, -0.03] | 1.45 [1.28, 1.61] | -0.17 [-0.28, -0.07] |

The same ablation for `relax` · `perturb` and the relaxed holo complex is in table 3 of
`affinity_tables.md`; on the relaxed holo complex the enthalpic free-sign fit is the best model
(1.44 on LP-PDBBind, against 1.47 with all terms).

### 6.4 Pools × aggregations — Kd + Ki, LP-PDBBind test complexes

`pose RMSD` / `pose ≤ 2 Å`: the symmetry-corrected RMSD to the crystal ligand of the aggregated
pose on the test complexes (for the means: the mean RMSD of the averaged poses); `slack` and
`≥ pK 5` of the conformal bound for the unmodified / the reweighted model.

| pool | aggregation | n | pose RMSD median (Å) | pose ≤ 2 Å (%) | constant MAE | unmodified MAE [95 % CI] | ligand size MAE [95 % CI] | reweighted ΔMAE [95 % CI] | non-negative ΔMAE [95 % CI] | reweighted + size ΔMAE [95 % CI] | conformal slack unmodified / reweighted | ≥ pK 5 % unmodified / reweighted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| apo_relax · perturb | best pose | 1,874 | 1.78 | 53 | 1.56 | 1.49 [1.44, 1.54] | 1.46 [1.41, 1.51] | -0.03 [-0.05, -0.01] | -0.04 [-0.06, -0.02] | -0.04 [-0.07, -0.02] | 2.38 / 2.35 | 9.3 / 10.0 |
| apo_relax · perturb | mean of 10 best | 1,874 | 3.42 | 23 | 1.56 | 1.51 [1.46, 1.56] | 1.46 [1.41, 1.51] | -0.03 [-0.06, -0.01] | -0.05 [-0.07, -0.03] | -0.05 [-0.08, -0.02] | 2.36 / 2.44 | 8.8 / 7.3 |
| apo_relax · perturb | mean (interface delta ≤ 0) | 1,874 | 6.03 | 0 | 1.56 | 1.52 [1.47, 1.57] | 1.46 [1.41, 1.51] | -0.01 [-0.04, +0.02] | +0.00 [-0.02, +0.03] | -0.04 [-0.08, -0.00] | 2.38 / 2.47 | 2.3 / 5.9 |
| apo_relax · perturb | best hit (oracle) | 1,718 | 0.89 | 100 | 1.57 | 1.54 [1.49, 1.59] | 1.44 [1.39, 1.48] | -0.03 [-0.06, -0.00] | -0.03 [-0.06, -0.01] | -0.07 [-0.10, -0.04] | 2.38 / 2.31 | 9.1 / 12.1 |
| relax · perturb | best pose | 1,874 | 0.74 | 69 | 1.56 | 1.50 [1.45, 1.56] | 1.46 [1.41, 1.51] | -0.05 [-0.07, -0.03] | -0.04 [-0.06, -0.03] | -0.05 [-0.08, -0.03] | 2.41 / 2.38 | 9.0 / 9.7 |
| relax · perturb | mean of 10 best | 1,874 | 2.62 | 36 | 1.56 | 1.51 [1.46, 1.56] | 1.46 [1.41, 1.51] | -0.05 [-0.07, -0.02] | -0.06 [-0.08, -0.04] | -0.05 [-0.08, -0.02] | 2.43 / 2.39 | 8.5 / 8.5 |
| relax · perturb | mean (interface delta ≤ 0) | 1,874 | 5.88 | 0 | 1.56 | 1.53 [1.48, 1.57] | 1.46 [1.41, 1.51] | -0.01 [-0.04, +0.01] | -0.01 [-0.03, +0.02] | -0.04 [-0.07, -0.00] | 2.38 / 2.42 | 2.1 / 5.5 |
| relax · perturb | best hit (oracle) | 1,803 | 0.57 | 100 | 1.56 | 1.53 [1.48, 1.58] | 1.44 [1.40, 1.49] | -0.05 [-0.07, -0.03] | -0.05 [-0.07, -0.03] | -0.08 [-0.10, -0.05] | 2.40 / 2.35 | 9.2 / 11.0 |
| apo_relax · perturb + std | best pose | 1,874 | 0.81 | 67 | 1.56 | 1.49 [1.44, 1.54] | 1.46 [1.41, 1.51] | -0.03 [-0.05, -0.02] | -0.03 [-0.05, -0.02] | -0.05 [-0.07, -0.03] | 2.38 / 2.22 | 9.4 / 12.3 |
| apo_relax · perturb + std | mean of 10 best | 1,874 | 1.44 | 60 | 1.56 | 1.49 [1.44, 1.54] | 1.46 [1.41, 1.51] | -0.03 [-0.05, -0.01] | -0.03 [-0.06, -0.01] | -0.04 [-0.07, -0.01] | 2.44 / 2.31 | 9.0 / 11.2 |
| apo_relax · perturb + std | mean (interface delta ≤ 0) | 1,874 | 4.32 | 0 | 1.56 | 1.52 [1.47, 1.57] | 1.46 [1.41, 1.51] | -0.02 [-0.05, +0.00] | -0.02 [-0.04, +0.01] | -0.04 [-0.07, -0.01] | 2.34 / 2.38 | 6.6 / 7.6 |
| apo_relax · perturb + std | best hit (oracle) | 1,830 | 0.60 | 100 | 1.56 | 1.52 [1.47, 1.57] | 1.45 [1.40, 1.50] | -0.04 [-0.07, -0.02] | -0.05 [-0.07, -0.03] | -0.07 [-0.09, -0.04] | 2.35 / 2.23 | 9.2 / 12.8 |
| relax · perturb + std | best pose | 1,874 | 0.51 | 80 | 1.56 | 1.55 [1.50, 1.60] | 1.46 [1.41, 1.51] | -0.06 [-0.08, -0.04] | -0.06 [-0.08, -0.05] | -0.08 [-0.10, -0.06] | 2.63 / 2.34 | 5.8 / 10.1 |
| relax · perturb + std | mean of 10 best | 1,874 | 0.54 | 82 | 1.56 | 1.55 [1.50, 1.60] | 1.46 [1.41, 1.51] | -0.07 [-0.09, -0.05] | -0.07 [-0.09, -0.05] | -0.08 [-0.10, -0.06] | 2.63 / 2.32 | 6.1 / 10.9 |
| relax · perturb + std | mean (interface delta ≤ 0) | 1,874 | 3.70 | 0 | 1.56 | 1.54 [1.49, 1.59] | 1.46 [1.41, 1.51] | -0.05 [-0.07, -0.03] | -0.06 [-0.07, -0.04] | -0.06 [-0.08, -0.03] | 2.40 / 2.40 | 7.7 / 7.8 |
| relax · perturb + std | best hit (oracle) | 1,863 | 0.48 | 100 | 1.56 | 1.56 [1.50, 1.61] | 1.46 [1.41, 1.51] | -0.08 [-0.10, -0.07] | -0.08 [-0.09, -0.06] | -0.09 [-0.11, -0.07] | 2.58 / 2.34 | 6.1 / 10.5 |
| relaxed holo complex (docking reference) | best pose | 1,874 | 0.29 | 96 | 1.56 | 1.60 [1.55, 1.65] | 1.46 [1.41, 1.51] | -0.13 [-0.15, -0.10] | -0.13 [-0.15, -0.11] | -0.13 [-0.15, -0.10] | 2.48 / 2.34 | 6.9 / 10.3 |
| crystal complex (input, unrelaxed) | best pose | 1,874 | 0.00 | 100 | 1.56 | 1.57 [1.52, 1.62] | 1.46 [1.41, 1.51] | -0.11 [-0.15, -0.06] | -0.10 [-0.14, -0.06] | -0.11 [-0.15, -0.06] | 2.45 / 2.32 | 0.0 / 10.6 |

### 6.5 The Kd and the Ki half of the headline test set, and IC50

LP-PDBBind, `apo_relax` · `perturb`, best pose; the Kd + Ki models evaluated on each half:

| predictor | Kd + Ki (n = 1,874) MAE [95 % CI] | Kd + Ki ΔMAE vs unmodified [95 % CI] | Kd only (n = 921) MAE [95 % CI] | Kd only ΔMAE vs unmodified [95 % CI] | Ki only (n = 953) MAE [95 % CI] | Ki only ΔMAE vs unmodified [95 % CI] |
|---|---|---|---|---|---|---|
| constant (training median / mean) | 1.56 [1.51, 1.61] | +0.06 [+0.03, +0.10] | 1.47 [1.40, 1.54] | +0.04 [-0.01, +0.09] | 1.64 [1.57, 1.71] | +0.09 [+0.03, +0.14] |
| unmodified (interface delta, calibrated) | 1.49 [1.44, 1.54] | — | 1.43 [1.36, 1.50] | — | 1.55 [1.48, 1.62] | — |
| ligand size (heavy atoms) | 1.46 [1.41, 1.51] | -0.03 [-0.07, +0.00] | 1.40 [1.33, 1.47] | -0.03 [-0.08, +0.02] | 1.51 [1.45, 1.58] | -0.03 [-0.08, +0.01] |
| reweighted (free sign) | 1.46 [1.41, 1.51] | -0.03 [-0.05, -0.01] | 1.40 [1.33, 1.47] | -0.03 [-0.06, +0.00] | 1.51 [1.45, 1.58] | -0.03 [-0.06, -0.00] |
| reweighted (non-negative) | 1.45 [1.41, 1.50] | -0.04 [-0.06, -0.02] | 1.40 [1.33, 1.47] | -0.03 [-0.07, -0.00] | 1.51 [1.44, 1.58] | -0.04 [-0.07, -0.01] |
| reweighted (free sign) + ligand size | 1.45 [1.40, 1.50] | -0.04 [-0.07, -0.02] | 1.38 [1.31, 1.45] | -0.06 [-0.09, -0.02] | 1.52 [1.45, 1.59] | -0.03 [-0.07, +0.00] |

IC50, trained and tested on the IC50 complexes (LP-PDBBind; the HAC and CleanSplit test sets
contain no IC50 complex):

| predictor | LP-PDBBind (n = 1,669) MAE [95 % CI] | LP-PDBBind ΔMAE vs unmodified [95 % CI] |
|---|---|---|
| constant (training median / mean) | 1.24 [1.20, 1.29] | +0.13 [+0.10, +0.16] |
| unmodified (interface delta, calibrated) | 1.11 [1.07, 1.15] | — |
| ligand size (heavy atoms) | 1.09 [1.05, 1.13] | -0.02 [-0.06, +0.01] |
| reweighted (free sign) | 1.10 [1.06, 1.14] | -0.02 [-0.04, +0.00] |
| reweighted (non-negative) | 1.09 [1.05, 1.13] | -0.02 [-0.04, -0.00] |
| reweighted (free sign) + ligand size | 1.06 [1.02, 1.10] | -0.05 [-0.08, -0.03] |

### 6.6 CASF-2016 core complexes outside the training and calibration sets — Kd + Ki, `apo_relax` · `perturb`, best pose

For HAC the core set *is* the test set (§6.2); for the other splits the core complexes that fell
into their training or validation set are removed (109 of 271 remain outside LP-PDBBind's, 267
outside CleanSplit's).

| predictor | trained on LP-PDBBind (n = 109) MAE [95 % CI] | LP-PDBBind ΔMAE vs unmodified [95 % CI] | trained on HAC (n = 271) MAE [95 % CI] | HAC ΔMAE vs unmodified [95 % CI] | trained on CleanSplit (n = 267) MAE [95 % CI] | CleanSplit ΔMAE vs unmodified [95 % CI] |
|---|---|---|---|---|---|---|
| constant (training median / mean) | 1.76 [1.52, 2.01] | +0.31 [+0.14, +0.48] | 1.74 [1.60, 1.89] | +0.25 [+0.16, +0.33] | 1.75 [1.60, 1.90] | +0.25 [+0.16, +0.34] |
| unmodified (interface delta, calibrated) | 1.46 [1.24, 1.66] | — | 1.50 [1.37, 1.63] | — | 1.49 [1.36, 1.63] | — |
| ligand size (heavy atoms) | 1.55 [1.35, 1.74] | +0.10 [-0.05, +0.26] | 1.50 [1.37, 1.63] | +0.00 [-0.10, +0.10] | 1.51 [1.38, 1.64] | +0.02 [-0.08, +0.12] |
| reweighted (free sign) | 1.44 [1.23, 1.64] | -0.01 [-0.11, +0.08] | 1.39 [1.27, 1.51] | -0.11 [-0.17, -0.05] | 1.38 [1.26, 1.51] | -0.11 [-0.17, -0.05] |
| reweighted (non-negative) | 1.42 [1.22, 1.62] | -0.03 [-0.12, +0.05] | 1.38 [1.26, 1.51] | -0.11 [-0.17, -0.05] | 1.38 [1.26, 1.51] | -0.11 [-0.17, -0.05] |
| reweighted (free sign) + ligand size | 1.43 [1.24, 1.62] | -0.03 [-0.14, +0.09] | 1.37 [1.25, 1.49] | -0.13 [-0.20, -0.06] | 1.38 [1.26, 1.50] | -0.11 [-0.19, -0.04] |

### 6.7 The unmodified interface delta on all labelled complete complexes (no split, no fit)

Pearson r of −`idelta_score` with pK over every labelled complete complex (the best-pose rows of
all ten pools plus the filtered mean of the std runs; the full table is table 8 of
`affinity_tables.md`) — the numbers comparable with the legacy grid's r ≈ 0.39 / 0.38 / 0.42:

| pool | aggregation | pose ≤ 2 Å (%) | Kd + Ki r [95 % CI] (n) | Kd r [95 % CI] (n) | Ki r [95 % CI] (n) | IC50 r [95 % CI] (n) |
|---|---|---|---|---|---|---|
| apo_relax · perturb | best pose | 50 | 0.428 [0.409, 0.447] (6,708) | 0.364 [0.337, 0.391] (3,579) | 0.455 [0.430, 0.480] (3,129) | 0.408 [0.380, 0.433] (4,579) |
| relax · perturb | best pose | 69 | 0.453 [0.434, 0.472] (6,708) | 0.389 [0.360, 0.416] (3,579) | 0.485 [0.461, 0.509] (3,129) | 0.441 [0.416, 0.466] (4,579) |
| apo_relax · perturb + std | best pose | 67 | 0.448 [0.428, 0.467] (6,708) | 0.389 [0.360, 0.416] (3,579) | 0.472 [0.447, 0.496] (3,129) | 0.435 [0.409, 0.460] (4,579) |
| apo_relax · perturb + std | mean (interface delta ≤ 0) | 1 | 0.330 [0.309, 0.351] (6,708) | 0.287 [0.258, 0.316] (3,579) | 0.351 [0.323, 0.379] (3,129) | 0.315 [0.289, 0.340] (4,577) |
| relax · perturb + std | best pose | 83 | 0.450 [0.429, 0.470] (6,708) | 0.389 [0.360, 0.418] (3,579) | 0.484 [0.459, 0.508] (3,129) | 0.443 [0.419, 0.469] (4,579) |
| relax · perturb + std | mean (interface delta ≤ 0) | 2 | 0.460 [0.441, 0.479] (6,708) | 0.374 [0.345, 0.401] (3,579) | 0.517 [0.493, 0.540] (3,129) | 0.430 [0.405, 0.454] (4,579) |
| relaxed holo complex (docking reference) | best pose | 97 | 0.401 [0.374, 0.427] (6,708) | 0.343 [0.307, 0.381] (3,579) | 0.441 [0.405, 0.476] (3,129) | 0.405 [0.367, 0.446] (4,579) |
| crystal complex (input, unrelaxed) | best pose | 100 | 0.011 [-0.013, 0.040] (6,708) | -0.035 [-0.065, 0.000] (3,579) | 0.047 [0.008, 0.101] (3,129) | 0.087 [0.067, 0.112] (4,579) |
| crystal · std | best pose | 84 | 0.454 [0.434, 0.473] (6,708) | 0.395 [0.367, 0.423] (3,579) | 0.483 [0.459, 0.507] (3,129) | 0.446 [0.422, 0.471] (4,579) |
| crystal · std | mean (interface delta ≤ 0) | 63 | 0.470 [0.451, 0.488] (6,706) | 0.380 [0.351, 0.409] (3,577) | 0.525 [0.501, 0.548] (3,129) | 0.441 [0.418, 0.464] (4,578) |
| crystal · perturb | best pose | 63 | 0.454 [0.435, 0.473] (6,708) | 0.386 [0.359, 0.414] (3,579) | 0.488 [0.464, 0.511] (3,129) | 0.439 [0.414, 0.464] (4,579) |
| relax · std | best pose | 87 | 0.452 [0.431, 0.471] (6,708) | 0.391 [0.362, 0.419] (3,579) | 0.485 [0.461, 0.509] (3,129) | 0.447 [0.424, 0.471] (4,579) |
| relax · std | mean (interface delta ≤ 0) | 63 | 0.470 [0.452, 0.488] (6,707) | 0.383 [0.354, 0.411] (3,578) | 0.522 [0.498, 0.545] (3,129) | 0.435 [0.412, 0.458] (4,579) |
| apo_relax · std | best pose | 71 | 0.445 [0.426, 0.465] (6,708) | 0.387 [0.360, 0.415] (3,579) | 0.469 [0.444, 0.493] (3,129) | 0.434 [0.408, 0.459] (4,579) |
| apo_relax · std | mean (interface delta ≤ 0) | 27 | 0.322 [0.301, 0.343] (6,707) | 0.282 [0.253, 0.312] (3,578) | 0.338 [0.310, 0.366] (3,129) | 0.307 [0.283, 0.331] (4,577) |

### 6.8 Learned energy weights — Kd + Ki, `apo_relax` · `perturb`, best pose, l1 fits

Energy weights w (pK = b − Σ w · term) normalised to fa_atr = 0.8 like the ranking weights of
S5; the free-sign fits can give negative weights; `—` = term not in the set. For comparison, the
S5 *ranking* weights (LP-PDBBind, Rosetta start) are fa_rep 0.50, fa_sol 0.33, fa_elec 0.33,
fa_pair 0.14, hbond_bb_sc 1.29, hbond_sc 1.08.

| model · term set · split | fa_atr | fa_rep | fa_sol | fa_elec | fa_pair | hbond_bb_sc | hbond_sc | intercept (pK) | n train |
|---|---|---|---|---|---|---|---|---|---|
| Rosetta default | 0.80 | 0.40 | 0.60 | 0.42 | 0.80 | 1.30 | 1.30 | — | — |
| reweighted (non-negative), all seven terms · LP-PDBBind | 0.80 | -0.00 | 0.24 | 0.22 | -0.00 | 0.39 | 0.30 | 2.91 | 3,672 |
| reweighted (non-negative), all seven terms · HAC | 0.80 | 0.02 | 0.33 | 0.19 | -0.00 | 0.36 | 0.38 | 3.45 | 6,331 |
| reweighted (non-negative), all seven terms · CleanSplit | 0.80 | 0.11 | 0.30 | 0.22 | -0.00 | 0.07 | 0.26 | 3.33 | 4,658 |
| reweighted (non-negative), without fa_pair · LP-PDBBind | 0.80 | -0.00 | 0.24 | 0.22 | — | 0.39 | 0.30 | 2.91 | 3,672 |
| reweighted (non-negative), without fa_pair · HAC | 0.80 | 0.02 | 0.33 | 0.19 | — | 0.36 | 0.38 | 3.45 | 6,331 |
| reweighted (non-negative), without fa_pair · CleanSplit | 0.80 | 0.11 | 0.30 | 0.22 | — | 0.07 | 0.26 | 3.33 | 4,658 |
| reweighted (non-negative), enthalpic (no fa_pair, no fa_sol) · LP-PDBBind | 0.80 | -0.00 | — | 0.07 | — | -0.00 | -0.00 | 2.93 | 3,672 |
| reweighted (non-negative), enthalpic (no fa_pair, no fa_sol) · HAC | 0.80 | -0.00 | — | -0.00 | — | -0.00 | -0.00 | 3.52 | 6,331 |
| reweighted (non-negative), enthalpic (no fa_pair, no fa_sol) · CleanSplit | 0.80 | 0.02 | — | -0.00 | — | -0.00 | -0.00 | 3.38 | 4,658 |
| reweighted (free sign), all seven terms · LP-PDBBind | 0.80 | -0.16 | 0.24 | 0.21 | 0.01 | 0.41 | 0.30 | 2.99 | 3,672 |
| reweighted (free sign), all seven terms · HAC | 0.80 | 0.03 | 0.33 | 0.19 | -0.17 | 0.35 | 0.38 | 3.47 | 6,331 |
| reweighted (free sign), all seven terms · CleanSplit | 0.80 | 0.11 | 0.30 | 0.23 | -0.09 | 0.07 | 0.26 | 3.32 | 4,658 |
| reweighted (free sign), without fa_pair · LP-PDBBind | 0.80 | -0.16 | 0.24 | 0.21 | — | 0.41 | 0.30 | 2.99 | 3,672 |
| reweighted (free sign), without fa_pair · HAC | 0.80 | 0.02 | 0.33 | 0.19 | — | 0.36 | 0.38 | 3.45 | 6,331 |
| reweighted (free sign), without fa_pair · CleanSplit | 0.80 | 0.11 | 0.30 | 0.22 | — | 0.07 | 0.26 | 3.32 | 4,658 |
| reweighted (free sign), enthalpic (no fa_pair, no fa_sol) · LP-PDBBind | 0.80 | -0.22 | — | 0.07 | — | -0.08 | -0.24 | 3.08 | 3,672 |
| reweighted (free sign), enthalpic (no fa_pair, no fa_sol) · HAC | 0.80 | -0.07 | — | -0.00 | — | -0.32 | -0.40 | 3.67 | 6,331 |
| reweighted (free sign), enthalpic (no fa_pair, no fa_sol) · CleanSplit | 0.80 | 0.05 | — | 0.09 | — | -0.68 | -0.54 | 3.48 | 4,658 |
| reweighted (free sign) + ligand size, all seven terms · LP-PDBBind | 0.80 | -0.19 | 0.55 | 0.38 | 0.43 | 1.18 | 1.42 | 2.25 | 3,672 |
| reweighted (free sign) + ligand size, all seven terms · HAC | 0.80 | -0.06 | 0.63 | 0.31 | -0.26 | 1.30 | 1.37 | 2.86 | 6,331 |
| reweighted (free sign) + ligand size, all seven terms · CleanSplit | 0.80 | 0.04 | 0.59 | 0.34 | -0.09 | 0.75 | 1.19 | 2.77 | 4,658 |
| reweighted (free sign) + ligand size, without fa_pair · LP-PDBBind | 0.80 | -0.18 | 0.54 | 0.39 | — | 1.10 | 1.40 | 2.24 | 3,672 |
| reweighted (free sign) + ligand size, without fa_pair · HAC | 0.80 | -0.06 | 0.63 | 0.31 | — | 1.32 | 1.38 | 2.86 | 6,331 |
| reweighted (free sign) + ligand size, without fa_pair · CleanSplit | 0.80 | 0.04 | 0.59 | 0.34 | — | 0.75 | 1.20 | 2.76 | 4,658 |
| reweighted (free sign) + ligand size, enthalpic (no fa_pair, no fa_sol) · LP-PDBBind | 0.80 | -0.39 | — | 0.15 | — | 0.04 | 0.10 | 2.56 | 3,672 |
| reweighted (free sign) + ligand size, enthalpic (no fa_pair, no fa_sol) · HAC | 0.80 | -0.26 | — | 0.00 | — | 0.16 | -0.06 | 3.21 | 6,331 |
| reweighted (free sign) + ligand size, enthalpic (no fa_pair, no fa_sol) · CleanSplit | 0.80 | -0.04 | — | 0.10 | — | -0.56 | -0.21 | 3.07 | 4,658 |
| lower-bound model (τ = 0.05), non-negative, all terms · LP-PDBBind | 0.80 | 0.07 | 0.21 | 0.14 | -0.00 | -0.00 | 0.30 | 0.52 | 3,672 |
| lower-bound model (τ = 0.05), non-negative, all terms · HAC | 0.80 | 0.12 | 0.34 | 0.18 | -0.00 | -0.00 | 0.52 | 0.57 | 6,331 |
| lower-bound model (τ = 0.05), non-negative, all terms · CleanSplit | 0.80 | 0.17 | 0.35 | 0.21 | -0.00 | -0.00 | 0.40 | 0.45 | 4,658 |

Raw coefficients (pK per raw unit) of the LP-PDBBind l1 models of the headline cell — the
calibration slope of the interface delta, −0.208 pK per REU, says one REU of interface delta is
worth 0.28 kcal/mol of binding free energy on average:

| predictor | idelta_score | ligand_n_heavy | fa_atr | fa_rep | fa_sol | fa_elec | fa_pair | hbond_bb_sc | hbond_sc | intercept |
|---|---|---|---|---|---|---|---|---|---|---|
| unmodified (interface delta, calibrated) | -0.2083 | — | — | — | — | — | — | — | — | 3.19 |
| ligand size (heavy atoms) | — | 0.0989 | — | — | — | — | — | — | — | 3.54 |
| reweighted (free sign) | — | — | -0.1244 | 0.0256 | -0.0367 | -0.0334 | -0.0017 | -0.0645 | -0.0460 | 2.99 |
| reweighted (non-negative) | — | — | -0.1354 | 0.0000 | -0.0413 | -0.0379 | 0.0000 | -0.0659 | -0.0515 | 2.91 |
| reweighted (free sign) + ligand size | — | 0.0622 | -0.0942 | 0.0222 | -0.0644 | -0.0450 | -0.0508 | -0.1389 | -0.1675 | 2.25 |

### 6.9 Pearson r of the least-squares (l2) fits — the CASF-comparable numbers

| predictor | LP-PDBBind (n = 1,874) r [95 % CI] | LP-PDBBind Δr vs unmodified [95 % CI] | HAC (n = 271) r [95 % CI] | HAC Δr vs unmodified [95 % CI] | CleanSplit (n = 151) r [95 % CI] | CleanSplit Δr vs unmodified [95 % CI] |
|---|---|---|---|---|---|---|
| constant (training median / mean) | — | — | — | — | — | — |
| unmodified (interface delta, calibrated) | 0.308 [0.270, 0.346] | — | 0.520 [0.429, 0.597] | — | 0.493 [0.381, 0.598] | — |
| ligand size (heavy atoms) | 0.418 [0.380, 0.457] | +0.110 [+0.070, +0.150] | 0.535 [0.444, 0.616] | +0.014 [-0.097, +0.127] | 0.639 [0.557, 0.717] | +0.146 [+0.029, +0.265] |
| reweighted (free sign) | 0.374 [0.334, 0.412] | +0.066 [+0.047, +0.087] | 0.625 [0.557, 0.685] | +0.104 [+0.048, +0.171] | 0.617 [0.530, 0.697] | +0.124 [+0.061, +0.198] |
| reweighted (non-negative) | 0.373 [0.333, 0.411] | +0.065 [+0.046, +0.086] | 0.626 [0.558, 0.685] | +0.106 [+0.050, +0.171] | 0.613 [0.526, 0.695] | +0.120 [+0.059, +0.192] |
| reweighted (free sign) + ligand size | 0.426 [0.388, 0.461] | +0.118 [+0.096, +0.140] | 0.629 [0.563, 0.689] | +0.109 [+0.045, +0.182] | 0.653 [0.575, 0.723] | +0.160 [+0.090, +0.241] |

## 7. Reading

- **In absolute terms nothing predicts.** On LP-PDBBind every predictor lies within 0.11 pK of
  the constant: the calibrated interface delta gains 0.06 pK over knowing nothing, the best
  reweighting 0.10, the heavy-atom count 0.10. A residual of 1.5 pK is a factor of 30 in Kd. The
  gap to the constant is larger on HAC and CleanSplit (0.25–0.35 pK) because their test
  distributions differ from the training median (the CASF core is enriched in strong binders),
  not because the models are better there.
- **A usable lower bound does not exist at this accuracy.** The conformal slack is 2.4 pK for the
  energy models and 2.0 for the size (the 95th percentile of the signed residual), so a complex
  predicted at pK 6.5 is certified above pK 4. On LP-PDBBind the bounds certify a 10 µM binder
  for 9–14 % of the complexes and a 1 µM binder for 2–3 %, against 80 % and 66 % of complexes that
  *are* such binders (`lower_bound.png`); below pK 3.7 the constant predictor's single bound
  certifies more complexes than any model, because the models spread their bounds around it.
  Coverage is 94–96 % on LP-PDBBind for the models (the constant 91.5 %: the validation and test
  distributions of that split differ) and conservative on HAC and CleanSplit (96–99 %, small
  calibration sets of 103 and 513 complexes); the quantile-regression bound is slightly more
  conservative (96–98 %) and certifies fewer complexes.
- **Reweighting helps a little and consistently.** ΔMAE −0.03 to −0.04 pK on LP-PDBBind, −0.11
  to −0.12 on HAC and CleanSplit, −0.13 on the relaxed holo complex, intervals excluding zero in
  every case but one. Free-sign and non-negative fits coincide (the free fit only turns `fa_pair`
  negative on two splits) and give the same weight set everywhere: `fa_rep` and `fa_pair` off,
  `fa_sol` 0.24–0.33, `fa_elec` ≈ 0.2, the H-bond terms 0.3–0.4 (CleanSplit drops
  `hbond_bb_sc`). The non-negative vector of the `l1` fit is written as
  `data/affinity/weights_nonneg_<split>.wts`.
- **Ligand size is as good as the energy on LP-PDBBind and worse on the CASF core.** Size
  1.46 vs reweighted 1.45–1.46 on LP-PDBBind; on HAC size 1.50 = unmodified 1.50 vs reweighted
  1.39, and on the core complexes outside the LP-PDBBind training set size is 0.10 pK worse than
  the unmodified score. The core set is built from clusters of ligands per target spanning an
  affinity range, i.e. a miniature of the diverse-ligand regime in which the size relation of
  PDBbind (one fitting binder per pocket) is expected to collapse — the first in-data hint for
  that hypothesis. The real test needs ligand series with new docking (inventory S7 to-do,
  Appendix B run E).
- **The pose is not the limiting factor; the default weights are.** The best hit (oracle, a
  correct pose by construction) predicts worse than the best-scoring pose (1.54 vs 1.49), the
  relaxed holo complex with the default weights is worse than the constant (1.60 vs 1.56) and so
  is the unrelaxed crystal complex (1.57); the reweighting takes all three to 1.46–1.47, the
  same as the docked pose. The information the interface delta carries about affinity does not
  depend on the pose being right, and with the default weights the native pose carries less of
  it than a docked one.
- **Term ablation.** Dropping `fa_pair` changes nothing (its weight is zero in every fit).
  Dropping `fa_sol` as well costs ≤ 0.01 pK on LP-PDBBind and nothing on HAC or CleanSplit, but
  the non-negative enthalpic fit puts every weight except `fa_atr` at zero on all three splits,
  i.e. it becomes a contact count, and the free-sign enthalpic fit gives the H-bond terms
  negative weights. For A.3 step 2 this means: an enthalpy-only energy loses nothing measurable at
  the single-pose level, but what survives of it is `fa_atr`; `fa_sol` and the H-bond terms carry
  the 0.02 pK that distinguishes the energy from a contact count. The weights were refitted per
  set, as decided; the default weights on the reduced sets were not evaluated.
- **Aggregations and pools.** The mean of the 10 best and the filtered mean are no better than
  the best pose in MAE (1.51–1.52 vs 1.49); the std runs change nothing. On all complexes without a
  split the filtered mean over the near-native ensemble of the std runs has the highest Pearson r
  (0.47 vs 0.45 for the best pose) — the only hint that an ensemble average carries information
  the single best pose does not, the question of A.3 step 2. The direct test of the distribution
  hypothesis (§8.2) is negative on these samples.
- **Label sets.** Ki labels are harder than Kd (constant 1.64 vs 1.47 pK) and the models gain
  the same 0.03–0.04 on both halves; IC50 has the tightest distribution (constant 1.24) and the
  largest gain of the calibrated score over the constant (−0.13), with size again equal to the
  energy.
- **Caveats.** PDBbind's label noise (different assays and laboratories) bounds the attainable
  MAE well above zero, but not at 1.5 pK; one set of exact labels, inequalities dropped; the HAC
  and CleanSplit test sets are small (271 / 151, intervals of ±0.13 to ±0.2 pK) and their
  calibration sets smaller (103 / 513); the split decides the number, so cross-paper comparisons
  need the same split; the size baseline is a property of PDBbind (S7 to-do); no clustering, no
  ensemble estimator (A.3 step 2 open).

## 8. Diagnostics (2026-10-22): the missed tails, and the pose-energy distribution as a signal

Source: `affinity.diagnostics` → `data/figures/affinity/diagnostics.md` and
`data/affinity/shape_statistics.parquet` (`uv run python -m affinity.diagnostics`). Two
questions raised by the headline figures: why is no complex predicted below pK 4, and does the
*distribution* of the pose energies, rather than their minimum, carry the affinity signal — the
hypothesis being that strong binders populate their top basin densely while weak binders sample
a flatter, worse region?

### 8.1 The missed tails are regression to the mean

Headline cell (Kd + Ki, `apo_relax` · `perturb`, best pose, LP-PDBBind test complexes, l1 fits);
`sd_ratio` = sd(prediction) / sd(label), `slope_pred_on_label` the least-squares slope of the
prediction on the label (≈ r² for a linear predictor), deciles of the experimental pK:

| predictor | sd_label | sd_pred | sd_ratio | r | slope_pred_on_label | mean_pred_lowest_decile | mean_pred_highest_decile | mae_lowest_decile | mae_middle_deciles | mae_highest_decile | n | label_q10 | label_q90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constant | 1.85 | 0.00 | 0.00 | nan | nan | 6.10 | 6.10 | 3.05 | 0.66 | 3.37 | 1874 | 3.91 | 8.74 |
| unmodified | 1.85 | 0.91 | 0.49 | 0.31 | 0.15 | 5.48 | 6.62 | 2.43 | 0.91 | 2.86 | 1874 | 3.91 | 8.74 |
| reweight | 1.85 | 0.98 | 0.53 | 0.37 | 0.20 | 5.19 | 6.72 | 2.15 | 0.94 | 2.78 | 1874 | 3.91 | 8.74 |
| size | 1.85 | 0.84 | 0.45 | 0.42 | 0.19 | 5.07 | 6.44 | 2.02 | 0.93 | 3.03 | 1874 | 3.91 | 8.74 |
| reweight_size | 1.85 | 1.04 | 0.56 | 0.43 | 0.24 | 4.84 | 6.64 | 1.79 | 1.00 | 2.84 | 1874 | 3.91 | 8.74 |

The predictions spread 45–56 % as much as the labels and move 0.15–0.24 pK per pK of label.
The lowest decile (pK < 3.9) is predicted at 4.8–5.5, the highest (pK > 8.7) at 6.4–6.7; the
MAE is 1.8–2.4 and 2.8–3.0 pK in the tails against 0.9–1.0 in the four middle deciles, where
the constant predictor itself reaches 0.66. A prediction below pK 4 would need an input two
standard deviations beyond the typical one, and mM binders do not produce such a best-pose
energy: their minimum interface delta lies in the same range as that of µM binders. No
calibration or loss change moves this; a slope of 0.6 needs r ≈ 0.8. The size model has the
best lowest-decile MAE (1.79 with the terms), so the mM tail is to a large part a small-ligand
tail.

### 8.2 The pose-energy distribution carries no signal beyond the minimum and the size

Per docking run of `apo_relax` · `perturb` (6,708 labelled complete complexes, no split):
`e_min` the best interface delta, `e_10` / `e_med` the 10th-best / median pose, `gap10` /
`gap_med` their distance to the minimum, `n_within2` / `n_within5` the poses within 2 / 5 REU of
the minimum, `hit_frac` the share of poses within 2 Å of the crystal ligand, `F_kT1` / `F_kT3`
the log-sum-exp free energy −kT log Σ exp(−E/kT) at kT = 1 / 3 REU (Paper 2's estimator S1),
`S_kT1` / `S_kT3` = F − e_min (≤ 0; closer to 0 = fewer poses near the minimum). Spearman ρ
with pK, with the heavy-atom count, and partial ρ with pK after regressing both on the
heavy-atom count, and on the heavy-atom count and `e_min`:

| statistic | rho_pk | rho_heavy_atoms | partial_rho_pk_given_heavy | partial_rho_pk_given_heavy_and_e_min |
|---|---|---|---|---|
| e_min | -0.425 | -0.407 | -0.284 | -0.003 |
| e_10 | -0.333 | -0.261 | -0.245 | -0.011 |
| e_med | -0.132 | -0.074 | -0.117 | 0.036 |
| gap10 | 0.308 | 0.389 | 0.153 | -0.011 |
| gap_med | 0.399 | 0.413 | 0.252 | 0.036 |
| n_within2 | -0.245 | -0.318 | -0.114 | -0.026 |
| n_within5 | -0.372 | -0.412 | -0.216 | -0.070 |
| hit_frac | -0.107 | -0.562 | 0.130 | 0.033 |
| F_kT1 | -0.407 | -0.372 | -0.276 | 0.027 |
| F_kT3 | -0.313 | -0.259 | -0.218 | 0.042 |
| S_kT1 | 0.293 | 0.361 | 0.158 | 0.027 |
| S_kT3 | 0.391 | 0.423 | 0.244 | 0.042 |
| n_heavy | 0.453 | 1.000 | -0.020 | 0.013 |

Medians for weak (pK < 5) and strong (pK > 8) binders within quintiles of `e_min` — the matched
comparison:

| e_min_bin | n_weak | n_strong | gap10_weak | gap10_strong | n_within2_weak | n_within2_strong | hit_frac_weak | hit_frac_strong | S_kT3_weak | S_kT3_strong |
|---|---|---|---|---|---|---|---|---|---|---|
| -36 … -18 REU | 75 | 554 | 5.00 | 7.09 | 3.00 | 3.00 | 0.05 | 0.02 | -6.68 | -5.75 |
| -18 … -15 REU | 221 | 329 | 3.72 | 3.87 | 4.00 | 4.00 | 0.05 | 0.02 | -9.21 | -8.68 |
| -15 … -12 REU | 377 | 201 | 2.51 | 2.75 | 6.00 | 5.00 | 0.04 | 0.02 | -10.67 | -9.94 |
| -12 … -10 REU | 498 | 151 | 2.08 | 2.28 | 9.00 | 8.00 | 0.04 | 0.01 | -11.55 | -11.25 |
| -10 … -0 REU | 629 | 100 | 1.71 | 1.97 | 13.00 | 10.00 | 0.02 | 0.02 | -12.34 | -11.95 |

Every statistic correlates with pK at |ρ| 0.1–0.4, but as strongly with the heavy-atom count,
and after conditioning on the heavy-atom count and the minimum energy the partial correlations
lie within ±0.07. The signs are the opposite of the hypothesis: strong binders have *larger*
gaps between their best pose and the rest and *fewer* poses within 2–5 REU of the minimum,
because the whole distribution scales with the magnitude of the energies — a scale effect of
`e_min` and the size, not an independent signal. At matched `e_min`, weak and strong binders
have the same gap, the same number of poses near the minimum and the same entropy-like term,
and the strong ones have a lower hit fraction (0.02 vs 0.04–0.05: they are the large ligands
that `apo_relax` · `perturb` re-docks less often). The log-sum-exp free energies track `e_min`
(partial ρ 0.03–0.04).

### 8.3 Consequences for A.3 step 2

The hypothesis is not refuted, but these samples cannot test it, and step 2 would reproduce
this null result with more machinery unless it changes three things:

- **The samples are catchment, not population.** A 5 Å perturbation followed by full
  minimisation returns which basin a start falls into (the initialisation dependence of S3),
  not how often a thermal ensemble visits it. Populations from this sampler measure the
  funnel's catchment in start space. Step 2 needs an unbiased or thermal sampler (Appendix B run
  A, Paper 2's C2) or the sampler-bias correction of its own specification.
- **Energy-space spread is the wrong coordinate.** A deep wide basin and a deep narrow one look
  alike in a histogram of 300 energies. The width is geometric — the RMSD or torsion spread of the
  poses that sit near the minimum — and needs pairwise ligand RMSDs per run (what the deleted
  cluster cache held; recomputable with `docking.ligand_rmsd`). *Done as step 2a on 2026-10-22:*
  `affinity.basins` computes them for every perturb run and clusters the poses into basins
  ([basins.md](basins.md)). *Tested 2026-10-23* (`affinity.basin_test`, [basins.md](basins.md)
  §9): the geometric statistics give the same null for population and width (partial ρ within
  ±0.08 for the best and the native basin, the population-weighted log-sum-exp worse than the
  minimum) and one weak positive — the number of basins of a run, strongest at a 3 Å cutoff:
  partial ρ −0.18 with pK given size, minimum and hit count, −0.026 to −0.053 pK of MAE beyond
  the reweighting + size on the three splits (basins.md §9.6).
- **Every spread statistic scales with |e_min| and the ligand size.** Step 2 must normalise per
  complex (z-scored energies as in the degeneracy analysis) or condition on the minimum and the
  size, and report the partial gain, not the raw correlation.

## 9. Threshold classifiers — the fourth predictor family (2026-10-23, `affinity.ordinal`)

Source: `affinity/ordinal.py` → `data/affinity/ordinal/{results.csv, auc.csv, predictions.parquet,
config.json}` and the tables in `data/figures/affinity/ordinal.md` (`uv run python -m affinity.ordinal`,
3 min). Idea (Paul, 2026-10-23): instead of regressing pK, train one binary classifier per threshold
and read the affinity off the stack of classifiers.

**Setup.** For every threshold t = 3 … 10 an L2-regularised logistic regression (C = 1, features
standardised on the training complexes) predicts P(pK ≥ t); the eight probabilities are made
monotone in t (running minimum), anchored at P = 1 for pK 2 and P = 0 for pK 11 and linearly
interpolated, which gives a predictive distribution per complex. Its **median** is the point
prediction and is evaluated exactly like every other predictor (MAE, paired ΔMAE on the same
bootstrap resamples, Pearson r); its mean is reported as well; its 5th percentile is a
probabilistic 95 % lower bound (`pd`) evaluated like the conformal bound (coverage, slack,
certified share). Two model forms: **free slopes** (one classifier per threshold, the Frank–Hall
decomposition of ordinal regression) and the **proportional-odds** model with one shared direction
and eight intercepts (statsmodels `OrderedModel`). Feature sets: the seven terms + heavy-atom count
(headline), the terms alone, the size alone, the interface delta alone. The references are the l1
regressions of §3 refitted on the same complexes. Per threshold the test AUC and the expected
calibration error (ten probability bins) are reported.

**Results (Kd + Ki, `apo_relax` · `perturb`, best pose; MAE in pK, ΔMAE to the reweighting + size).**

| test set | reweighted + size (l1) | threshold classifiers, median | ΔMAE [95 % CI] | distribution mean | proportional odds, median |
|---|---|---|---|---|---|
| LP-PDBBind (n = 1,874) | 1.448 | 1.433 | −0.015 [−0.023, −0.007] | 1.409 | 1.434 |
| CASF-2016 core (HAC, n = 271) | 1.370 | 1.356 | −0.014 [−0.037, +0.007] | 1.368 | 1.359 |
| CleanSplit (n = 151) | 1.454 | 1.412 | −0.042 [−0.077, −0.008] | 1.441 | 1.437 |
| CASF core outside LP-PDBBind train + val (n = 109) | 1.429 | 1.363 | −0.066 [−0.105, −0.027] | 1.364 | 1.384 |

**With the 3 Å basin count as an eighth feature** (`terms_size_basins`, the count of §9 of
[basins.md](basins.md)): median MAE 1.424 on LP-PDBBind (−0.024 [−0.036, −0.013] to the reweighting +
size; −0.009 [−0.018, +0.000] to the classifiers without the count), 1.308 on the CASF core (−0.062
[−0.093, −0.031]; −0.048 to the classifiers without it), 1.365 on CleanSplit (−0.089 [−0.137, −0.043];
−0.047), 1.337 on the CASF core outside LP-PDBBind training (−0.092 [−0.151, −0.034]); Pearson r 0.438 /
0.661 / 0.699; AUC per threshold 0.01 higher throughout. The two additions, the ordinal fit and the
basin count, stack.

Pearson r is otherwise unchanged (0.427 vs 0.429 on LP-PDBBind, 0.63 vs 0.63 on the CASF core). The
ablations locate the gain: the classifiers on the interface delta alone (1.494) or the size alone
(1.451) equal their linear calibrations, so the non-linear link adds nothing; the free-slope and the
shared-slope models agree to 0.001 on LP-PDBBind, so threshold-specific weights add nothing either;
what is left is the ordinal likelihood fitting the direction of the seven terms + size to separate
the thresholds rather than to minimise the absolute error, worth 0.015 pK on the large split and
0.04–0.07 on the small ones.

**The lower bound.** The 5th percentile of the distribution over-covers (95–98 %) and sits 2.6–2.7
pK below the median; it certifies a 10 µM binder for 5 % of the LP-PDBBind test complexes against
14 % for the conformal bound of the regression, but for 9 % against 6–8 % on the CASF core and
CleanSplit. The classifiers' probabilities are well calibrated on the CASF core and CleanSplit (ECE
≤ 0.09) and drift on LP-PDBBind at the middle thresholds (ECE 0.12–0.16 at pK 5–7: the test
complexes are more often above pK 5 than the training complexes, 80 % against the predicted 68 %),
a property of that split's label shift rather than of the model.

**Where the energy discriminates** (test AUC of P(pK ≥ t), terms + size, free slopes):

| threshold t | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|
| LP-PDBBind | 0.87 | 0.83 | 0.78 | 0.71 | 0.64 | 0.66 | 0.68 | 0.67 |
| CASF-2016 core | 0.90 | 0.85 | 0.83 | 0.79 | 0.81 | 0.83 | 0.80 | 0.80 |
| CleanSplit | 0.89 | 0.87 | 0.84 | 0.80 | 0.86 | 0.82 | 0.86 | 0.82 |

On LP-PDBBind the discrimination is at the weak end: telling a complex below pK 3 or 4 from the
rest works (0.87 / 0.83, mostly small ligands), telling a µM from a nM binder does not (0.64 at
pK 7). The size alone reaches 0.83 / 0.82 at pK 3 / 4 and 0.65–0.70 above pK 7; the interface delta
alone 0.78 / 0.74 and 0.60–0.64. The smaller test sets sit higher at every threshold, as their
Pearson r does.

**Reading.** The threshold stack is a small but consistent improvement over the regression on the
same inputs, and a more useful output: a calibrated probability of passing a threshold and a
distribution per complex instead of a point. It does not move the information limit: the median
still clusters around the base rate, the slope of the prediction on the label stays near 0.2, and
the AUC curve says the same as the MAE — the energy and the size separate weak from very weak
binders and little else.

---

## 10. The size-matched pair test (2026-12-18, `affinity.matched_pairs`)

Every result above is reported against a **ligand-size baseline**, and on the headline cell that
baseline is as good as anything built from the energy (1.46 against 1.45–1.49). Sections 6–9
treated that as one approach among several. It is not: it is a statement about what the benchmark
can measure at all, and this section tests it directly.

### 10.1 Why a matched design and not a partial correlation

All seven interface terms are **extensive** — they grow with the number of atoms in contact — so
the ligand's heavy-atom count cannot be separated from "quality of chemistry" inside the feature
vector. Across the seven terms, a term's correlation with pK is almost exactly its correlation
with ligand size (ρ = 0.93, r = 0.96 over the seven), and the three terms that are not size-coupled
(`fa_elec`, `fa_pair`, `hbond_bb_sc`) are precisely the three that carry no signal:

| term | r with pK | r with heavy atoms |
|---|---|---|
| `fa_atr` | −0.482 | −0.651 |
| `fa_rep` | +0.350 | +0.441 |
| `fa_sol` | +0.171 | +0.314 |
| `hbond_sc` | +0.134 | +0.272 |
| `hbond_bb_sc` | −0.152 | −0.126 |
| `fa_pair` | +0.051 | +0.047 |
| `fa_elec` | +0.031 | +0.087 |

The partial correlations of §8.2 subtract the size contribution linearly, which is the assumption
in doubt. The pair test removes the size axis from the **data** instead: it compares only
complexes whose ligands have the same number of heavy atoms, and asks a binary question with a
chance baseline of 50 %.

> Given two complexes whose ligands have the same heavy-atom count, one of which binds more
> tightly, does the score order them correctly?

No calibration, scale or intercept enters it, and a predictor cannot score by learning the mean
affinity of a size class, because both members of a pair share it.

**Protein identity is deliberately not matched.** The models never see the receptor sequence, so
the only confound that needs removing is the one that is in the features. A within-target variant
was built first and dropped: it answers the narrower lead-optimisation question, costs ~94 % of the
pairs (88 target groups instead of 1,874 complexes) and is dominated by a few congeneric series —
the largest single target supplied 41 % of its pairs.

**Uncertainty is bootstrapped over complexes, not pairs.** A complex belongs to many pairs, so
resampling pairs understates the interval badly; under a resample a pair's weight is the product
of its two members' counts. On the within-target variant this correction moved the interval on the
unmodified score from ±2.8 points to [49.1, 62.5].

### 10.2 Result — headline cell, `kdki`, `apo_relax` · `perturb`, best pose, l1

Accuracy in percent [95 % CI]; `all` = every pair of the evaluation set, `matched` = identical
heavy-atom count. Restricted to pairs that differ by more than 1 pK (a tenfold difference in Kd;
median |ΔpK| of the matched pairs 2.24).

| | LP-PDBBind test (n = 1,874) | | CASF-2016 core (n = 271) | |
|---|---|---|---|---|
| | all (1,225,069 pairs) | matched (39,274) | all (27,386) | matched (759) |
| ligand size | 67.7 [65.9, 69.6] | **50.0** | 74.2 [70.3, 77.9] | **50.0** |
| interface delta | 62.2 [60.3, 63.8] | 52.0 [49.6, 54.4] | 72.1 [67.9, 76.0] | 63.9 [56.1, 71.9] |
| reweighting | 65.3 [63.3, 67.2] | 52.1 [49.6, 54.5] | 78.2 [74.9, 81.2] | 65.2 [57.3, 73.1] |
| reweighting + size | 67.8 [65.9, 69.6] | 52.7 [50.3, 55.1] | 77.9 [74.5, 80.9] | 64.2 [55.2, 72.5] |

On the broad LP-PDBBind test set the best model scores **67.8 %** over all pairs and the ligand's
heavy-atom count scores **67.7 %**. The model is not beating the shortcut, it *is* the shortcut.
Hold size fixed and everything collapses to 52–53 %, on pairs that differ by a factor of 170 in
Kd. The unmodified interface delta's interval includes 50.

The other evaluation sets sit between: CleanSplit test (n = 151, 237 matched pairs) 58.6 / 62.4 /
59.1 for score / reweighting / reweighting + size, CASF core outside the LP-PDBBind training and
calibration sets (n = 109, 142 matched pairs) 58.5 / 59.2 / 54.9.

### 10.3 How dominant is the shortcut in the data?

All 22,463,687 pairs of the 6,708 labelled complexes, no split. `size_concordance` is the pairwise
accuracy a model reaches by learning nothing but the heavy-atom count.

| | share of all pairs | size_concordance |
|---|---|---|
| all pairs | 100 % | **65.6 %** |
| identical heavy-atom count | **2.87 %** | 50.0 % |
| within 1 atom | 8.5 % | 51.1 % |
| within 2 atoms | 14.1 % | 51.9 % |
| within 3 atoms | 19.5 % | 52.6 % |
| within 5 atoms | 29.9 % | 54.1 % |

**This is the core fact.** Roughly 97 % of the pairwise training signal rewards ligand size, and
under 3 % of it is neutral to size and therefore able to punish the shortcut. A learner minimising
a loss over these pairs will take the size axis, and the counterexamples are too few to pull it
off. The contrast *exists* in the data — 78 % of the pK variance survives at fixed atom count —
but it has almost no weight.

### 10.4 The CASF contrast, and what does not explain it

The matched-size accuracy is 52 % on the broad LP-PDBBind test set and 60–65 % on every
CASF-core evaluation. Three controls on the LP-PDBBind test set (one-off, reproducible with
`affinity.matched_pairs.pair_accuracy` on a filtered frame):

- **Not sample size.** 40 random 271-complex subsets — the size of a CASF-core evaluation — give
  a mean matched accuracy of 51.8 % for the interface delta, range 46.4–57.6 %. The CASF-core
  value of 63.9 % lies outside that range.
- **Not structure resolution**, which runs the other way: 0–1.8 Å 45.4 % [42.3, 48.2] (below
  chance, unexplained), 1.8–2.0 Å 51.8 %, 2.0–2.5 Å 62.2 % [56.5, 67.2].
- **Not the publication era**: 51–54 % in every year band. By measurement type, Kd 53.9 % and
  Ki 49.2 %.

**Reading (interpretation).** What distinguishes the CASF core is its construction — about five
ligands per target chosen to span at least four log units of affinity — so its matched-size pairs
are largely *within target* and deliberately spread in potency. That is the design under which the
energy function discriminates and the atom count cannot. It is the same message as §6.6 and §9
reaching higher numbers on the curated sets, now in a form that does not depend on calibration.
The 45.4 % at high resolution is not understood and should not be built on.

### 10.5 How to run

```bash
uv run python -m affinity.matched_pairs        # ~20 s
```

→ `data/affinity/matched_pairs/{results.csv, shortcut.csv, config.json}` and the tables in
`data/figures/affinity/matched_pairs.md`. Options: `--label-set`, `--pool`, `--aggregation`,
`--loss`, `--tolerances 0 2`, `--min-dpk 0 1`, `--n-boot`.

---

## 11. Conclusion for Track 3, and the outlook

### 11.1 What the track establishes

1. **The interface delta does not predict binding affinity in absolute terms.** 1.49 pK against a
   constant predictor's 1.56 on the headline cell; a reweighting of the seven terms reaches
   1.45–1.46 and threshold classifiers 1.43.
2. **Almost all of that is ligand size.** The heavy-atom count alone reaches 1.46 pK and 67.7 %
   pairwise accuracy, against the best model's 1.45 and 67.8 %. At matched size the models fall
   to 52–53 % on the broad test set.
3. **The benchmark, not only the method, is responsible.** 97 % of PDBbind's pairwise signal
   rewards the atom count and under 3 % is neutral to it, so the shortcut is what a learner is
   paid to find. On the one evaluation set built to balance potency within a target — the
   CASF-2016 core — the ordering flips and the energy discriminates at matched size (64 %).

**The conclusion for future work is that the dataset has to change before the method does.**
Training a binding-affinity model on PDBbind alone optimises an atom counter, and no reweighting,
tree, threshold stack or network changes that, because the loss is dominated by pairs in which
size and affinity agree. What is needed is potency variation at fixed size, at volume and under
consistent assay conditions — which is what large-scale assay collections (ChEMBL, PubChem
BioAssay) hold and what PDBbind, with 6,708 labelled complexes over 3,783 targets, 77 % of which
contribute a single complex and none of which contributes a measured non-binder, cannot supply.

### 11.2 Outlook — affinity as the objective makes structural correctness optional

Using assay data for a structure-based model appears to require solving the pose problem first,
since the measurement has no structure attached. The results of this track suggest it does not.

**The correct pose is not the better predictor.** On the headline cell the best *hit* — the oracle
pose that perfect ranking would select — predicts pK with MAE 1.536 and r 0.280 (n = 1,718, the
complexes that have a hit), against 1.492 and r 0.308 for the lowest-energy pose over all 1,874.
Solving the ranking failure of Track 2 would buy nothing here. The pose that the score picks
carries at least as much affinity information as the pose that is right.

If affinity is the training objective, structural correctness therefore need not be a quality
gate. One can generate an ensemble, aggregate over it and lose nothing measurable — which unlocks
assay data without first answering the structural-correctness question for every compound. Track 1
supports the premise from the other side: a pose within 2 Å is present in 88.5 % of
`apo_relax · perturb` runs even though the score puts it first in only 53.1 %, so a meaningful
structure is *among* the samples with high probability even when it cannot be identified.

Two limits on that outlook, both measured here:

- **Fixed aggregations gain nothing.** Mean over the poses with a negative interface delta gives
  1.519 and the mean of the best ten 1.511, both worse than the single best pose (1.492); the
  pose-energy distribution statistics of §8.2 carry partial ρ within ±0.07 given size and
  minimum. A *learned* set-level model over the full pose ensemble is a different object and is
  untested here, but hand-designed summaries of a fixed linear score have come up empty.
- **The shortcut survives the ensemble.** The location of a run's energy distribution scales with
  ligand size exactly as its minimum does, so an ensemble model trained on PDBbind would find the
  same shortcut waiting. The ensemble question and the dataset question are independent, and the
  dataset is the binding constraint on both.

### 11.3 The question this opens

Dropping the pose-correctness gate raises an old question in the docking literature that this
project does not answer and cannot answer with its present data: **can docking discard non-binders,
or does it force every ligand into a position that looks good?**

Nothing in this corpus bears on it, because PDBbind contains no non-binders — every complex here
is a crystallised binder, and the sampler was never asked to fail. The concern is concrete: the
protocol optimises each ligand into the pocket and reports the best of 300 trajectories, a
procedure with no mechanism for returning "this does not bind". If the energy of the best pose is
systematically good for true non-binders as well, an affinity model trained on docked ensembles
would be overconfident in exactly the regime that matters for screening. Any use of assay data
along the lines of §11.2 has to measure this first, on complexes with measured inactives — it is a
prerequisite for the proposal, not a detail of it.
