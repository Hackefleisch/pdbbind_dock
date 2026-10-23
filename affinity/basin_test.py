"""
affinity.basin_test
-------------------
The test of A.3 step 2a (S7's to-do, decided 2026-10-22): do the **basin statistics** of a
docking run carry affinity information beyond the minimum interface delta and the ligand size?
Input: the basin tables of :mod:`affinity.basins` (``runs.parquet``, ``basins.parquet``), the
labels and the feature cache of the affinity grid. Two parts, per pool (the perturb run of a
receptor state) and per cutoff (1 Å, 2 Å):

1. **The partial-correlation protocol** of affinity.md §8.2 on all labelled complete complexes
   (no split, no fit): for every statistic its Spearman ρ with pK and with the heavy-atom count,
   and the partial ρ with pK after regressing both on the heavy-atom count, on the heavy-atom
   count and the run minimum ``e_min``, and additionally on the number of hits (the pose-
   correctness confounder); plus the matched weak (pK < 5) / strong (pK > 8) medians within
   quintiles of ``e_min``.
2. **The affinity grid with basin features**: on the three splits of S7 (train → point fit,
   val → conformal slack, test / CASF core → evaluation; l1 and l2 fits) the constant, the
   calibrated interface delta, the size and the reweighting + size as references, then the basin
   statistics alone, added to the interface delta, added to the reweighting + size, the basin-
   weighted log-sum-exp estimators calibrated alone (as replacements for the minimum), and the
   oracle version with the native-basin statistics. MAE with bootstrap intervals, the paired
   ΔMAE to the calibrated interface delta, to the constant and to the reweighting + size, the
   95 % lower bounds.

Statistics (per run × cutoff; ``WIDTH_FALLBACK`` = cutoff / 2 stands in for the undefined width
of a singleton basin, close to the median width of the populated basins at both cutoffs):

prediction-time (``RUN_STATS``)
    ``n_basins``, ``n_singletons``, ``n_eff`` (exp of the population entropy), ``pop_entropy``,
    ``n_basins_within2`` / ``within5`` (founder within 2 / 5 REU of the minimum),
    ``best_population``, ``best_population_frac``, ``best_width_mean``, ``best_width_max``,
    ``best_singleton`` (flag), ``largest_population``, ``largest_is_best``.
log-sum-exp estimators (``LSE_STATS``, kT = 1 and 3 REU, E_b = founder interface delta)
    ``F_basin_kT``  −kT log Σ_b exp(−E_b/kT) over the basins (each minimum once);
    ``F_pop_kT``    weight = population n_b (Paper 2's S2, catchment as degeneracy);
    ``F_logpop_kT`` weight = ln(1 + n_b);
    ``F_width_kT``  weight = width_mean of the basin (S3; fallback for singletons);
    and ``S_*`` = F − e_min (≤ 0 for the unweighted version; the entropy-like part).
oracle (``NATIVE_STATS``; the crystal pose is needed to know them)
    ``native_population`` (0 when the run has no native basin), ``native_width_mean``,
    ``native_gap`` (the run's largest founder gap when there is none), ``native_basin`` (its
    index; the number of basins when there is none), ``n_native_basins``, ``native_hits_frac``,
    ``n_hits``, ``hit_frac``.

Outputs: ``<AFFINITY_DIR>/basin_test/`` (``basin_features.parquet``, ``correlations.csv``,
``matched.csv``, ``grid_results.csv``, ``grid_predictions.parquet``, ``config.json``) and the
tables in ``<OUTPUT_DIR>/affinity/basin_test.md``.

Usage::

    uv run python -m affinity.basin_test                                  # three perturb pools, 1 and 2 Å, three splits
    uv run python -m affinity.basin_test --pool apo_relax_docking_perturb --cutoffs 2 --split lppdbbind
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

from docking_analysis.constants import AFFINITY_DIR, BASINS_DIR, OUTPUT_DIR

from .data import FEATURE_COLS, FEATURES_PATH, HEADLINE_AGG, HEADLINE_POOL, LABEL_SETS, SPLIT_SCHEMES, assign_split, casf_core_ids, complex_info, load_labels
from .diagnostics import _partial_spearman
from .evaluate import MIN_N, conformal_slack, evaluate, frame_markdown
from .models import LOWER_TAU, Linear, fit_ols, fit_quantile

SCHEMA = 1
POOLS = ("apo_relax_docking_perturb", "relax_docking_perturb", "crystal_docking_perturb")
CUTOFFS = (1.0, 2.0)
KTS = (1.0, 3.0)
RUN_STATS = ["n_basins", "n_singletons", "n_eff", "pop_entropy", "n_basins_within2", "n_basins_within5", "best_population",
             "best_population_frac", "best_width_mean", "best_width_max", "best_singleton", "largest_population", "largest_is_best"]
LSE_KINDS = ("basin", "pop", "logpop", "width")
LSE_STATS = [f"{p}_{k}_kT{kt:g}" for k in LSE_KINDS for kt in KTS for p in ("F", "S")]
NATIVE_STATS = ["native_population", "native_width_mean", "native_gap", "native_basin", "n_native_basins", "native_hits_frac", "n_hits", "hit_frac"]
CONTROLS = ["e_min", "n_heavy"]
BASIN_GROUP = ["n_basins", "n_eff", "n_basins_within2", "n_basins_within5", "best_population", "best_width_mean", "best_singleton",
               "largest_population", "largest_is_best", "S_pop_kT3", "S_width_kT3"]        # the prediction-time feature group of the grid
NATIVE_GROUP = ["native_population", "native_width_mean", "native_gap", "native_basin", "n_native_basins"]
LOSSES = ("l1", "l2")
MATCHED_STATS = ["best_population", "best_width_mean", "n_basins", "n_basins_within5", "n_eff", "S_pop_kT3", "S_width_kT3"]


def width_fallback(cutoff: float) -> float:
    return cutoff / 2


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------
def lse_statistics(basins: pd.DataFrame, cutoff: float, kts=KTS) -> pd.DataFrame:
    """Per (pdb, protocol): the log-sum-exp free energies over the basins for every weighting
    and kT, as F (absolute, REU) and S = F − e_min. ``basins`` holds one cutoff."""
    keys = ["pdb", "protocol"]
    g = basins.groupby(keys, sort=False, observed=True)
    e_min = g["founder_score"].min().rename("e_min")
    gap = basins["gap"].to_numpy(np.float64)
    w = {"basin": np.ones(len(basins)), "pop": basins["population"].to_numpy(np.float64),
         "logpop": np.log1p(basins["population"].to_numpy(np.float64)),
         "width": basins["width_mean"].fillna(width_fallback(cutoff)).to_numpy(np.float64)}
    out = pd.DataFrame(e_min)
    for kt in kts:
        b = np.exp(-gap / kt)
        for k, wk in w.items():
            s = pd.Series(wk * b, index=basins.index).groupby([basins["pdb"], basins["protocol"]], sort=False, observed=True).sum()
            S = -kt * np.log(s.reindex(out.index).to_numpy())
            out[f"S_{k}_kT{kt:g}"] = S
            out[f"F_{k}_kT{kt:g}"] = S + out["e_min"].to_numpy()
    return out.reset_index()


def build_basin_features(pools=POOLS, cutoffs=CUTOFFS, base: Path = BASINS_DIR, log=print) -> pd.DataFrame:
    """One row per PDBbind complex × pool × cutoff with the run, LSE and native statistics."""
    runs = pd.read_parquet(base / "runs.parquet")
    runs = runs[(runs["set"] == "pdbbind") & runs["protocol"].isin(pools) & runs["cutoff"].isin(cutoffs)]
    cols = ["set", "pdb", "protocol", "cutoff", "founder_score", "gap", "population", "width_mean"]
    bas = pq.read_table(base / "basins.parquet", columns=cols, filters=[("set", "=", "pdbbind"), ("protocol", "in", list(pools))]).to_pandas()
    parts = []
    for c in cutoffs:
        r = runs[runs["cutoff"] == c].copy()
        fb = width_fallback(c)
        r["best_singleton"] = (r["best_population"] == 1).astype(int)
        r["best_width_mean"] = r["best_width_mean"].fillna(fb)
        r["best_width_max"] = r["best_width_max"].fillna(fb)
        r["largest_is_best"] = r["largest_is_best"].astype(int)
        r["hit_frac"] = r["n_hits"] / r["n_clustered"]
        lse = lse_statistics(bas[bas["cutoff"] == c], c)
        r = r.merge(lse.drop(columns="e_min"), on=["pdb", "protocol"], how="left")
        # the largest founder gap of the run stands in for a missing native basin
        gmax = bas[bas["cutoff"] == c].groupby(["pdb", "protocol"], observed=True)["gap"].max().rename("gap_max").reset_index()
        r = r.merge(gmax, on=["pdb", "protocol"], how="left")
        none = (r["native_basin"] < 0).to_numpy()
        r.loc[none, "native_population"] = 0
        r["native_width_mean"] = r["native_width_mean"].fillna(fb)
        r.loc[none, "native_basin"] = r.loc[none, "n_basins"].to_numpy()
        r.loc[none, "native_gap"] = r.loc[none, "gap_max"].to_numpy()
        parts.append(r)
        log(f"basin features: cutoff {c:g} Å: {len(r):,} runs, {int(none.sum()):,} without a native basin")
    f = pd.concat(parts, ignore_index=True)
    keep = ["pdb", "protocol", "cutoff", "e_min", "n_heavy", "n_clustered"] + RUN_STATS + LSE_STATS + NATIVE_STATS + ["gap_max"]
    return f[keep].rename(columns={"protocol": "pool"})


# ---------------------------------------------------------------------------
# 1. the correlation protocol
# ---------------------------------------------------------------------------
def correlations(t: pd.DataFrame, stats: list[str]) -> pd.DataFrame:
    y, h, e, nh = (t[c].to_numpy(float) for c in ("pk", "n_heavy", "e_min", "n_hits"))
    rows = []
    for c in stats:
        a = t[c].to_numpy(float)
        if np.ptp(a) == 0:
            continue
        rows.append({"statistic": c, "rho_pk": spearmanr(a, y).statistic, "rho_heavy_atoms": spearmanr(a, h).statistic,
                     "rho_e_min": spearmanr(a, e).statistic, "rho_n_hits": spearmanr(a, nh).statistic,
                     "partial_rho_pk_given_heavy": _partial_spearman(a, y, h[:, None]),
                     "partial_rho_pk_given_heavy_and_e_min": _partial_spearman(a, y, np.column_stack([h, e])),
                     "partial_rho_pk_given_heavy_e_min_n_hits": _partial_spearman(a, y, np.column_stack([h, e, nh]))})
    return pd.DataFrame(rows)


def matched_table(t: pd.DataFrame, stats=MATCHED_STATS, weak: float = 5.0, strong: float = 8.0, n_bins: int = 5) -> pd.DataFrame:
    q = pd.qcut(t["e_min"], n_bins, labels=False)
    rows = []
    for i in range(n_bins):
        b = t[q == i]
        w, s = b[b["pk"] < weak], b[b["pk"] > strong]
        row = {"e_min_bin": f"{b['e_min'].min():.0f} … {b['e_min'].max():.0f} REU", "n_weak": len(w), "n_strong": len(s)}
        for c in stats:
            row[f"{c}_weak"], row[f"{c}_strong"] = w[c].median(), s[c].median()
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. the grid with basin features
# ---------------------------------------------------------------------------
def grid_predictors() -> dict[str, list[str]]:
    """Predictor name -> feature columns (prediction-time unless marked oracle)."""
    terms_size = FEATURE_COLS + ["ligand_n_heavy"]
    p = {"constant": [], "unmodified": ["idelta_score"], "size": ["ligand_n_heavy"], "reweight_size": terms_size,
         "basin": BASIN_GROUP, "unmodified_basin": ["idelta_score"] + BASIN_GROUP, "size_basin": ["ligand_n_heavy"] + BASIN_GROUP,
         "reweight_size_basin": terms_size + BASIN_GROUP,
         "size_nbasins": ["ligand_n_heavy", "n_basins"], "reweight_size_nbasins": terms_size + ["n_basins"]}
    for k in LSE_KINDS:
        for kt in KTS:
            p[f"lse_{k}_kT{kt:g}"] = [f"F_{k}_kT{kt:g}"]
    p["reweight_size_lse"] = terms_size + [f"F_{k}_kT3" for k in LSE_KINDS]
    p["oracle_native"] = NATIVE_GROUP
    p["oracle_reweight_size_native"] = terms_size + NATIVE_GROUP
    p["oracle_reweight_size_basin_native"] = terms_size + BASIN_GROUP + NATIVE_GROUP
    return p


PREDICTOR_LABELS = {"constant": "constant (training median / mean)", "unmodified": "unmodified (interface delta, calibrated)",
                    "size": "ligand size (heavy atoms)", "reweight_size": "reweighted + size (reference of the gain)",
                    "basin": "basin statistics alone", "unmodified_basin": "interface delta + basin statistics",
                    "size_basin": "size + basin statistics", "reweight_size_basin": "reweighted + size + basin statistics",
                    "reweight_size_lse": "reweighted + size + the four LSE estimators (kT = 3)",
                    "size_nbasins": "size + number of basins", "reweight_size_nbasins": "reweighted + size + number of basins",
                    "oracle_native": "ORACLE: native-basin statistics alone", "oracle_reweight_size_native": "ORACLE: reweighted + size + native-basin statistics",
                    "oracle_reweight_size_basin_native": "ORACLE: reweighted + size + basin + native-basin statistics"}
for _k, _lab in (("basin", "LSE over basins, unweighted"), ("pop", "LSE over basins, weight = population (S2)"),
                 ("logpop", "LSE over basins, weight = ln(1 + population)"), ("width", "LSE over basins, weight = width (S3)")):
    for _kt in KTS:
        PREDICTOR_LABELS[f"lse_{_k}_kT{_kt:g}"] = f"{_lab}, kT = {_kt:g} REU, calibrated alone"


def fit_linear(name: str, cols: list[str], frame: pd.DataFrame, loss: str = "l2", tau: float | None = None) -> Linear:
    X = frame[cols].to_numpy(np.float64) if cols else np.zeros((len(frame), 0))
    y = frame["pk"].to_numpy(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if tau is not None:
            coef, b = fit_quantile(X, y, tau)
        elif loss == "l1":
            coef, b = fit_quantile(X, y, 0.5)
        else:
            coef, b = fit_ols(X, y)
    return Linear(name, list(cols), coef, b, n_train=len(y), loss=loss, tau=tau)


def run_grid(table: pd.DataFrame, splits, pools, cutoffs, losses=LOSSES, n_boot: int = 2000, seed: int = 0, log=print
             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    preds_def = grid_predictors()
    casf = casf_core_ids()
    results, predictions = [], []
    for split in splits:
        assignment = assign_split(table["pdb"].unique(), split, seed)
        train_ids, cal_ids, test_ids = (set(assignment.index[assignment.eq(k)]) for k in ("train", "val", "test"))
        casf_ids = (casf & set(table["pdb"])) - train_ids - cal_ids
        for pool in pools:
            for c in cutoffs:
                t = table[(table["pool"] == pool) & (table["cutoff"] == c)]
                tr, ca = t[t["pdb"].isin(train_ids)], t[t["pdb"].isin(cal_ids)]
                evals = {"test": t[t["pdb"].isin(test_ids)], "casf_core": t[t["pdb"].isin(casf_ids)]}
                if len(tr) < MIN_N:
                    continue
                models = {(k, loss): fit_linear(k, cols, tr, loss) for k, cols in preds_def.items() for loss in losses}
                qr = {k: fit_linear(k, cols, tr, tau=LOWER_TAU) for k, cols in preds_def.items()}
                slack = {(k, loss): conformal_slack(m.predict(ca), ca["pk"]) for (k, loss), m in models.items()} if len(ca) >= MIN_N else {}
                for ev, frame in evals.items():
                    if len(frame) < MIN_N:
                        continue
                    for loss in losses:
                        p = {k: models[(k, loss)].predict(frame) for k in preds_def}
                        bounds = {k: {"qr": qr[k].predict(frame)} for k in preds_def}
                        if slack:
                            for k in preds_def:
                                bounds[k]["cp"] = p[k] - slack[(k, loss)]
                        s = evaluate(frame["pk"], p, bounds, reference="unmodified", null="constant", n_boot=n_boot, seed=seed)
                        s2 = evaluate(frame["pk"], p, None, reference="reweight_size", null="constant", n_boot=n_boot, seed=seed)
                        ren = {f"d_{m}{suf}": f"d_{m}_vs_rws{suf}" for m in ("mae", "r") for suf in ("", "_lo", "_hi")}
                        s = s.merge(s2[["predictor"] + list(ren)].rename(columns=ren), on="predictor", how="left")
                        for kk, v in (("loss", loss), ("eval_set", ev), ("cutoff", c), ("pool", pool), ("split", split)):
                            s.insert(0, kk, v)
                        s["n_train"], s["n_cal"] = len(tr), len(ca)
                        results.append(s)
                        if ev == "test" and loss == "l1":
                            pr = frame[["pdb", "pk", "ligand_n_heavy", "idelta_score", "n_hits"] + BASIN_GROUP].copy()
                            for k in preds_def:
                                pr[f"pred_{k}"] = p[k]
                            for kk, v in (("cutoff", c), ("pool", pool), ("split", split)):
                                pr.insert(0, kk, v)
                            predictions.append(pr)
                        if ev == "test" and loss == "l1":
                            r = s.set_index("predictor")
                            log(f"  [{split} / {pool} / {c:g} Å] n train {len(tr):,} cal {len(ca):,} test {len(frame):,} (l1 MAE): "
                                + " | ".join(f"{k} {r.loc[k, 'mae']:.3f}" for k in ("constant", "unmodified", "size", "reweight_size", "basin",
                                                                                     "reweight_size_basin", "lse_pop_kT3", "oracle_reweight_size_native")))
    return pd.concat(results, ignore_index=True), pd.concat(predictions, ignore_index=True)


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------
def _ci(r, k, fmt=".2f", sign=False):
    if k not in r or pd.isna(r[k]):
        return "—"
    f = f"+{fmt}" if sign else fmt
    return f"{r[k]:{f}} [{r[f'{k}_lo']:{f}}, {r[f'{k}_hi']:{f}}]"


def grid_markdown(s: pd.DataFrame, order: list[str]) -> str:
    head = ["predictor", "n", "MAE [95 % CI]", "ΔMAE vs unmodified", "ΔMAE vs reweighted + size", "ΔMAE vs constant", "r",
            "conformal LB: slack", "coverage %", "≥ pK 5 %", "≥ pK 6 %"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    t = s.set_index("predictor")
    for k in order:
        if k not in t.index:
            continue
        r = t.loc[k]
        cells = [PREDICTOR_LABELS.get(k, k), str(int(r["n"])), _ci(r, "mae"), "—" if k == "unmodified" else _ci(r, "d_mae", sign=True),
                 "—" if k == "reweight_size" else _ci(r, "d_mae_vs_rws", sign=True), "—" if k == "constant" else _ci(r, "d_mae_null", sign=True),
                 f"{r['r']:.3f}"]
        if "cp_slack" in r and pd.notna(r["cp_slack"]):
            cells += [f"{r['cp_slack']:.2f}", f"{r['cp_coverage']:.1f}", f"{r['cp_cert5']:.1f}", f"{r['cp_cert6']:.1f}"]
        else:
            cells += ["—"] * 4
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


GRID_ORDER = ["constant", "unmodified", "size", "reweight_size", "basin", "unmodified_basin", "size_basin", "reweight_size_basin",
              "size_nbasins", "reweight_size_nbasins",
              "lse_basin_kT1", "lse_basin_kT3", "lse_pop_kT1", "lse_pop_kT3", "lse_logpop_kT3", "lse_width_kT1", "lse_width_kT3", "reweight_size_lse",
              "oracle_native", "oracle_reweight_size_native", "oracle_reweight_size_basin_native"]


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", nargs="+", default=list(POOLS), choices=POOLS)
    ap.add_argument("--cutoffs", nargs="+", type=float, default=list(CUTOFFS))
    ap.add_argument("--split", nargs="+", default=["all"], choices=SPLIT_SCHEMES + ("all",))
    ap.add_argument("--label-set", default="kdki", choices=list(LABEL_SETS))
    ap.add_argument("--loss", nargs="+", default=list(LOSSES), choices=LOSSES)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--basins-dir", type=Path, default=BASINS_DIR)
    ap.add_argument("--out-dir", type=Path, default=AFFINITY_DIR / "basin_test")
    ap.add_argument("--md-out", type=Path, default=OUTPUT_DIR / "affinity" / "basin_test.md")
    ap.add_argument("--skip-grid", action="store_true")
    args = ap.parse_args(argv)
    splits = list(SPLIT_SCHEMES) if "all" in args.split else args.split
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- features -----------------------------------------------------------------------------------
    bf = build_basin_features(tuple(args.pool), tuple(args.cutoffs), args.basins_dir)
    labels = load_labels()
    pk = labels[labels["exact"] & labels["kind"].isin(LABEL_SETS[args.label_set])].set_index("pdb")["pk"]
    info = complex_info("pdbbind").set_index("pdb")["ligand_n_heavy"]
    feats = pd.read_parquet(FEATURES_PATH)
    feats = feats[(feats["aggregation"] == HEADLINE_AGG) & feats["pool"].isin(args.pool)][["pdb", "pool", "idelta_score"] + FEATURE_COLS]
    table = bf.merge(feats, on=["pdb", "pool"], how="inner")
    table["pk"] = pk.reindex(table["pdb"]).to_numpy()
    table["ligand_n_heavy"] = info.reindex(table["pdb"]).to_numpy()
    table = table.dropna(subset=["pk", "ligand_n_heavy"]).reset_index(drop=True)
    table.to_parquet(out / "basin_features.parquet", index=False)
    n_cx = table.groupby(["pool", "cutoff"])["pdb"].nunique()
    print(f"labelled complexes per pool × cutoff: {n_cx.to_dict()}", flush=True)
    assert np.allclose(table["e_min"], table["idelta_score"], atol=1e-3), "run minimum differs from the best-pose interface delta"

    # ---- 1. correlations ----------------------------------------------------------------------------
    stats = RUN_STATS + LSE_STATS + NATIVE_STATS + ["e_min", "n_heavy"]
    corr, matched = [], []
    for (pool, c), t in table.groupby(["pool", "cutoff"], sort=False):
        cr = correlations(t, stats)
        cr.insert(0, "cutoff", c); cr.insert(0, "pool", pool); cr["n"] = len(t)
        corr.append(cr)
        m = matched_table(t)
        m.insert(0, "cutoff", c); m.insert(0, "pool", pool)
        matched.append(m)
    corr, matched = pd.concat(corr, ignore_index=True), pd.concat(matched, ignore_index=True)
    corr.to_csv(out / "correlations.csv", index=False)
    matched.to_csv(out / "matched.csv", index=False)

    # ---- 2. grid ------------------------------------------------------------------------------------
    grid = pred = None
    if not args.skip_grid:
        grid, pred = run_grid(table, splits, args.pool, args.cutoffs, tuple(args.loss), args.n_boot, args.seed)
        grid.to_csv(out / "grid_results.csv", index=False)
        pred.to_parquet(out / "grid_predictions.parquet", index=False)

    # ---- markdown -----------------------------------------------------------------------------------
    md = [f"# The basin statistics against pK (`affinity.basin_test`, {time.strftime('%Y-%m-%d')})", "",
          f"Label set `{args.label_set}` (exact values), PDBbind complete complexes; basins from `{args.basins_dir}` (founders by interface delta); "
          f"singleton widths replaced by cutoff / 2; `n_hits` = hits (≤ 2 Å) among the run's poses. Statistics marked `native_*` and "
          "`oracle_*` need the crystal pose (diagnostic only).", ""]
    md += ["## 1. Correlation protocol (all labelled complexes, no split, no fit)", "",
           "Spearman ρ of every statistic with pK, with the heavy-atom count, with the run minimum `e_min` and with the number of hits; "
           "partial ρ with pK after regressing both on the heavy-atom count, on the heavy-atom count and `e_min`, and on those plus `n_hits`.", ""]
    for (pool, c), cr in corr.groupby(["pool", "cutoff"], sort=False):
        md += [f"### `{pool}`, cutoff {c:g} Å — n = {int(cr['n'].iloc[0]):,}", "", frame_markdown(cr.drop(columns=["pool", "cutoff", "n"]), ".3f"), ""]
        m = matched[(matched["pool"] == pool) & (matched["cutoff"] == c)].drop(columns=["pool", "cutoff"])
        md += ["Medians for weak (pK < 5) and strong (pK > 8) binders within quintiles of `e_min`:", "", frame_markdown(m, ".2f"), ""]
    if grid is not None:
        md += ["## 2. Affinity grid with basin features", "",
               "Point fits on the training complexes, conformal slack on the validation complexes, evaluation on the test complexes; "
               "`ΔMAE` paired on the same bootstrap resamples (2,000). The question is the column *ΔMAE vs reweighted + size*: the gain "
               "of the basin statistics beyond the seven terms and the ligand size. Headline rows: `l1` (median-regression) fits.", ""]
        for split in splits:
            for pool in args.pool:
                for c in args.cutoffs:
                    for loss in ("l1",):
                        s = grid[(grid["split"] == split) & (grid["pool"] == pool) & (grid["cutoff"] == c) & (grid["eval_set"] == "test") & (grid["loss"] == loss)]
                        if len(s):
                            md += [f"### split `{split}` · `{pool}` · cutoff {c:g} Å · test complexes · {loss} fits", "", grid_markdown(s, GRID_ORDER), ""]
        md += ["### CASF-2016 core complexes outside train + val (l1 fits), headline pool", ""]
        for split in splits:
            for c in args.cutoffs:
                s = grid[(grid["split"] == split) & (grid["pool"] == HEADLINE_POOL) & (grid["cutoff"] == c) & (grid["eval_set"] == "casf_core") & (grid["loss"] == "l1")]
                if len(s):
                    md += [f"#### split `{split}` · cutoff {c:g} Å", "", grid_markdown(s, ["constant", "unmodified", "size", "reweight_size", "basin", "reweight_size_basin",
                                                                                              "lse_pop_kT3", "lse_width_kT3", "oracle_reweight_size_native"]), ""]
    args.md_out.write_text("\n".join(md))
    config = {"schema": SCHEMA, **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "splits": splits,
              "run_stats": RUN_STATS, "lse_stats": LSE_STATS, "native_stats": NATIVE_STATS, "basin_group": BASIN_GROUP, "native_group": NATIVE_GROUP,
              "predictors": grid_predictors(), "n_complexes": {f"{k[0]}/{k[1]:g}": int(v) for k, v in n_cx.items()}, "elapsed_s": time.time() - t0}
    (out / "config.json").write_text(json.dumps(config, indent=1))
    print("\n".join(md))
    print(f"-> {args.md_out}; data -> {out} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
