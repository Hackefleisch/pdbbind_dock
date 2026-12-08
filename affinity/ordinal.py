"""
affinity.ordinal
----------------
The fourth predictor family of Track 3 (added 2026-10-23 after the poster discussion): **threshold
classifiers**. Instead of regressing pK, one logistic classifier per threshold t ∈ THRESHOLDS predicts
P(pK ≥ t) from the same features as the regressions; the classifiers' probabilities, made monotone in
t, form a predictive distribution per complex whose **median** is the point prediction (evaluated with
the MAE, the scatter and the paired bootstrap of :mod:`affinity.evaluate`, like every other predictor)
and whose 5th percentile is a **95 % lower bound** (``pd``), the probabilistic counterpart of the
conformal bound. The Frank–Hall decomposition of ordinal regression with free slopes per threshold
(``free``: the weights may differ between "weak vs very weak" and "strong vs very strong") is
compared with the proportional-odds model with one shared slope (``shared``, statsmodels
``OrderedModel``), and both with the regression references of :mod:`affinity.models` fitted on the
same complexes (constant, calibrated interface delta, size, reweighted + size; l1).

Feature sets (``FEATURE_SETS``): ``terms_size`` (the seven interface terms + heavy atoms, the
headline), ``terms``, ``size``, ``unmodified`` (the interface delta alone), ``terms_size_basins`` (+ the
number of 3 Å basins of the run from ``affinity.basin_test``, when its feature file exists). Features are
standardised on the training complexes; the classifiers use L2-regularised logistic regression (C = 1).

Distribution: S(t) = P(pK ≥ t) at the thresholds, anchored at S(T_LO) = 1 and S(T_HI) = 0 and linearly
interpolated; the running minimum over t enforces monotonicity. Median = the x with S(x) = 0.5; mean =
T_LO + ∫ S; lower bound = the x with S(x) = 0.95.

Diagnostics: per threshold the test AUC of every family (where the energy discriminates) and the
calibration of the probabilities (expected calibration error over ten probability bins).

Outputs (``<AFFINITY_DIR>/ordinal/``): ``results.csv`` (one row per split × family × predictor, the
``evaluate`` columns), ``auc.csv`` (split × family × threshold: AUC, ECE, positives), ``predictions.parquet``
(per test complex: label, median / mean / lower bound per family, the probabilities), ``config.json``;
tables in ``<OUTPUT_DIR>/affinity/ordinal.md``.

Usage::

    uv run python -m affinity.ordinal [--split all] [--thresholds 3 4 5 6 7 8 9 10] [--pool apo_relax_docking_perturb]
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from docking_analysis.constants import AFFINITY_DIR, OUTPUT_DIR

from .data import FEATURE_COLS, FEATURES_PATH, HEADLINE_AGG, HEADLINE_POOL, LABEL_SETS, RUN_POOLS, SPLIT_SCHEMES, assign_split, casf_core_ids, complex_info, load_labels
from .evaluate import MIN_N, conformal_slack, evaluate, frame_markdown
from .models import fit as fit_linear

THRESHOLDS = tuple(range(3, 11))
T_LO, T_HI = 2.0, 11.0
FEATURE_SETS = {"terms_size": FEATURE_COLS + ["ligand_n_heavy"], "terms": list(FEATURE_COLS), "size": ["ligand_n_heavy"], "unmodified": ["idelta_score"],
                "terms_size_basins": FEATURE_COLS + ["ligand_n_heavy", "n_basins"]}      # n_basins: the 3 Å basin count of the run (affinity.basin_test features)
BASIN_FEATURES = AFFINITY_DIR / "basin_test_c3_4" / "basin_features.parquet"
BASIN_CUTOFF = 3.0
FAMILIES = ("free", "shared")
REFERENCES = ("constant", "unmodified", "size", "reweight_size")
ALPHA = 0.05
LABELS = {"free": "threshold classifiers, free slopes", "shared": "proportional odds, shared slope"}


# ---------------------------------------------------------------------------
# the distribution and its summaries
# ---------------------------------------------------------------------------
def monotone(S: np.ndarray) -> np.ndarray:
    """Running minimum over the thresholds (P(pK ≥ t) must not increase with t)."""
    return np.minimum.accumulate(S, axis=1)


def _anchored(S: np.ndarray, thresholds) -> tuple[np.ndarray, np.ndarray]:
    t = np.concatenate([[T_LO], np.asarray(thresholds, float), [T_HI]])
    s = np.column_stack([np.ones(len(S)), S, np.zeros(len(S))])
    return t, s


def quantile(S: np.ndarray, thresholds, level: float) -> np.ndarray:
    """The x where the interpolated S(x) = P(pK ≥ x) falls to *level*: level 0.5 = median, 0.95 = lower bound."""
    t, s = _anchored(S, thresholds)
    out = np.empty(len(S))
    for i in range(len(S)):
        si = s[i]
        k = int(np.argmax(si < level))                      # first anchor below the level (si[0] = 1 ≥ level, si[-1] = 0 < level)
        x0, x1, y0, y1 = t[k - 1], t[k], si[k - 1], si[k]
        out[i] = x0 + (y0 - level) / (y0 - y1) * (x1 - x0) if y0 > y1 else x0
    return out


def mean_of(S: np.ndarray, thresholds) -> np.ndarray:
    t, s = _anchored(S, thresholds)
    return T_LO + np.trapezoid(s, t, axis=1) if hasattr(np, "trapezoid") else T_LO + np.trapz(s, t, axis=1)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
class Standardiser:
    def __init__(self, X):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0

    def __call__(self, X):
        return (X - self.mu) / self.sd


def fit_free(X, y, thresholds, C: float = 1.0) -> list[LogisticRegression]:
    models = []
    for t in thresholds:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            models.append(LogisticRegression(C=C, max_iter=2000).fit(X, (y >= t).astype(int)))
    return models


def predict_free(models, X) -> np.ndarray:
    return monotone(np.column_stack([m.predict_proba(X)[:, 1] for m in models]))


def fit_shared(X, y, thresholds):
    """Proportional-odds (cumulative logit) model on the ordinal bins cut at the thresholds."""
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    bins = np.digitize(y, thresholds)                        # 0 … len(thresholds)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = OrderedModel(bins, X, distr="logit").fit(method="bfgs", maxiter=500, disp=False)
    return res


def predict_shared(res, X, thresholds) -> np.ndarray:
    P = np.asarray(res.predict(X))                           # class probabilities, classes 0 … K
    cdf = np.cumsum(P, axis=1)                               # P(bin ≤ k)
    S = 1.0 - cdf[:, :len(thresholds)]                       # P(pK ≥ t_k) = 1 − P(bin ≤ k−1 … ) with bin k = [t_k, t_{k+1})
    return monotone(np.clip(S, 0, 1))


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error of probabilities *p* for binary outcomes *y*."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    out = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run(table: pd.DataFrame, splits, thresholds, n_boot: int, seed: int, log=print):
    casf = casf_core_ids()
    results, aucs, preds_out = [], [], []
    for split in splits:
        assignment = assign_split(table["pdb"].unique(), split, seed)
        ids = {k: set(assignment.index[assignment.eq(k)]) for k in ("train", "val", "test")}
        tr, ca, te = (table[table["pdb"].isin(ids[k])] for k in ("train", "val", "test"))
        casf_te = table[table["pdb"].isin((casf & set(table["pdb"])) - ids["train"] - ids["val"])]
        y_tr = tr["pk"].to_numpy(float)
        # references: the l1 regressions of the grid on the same complexes, with the conformal bound
        refs = {k: fit_linear(k, tr, y_tr, loss="l1") for k in REFERENCES}
        slack = {k: conformal_slack(m.predict(ca), ca["pk"]) for k, m in refs.items()} if len(ca) >= MIN_N else {}
        for ev_name, frame in (("test", te), ("casf_core", casf_te)):
            if len(frame) < MIN_N:
                continue
            y = frame["pk"].to_numpy(float)
            preds, bounds = {}, {}
            for k, m in refs.items():
                preds[k] = m.predict(frame)
                bounds[k] = {"cp": preds[k] - slack[k]} if slack else {}
            pr = frame[["pdb", "pk", "ligand_n_heavy", "idelta_score"]].copy()
            for fam in FAMILIES:
                for fs, cols in FEATURE_SETS.items():
                    std = Standardiser(tr[cols].to_numpy(float))
                    Xtr, Xev = std(tr[cols].to_numpy(float)), std(frame[cols].to_numpy(float))
                    if fam == "free":
                        S = predict_free(fit_free(Xtr, y_tr, thresholds), Xev)
                    else:
                        S = predict_shared(fit_shared(Xtr, y_tr, thresholds), Xev, thresholds)
                    key = f"{fam}:{fs}"
                    med, mean, lb = quantile(S, thresholds, 0.5), mean_of(S, thresholds), quantile(S, thresholds, 1 - ALPHA)
                    preds[key], bounds[key] = med, {"pd": lb}
                    preds[f"{key}:mean"], bounds[f"{key}:mean"] = mean, {"pd": lb}
                    pr[f"median_{key}"], pr[f"mean_{key}"], pr[f"lb_{key}"] = med, mean, lb
                    for j, t in enumerate(thresholds):
                        yt = (y >= t).astype(int)
                        pr[f"p{t:g}_{key}"] = S[:, j]
                        aucs.append({"split": split, "eval_set": ev_name, "family": fam, "features": fs, "threshold": t, "n": len(y),
                                     "positives": int(yt.sum()), "auc": roc_auc_score(yt, S[:, j]) if 0 < yt.sum() < len(yt) else np.nan,
                                     "ece": ece(S[:, j], yt), "mean_p": float(S[:, j].mean()), "rate": float(yt.mean())})
            summary = evaluate(y, preds, bounds, reference="unmodified", null="constant", n_boot=n_boot, seed=seed)
            s2 = evaluate(y, preds, None, reference="reweight_size", null="constant", n_boot=n_boot, seed=seed)
            ren = {f"d_{m}{suf}": f"d_{m}_vs_rws{suf}" for m in ("mae", "r") for suf in ("", "_lo", "_hi")}
            summary = summary.merge(s2[["predictor"] + list(ren)].rename(columns=ren), on="predictor", how="left")
            summary.insert(0, "eval_set", ev_name)
            summary.insert(0, "split", split)
            summary["n_train"], summary["n_cal"] = len(tr), len(ca)
            results.append(summary)
            pr.insert(0, "eval_set", ev_name)
            pr.insert(0, "split", split)
            preds_out.append(pr)
            if ev_name == "test":
                s = summary.set_index("predictor")
                log(f"  [{split}] train {len(tr):,} test {len(te):,} MAE: " + " | ".join(
                    f"{k} {s.loc[k, 'mae']:.3f}" for k in ("constant", "unmodified", "reweight_size", "free:terms_size", "free:terms_size:mean", "shared:terms_size", "free:unmodified", "free:size", "free:terms_size_basins") if k in s.index))
    return pd.concat(results, ignore_index=True), pd.DataFrame(aucs), pd.concat(preds_out, ignore_index=True)


def _ci(r, k, fmt=".2f", sign=False):
    if k not in r or pd.isna(r[k]):
        return "—"
    f = f"+{fmt}" if sign else fmt
    return f"{r[k]:{f}} [{r[f'{k}_lo']:{f}}, {r[f'{k}_hi']:{f}}]"


def results_markdown(s: pd.DataFrame) -> str:
    order = list(REFERENCES) + [f"{fam}:{fs}" for fam in FAMILIES for fs in FEATURE_SETS] + ["free:terms_size:mean"]
    labels = {"constant": "constant (training median)", "unmodified": "calibrated interface delta (l1)", "size": "heavy-atom count (l1)",
              "reweight_size": "reweighted terms + size (l1)"}
    for fam in FAMILIES:
        for fs in FEATURE_SETS:
            labels[f"{fam}:{fs}"] = f"{LABELS[fam]}, {fs.replace('_', ' + ')}: median"
    labels["free:terms_size:mean"] = "threshold classifiers, free slopes, terms + size: mean"
    head = ["predictor", "n", "MAE [95 % CI]", "ΔMAE vs calibrated interface delta", "ΔMAE vs reweighted + size", "r", "lower bound: slack", "coverage %", "≥ pK 5 %", "≥ pK 6 %"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    t = s.set_index("predictor")
    for k in order:
        if k not in t.index:
            continue
        r = t.loc[k]
        kind = "cp" if k in REFERENCES else "pd"
        cells = [labels.get(k, k), str(int(r["n"])), _ci(r, "mae"), "—" if k == "unmodified" else _ci(r, "d_mae", sign=True),
                 "—" if k == "reweight_size" else _ci(r, "d_mae_vs_rws", sign=True), f"{r['r']:.3f}"]
        if f"{kind}_slack" in r and pd.notna(r[f"{kind}_slack"]):
            cells += [f"{r[f'{kind}_slack']:.2f}", f"{r[f'{kind}_coverage']:.1f}", f"{r[f'{kind}_cert5']:.1f}", f"{r[f'{kind}_cert6']:.1f}"]
        else:
            cells += ["—"] * 4
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", nargs="+", default=["all"], choices=SPLIT_SCHEMES + ("all",))
    ap.add_argument("--thresholds", nargs="+", type=float, default=list(THRESHOLDS))
    ap.add_argument("--pool", default=HEADLINE_POOL, choices=list(RUN_POOLS))
    ap.add_argument("--label-set", default="kdki", choices=list(LABEL_SETS))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=AFFINITY_DIR / "ordinal")
    ap.add_argument("--md-out", type=Path, default=OUTPUT_DIR / "affinity" / "ordinal.md")
    args = ap.parse_args(argv)
    splits = list(SPLIT_SCHEMES) if "all" in args.split else args.split
    thresholds = tuple(args.thresholds)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    feats = pd.read_parquet(FEATURES_PATH)
    feats = feats[(feats["pool"] == args.pool) & (feats["aggregation"] == HEADLINE_AGG)][["pdb", "idelta_score"] + FEATURE_COLS]
    labels = load_labels()
    pk = labels[labels["exact"] & labels["kind"].isin(LABEL_SETS[args.label_set])].set_index("pdb")["pk"]
    info = complex_info("pdbbind").set_index("pdb")["ligand_n_heavy"]
    table = feats.copy()
    table["pk"] = pk.reindex(table["pdb"]).to_numpy()
    table["ligand_n_heavy"] = info.reindex(table["pdb"]).to_numpy()
    table = table.dropna(subset=["pk", "ligand_n_heavy"]).reset_index(drop=True)
    if BASIN_FEATURES.exists():
        b = pd.read_parquet(BASIN_FEATURES, columns=["pdb", "pool", "cutoff", "n_basins"])
        b = b[(b["pool"] == args.pool) & (b["cutoff"] == BASIN_CUTOFF)].set_index("pdb")["n_basins"]
        table["n_basins"] = b.reindex(table["pdb"]).to_numpy()
        table = table.dropna(subset=["n_basins"]).reset_index(drop=True)
        print(f"ordinal: basin count at {BASIN_CUTOFF:g} Å joined from {BASIN_FEATURES}", flush=True)
    else:
        FEATURE_SETS.pop("terms_size_basins", None)
    print(f"ordinal: {len(table):,} labelled complexes, thresholds {list(thresholds)}, pool {args.pool}", flush=True)
    results, aucs, preds = run(table, splits, thresholds, args.n_boot, args.seed)
    results.to_csv(args.out_dir / "results.csv", index=False)
    aucs.to_csv(args.out_dir / "auc.csv", index=False)
    preds.to_parquet(args.out_dir / "predictions.parquet", index=False)
    md = [f"# Threshold classifiers (`affinity.ordinal`, {time.strftime('%Y-%m-%d')})", "",
          f"Label set `{args.label_set}`, pool `{args.pool}`, best pose; one logistic classifier per threshold t ∈ {list(map(int, thresholds))} "
          "predicting P(pK ≥ t) (free slopes) against the proportional-odds model (shared slope); point prediction = median of the implied "
          "distribution (mean also shown); lower bound = its 5th percentile (`pd`, evaluated like the conformal bound `cp` of the regressions: "
          "coverage, mean slack, share certified ≥ pK 5 / 6). References: the l1 regressions of the grid fitted on the same complexes.", ""]
    for split in splits:
        for ev in ("test", "casf_core"):
            s = results[(results["split"] == split) & (results["eval_set"] == ev)]
            if len(s):
                md += [f"## split `{split}` · {ev}", "", results_markdown(s), ""]
    a = aucs[(aucs["eval_set"] == "test") & (aucs["family"] == "free")]
    piv = a.pivot_table(index=["split", "threshold"], columns="features", values="auc").reset_index()
    md += ["## Discrimination per threshold — test AUC of P(pK ≥ t), free-slope classifiers", "", frame_markdown(piv, ".3f"), "",
           "Calibration (expected calibration error, ten probability bins) of the terms + size classifiers on the test complexes:", "",
           frame_markdown(a[a["features"] == "terms_size"][["split", "threshold", "positives", "rate", "mean_p", "auc", "ece"]], ".3f"), ""]
    args.md_out.write_text("\n".join(md))
    (args.out_dir / "config.json").write_text(json.dumps({"thresholds": list(thresholds), "t_lo": T_LO, "t_hi": T_HI, "pool": args.pool,
                                                           "label_set": args.label_set, "splits": splits, "feature_sets": FEATURE_SETS,
                                                           "n_complexes": int(len(table)), "elapsed_s": time.time() - t0}, indent=1))
    print("\n".join(md))
    print(f"-> {args.md_out}; data -> {args.out_dir} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
