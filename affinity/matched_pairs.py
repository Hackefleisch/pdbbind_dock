"""
affinity.matched_pairs
----------------------
**The size-matched pair test** (added 2026-12-18, documented in ``docs/affinity.md`` §10).

Every feature of Track 3 is an *extensive* quantity: the seven interface terms all grow with the
number of atoms in contact, so the ligand's heavy-atom count cannot be separated from "quality of
chemistry" inside the feature vector. The usual answer — a partial correlation — assumes the size
contribution can be subtracted linearly, which is exactly the assumption in doubt. This module
removes the size axis from the **data** instead of from the model, by comparing only complexes
that have the same number of heavy atoms.

The test is a binary question with a chance baseline of 50 %:

    given two complexes with the same heavy-atom count, one of which binds more tightly,
    does the score put them in the right order?

No calibration, scale or intercept enters it, and a predictor cannot score by learning the mean
affinity of a size class, because the two members of a pair share it. Protein identity is *not*
controlled: the models never see the receptor sequence, so the only confound that needs matching
is the one that is in the features. (An earlier within-target variant was dropped for that reason
— it answered a narrower question and cost ~94 % of the pairs.)

Two tables are produced:

1. ``results.csv`` — pairwise accuracy of each comparator over all pairs of held-out complexes and
   over the size-matched subsets, per split and evaluation set, with a bootstrap **over
   complexes** (a complex takes part in many pairs, so resampling pairs would understate the
   uncertainty badly: a pair's weight under a resample is the product of its two members' counts).
2. ``shortcut.csv`` — how dominant the shortcut is in the data itself: over all pairs of the
   labelled complexes, how often the ligand-size ordering already agrees with the affinity
   ordering, and what share of pairs is size-matched and therefore unable to reward it.

Usage::

    uv run python -m affinity.matched_pairs [--label-set kdki] [--pool apo_relax_docking_perturb]
        [--aggregation best] [--loss l1] [--tolerances 0 2] [--min-dpk 0 1] [--n-boot 500]
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from docking_analysis.constants import AFFINITY_DIR, OUTPUT_DIR

from .data import HEADLINE_AGG, HEADLINE_LABELS, HEADLINE_POOL, RUN_POOLS, complex_info, load_features, load_labels
from .evaluate import frame_markdown

#: comparator -> (column in ``predictions.parquet``, sign that makes "larger = stronger binder").
#: ``idelta_score`` is an energy, so its sign is flipped. The calibrated interface delta
#: (``pred_unmodified``) and the fitted size model (``pred_size``) are monotone transforms of
#: ``idelta_score`` and ``ligand_n_heavy``: their pairwise accuracy is identical by construction,
#: so they are not listed separately.
COMPARATORS: dict[str, tuple[str, int]] = {
    "ligand size": ("ligand_n_heavy", +1),
    "interface delta": ("idelta_score", -1),
    "reweighting": ("pred_reweight_nonneg", +1),
    "reweighting + size": ("pred_reweight_size", +1),
}


# ---------------------------------------------------------------------------
# the pair test
# ---------------------------------------------------------------------------
def _pairs(hac: np.ndarray, pk: np.ndarray, tolerance: int | None, min_dpk: float):
    """Indices of the pairs kept: |Δ heavy atoms| ≤ tolerance (None = all) and |Δ pK| > min_dpk."""
    i, j = np.triu_indices(len(hac), 1)
    keep = np.abs(pk[i] - pk[j]) > min_dpk
    if tolerance is not None:
        keep &= np.abs(hac[i] - hac[j]) <= tolerance
    return i[keep], j[keep]


def _correct(values: np.ndarray, i: np.ndarray, j: np.ndarray, y: np.ndarray) -> np.ndarray:
    """1.0 where the comparator orders the pair correctly, 0.5 on a tie, 0.0 otherwise."""
    d = values[i] - values[j]
    return np.where(d == 0, 0.5, (np.sign(d) == y).astype(np.float32)).astype(np.float32)


def pair_accuracy(df: pd.DataFrame, tolerance: int | None, min_dpk: float, n_boot: int = 500,
                  seed: int = 0, comparators: dict[str, tuple[str, int]] = COMPARATORS) -> pd.DataFrame:
    """Pairwise accuracy of every comparator, with a bootstrap over complexes.

    The bootstrap resamples *complexes*: under a resample a pair appears ``count_i × count_j``
    times, which is the correct weight — pairs are not independent observations.
    """
    hac = df["ligand_n_heavy"].to_numpy(float)
    pk = df["pk"].to_numpy(float)
    i, j = _pairs(hac, pk, tolerance, min_dpk)
    if len(i) == 0:
        return pd.DataFrame()
    y = np.sign(pk[i] - pk[j])
    correct = {k: _correct(sign * df[col].to_numpy(float), i, j, y) for k, (col, sign) in comparators.items()}

    rng = np.random.default_rng(seed)
    n = len(df)
    boots: dict[str, list[float]] = {k: [] for k in correct}
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n)
        wt = (cnt[i] * cnt[j]).astype(np.float64)
        total = wt.sum()
        if total <= 0:
            continue
        for k, c in correct.items():
            boots[k].append(100.0 * float(wt @ c) / total)

    med = float(np.median(np.abs(pk[i] - pk[j])))
    rows = []
    for k, c in correct.items():
        b = np.asarray(boots[k])
        rows.append({"comparator": k, "n_complexes": n, "n_pairs": len(i), "median_abs_dpk": med,
                     "accuracy": 100.0 * float(c.mean()),
                     "ci_lo": float(np.percentile(b, 2.5)) if len(b) else np.nan,
                     "ci_hi": float(np.percentile(b, 97.5)) if len(b) else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# how dominant is the shortcut in the data?
# ---------------------------------------------------------------------------
def shortcut_dominance(hac: np.ndarray, pk: np.ndarray, tolerances=(0, 1, 2, 3, 5)) -> pd.DataFrame:
    """Exact enumeration over all pairs of the labelled complexes (chunked, never materialised).

    ``size_concordance`` = share of pairs whose ligand-size ordering agrees with the affinity
    ordering (ties count 0.5) — the pairwise accuracy a model reaches by learning nothing but the
    heavy-atom count. ``share_of_all_pairs`` = how much of the pairwise signal a tolerance covers.
    """
    n = len(hac)
    total = 0
    conc = 0.0
    per_tol = {t: [0, 0.0] for t in tolerances}
    for a in range(n - 1):
        dh = hac[a] - hac[a + 1:]
        dp = pk[a] - pk[a + 1:]
        m = dp != 0                                        # pairs with a real affinity difference
        dh, dp = dh[m], dp[m]
        agree = np.where(dh == 0, 0.5, (np.sign(dh) == np.sign(dp)).astype(float))
        total += len(dp)
        conc += float(agree.sum())
        for t in tolerances:
            sel = np.abs(dh) <= t
            per_tol[t][0] += int(sel.sum())
            per_tol[t][1] += float(agree[sel].sum())
    rows = [{"tolerance": "all", "n_pairs": total, "share_of_all_pairs": 100.0,
             "size_concordance": 100.0 * conc / total}]
    for t in tolerances:
        cnt, agr = per_tol[t]
        rows.append({"tolerance": f"<= {t}", "n_pairs": cnt, "share_of_all_pairs": 100.0 * cnt / total,
                     "size_concordance": 100.0 * agr / cnt if cnt else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def run(pred: pd.DataFrame, label_set: str, pool: str, aggregation: str, loss: str,
        tolerances=(0, 2), min_dpks=(0.0, 1.0), n_boot: int = 500, seed: int = 0, log=print) -> pd.DataFrame:
    """The pair test for every split × evaluation set of one cell of the S7 grid."""
    base = pred[(pred["label_set"] == label_set) & (pred["pool"] == pool)
                & (pred["aggregation"] == aggregation) & (pred["loss"] == loss)]
    out = []
    for split in sorted(base["split"].unique()):
        for eval_set in sorted(base[base["split"] == split]["eval_set"].unique()):
            df = base[(base["split"] == split) & (base["eval_set"] == eval_set)].dropna(
                subset=["pk", "ligand_n_heavy"]).reset_index(drop=True)
            if len(df) < 20:
                continue
            for tol in (None, *tolerances):
                for mind in min_dpks:
                    t = pair_accuracy(df, tol, mind, n_boot=n_boot, seed=seed)
                    if t.empty:
                        continue
                    t.insert(0, "min_dpk", mind)
                    t.insert(0, "tolerance", "all" if tol is None else f"<= {tol}")
                    t.insert(0, "eval_set", eval_set)
                    t.insert(0, "split", split)
                    out.append(t)
            log(f"  {split:11s} {eval_set:10s} n={len(df):5d}")
    return pd.concat(out, ignore_index=True)


def _cell(res: pd.DataFrame, split: str, eval_set: str, min_dpk: float) -> pd.DataFrame:
    t = res[(res["split"] == split) & (res["eval_set"] == eval_set) & (res["min_dpk"] == min_dpk)]
    rows = []
    for comp in COMPARATORS:
        r = {"comparator": comp}
        for tol in t["tolerance"].unique():
            s = t[(t["comparator"] == comp) & (t["tolerance"] == tol)]
            if s.empty:
                continue
            s = s.iloc[0]
            r[f"{tol}"] = f"{s['accuracy']:.1f} [{s['ci_lo']:.1f}, {s['ci_hi']:.1f}]"
        rows.append(r)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", type=Path, default=AFFINITY_DIR)
    ap.add_argument("--out-dir", type=Path, default=AFFINITY_DIR / "matched_pairs")
    ap.add_argument("--figures", type=Path, default=OUTPUT_DIR / "affinity")
    ap.add_argument("--label-set", default=HEADLINE_LABELS)
    ap.add_argument("--pool", default=HEADLINE_POOL, choices=list(RUN_POOLS))
    ap.add_argument("--aggregation", default=HEADLINE_AGG)
    ap.add_argument("--loss", default="l1")
    ap.add_argument("--tolerances", type=int, nargs="+", default=[0, 2])
    ap.add_argument("--min-dpk", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)

    print("pair test on the held-out complexes:")
    pred = pd.read_parquet(args.in_dir / "predictions.parquet")
    res = run(pred, args.label_set, args.pool, args.aggregation, args.loss,
              tuple(args.tolerances), tuple(args.min_dpk), args.n_boot, args.seed)
    res.to_csv(args.out_dir / "results.csv", index=False)

    print("shortcut dominance over the labelled set:")
    feat = load_features(args.in_dir / "features.parquet")
    feat = feat[(feat["pool"] == args.pool) & (feat["aggregation"] == args.aggregation)]
    lab = load_labels()
    lab = lab[lab["exact"] & lab["kind"].isin(["Kd", "Ki"] if args.label_set == "kdki" else ["IC50"])]
    info = complex_info()
    d = (feat[["pdb"]].merge(lab[["pdb", "pk"]], on="pdb")
         .merge(info[["pdb", "ligand_n_heavy"]], on="pdb").dropna())
    sc = shortcut_dominance(d["ligand_n_heavy"].to_numpy(float), d["pk"].to_numpy(float))
    sc.insert(0, "n_complexes", len(d))
    sc.to_csv(args.out_dir / "shortcut.csv", index=False)

    md = ["# The size-matched pair test (`affinity.matched_pairs`)", "",
          f"{args.label_set}, `{args.pool}`, {args.aggregation} pose, {args.loss} fits. "
          f"Generated {date.today().isoformat()}.", "",
          "**The question.** Given two complexes whose ligands have the same number of heavy atoms, one of "
          "which binds more tightly, does the score order them correctly? Chance is 50 %. No calibration "
          "enters it, and the mean affinity of a size class cannot help, because both members of a pair "
          "share it. Protein identity is deliberately *not* matched: the models never see the receptor, so "
          "the only confound that needs removing is the one that is in the features.", "",
          "**Why matching rather than a partial correlation.** All seven interface terms are extensive, so "
          "ligand size cannot be separated from interaction quality inside the feature vector. Partialling "
          "it out assumes the size contribution is linear and subtractable; matching assumes nothing.", "",
          "**Reading the tables.** Accuracy in percent with a 95 % bootstrap interval over *complexes* "
          "(a complex belongs to many pairs, so a pair's weight under a resample is the product of its two "
          "members' counts). The `all` column uses every pair of the evaluation set; `<= k` keeps pairs "
          "whose heavy-atom counts differ by at most k. The calibrated interface delta and the fitted size "
          "model are monotone transforms of the interface delta and the heavy-atom count, so their accuracy "
          "is identical to the rows shown and they are omitted.", ""]
    for split in sorted(res["split"].unique()):
        for eval_set in sorted(res[res["split"] == split]["eval_set"].unique()):
            for mind in sorted(res["min_dpk"].unique()):
                sel = res[(res["split"] == split) & (res["eval_set"] == eval_set) & (res["min_dpk"] == mind)]
                if sel.empty:
                    continue
                head = sel.iloc[0]
                npairs = {r["tolerance"]: int(r["n_pairs"]) for _, r in sel.iterrows()}
                line = (f"{int(head['n_complexes'])} complexes; pairs per column: "
                        + ", ".join(f"`{k}` {v:,}" for k, v in npairs.items()))
                matched = sel[sel["tolerance"] == "<= 0"]
                if not matched.empty:
                    line += f"; median |Δ pK| of the size-matched pairs {matched['median_abs_dpk'].iloc[0]:.2f}"
                md += [f"## {split} · {eval_set} · |Δ pK| > {mind:g}", "", line, "",
                       frame_markdown(_cell(res, split, eval_set, mind)), ""]
    md += ["## How dominant is the shortcut in the data?", "",
           f"All pairs of the {len(d):,} labelled complexes of this pool (no split). "
           "`size_concordance` is the pairwise accuracy a model reaches by learning nothing but the "
           "heavy-atom count; `share_of_all_pairs` is how much of the pairwise training signal each "
           "tolerance covers. The size-matched pairs are the only ones that can punish the shortcut.", "",
           frame_markdown(sc, ".2f"), ""]
    (args.figures / "matched_pairs.md").write_text("\n".join(md))
    (args.out_dir / "config.json").write_text(json.dumps(
        {"date": date.today().isoformat(), "label_set": args.label_set, "pool": args.pool,
         "aggregation": args.aggregation, "loss": args.loss, "tolerances": args.tolerances,
         "min_dpk": args.min_dpk, "n_boot": args.n_boot, "seed": args.seed,
         "comparators": {k: list(v) for k, v in COMPARATORS.items()}}, indent=2))
    print("\n".join(md))
    print(f"-> {args.out_dir / 'results.csv'}, {args.out_dir / 'shortcut.csv'}, "
          f"{args.figures / 'matched_pairs.md'}")


if __name__ == "__main__":
    main()
