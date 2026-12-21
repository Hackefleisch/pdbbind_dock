"""
affinity.size_pk
----------------
**Ligand size against affinity in the benchmark itself** (added 2026-12-21, documented in
``docs/affinity.md`` §10).

Every result of Track 3 is reported against a ligand-size baseline, and on the headline cell that
baseline is as good as anything built from the energy (MAE 1.46 pK against 1.45–1.49). That is a
statement about the *dataset*, not about the model: all seven interface terms are extensive — they
grow with the number of atoms in contact — so a predictor fitted on these complexes is rewarded for
counting atoms. This module characterises the relation directly, on the complexes the track is
trained and evaluated on: the docked PDBbind complexes with an exact Kd or Ki label.

Two panels, one figure (``size_pk.png``):

A. every complex as a point, heavy-atom count against pK, with the least-squares line — the
   strength and the slope of the relation, and how wide the cloud around it is;
B. the pK distribution per heavy-atom bin as a box plot — the same relation without the
   assumption that it is linear, and the spread that survives inside a size class.

The accompanying table (``bins.csv``, ``size_pk.md``) carries the per-bin counts, quantiles and
median ligand efficiency, and the variance decomposition: how much of the pK variance lies
*between* the size bins and how much survives *within* them.

Usage::

    uv run python -m affinity.size_pk [--label-set kdki] [--bins 10 15 20 25 30 35 40 50]
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from docking_analysis.constants import AFFINITY_DIR, OUTPUT_DIR

from .data import HEADLINE_LABELS, complex_info, load_labels
from .evaluate import frame_markdown
from .report import C_BLUE, INK, INK2, SURFACE, _style

#: upper edges of the heavy-atom bins of panel B; the first bin is everything below the first edge
#: and the last everything above the last edge.
BIN_EDGES = (10, 15, 20, 25, 30, 35, 40, 50)

#: kcal/mol per pK unit at 298 K (RT ln 10), for the ligand-efficiency column.
RT_LN10 = 1.364

LABEL_KINDS = {"kdki": ("Kd", "Ki"), "kd": ("Kd",), "ki": ("Ki",), "ic50": ("IC50",)}
LABEL_SET_LABELS = {"kdki": "exact Kd + Ki", "kd": "exact Kd", "ki": "exact Ki", "ic50": "exact IC50"}
SET_LABELS = {"pdbbind": "PDBbind", "posebuster": "PoseBusters", "astex": "Astex"}


# ---------------------------------------------------------------------------
def load(label_set: str = HEADLINE_LABELS, set_name: str = "pdbbind") -> pd.DataFrame:
    """The complete docked complexes of ``set_name`` that carry an exact label of ``label_set``."""
    lab = load_labels()
    lab = lab[lab["exact"] & lab["kind"].isin(LABEL_KINDS[label_set])]
    d = lab[["pdb", "kind", "pk", "resolution", "year"]].merge(
        complex_info(set_name)[["pdb", "ligand_n_heavy"]], on="pdb")
    d["ligand_efficiency"] = RT_LN10 * d["pk"] / d["ligand_n_heavy"]
    return d.dropna(subset=["pk", "ligand_n_heavy"]).reset_index(drop=True)


def assign_bins(d: pd.DataFrame, edges=BIN_EDGES) -> np.ndarray:
    """Index of the heavy-atom bin of every complex: bin *i* ends at ``edges[i]``, the last is open."""
    inner = [e for e in edges if d["ligand_n_heavy"].min() <= e < d["ligand_n_heavy"].max()]
    return np.digitize(d["ligand_n_heavy"].to_numpy(), inner, right=True)


def bin_table(d: pd.DataFrame, edges=BIN_EDGES) -> pd.DataFrame:
    """Per heavy-atom bin: count, the pK quantiles, the spread and the median ligand efficiency."""
    g = d.groupby(assign_bins(d, edges), sort=True)
    t = pd.DataFrame({
        "n": g.size(),
        "atoms_lo": g["ligand_n_heavy"].min().astype(int),
        "atoms_hi": g["ligand_n_heavy"].max().astype(int),
        "pk_q05": g["pk"].quantile(0.05), "pk_q25": g["pk"].quantile(0.25),
        "pk_median": g["pk"].median(),
        "pk_q75": g["pk"].quantile(0.75), "pk_q95": g["pk"].quantile(0.95),
        "pk_mean": g["pk"].mean(), "pk_sd": g["pk"].std(),
        "pk_min": g["pk"].min(), "pk_max": g["pk"].max(),
        "ligand_efficiency_median": g["ligand_efficiency"].median(),
    }).reset_index(drop=True)
    t.insert(0, "bin", [f"{lo}–{hi}" for lo, hi in zip(t["atoms_lo"], t["atoms_hi"])])
    return t


def statistics(d: pd.DataFrame, edges=BIN_EDGES, drug_like=(18, 38)) -> dict:
    """The correlations, the fitted line and the between- / within-bin variance decomposition."""
    x, y = d["ligand_n_heavy"].to_numpy(float), d["pk"].to_numpy(float)
    fit = stats.linregress(x, y)
    groups = [g for _, g in d.groupby(assign_bins(d, edges), sort=True)]
    dof = sum(len(g) - 1 for g in groups if len(g) > 1)
    within = sum(g["pk"].var(ddof=1) * (len(g) - 1) for g in groups if len(g) > 1) / dof
    exact = [g for _, g in d.groupby("ligand_n_heavy") if len(g) > 1]
    dof_e = sum(len(g) - 1 for g in exact)
    within_exact = sum(g["pk"].var(ddof=1) * (len(g) - 1) for g in exact) / dof_e
    s = d[d["ligand_n_heavy"].between(*drug_like)]
    return {
        "n": int(len(d)),
        "pearson_r": float(stats.pearsonr(x, y)[0]),
        "spearman_rho": float(stats.spearmanr(x, y)[0]),
        "r_squared": float(stats.pearsonr(x, y)[0] ** 2),
        "slope_pk_per_atom": float(fit.slope), "intercept": float(fit.intercept),
        "kcal_per_atom": float(RT_LN10 * fit.slope),
        "pk_sd": float(y.std(ddof=1)),
        "within_bin_sd": float(np.sqrt(within)),
        "between_bin_variance_share": float(1 - within / y.var(ddof=1)),
        "within_exact_count_variance_share": float(within_exact / y.var(ddof=1)),
        "drug_like_range": list(drug_like), "drug_like_n": int(len(s)),
        "drug_like_r": float(stats.pearsonr(s["ligand_n_heavy"], s["pk"])[0]),
        "ligand_efficiency_small": float(d[d["ligand_n_heavy"] <= 10]["ligand_efficiency"].median()),
        "ligand_efficiency_large": float(d[d["ligand_n_heavy"] > 50]["ligand_efficiency"].median()),
    }


# ---------------------------------------------------------------------------
def figure(d: pd.DataFrame, out: Path, label_set: str = HEADLINE_LABELS, edges=BIN_EDGES,
           seed: int = 0) -> Path:
    """Panel A: every complex with the least-squares line. Panel B: pK per size bin as a box plot."""
    st, t = statistics(d, edges), bin_table(d, edges)
    x, y = d["ligand_n_heavy"].to_numpy(float), d["pk"].to_numpy(float)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.4, 4.4), facecolor=SURFACE,
                                     gridspec_kw={"width_ratios": [1, 1.15]})

    # A — the complexes and the fitted line
    _style(ax_a)
    jitter = np.random.default_rng(seed).uniform(-0.4, 0.4, len(x))
    ax_a.scatter(x + jitter, y, s=4, color=C_BLUE, alpha=0.18, linewidths=0, rasterized=True)
    xs = np.array([x.min(), x.max()])
    ax_a.plot(xs, st["intercept"] + st["slope_pk_per_atom"] * xs, color=INK, linewidth=1.8)
    ax_a.set_xlabel("ligand heavy atoms")
    ax_a.set_ylabel("experimental pK")
    ax_a.set_title("A   every complex, with the least-squares line", fontsize=9.5, loc="left")
    ax_a.text(0.97, 0.05,
              f"r = {st['pearson_r']:.2f},  ρ = {st['spearman_rho']:.2f},  r² = {st['r_squared']:.2f}\n"
              f"{st['slope_pk_per_atom']:.3f} pK per heavy atom\n"
              f"SD of pK about the line {np.std(y - st['intercept'] - st['slope_pk_per_atom'] * x, ddof=2):.2f}",
              transform=ax_a.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK2)

    # B — the distribution per size bin
    _style(ax_b)
    groups = [g["pk"].to_numpy() for _, g in d.groupby(assign_bins(d, edges), sort=True)]
    bp = ax_b.boxplot(groups, widths=0.62, showfliers=False, patch_artist=True, whis=(5, 95))
    for box in bp["boxes"]:
        box.set(facecolor=C_BLUE, alpha=0.30, edgecolor=C_BLUE, linewidth=1.2)
    for part, color in (("whiskers", C_BLUE), ("caps", C_BLUE), ("medians", INK)):
        for line in bp[part]:
            line.set(color=color, linewidth=1.6 if part == "medians" else 1.1)
    ax_b.set_xticks(range(1, len(groups) + 1),
                    [f"{b}\nn = {n:,}" for b, n in zip(t["bin"], t["n"])], fontsize=8, linespacing=1.5)
    ax_b.set_xlabel("ligand heavy atoms")
    ax_b.set_ylabel("experimental pK")
    ax_b.set_ylim(0, max(14.5, float(y.max()) + 0.5))
    ax_b.set_title("B   pK per size bin (box = quartiles, whiskers = 5–95 %)",
                   fontsize=9.5, loc="left")
    ax_b.text(0.03, 0.97,
              f"median pK rises {t['pk_median'].max() - t['pk_median'].min():.1f} across the bins\n"
              f"SD of pK overall {st['pk_sd']:.2f}, within a bin {st['within_bin_sd']:.2f}\n"
              f"{100 * st['between_bin_variance_share']:.0f} % of the variance lies between the bins",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=8.5, color=INK2)

    fig.suptitle(f"Ligand size against affinity in the docked PDBbind complexes "
                 f"({LABEL_SET_LABELS[label_set]} labels, n = {st['n']:,})",
                 fontsize=9.5, color=INK2)
    fig.tight_layout()
    path = out / "size_pk.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=AFFINITY_DIR / "size_pk")
    ap.add_argument("--figures", type=Path, default=OUTPUT_DIR / "affinity")
    ap.add_argument("--label-set", default=HEADLINE_LABELS, choices=list(LABEL_KINDS))
    ap.add_argument("--set", dest="set_name", default="pdbbind")
    ap.add_argument("--bins", type=int, nargs="+", default=list(BIN_EDGES),
                    help="upper edges of the heavy-atom bins of panel B")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    edges = tuple(args.bins)

    d = load(args.label_set, args.set_name)
    st, t = statistics(d, edges), bin_table(d, edges)
    t.to_csv(args.out_dir / "bins.csv", index=False)
    d.to_csv(args.out_dir / "complexes.csv", index=False)
    fig_path = None if args.no_figure else figure(d, args.figures, args.label_set, edges, args.seed)

    md = ["# Ligand size against affinity in the benchmark (`affinity.size_pk`)", "",
          f"{LABEL_SET_LABELS[args.label_set]} labels of the complete docked "
          f"{SET_LABELS.get(args.set_name, args.set_name)} complexes "
          f"(n = {st['n']:,}) — the complexes Track 3 is trained and evaluated on. "
          f"Generated {date.today().isoformat()}.", "",
          "**Why this is here.** Every approach of the track is reported against a ligand-size baseline, "
          "and on the headline cell that baseline is as good as anything built from the energy. All seven "
          "interface terms are *extensive* — they grow with the number of atoms in contact — so the "
          "question is what the labels themselves do with ligand size. This is a property of the dataset, "
          "measured before any model.", ""]
    if fig_path is not None:
        md += [f"![ligand size against pK]({fig_path.name})", "",
               "Panel A: every complex with the least-squares line (x jittered by ±0.4 atoms, the counts "
               "are integers). Panel B: the pK distribution per heavy-atom bin — box = quartiles, "
               "whiskers = the 5th and 95th percentile.", ""]
    md += ["## The relation", "",
           f"| quantity | value |", "|---|---|",
           f"| complexes | {st['n']:,} |",
           f"| Pearson r (heavy atoms, pK) | **{st['pearson_r']:.3f}** |",
           f"| Spearman ρ | {st['spearman_rho']:.3f} |",
           f"| r² — share of the pK variance a straight line in size explains | **{100 * st['r_squared']:.1f} %** |",
           f"| least-squares slope | {st['slope_pk_per_atom']:.4f} pK per heavy atom "
           f"({st['kcal_per_atom']:.3f} kcal/mol at 298 K) |",
           f"| SD of pK, overall | {st['pk_sd']:.2f} |",
           f"| SD of pK within a size bin (pooled) | {st['within_bin_sd']:.2f} |",
           f"| share of the pK variance lying *between* the size bins | **{100 * st['between_bin_variance_share']:.1f} %** |",
           f"| share surviving at an *identical* heavy-atom count | **{100 * st['within_exact_count_variance_share']:.1f} %** |",
           f"| Pearson r within the drug-like range ({st['drug_like_range'][0]}–{st['drug_like_range'][1]} atoms, "
           f"n = {st['drug_like_n']:,}) | {st['drug_like_r']:.3f} |",
           f"| median ligand efficiency, ≤ 10 atoms / > 50 atoms | "
           f"{st['ligand_efficiency_small']:.2f} / {st['ligand_efficiency_large']:.2f} kcal/mol per heavy atom |",
           "",
           "**Reading.** Affinity rises with ligand size across the benchmark — the median pK climbs "
           f"{t['pk_median'].max() - t['pk_median'].min():.1f} units from the smallest to the largest bin — but the "
           f"relation is a composition axis, not a local law: it explains {100 * st['r_squared']:.0f} % of the "
           f"variance, {100 * st['within_exact_count_variance_share']:.0f} % of the variance survives at an "
           f"identical atom count, and inside the drug-like range the correlation falls to "
           f"{st['drug_like_r']:.2f}. The set runs from fragments to drug-sized ligands, and ligand efficiency "
           f"falls monotonically along it ({st['ligand_efficiency_small']:.2f} → "
           f"{st['ligand_efficiency_large']:.2f} kcal/mol per heavy atom), so the trend is carried by the "
           "fragment-to-drug composition of the benchmark rather than by bigger being better within a series.", "",
           "## Per size bin", "",
           "`ligand_efficiency_median` in kcal/mol per heavy atom (1.364 · pK / heavy atoms).", "",
           frame_markdown(t, ".2f"), ""]
    (args.figures / "size_pk.md").write_text("\n".join(md))
    (args.out_dir / "config.json").write_text(json.dumps(
        {"date": date.today().isoformat(), "label_set": args.label_set, "set": args.set_name,
         "bins": list(edges), "seed": args.seed, "statistics": st}, indent=2))
    print("\n".join(md))
    print(f"-> {args.out_dir / 'bins.csv'}, {args.figures / 'size_pk.md'}"
          + (f", {fig_path}" if fig_path else ""))


if __name__ == "__main__":
    main()
