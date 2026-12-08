"""Poster figures (2026-10-23): one PNG per figure, no titles or captions (they live in the primer),
300 dpi, the dissertation palette of scripts/thesis_colors.py. Run: uv run python scripts/poster_figures.py
-> data/figures/poster/."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_colors as C
C_ = C
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/figures/poster"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 18, "axes.labelsize": 19, "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 16,
                     "axes.linewidth": 1.0, "lines.linewidth": 2.5, "lines.markersize": 9, "savefig.dpi": 300, "savefig.facecolor": "white",
                     "axes.grid": False})
STATE_COL = {"crystal": C.BLUE, "relax": C.BURGUNDY, "apo_relax": C.OCHRE}
STATE_LAB = {"crystal": "crystal", "relax": "relaxed holo", "apo_relax": "relaxed without ligand"}
SPLIT_COL = {"lppdbbind": C.BLUE, "hac": C.BURGUNDY, "cleansplit": C.OCHRE}
SPLIT_LAB = {"lppdbbind": "LP-PDBBind (n = 1,874)", "hac": "CASF-2016 core (n = 271)", "cleansplit": "CleanSplit (n = 151)"}
HP = "apo_relax_docking_perturb"


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=C.GRID, linewidth=1.0)
    ax.set_axisbelow(True)


# =====================================================================================
# Panel 1
# =====================================================================================
def p1a_funnel():
    rows = [("PDBbind v2020 index", 19037, C.BLUE_L), ("cleaned docking inputs", 11460, C.BLUE), ("complete (6 × 300 poses)", 11444, C.BLUE),
            ("PoseBusters set", 428, C.BURGUNDY_L), ("complete", 388, C.BURGUNDY),
            ("Astex Diverse set", 85, C.OCHRE_L), ("complete", 84, C.OCHRE)]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    y = np.array([0, 1, 2, 3.6, 4.6, 6.2, 7.2])
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
    for yi, (lab, n, _) in zip(y, rows):
        ax.text(n + 250, yi, f"{n:,}", va="center", ha="left", fontsize=17, color=C.INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("complexes")
    ax.set_xlim(0, 22500)
    ax.set_xticks([0, 5000, 10000, 15000, 20000])
    ax.set_xticklabels(["0", "5K", "10K", "15K", "20K"])
    grid(ax, "x")
    save(fig, "p1a_dataset_funnel.png")


def p1b_labels():
    lab = pd.read_csv(ROOT / "data/affinity/labels.csv")
    cx = pd.read_parquet(ROOT / "data/docking_stats/pdbbind_full/complexes.parquet", columns=["pdb", "complete"])
    lab = lab[lab["exact"] & lab["pdb"].isin(cx.loc[cx["complete"].eq(True), "pdb"])]
    fig, ax = plt.subplots(figsize=(10, 6.2))
    bins = np.arange(0, 14.5, 0.5)
    for kind, col in (("Kd", C.BLUE), ("Ki", C.BURGUNDY), ("IC50", C.OCHRE)):
        v = lab.loc[lab["kind"] == kind, "pk"]
        ax.hist(v, bins=bins, histtype="step", linewidth=2.5, color=col, label=f"{kind} (n = {len(v):,})")
        ax.hist(v, bins=bins, histtype="stepfilled", color=col, alpha=0.08)
    ax.set_xlabel("experimental affinity, pK = −log10(K / M)")
    ax.set_ylabel("complexes")
    ax.set_xlim(0, 14)
    ax.legend(loc="upper right")
    grid(ax, "y")
    save(fig, "p1b_affinity_labels.png")


# =====================================================================================
# Panel 2
# =====================================================================================
def _success(state, mode):
    t = pd.read_csv(ROOT / f"data/figures/benchmark/success_{state}_docking_{mode}_rmsd_to_crystal_idelta_score_2A.csv", index_col=0)
    return t


def p2a_sampling_vs_ranking():
    combos = [(s, m) for m in ("std", "perturb") for s in ("crystal", "relax", "apo_relax")]
    fig, ax = plt.subplots(figsize=(13, 6.5))
    w = 0.26
    x = np.arange(len(combos)) * 1.0
    series = [("any hit among 300 poses", "any_hit", C.SEQ[2]), ("hit among the 5 best-scored", "top5", C.SEQ[4]), ("best-scored pose is a hit", "top1", C.SEQ[6])]
    for j, (lab, col, color) in enumerate(series):
        vals = [_success(s, m).loc["PDBbind", col] for s, m in combos]
        bars = ax.bar(x + (j - 1) * w, vals, width=w - 0.03, color=color, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=13, color=C.INK)
    ax.set_xticks(x)
    short = {"crystal": "crystal", "relax": "relaxed holo", "apo_relax": "relaxed, no ligand"}
    ax.set_xticklabels([f"{short[s]}\n{'standard start' if m == 'std' else 'perturbed start'}" for s, m in combos], fontsize=14)
    ax.set_ylabel("% of PDBbind complexes (n = 11,444)")
    ax.set_ylim(0, 106)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.axvline(2.5, color=C.RULE, linewidth=1.2)
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.5)
    grid(ax, "y")
    save(fig, "p2a_sampling_vs_ranking.png")


def p2b_success_vs_n():
    per = pd.read_parquet(ROOT / "data/figures/benchmark/per_complex_protocol_pdbbind_rmsd_to_crystal_idelta_score_2A.parquet",
                          columns=["pdb", "protocol", "hit_frac", "first_hit_rank", "n"])
    k = np.arange(1, 301)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ends = []
    for st in ("crystal", "relax", "apo_relax"):
        p = per.loc[per["protocol"] == f"{st}_docking_perturb", "hit_frac"].to_numpy(float)
        p = p / 100 if p.max() > 1 else p
        curve = 100 * (1 - (1 - p[:, None]) ** k[None, :]).mean(axis=0)
        ax.plot(k, curve, color=STATE_COL[st], label=STATE_LAB[st], linestyle="--" if st == "relax" else "-", dashes=(6, 4) if st == "relax" else (None, None))
        ends.append((curve[-1], st))
    ends.sort()
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):                      # push colliding end labels apart
        ys[i] = max(ys[i], ys[i - 1] + 4.5)
    for (v, st), yl in zip(ends, ys):
        ax.text(306, yl, f"{v:.0f} %", va="center", ha="left", fontsize=15, color=C.INK)
        ax.plot([300, 304], [v, yl], color=C.RULE, linewidth=1)
    ax.set_xscale("log")
    ax.set_xlim(1, 400)
    ax.set_xticks([1, 3, 10, 30, 100, 300])
    ax.set_xticklabels(["1", "3", "10", "30", "100", "300"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("number of docking poses sampled, N")
    ax.set_ylabel("% complexes with ≥ 1 pose within 2 Å")
    ax.legend(loc="lower right", title="receptor state, perturbed start")
    grid(ax, "y")
    save(fig, "p2b_success_vs_n.png")


def p2c_success_at_k():
    per = pd.read_parquet(ROOT / "data/figures/benchmark/per_complex_protocol_pdbbind_rmsd_to_crystal_idelta_score_2A.parquet",
                          columns=["pdb", "protocol", "first_hit_rank", "n"])
    k = np.arange(1, 301)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for st in ("crystal", "relax", "apo_relax"):
        r = per.loc[per["protocol"] == f"{st}_docking_perturb", "first_hit_rank"].to_numpy(float)
        r = np.where(np.isnan(r), np.inf, r)
        curve = 100 * np.array([(r < kk).mean() for kk in k])    # first_hit_rank is 0-based
        ax.plot(k, curve, color=STATE_COL[st], label=STATE_LAB[st])
        ax.text(302, curve[-1], f"{curve[-1]:.0f} %", va="center", ha="left", fontsize=15, color=C.INK)
        ax.plot([1], [curve[0]], "o", color=STATE_COL[st], markeredgecolor="white", markeredgewidth=2, zorder=4)
        ax.text(1.09, curve[0], f"{curve[0]:.0f} %", fontsize=15, color=C.INK, va="center", zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    ax.set_xscale("log")
    ax.set_xlim(1, 400)
    ax.set_xticks([1, 3, 10, 30, 100, 300])
    ax.set_xticklabels(["1", "3", "10", "30", "100", "300"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("k best-scored poses considered (interface delta)")
    ax.set_ylabel("% complexes with a hit\namong the k best-scored")
    ax.legend(loc="lower right", title="receptor state, perturbed start")
    grid(ax, "y")
    save(fig, "p2c_success_at_k.png")


# =====================================================================================
# Panel 3
# =====================================================================================
APPROACHES = [("reweight_rosetta", "reweighted terms\n(non-negative, Rosetta start)"), ("reweight_random", "reweighted terms\n(non-negative, random start)"),
              ("tree", "LambdaRank tree"), ("ranker", "MLP ranker")]


def p3a_approaches():
    r = pd.read_csv(ROOT / "data/figures/ranking/ranking_results.csv")
    r = r[(r["split"] == "lppdbbind") & (r["protocol"] == HP) & (r["set"] == "pdbbind") & (r["scorer"] != "idelta_score")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharey=True)
    base = pd.read_csv(ROOT / "data/figures/ranking/ranking_results.csv")
    base = base[(base["split"] == "lppdbbind") & (base["protocol"] == HP) & (base["set"] == "pdbbind") & (base["scorer"] == "idelta_score")].iloc[0]
    y = np.arange(len(APPROACHES))[::-1]
    for ax, k in zip(axes, (1, 5, 10)):
        for yi, (key, lab) in zip(y, APPROACHES):
            row = r[r["approach"] == key].iloc[0]
            d, lo, hi = row[f"d_top{k}"], row[f"d_top{k}_lo"], row[f"d_top{k}_hi"]
            ax.plot([lo, hi], [yi, yi], color=C.BLUE, linewidth=3, solid_capstyle="round")
            ax.plot([d], [yi], "o", color=C.BLUE, markersize=11, markeredgecolor="white", markeredgewidth=2)
        ax.axvline(0, color=C.INK2, linewidth=1.2)
        ax.set_xlim(-3, 4)
        ax.set_xlabel(f"Δ Success@{k} vs unmodified\n(unmodified: {base[f'top{k}']:.1f} %)")
        grid(ax, "x")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for _, lab in APPROACHES])
    fig.subplots_adjust(wspace=0.12)
    save(fig, "p3a_approaches_delta.png")


def p3b_oracle():
    g = pd.read_csv(ROOT / "data/figures/degeneracy/oracle_gap.csv")
    t = g[(g["split"] == "lppdbbind") & (g["set"] == "pdbbind") & (g["protocol"] == HP) & (g["n_hit"] >= 2)]
    cols = [("top1_idelta_score", "unmodified interface delta", C.GRAY), ("top1_reweight_rosetta", "reweighted terms", C.BLUE), ("top1_tree", "LambdaRank tree", C.BLUE),
            ("top1_ranker", "MLP ranker", C.BLUE), ("top1_oracle_cv", "per-complex oracle,\ncross-validated", C.BURGUNDY), ("top1_oracle_in", "per-complex oracle,\nin-sample (ceiling)", C.BURGUNDY)]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(t), size=(2000, len(t)))
    fig, ax = plt.subplots(figsize=(11, 6.2))
    y = np.arange(len(cols))[::-1]
    for yi, (c, lab, col) in zip(y, cols):
        v = t[c].to_numpy(float)
        m = 100 * v.mean()
        b = 100 * v[idx].mean(axis=1)
        lo, hi = np.percentile(b, [2.5, 97.5])
        ax.plot([lo, hi], [yi, yi], color=col, linewidth=3, solid_capstyle="round")
        ax.plot([m], [yi], "o", color=col, markersize=11, markeredgecolor="white", markeredgewidth=2)
        ax.text(hi + 0.4, yi, f"{m:.1f}", va="center", fontsize=15, color=C.INK)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab, _ in cols])
    ax.set_xlabel(f"Success@1, % of the {len(t):,} LP-PDBBind test runs with ≥ 2 hits")
    ax.set_xlim(0, 100)
    grid(ax, "x")
    save(fig, "p3b_oracle_ceiling.png")


def p3c_decoys_hexbin():
    runs = pd.read_parquet(ROOT / "data/ranking/degeneracy/runs.parquet", columns=["set", "protocol", "n_hit", "best_hit", "best_d_eu", "median_cc_eu", "best_d_idelta_nn"])
    x = runs[(runs["set"] == "pdbbind") & (runs["protocol"] == HP) & (runs["n_hit"] >= 2) & ~runs["best_hit"]].dropna()
    ratio = x["best_d_eu"] / x["median_cc_eu"]
    fig, ax = plt.subplots(figsize=(10, 7))
    hb = ax.hexbin(np.log10(ratio), x["best_d_idelta_nn"], gridsize=38, cmap="thesis_seq", mincnt=1, linewidths=0.2, edgecolors="white")
    ax.axvline(0, color=C.INK2, linewidth=1.5)
    ax.axhline(0, color=C.INK2, linewidth=1.5)
    ax.set_xticks([-1, 0, 1, 2])
    ax.set_xticklabels(["0.1", "1", "10", "100"])
    ax.set_xlabel("distance of the winning decoy to the nearest correct pose,\nin units of the run's correct–correct spread (energy space)")
    ax.set_ylabel("interface delta: winning decoy minus\nnearest correct pose (REU)")
    ax.set_ylim(-25, 10)
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label(f"Top-1 failures (n = {len(x):,})")
    cb.outline.set_visible(False)
    ax.text(0.03, 0.04, "decoy scores better ↓", transform=ax.transAxes, fontsize=14, color=C.INK2)
    ax.text(0.42, 0.95, "far from any correct pose →", transform=ax.transAxes, fontsize=14, color=C.INK2)
    save(fig, "p3c_optional_energy_space_hexbin.png")


def p3c_failure_margin():
    """Top-1 failures of apo_relax · perturb on all complete PDBbind runs with a hit: RMSD of the winning
    pose against its interface-delta margin over the best correct pose of the same run."""
    import pyarrow.parquet as pq
    d = pq.read_table(ROOT / "data/docking_stats/pdbbind_full/docked.parquet", columns=["pdb", "idelta_score", "rmsd_to_crystal"],
                      filters=[("protocol", "=", HP)]).to_pandas()
    cx = pd.read_parquet(ROOT / "data/docking_stats/pdbbind_full/complexes.parquet", columns=["pdb", "complete"])
    d = d[d["pdb"].isin(cx.loc[cx["complete"].eq(True), "pdb"])]
    win = d.loc[d.groupby("pdb")["idelta_score"].idxmin()].set_index("pdb")
    best_hit = d[d["rmsd_to_crystal"] <= 2].groupby("pdb")["idelta_score"].min()
    f = win.join(best_hit.rename("best_hit_score"), how="inner")
    f = f[f["rmsd_to_crystal"] > 2]
    margin = f["idelta_score"] - f["best_hit_score"]          # ≤ 0: the wrong pose wins by |margin| REU
    print(f"p3c: {len(f):,} Top-1 failures with a hit in the run; margin median {margin.median():.2f} REU, "
          f"q25 {margin.quantile(.25):.2f}, q75 {margin.quantile(.75):.2f}; within 1 REU {100 * (margin > -1).mean():.0f} %; "
          f"winner > 5 Å: {100 * (f['rmsd_to_crystal'] > 5).mean():.0f} %, winner 2-3 Å: {100 * (f['rmsd_to_crystal'] <= 3).mean():.0f} %")
    fig, ax = plt.subplots(figsize=(10, 7))
    hb = ax.hexbin(f["rmsd_to_crystal"].clip(upper=16), margin.clip(lower=-20), gridsize=36, cmap="thesis_seq", mincnt=1,
                   linewidths=0.2, edgecolors="white", extent=(2, 16, -20, 0))
    ax.axvline(5, color=C.INK2, linewidth=1.2)
    ax.axhline(-1, color=C.INK2, linewidth=1.2)
    ax.text(5.15, -19.3, "> 5 Å: not a near miss", fontsize=14, color=C.INK2)
    ax.text(15.8, -0.75, "wins by less than 1 REU", fontsize=14, color=C.INK2, ha="right", va="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    ax.set_xlim(2, 16)
    ax.set_ylim(-20, 0.3)
    ax.set_xlabel("RMSD of the best-scored pose to the crystal ligand (Å)")
    ax.set_ylabel("score margin: best-scored pose minus\nbest correct pose of the same run (REU)")
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label(f"Top-1 failures (n = {len(f):,})")
    cb.outline.set_visible(False)
    save(fig, "p3c_top1_failure_margin.png")


def _decoy_contributions():
    """Top-1 failures of apo_relax · perturb (PDBbind, complete runs with a hit): the weighted contribution of every
    interface term to the margin by which the best-scored (wrong) pose beats the best correct pose of the run."""
    import pyarrow.parquet as pq
    from ranking.data import FEATURE_COLS, rosetta_weights
    d = pq.read_table(ROOT / "data/docking_stats/pdbbind_full/docked.parquet", columns=["pdb", "idelta_score", "rmsd_to_crystal"] + FEATURE_COLS,
                      filters=[("protocol", "=", HP)]).to_pandas()
    cx = pd.read_parquet(ROOT / "data/docking_stats/pdbbind_full/complexes.parquet", columns=["pdb", "complete"])
    d = d[d["pdb"].isin(cx.loc[cx["complete"].eq(True), "pdb"])]
    win = d.loc[d.groupby("pdb")["idelta_score"].idxmin()].set_index("pdb")
    hits = d[d["rmsd_to_crystal"] <= 2]
    best = hits.loc[hits.groupby("pdb")["idelta_score"].idxmin()].set_index("pdb")
    f = win.join(best, rsuffix="_hit", how="inner")
    f = f[f["rmsd_to_crystal"] > 2]
    contrib = (f[FEATURE_COLS].to_numpy() - f[[c + "_hit" for c in FEATURE_COLS]].to_numpy()) * rosetta_weights()
    return contrib, [c.replace("raw_delta_", "") for c in FEATURE_COLS]


TERM_LABELS = {"fa_atr": "attraction (fa_atr)", "fa_rep": "repulsion (fa_rep)", "fa_sol": "solvation (fa_sol)", "fa_elec": "electrostatics (fa_elec)",
               "fa_pair": "pair potential (fa_pair)", "hbond_bb_sc": "H-bond backbone (hbond_bb_sc)", "hbond_sc": "H-bond side chain (hbond_sc)"}


def p3e_term_balance():
    """Per term: share of the failures in which the term favours the wrong pose against the share in which it favours the correct one."""
    C, terms = _decoy_contributions()
    fig, ax = plt.subplots(figsize=(11, 6.2))
    y = np.arange(len(terms))[::-1]
    for yi, j in zip(y, range(len(terms))):
        c = C[:, j]
        neg, pos = 100 * (c < -1e-9).mean(), 100 * (c > 1e-9).mean()
        ax.barh(yi, -neg, color=C_.BURGUNDY, height=0.6)
        ax.barh(yi, pos, color=C_.BLUE, height=0.6)
        ax.text(-neg - 1.5, yi, f"{neg:.0f} %", ha="right", va="center", fontsize=15, color=C_.INK)
        ax.text(pos + 1.5, yi, f"{pos:.0f} %", ha="left", va="center", fontsize=15, color=C_.INK)
    ax.axvline(0, color=C_.INK2, linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([TERM_LABELS[t] for t in terms])
    ax.set_xlim(-95, 95)
    ax.set_xticks([-80, -60, -40, -20, 0, 20, 40, 60, 80])
    ax.set_xticklabels(["80", "60", "40", "20", "0", "20", "40", "60", "80"])
    ax.set_xlabel(f"% of the {len(C):,} Top-1 failures")
    ax.legend(handles=[matplotlib.patches.Patch(color=C_.BURGUNDY, label="term favours the wrong pose"), matplotlib.patches.Patch(color=C_.BLUE, label="term favours the correct pose")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    grid(ax, "x")
    save(fig, "p3e_decoy_term_balance.png")


def p3f_decoy_archetypes(k: int = 4):
    """k-means archetypes of the per-term contributions: the main ways a wrong pose wins."""
    from sklearn.cluster import KMeans
    C, terms = _decoy_contributions()
    Z = C / C.std(0)
    km = KMeans(k, n_init=10, random_state=0).fit(Z)
    order = np.argsort(-np.bincount(km.labels_))
    fig, axes = plt.subplots(1, k, figsize=(4.2 * k, 6.2), sharey=True)
    y = np.arange(len(terms))[::-1]
    for ax, c in zip(axes, order):
        m = km.labels_ == c
        med = np.median(C[m], axis=0)
        ax.barh(y, med, color=[C_.BURGUNDY if v < 0 else C_.BLUE for v in med], height=0.6)
        ax.axvline(0, color=C_.INK2, linewidth=1.2)
        ax.set_xlim(-5.5, 5.5)
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.text(0.5, 1.02, f"{100 * m.mean():.0f} % of failures", transform=ax.transAxes, ha="center", va="bottom", fontsize=16, color=C_.INK)
        grid(ax, "x")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([TERM_LABELS[t] for t in terms])
    fig.text(0.5, -0.01, "median contribution of the term to the wrong pose's margin (REU)\nnegative = favours the wrong pose, positive = favours the correct pose", ha="center", va="top", fontsize=16, color=C_.INK)
    fig.subplots_adjust(wspace=0.12)
    save(fig, "p3f_decoy_archetypes.png")


def p3g_atr_vs_sol():
    """The two dominant terms against each other: the trade-off that no weighting resolves."""
    C, terms = _decoy_contributions()
    ia, isol = terms.index("fa_atr"), terms.index("fa_sol")
    x, yv = np.clip(C[:, ia], -12, 12), np.clip(C[:, isol], -12, 12)
    fig, ax = plt.subplots(figsize=(8.5, 8))
    hb = ax.hexbin(x, yv, gridsize=34, cmap="thesis_seq", mincnt=1, linewidths=0.2, edgecolors="white", extent=(-12, 12, -12, 12))
    ax.axhline(0, color=C_.INK2, linewidth=1.2)
    ax.axvline(0, color=C_.INK2, linewidth=1.2)
    ax.plot([-12, 12], [12, -12], color=C_.RULE, linewidth=1.2)
    ax.text(-11.5, -11.4, "more contacts,\nless desolvation", fontsize=13, color=C_.INK2, va="bottom", ha="left")
    ax.text(11.5, -11.4, "fewer contacts,\nmuch less desolvation", fontsize=13, color=C_.INK2, va="bottom", ha="right")
    ax.text(-11.5, 11.4, "more contacts,\nmore desolvation", fontsize=13, color=C_.INK2, va="top", ha="left")
    ax.text(11.5, 11.4, "wrong pose relative\nto the correct pose:", fontsize=13, color=C_.INK2, va="top", ha="right")
    ax.set_xlabel("attraction: wrong minus correct pose (REU)")
    ax.set_ylabel("solvation: wrong minus correct pose (REU)")
    ax.set_aspect("equal")
    cb = fig.colorbar(hb, ax=ax, pad=0.02, shrink=0.8)
    cb.set_label(f"Top-1 failures (n = {len(C):,})")
    cb.outline.set_visible(False)
    save(fig, "p3g_decoy_attraction_vs_solvation.png")


def p3d_weights():
    defaults = json.loads((ROOT / "docking_analysis/scfx_weights.json").read_text())
    learned = dict(l.split() for l in (ROOT / "data/ranking/reweight_rosetta_lppdbbind/weights.wts").read_text().strip().splitlines())
    terms = ["fa_atr", "fa_rep", "fa_sol", "fa_elec", "fa_pair", "hbond_bb_sc", "hbond_sc"]
    fig, ax = plt.subplots(figsize=(10, 6.2))
    y = np.arange(len(terms))[::-1]
    for yi, t in zip(y, terms):
        d, l = float(defaults[t]), float(learned[t])
        ax.plot([d, l], [yi, yi], color=C.RULE, linewidth=3, zorder=1)
        ax.plot([d], [yi], "o", color=C.BLUE_L, markersize=12, markeredgecolor="white", markeredgewidth=2, zorder=2)
        ax.plot([l], [yi], "o", color=C.BLUE, markersize=12, markeredgecolor="white", markeredgewidth=2, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(terms)
    ax.set_xlabel("weight, normalised to fa_atr = 0.8 (all seven free in training)")
    ax.set_xlim(0, 1.5)
    ax.legend(handles=[Line2D([], [], marker="o", color=C.BLUE_L, linestyle="", markersize=12, label="Rosetta default (ligand.wts)"),
                       Line2D([], [], marker="o", color=C.BLUE, linestyle="", markersize=12, label="learned for pose ranking (LP-PDBBind)")],
              loc="lower left", bbox_to_anchor=(0.0, 0.0))
    grid(ax, "x")
    save(fig, "p3d_learned_weights.png")


# =====================================================================================
# Panel 4
# =====================================================================================
def p4a_mae():
    r = pd.read_csv(ROOT / "data/affinity/results.csv")
    base = (r["label_set"] == "kdki") & (r["split"] == "lppdbbind") & (r["eval_set"] == "test") & (r["loss"] == "l1")
    def row(pool, agg, pred):
        return r[base & (r["pool"] == pool) & (r["aggregation"] == agg) & (r["predictor"] == pred)].iloc[0]
    items = [("constant (training median)", row(HP, "best", "constant"), C.GRAY),
             ("best-scored pose: interface delta, linearly calibrated", row(HP, "best", "unmodified"), C.BLUE),
             ("ligand heavy-atom count", row(HP, "best", "size"), C.BLUE),
             ("best-scored pose: reweighted interface terms", row(HP, "best", "reweight"), C.BLUE),
             ("reweighted terms + heavy-atom count", row(HP, "best", "reweight_size"), C.BLUE),
             ("best-scored correct pose (RMSD ≤ 2 Å): interface delta", row(HP, "best_hit", "unmodified"), C.BURGUNDY),
             ("relaxed crystal complex: interface delta", row("relax_ref", "best", "unmodified"), C.BURGUNDY)]
    fig, ax = plt.subplots(figsize=(12, 6.4))
    y = np.arange(len(items))[::-1]
    const = items[0][1]["mae"]
    ax.axvline(const, color=C.GRAY, linewidth=1.5)
    for yi, (lab, rr, col) in zip(y, items):
        ax.plot([rr["mae_lo"], rr["mae_hi"]], [yi, yi], color=col, linewidth=3, solid_capstyle="round")
        ax.plot([rr["mae"]], [yi], "o", color=col, markersize=12, markeredgecolor="white", markeredgewidth=2)
        ax.text(rr["mae_hi"] + 0.03, yi, f"{rr['mae']:.2f}", va="center", fontsize=15, color=C.INK)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for lab, _, _ in items], fontsize=15)
    ax.set_xlabel("mean absolute error in pK, LP-PDBBind test complexes (n = 1,874)")
    ax.set_xlim(0, 2)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    grid(ax, "x")
    save(fig, "p4a_mae_predictors.png")


def p4b_scatter(pred: str = "reweight", name: str = "p4b_scatter_reweighted.png", ylabel: str = "predicted pK (reweighted interface terms)"):
    p = pd.read_parquet(ROOT / "data/affinity/predictions.parquet")
    p = p[(p["label_set"] == "kdki") & (p["split"] == "lppdbbind") & (p["pool"] == HP) & (p["aggregation"] == "best") & (p["eval_set"] == "test") & (p["loss"] == "l1")]
    x, yv = p["pk"].to_numpy(float), p[f"pred_{pred}"].to_numpy(float)
    print(f"p4b {pred}: slope {np.polyfit(x, yv, 1)[0]:.2f}, MAE {np.abs(yv - x).mean():.2f}")
    fig, ax = plt.subplots(figsize=(8.5, 8))
    hb = ax.hexbin(x, yv, gridsize=30, cmap="thesis_seq", mincnt=1, linewidths=0.2, edgecolors="white", extent=(1, 13, 1, 13), vmin=0, vmax=32)
    ax.plot([1, 13], [1, 13], color=C.INK2, linewidth=1.5)
    a, b = np.polyfit(x, yv, 1)
    xx = np.array([x.min(), x.max()])
    ax.plot(xx, a * xx + b, color=C.BURGUNDY, linewidth=2.5)
    ax.text(0.03, 0.93, f"slope of prediction on label: {a:.2f}", transform=ax.transAxes, fontsize=15, color=C.INK2)
    ax.set_xlim(1, 13)
    ax.set_ylim(1, 13)
    ax.set_xticks(range(2, 13, 2))
    ax.set_yticks(range(2, 13, 2))
    ax.set_xlabel("experimental pK")
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal")
    cb = fig.colorbar(hb, ax=ax, pad=0.02, shrink=0.8)
    cb.set_label("complexes")
    cb.outline.set_visible(False)
    save(fig, name)


def p4c_certified():
    p = pd.read_parquet(ROOT / "data/affinity/predictions.parquet")
    p = p[(p["label_set"] == "kdki") & (p["split"] == "lppdbbind") & (p["pool"] == HP) & (p["aggregation"] == "best") & (p["eval_set"] == "test") & (p["loss"] == "l1")]
    th = np.arange(2, 10.01, 0.1)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.plot(th, [100 * (p["pk"] >= t).mean() for t in th], color=C.INK2, linewidth=2.5, label="experimental pK ≥ threshold")
    for col, color, lab in (("cp_reweight_size", C.BLUE, "95 % lower bound, reweighted terms + size"), ("cp_size", C.BURGUNDY, "95 % lower bound, heavy-atom count"),
                            ("cp_constant", C.OCHRE, "95 % lower bound, constant")):
        ax.plot(th, [100 * (p[col] >= t).mean() for t in th], color=color, label=lab)
    for t, lab in ((5, "10 µM"), (6, "1 µM")):
        ax.axvline(t, color=C.RULE, linewidth=1.2)
        ax.text(t + 0.05, 97, lab, fontsize=14, color=C.INK2)
    ax.set_xlabel("pK threshold")
    ax.set_ylabel("% of test complexes above the threshold")
    ax.set_xlim(2, 10)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=1.5)
    grid(ax, "y")
    save(fig, "p4c_optional_certified_share.png")


def p4c_affinity_weights():
    defaults = json.loads((ROOT / "docking_analysis/scfx_weights.json").read_text())
    learned = dict(l.split() for l in (ROOT / "data/affinity/weights_nonneg_lppdbbind.wts").read_text().strip().splitlines())
    terms = ["fa_atr", "fa_rep", "fa_sol", "fa_elec", "fa_pair", "hbond_bb_sc", "hbond_sc"]
    fig, ax = plt.subplots(figsize=(10, 6.2))
    y = np.arange(len(terms))[::-1]
    for yi, t in zip(y, terms):
        d, l = float(defaults[t]), max(float(learned[t]), 0.0)
        ax.plot([d, l], [yi, yi], color=C.RULE, linewidth=3, zorder=1)
        ax.plot([d], [yi], "o", color=C.BURGUNDY_L, markersize=12, markeredgecolor="white", markeredgewidth=2, zorder=2)
        ax.plot([l], [yi], "o", color=C.BURGUNDY, markersize=12, markeredgecolor="white", markeredgewidth=2, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(terms)
    ax.set_xlabel("weight, normalised to fa_atr = 0.8 (non-negative fit to pK)")
    ax.set_xlim(0, 1.5)
    ax.legend(handles=[Line2D([], [], marker="o", color=C.BURGUNDY_L, linestyle="", markersize=11, label="Rosetta default\n(ligand.wts)"),
                       Line2D([], [], marker="o", color=C.BURGUNDY, linestyle="", markersize=11, label="learned for affinity\n(LP-PDBBind)")],
              loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=14, labelspacing=0.9)
    grid(ax, "x")
    save(fig, "p4c_affinity_weights.png")


def p4f_ordinal_auc():
    """Can the score tell classes of binders apart? Test AUC of 'pK >= t' per threshold on LP-PDBBind: the raw
    interface delta and the raw heavy-atom count (no fit) against the threshold classifiers on the terms + size
    (+ the 3 A basin count)."""
    from sklearn.metrics import roc_auc_score
    a = pd.read_csv(ROOT / "data/affinity/ordinal/auc.csv")
    a = a[(a["split"] == "lppdbbind") & (a["eval_set"] == "test") & (a["family"] == "free")]
    pr = pd.read_parquet(ROOT / "data/affinity/ordinal/predictions.parquet")
    pr = pr[(pr["split"] == "lppdbbind") & (pr["eval_set"] == "test")]
    th = sorted(a["threshold"].unique())
    raw = {"idelta": [roc_auc_score(pr["pk"] >= t, -pr["idelta_score"]) for t in th], "size": [roc_auc_score(pr["pk"] >= t, pr["ligand_n_heavy"]) for t in th]}
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for fs, col, lab, ls in (("terms_size_basins", C_.BLUE, "classifiers: reweighted terms + size + basin count (3 Å)", "-"),
                             ("terms_size", C_.BLUE_L, "classifiers: reweighted terms + size", "-")):
        t = a[a["features"] == fs].sort_values("threshold")
        ax.plot(t["threshold"], t["auc"], color=col, marker="o", markersize=9, markeredgecolor="white", markeredgewidth=2, label=lab, linestyle=ls)
    ax.plot(th, raw["size"], color=C_.BURGUNDY, marker="o", markersize=9, markeredgecolor="white", markeredgewidth=2, label="heavy-atom count as is (no fit)")
    ax.plot(th, raw["idelta"], color=C_.GRAY, marker="o", markersize=9, markeredgecolor="white", markeredgewidth=2, label="Rosetta interface delta as is (no fit)")
    ax.axhline(0.5, color=C_.RULE, linewidth=1.2)
    ax.text(10.1, 0.505, "chance", fontsize=13, color=C_.INK2, va="bottom", ha="right")
    ax.set_xlabel("pK threshold t (classes: pK ≥ t against the rest)")
    ax.set_ylabel("AUC on the LP-PDBBind test complexes")
    ax.set_xticks(range(3, 11))
    ax.set_ylim(0.45, 1.0)
    ax.legend(loc="upper right", fontsize=14)
    grid(ax, "y")
    save(fig, "p4f_ordinal_auc.png")


def p4b_scatter_ordinal():
    p = pd.read_parquet(ROOT / "data/affinity/ordinal/predictions.parquet")
    p = p[(p["split"] == "lppdbbind") & (p["eval_set"] == "test")]
    x, yv = p["pk"].to_numpy(float), p["median_free:terms_size"].to_numpy(float)
    print(f"p4b ordinal: slope {np.polyfit(x, yv, 1)[0]:.2f}, MAE {np.abs(yv - x).mean():.2f}")
    fig, ax = plt.subplots(figsize=(8.5, 8))
    hb = ax.hexbin(x, yv, gridsize=30, cmap="thesis_seq", mincnt=1, linewidths=0.2, edgecolors="white", extent=(1, 13, 1, 13), vmin=0, vmax=32)
    ax.plot([1, 13], [1, 13], color=C_.INK2, linewidth=1.5)
    a, b = np.polyfit(x, yv, 1)
    xx = np.array([x.min(), x.max()])
    ax.plot(xx, a * xx + b, color=C_.BURGUNDY, linewidth=2.5)
    ax.text(0.03, 0.93, f"slope of prediction on label: {a:.2f}", transform=ax.transAxes, fontsize=15, color=C_.INK2)
    ax.set_xlim(1, 13)
    ax.set_ylim(1, 13)
    ax.set_xticks(range(2, 13, 2))
    ax.set_yticks(range(2, 13, 2))
    ax.set_xlabel("experimental pK")
    ax.set_ylabel("predicted pK\n(threshold classifiers, median)")
    ax.set_aspect("equal")
    cb = fig.colorbar(hb, ax=ax, pad=0.02, shrink=0.8)
    cb.set_label("complexes")
    cb.outline.set_visible(False)
    save(fig, "p4b_scatter_ordinal.png")


def p4d_basin_count_effect():
    g = pd.concat([pd.read_csv(ROOT / "data/affinity/basin_test/grid_results.csv"), pd.read_csv(ROOT / "data/affinity/basin_test_c3_4/grid_results.csv")], ignore_index=True)
    g = g[(g["pool"] == HP) & (g["eval_set"] == "test") & (g["loss"] == "l1") & (g["predictor"] == "reweight_size_nbasins")]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.axhline(0, color=C.INK2, linewidth=1.2)
    for j, (split, col) in enumerate(SPLIT_COL.items()):
        s = g[g["split"] == split].sort_values("cutoff")
        x = s["cutoff"].to_numpy() + (j - 1) * 0.08
        ax.plot(x, s["d_mae_vs_rws"], color=col, label=SPLIT_LAB[split], zorder=3)
        for xi, lo, hi in zip(x, s["d_mae_vs_rws_lo"], s["d_mae_vs_rws_hi"]):
            ax.plot([xi, xi], [lo, hi], color=col, linewidth=2.5, solid_capstyle="round", zorder=2)
        ax.plot(x, s["d_mae_vs_rws"], "o", color=col, markersize=10, markeredgecolor="white", markeredgewidth=2, zorder=4)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("RMSD cutoff of the basin clustering (Å)")
    ax.set_ylabel("Δ MAE in pK when the number of basins\nis added to reweighted terms + size")
    ax.set_ylim(-0.1, 0.03)
    ax.legend(loc="lower left")
    grid(ax, "y")
    save(fig, "p4d_basin_count_effect.png")


def p4e_fragmentation():
    runs = pd.concat([pd.read_parquet(ROOT / f"data/affinity/{d}/runs.parquet", columns=["set", "protocol", "cutoff", "n_basins", "best_population", "n_singletons"])
                      for d in ("basins", "basins_c3_4")], ignore_index=True)
    r = runs[(runs["set"] == "pdbbind") & (runs["protocol"] == HP)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, col, lab in zip(axes, ("n_basins", "best_population"), ("basins per run (300 poses)", "poses in the basin\nof the best-scored pose")):
        q = r.groupby("cutoff")[col].quantile([0.25, 0.5, 0.75]).unstack()
        ax.fill_between(q.index, q[0.25], q[0.75], color=C.BLUE_L, alpha=0.45, linewidth=0)
        ax.plot(q.index, q[0.5], color=C.BLUE, marker="o", markersize=10, markeredgecolor="white", markeredgewidth=2)
        for xi, m in zip(q.index, q[0.5]):
            ax.text(xi + 0.08, m, f"{m:.0f}", fontsize=15, color=C.INK, va="center")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("RMSD cutoff of the basin clustering (Å)")
        ax.set_ylabel(lab)
        ax.set_ylim(0, None)
        grid(ax, "y")
    axes[0].legend(handles=[Line2D([], [], color=C.BLUE, marker="o", label="median"), matplotlib.patches.Patch(color=C.BLUE_L, alpha=0.45, label="interquartile range")], loc="upper right")
    fig.subplots_adjust(wspace=0.3)
    save(fig, "p4e_basin_fragmentation.png")


if __name__ == "__main__":
    for fn in (p1a_funnel, p1b_labels, p2a_sampling_vs_ranking, p2b_success_vs_n, p2c_success_at_k,
               p3a_approaches, p3b_oracle, p3c_failure_margin, p3c_decoys_hexbin, p3d_weights,
               p3e_term_balance, p3f_decoy_archetypes, p3g_atr_vs_sol,
               p4a_mae, p4c_affinity_weights, p4c_certified, p4d_basin_count_effect, p4e_fragmentation, p4f_ordinal_auc, p4b_scatter_ordinal):
        fn()
    p4b_scatter("unmodified", "p4b_scatter_unmodified.png", "predicted pK (interface delta, calibrated)")
    p4b_scatter("reweight", "p4b_scatter_reweighted.png", "predicted pK (reweighted interface terms)")
