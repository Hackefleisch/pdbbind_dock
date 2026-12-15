"""
start_dependency.report
-----------------------
The tables and figures of Josephine Eboh's starting-position study (Paper 1, section 6), from
the tables written by :mod:`start_dependency.import_source`.

Output under ``<OUTPUT_DIR>/start_dependency/``::

    start_dependency_tables.md    the five tables (overview, success vs starting RMSD,
                                  minimised vs clashing starts, sampling vs ranking,
                                  and the complete per-start table)
    success_vs_start_rmsd.png     success rate against starting RMSD, per variant
    sampling_vs_ranking.png       lowest RMSD reached and RMSD of the best-scoring pose
    pose_rmsd_distributions.png   the distribution of pose RMSD per starting-RMSD bin

Usage::

    uv run python -m start_dependency.report [--no-figures]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from docking_analysis.constants import OUTPUT_DIR, REPO_ROOT  # noqa: E402

from .data import (  # noqa: E402
    PDB_IDS,
    POSES_PATH,
    RMSD_BIN_LABELS,
    SUCCESS_RMSD,
    VARIANTS,
    load_poses,
    load_runs,
    rmsd_bin,
)

# the dissertation palette (scripts/thesis_colors.py), with a plain fallback
sys.path.insert(0, str(REPO_ROOT / "scripts"))
try:
    import thesis_colors as C  # noqa: E402

    BLUE, BURGUNDY, OCHRE, GRID, INK2 = C.BLUE, C.BURGUNDY, C.OCHRE, C.GRID, C.INK2
except Exception:  # pragma: no cover - only if the palette module is missing
    BLUE, BURGUNDY, OCHRE, GRID, INK2 = "#2058BC", "#8F1C3D", "#C58501", "#E6E8EB", "#535861"

DIR_COLOR = {"no_perturb": BLUE, "perturb": BURGUNDY}
DIR_LABEL = {"no_perturb": "no perturbation", "perturb": "perturbation (5 Å)"}
VARIANT_LABEL = {
    "high_res": "minimised starts (high-resolution stage)",
    "no_high_res": "clashing starts (no high-resolution stage)",
}
MARKERS = {p: m for p, m in zip(PDB_IDS, ["o", "s", "D", "^", "v", "P"])}


# --------------------------------------------------------------------------- tables
def _fmt(x: float, nd: int = 1) -> str:
    return "–" if pd.isna(x) else f"{x:.{nd}f}"


def _md(df: pd.DataFrame) -> str:
    """A GitHub markdown table from a DataFrame (``to_markdown`` needs tabulate)."""
    cols = [str(c) for c in df.columns]
    body = [[("" if pd.isna(v) else str(v)) for v in row] for row in df.itertuples(index=False)]
    width = [max(len(c), *(len(r[i]) for r in body)) if body else len(c) for i, c in enumerate(cols)]
    lines = ["| " + " | ".join(c.ljust(w) for c, w in zip(cols, width)) + " |",
             "|" + "|".join("-" * (w + 2) for w in width) + "|"]
    lines += ["| " + " | ".join(v.ljust(w) for v, w in zip(r, width)) + " |" for r in body]
    return "\n".join(lines)


def convention_table(runs: pd.DataFrame) -> str:
    """What changing the RMSD convention does to the success rates.

    Her published number -> symmetry correction on her own reference -> this project's
    convention (symmetry-corrected against the crystal ligand).
    """
    rows = []
    for (variant, direction), g in runs.groupby(["variant", "direction"], sort=True):
        w = g.n_poses.sum()
        rows.append({
            "variant": variant, "direction": direction, "runs": len(g), "poses": int(w),
            "hers (name-matched, vs relaxed)": f"{(g.success_rate_relax * g.n_poses).sum() / w:.2f}",
            "+ symmetry (vs relaxed)": f"{(g.success_rate_relax_sym * g.n_poses).sum() / w:.2f}",
            "+ crystal reference (used here)": f"{100 * g.n_success.sum() / w:.2f}",
        })
    total = {
        "variant": "all", "direction": "all", "runs": len(runs), "poses": int(runs.n_poses.sum()),
        "hers (name-matched, vs relaxed)":
            f"{(runs.success_rate_relax * runs.n_poses).sum() / runs.n_poses.sum():.2f}",
        "+ symmetry (vs relaxed)":
            f"{(runs.success_rate_relax_sym * runs.n_poses).sum() / runs.n_poses.sum():.2f}",
        "+ crystal reference (used here)":
            f"{100 * runs.n_success.sum() / runs.n_poses.sum():.2f}",
    }
    return _md(pd.DataFrame(rows + [total]))


def overview_table(runs: pd.DataFrame) -> str:
    rows = []
    for (pdb, variant), g in runs.groupby(["pdb", "variant"], sort=True):
        wide = g.pivot(index="start", columns="direction",
                       values=["success_rate", "n_success", "n_poses"])
        rows.append({
            "complex": pdb,
            "starts": len(wide),
            "starting RMSD (Å)": f"{g.start_rmsd.min():.1f}–{g.start_rmsd.max():.1f}",
            "median start score (REU)": f"{g.start_total_score.median():,.0f}",
            "variant": variant,
            "no perturb %": 100 * wide[("n_success", "no_perturb")].sum() / wide[("n_poses", "no_perturb")].sum(),
            "perturb %": 100 * wide[("n_success", "perturb")].sum() / wide[("n_poses", "perturb")].sum(),
            "runs with ≥1 hit, no perturb": f"{int((wide[('n_success', 'no_perturb')] > 0).sum())}/{len(wide)}",
            "runs with ≥1 hit, perturb": f"{int((wide[('n_success', 'perturb')] > 0).sum())}/{len(wide)}",
        })
    df = pd.DataFrame(rows)
    out = []
    for variant in VARIANTS:
        sub = df[df.variant == variant].drop(columns="variant")
        out.append(f"**{VARIANT_LABEL[variant]}** (`{variant}`)\n")
        sub = sub.copy()
        for c in ("no perturb %", "perturb %"):
            sub[c] = sub[c].map(lambda v: f"{v:.2f}")
        out.append(_md(sub))
        out.append("")
    return "\n".join(out)


def bin_table(runs: pd.DataFrame) -> str:
    runs = runs.copy()
    runs["bin"] = pd.Categorical(runs["start_rmsd_bin"], categories=RMSD_BIN_LABELS, ordered=True)
    rows = []
    for (variant, b, direction), g in runs.groupby(["variant", "bin", "direction"], observed=True, sort=True):
        rows.append({
            "variant": variant, "starting RMSD (Å)": str(b), "direction": direction,
            "runs": len(g), "poses": int(g.n_poses.sum()),
            "success %": 100 * g.n_success.sum() / g.n_poses.sum(),
            "runs with ≥1 hit": f"{int((g.n_success > 0).sum())}/{len(g)}",
            "median best RMSD (Å)": g.best_rmsd.median(),
        })
    df = pd.DataFrame(rows)
    out = []
    for variant in VARIANTS:
        sub = df[df.variant == variant].drop(columns="variant")
        wide = sub.pivot(index="starting RMSD (Å)", columns="direction",
                         values=["runs", "poses", "success %", "runs with ≥1 hit", "median best RMSD (Å)"])
        wide = wide.reindex([b for b in RMSD_BIN_LABELS if b in wide.index])
        flat = pd.DataFrame({
            "starting RMSD (Å)": wide.index,
            "runs": wide[("runs", "no_perturb")].astype("Int64"),
            "no perturb, success %": wide[("success %", "no_perturb")].map(lambda v: _fmt(v, 2)),
            "no perturb, ≥1 hit": wide[("runs with ≥1 hit", "no_perturb")],
            "no perturb, median best RMSD": wide[("median best RMSD (Å)", "no_perturb")].map(lambda v: _fmt(v, 2)),
            "perturb, success %": wide[("success %", "perturb")].map(lambda v: _fmt(v, 2)),
            "perturb, ≥1 hit": wide[("runs with ≥1 hit", "perturb")],
            "perturb, median best RMSD": wide[("median best RMSD (Å)", "perturb")].map(lambda v: _fmt(v, 2)),
        })
        out.append(f"**{VARIANT_LABEL[variant]}** (`{variant}`)\n")
        out.append(_md(flat))
        out.append("")
    return "\n".join(out)


def variant_table(runs: pd.DataFrame) -> str:
    """Minimised against clashing starts, matched by starting-RMSD bin and direction."""
    runs = runs.copy()
    runs["bin"] = pd.Categorical(runs["start_rmsd_bin"], categories=RMSD_BIN_LABELS, ordered=True)
    rows = []
    for (b, direction), g in runs.groupby(["bin", "direction"], observed=True, sort=True):
        row = {"starting RMSD (Å)": str(b), "direction": direction}
        for variant in VARIANTS:
            s = g[g.variant == variant]
            row[f"{variant}: runs"] = len(s)
            row[f"{variant}: success %"] = (
                _fmt(100 * s.n_success.sum() / s.n_poses.sum(), 2) if len(s) else "–")
        rows.append(row)
    return _md(pd.DataFrame(rows))


def ranking_table(runs: pd.DataFrame) -> str:
    """Was a correct pose sampled, and did the score find it?"""
    rows = []
    for (variant, direction), g in runs.groupby(["variant", "direction"], sort=True):
        rows.append({
            "variant": variant, "direction": direction, "runs": len(g),
            "sampled (best RMSD < 2 Å)": f"{100 * (g.best_rmsd < SUCCESS_RMSD).mean():.1f} %",
            "ranked by total score": f"{100 * (g.rmsd_of_best_total_score < SUCCESS_RMSD).mean():.1f} %",
            "ranked by interface delta": f"{100 * (g.rmsd_of_best_interface_delta < SUCCESS_RMSD).mean():.1f} %",
            "median pose success %": f"{g.success_rate.median():.2f}",
        })
    return _md(pd.DataFrame(rows))


def per_start_table(runs: pd.DataFrame) -> str:
    out = []
    for (pdb, variant), g in runs.groupby(["pdb", "variant"], sort=True):
        wide = g.pivot(index="start", columns="direction",
                       values=["success_rate", "best_rmsd", "rmsd_of_best_total_score"])
        start_rmsd = g.drop_duplicates("start").set_index("start")[["start_rmsd", "start_total_score"]]
        flat = pd.DataFrame({
            "start": wide.index,
            "starting RMSD (Å)": start_rmsd.loc[wide.index, "start_rmsd"].map(lambda v: f"{v:.3f}"),
            "start score (REU)": start_rmsd.loc[wide.index, "start_total_score"].map(lambda v: f"{v:,.0f}"),
            "no perturb, success %": wide[("success_rate", "no_perturb")].map(lambda v: _fmt(v, 2)),
            "no perturb, best RMSD": wide[("best_rmsd", "no_perturb")].map(lambda v: _fmt(v, 2)),
            "perturb, success %": wide[("success_rate", "perturb")].map(lambda v: _fmt(v, 2)),
            "perturb, best RMSD": wide[("best_rmsd", "perturb")].map(lambda v: _fmt(v, 2)),
        }).sort_values("starting RMSD (Å)", key=lambda s: s.astype(float))
        out.append(f"**{pdb} — {VARIANT_LABEL[variant]}**\n")
        out.append(_md(flat))
        out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------- figures
def _grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_success_vs_start_rmsd(runs: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, variant in zip(axes, VARIANTS):
        sub = runs[runs.variant == variant]
        for direction in ("no_perturb", "perturb"):
            s = sub[sub.direction == direction]
            for pdb, g in s.groupby("pdb"):
                ax.scatter(g.start_rmsd, g.success_rate, s=38, marker=MARKERS[pdb],
                           color=DIR_COLOR[direction], alpha=0.85, linewidths=0)
            # binned mean over all complexes
            b = s.assign(bin=rmsd_bin(s.start_rmsd)).groupby("bin", observed=True)
            m = b.apply(lambda g: 100 * g.n_success.sum() / g.n_poses.sum(), include_groups=False)
            centre = b["start_rmsd"].median()
            ax.plot(centre, m, color=DIR_COLOR[direction], linewidth=2.0, alpha=0.9, zorder=1)
        ax.set_title(VARIANT_LABEL[variant], fontsize=10)
        ax.set_xlabel("RMSD of the starting pose to the relaxed reference (Å)")
        _grid(ax)
    axes[0].set_ylabel("poses within 2 Å (%)")
    handles = [Line2D([], [], color=DIR_COLOR[d], marker="o", linestyle="-", label=DIR_LABEL[d])
               for d in ("no_perturb", "perturb")]
    handles += [Line2D([], [], color=INK2, marker=MARKERS[p], linestyle="none", label=p) for p in PDB_IDS]
    axes[1].legend(handles=handles, fontsize=8, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_sampling_vs_ranking(runs: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), sharex="col", sharey=True)
    cols = [("best_rmsd", "lowest ligand RMSD reached (sampling)"),
            ("rmsd_of_best_total_score", "RMSD of the best-scoring pose (ranking)")]
    for i, variant in enumerate(VARIANTS):
        for j, (col, title) in enumerate(cols):
            ax = axes[i, j]
            sub = runs[runs.variant == variant]
            for direction in ("no_perturb", "perturb"):
                s = sub[sub.direction == direction]
                ax.scatter(s.start_rmsd, s[col], s=34, color=DIR_COLOR[direction],
                           alpha=0.8, linewidths=0, label=DIR_LABEL[direction])
            ax.axhline(SUCCESS_RMSD, color=OCHRE, linestyle="--", linewidth=1.4)
            ax.set_yscale("log")
            if i == 0:
                ax.set_title(title, fontsize=10)
            if i == len(VARIANTS) - 1:
                ax.set_xlabel("RMSD of the starting pose (Å)")
            if j == 0:
                ax.set_ylabel(f"{VARIANT_LABEL[variant]}\nligand RMSD (Å)", fontsize=9)
            _grid(ax, axis="both")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_pose_distributions(poses: pd.DataFrame, out: Path) -> None:
    poses = poses.assign(bin=rmsd_bin(poses.start_rmsd))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, variant in zip(axes, VARIANTS):
        sub = poses[poses.variant == variant]
        bins = [b for b in RMSD_BIN_LABELS if (sub["bin"] == b).any()]
        for k, direction in enumerate(("no_perturb", "perturb")):
            data = [sub.loc[(sub["bin"] == b) & (sub.perturb == (direction == "perturb")),
                            "rmsd_to_relax"].to_numpy() for b in bins]
            data = [d if len(d) else np.array([np.nan]) for d in data]
            pos = np.arange(len(bins)) + (k - 0.5) * 0.38
            parts = ax.violinplot(data, positions=pos, widths=0.34, showextrema=False, showmedians=True)
            for body in parts["bodies"]:
                body.set_facecolor(DIR_COLOR[direction])
                body.set_alpha(0.65)
                body.set_linewidth(0)
            parts["cmedians"].set_color(INK2)
            parts["cmedians"].set_linewidth(1.2)
        ax.axhline(SUCCESS_RMSD, color=OCHRE, linestyle="--", linewidth=1.4)
        ax.set_xticks(np.arange(len(bins)))
        ax.set_xticklabels(bins)
        ax.set_xlabel("RMSD of the starting pose (Å)")
        ax.set_title(VARIANT_LABEL[variant], fontsize=10)
        ax.set_ylim(0, 18)
        _grid(ax)
    axes[0].set_ylabel("ligand RMSD of the docked pose (Å)")
    axes[1].legend(handles=[Line2D([], [], color=DIR_COLOR[d], linewidth=7, alpha=0.65, label=DIR_LABEL[d])
                            for d in ("no_perturb", "perturb")], fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- CLI
LEGEND = f"""\
Josephine Eboh's starting-position study. Six complexes, 12 000 generated starting points,
157 of them docked 150 times with and without the `initial_perturb="5.0"` option of the
`Transform` mover — 47 100 poses in all.

**Reference and RMSD — this project's convention.** Every RMSD in these tables is
`rmsd_to_crystal`: **symmetry-corrected, in place, all ligand heavy atoms, against the crystal
ligand**, recomputed at import from the ligand coordinates of each of her structures with the
same code that corrects the main docking tables (`docking.ligand_rmsd`). A pose is a hit at
≤ {SUCCESS_RMSD:g} Å and the success rate of a run is the share of its 150 poses that are, exactly as in
the Track 1 benchmark. Her own Rosetta protocol reported something else — a name-matched RMSD
against the *relaxed holo complex* — which is kept in the tables as `success_rate_relax` and
reproduces her published numbers; section 0 below shows what each step changes. Her relaxed
references sit 0.06–0.55 Å from the crystal ligands, so her structures were built in the crystal
frame and the in-place comparison is meaningful.

**Variants.** `high_res` — starting points generated with `transform_perturb.xml`
(`Transform cycles=500` + `HighResDocker` + `FinalMinimizer`), i.e. energy-minimised.
`no_high_res` — generated with `transform_perturb_no_high_res.xml` (`Transform cycles=1`, no
high-resolution stage), i.e. unminimised and clashing (median total score in the thousands of
REU). The two variants differ **only** in how the starts were made; both were then docked with
the same two protocols.

**Directions.** `perturb` — docked with `transform_perturb.xml`, which translates the ligand by
up to 5 Å before the Monte-Carlo search. `no_perturb` — docked with `transform.xml`, identical
but without that initial translation.

Source tables: `data/start_dependency/{{starts,poses}}.parquet` and `ligand_xyz/`; per-run summary:
`start_dependency/success_rates.csv` (tracked). Regenerate with
`uv run python -m start_dependency.report`.
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR / "start_dependency")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs()   # tracked package data: enough for every table
    poses = None         # only the pose-distribution figure needs the imported pose table
    if POSES_PATH.exists():
        poses = load_poses()
    else:
        print(f"{POSES_PATH} is missing — run `python -m start_dependency.import_source` for "
              "the pose-distribution figure; the tables do not need it.")

    md = ["# Starting-position dependence of RosettaLigand", "", LEGEND, "",
          "## 0. What the RMSD convention changes", "",
          "Pose-level hit rate under her definition, then with symmetry correction on her own "
          "relaxed reference, then on this project's convention (symmetry-corrected against the "
          "crystal ligand, hit at ≤ 2 Å). Every later table uses the last column.", "",
          convention_table(runs), "",
          "## 1. The twelve runs", "", overview_table(runs), "",
          "## 2. Success rate against the RMSD of the starting pose", "", bin_table(runs), "",
          "## 3. Minimised against clashing starting structures", "",
          "Matched by starting-RMSD bin and docking protocol.", "", variant_table(runs), "",
          "## 4. Sampling against ranking", "",
          "Share of the 314 runs in which a pose below 2 Å was *sampled at all*, and the share in "
          "which the best-scoring pose is that close.", "", ranking_table(runs), "",
          "## 5. Every start", "", per_start_table(runs), ""]
    path = args.out_dir / "start_dependency_tables.md"
    path.write_text("\n".join(md))
    print(f"wrote {path}")

    if not args.no_figures:
        figures = [("success_vs_start_rmsd.png", lambda p: fig_success_vs_start_rmsd(runs, p)),
                   ("sampling_vs_ranking.png", lambda p: fig_sampling_vs_ranking(runs, p))]
        if poses is not None:
            figures.append(("pose_rmsd_distributions.png", lambda p: fig_pose_distributions(poses, p)))
        for name, fn in figures:
            fn(args.out_dir / name)
            print(f"wrote {args.out_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
