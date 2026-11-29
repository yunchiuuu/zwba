"""
run_tonic_overlap.py   (optional; needs stage F1 and stage F2 outputs)
======================================================================
How much do the two tonic methods pick the same cells?  Per fish, for POS and NEG sets separately:

    n_dz, n_glm, n_both        set sizes and intersection (indices into the full cell array)
    jaccard                    n_both / n_union
    enrichment                 n_both / expected,  expected = n_dz * n_glm / N_valid  (hypergeometric mean; 1 = chance)
    sign_conflict              cells that are POS in one method and NEG in the other (should be ~0)

Why enrichment and not only Jaccard: the ΔZ set size is fixed by p (top-5% per σ stratum) while the GLM set size
is set by a null, so Jaccard is capped by the size mismatch; enrichment says whether the overlap beats chance.

Regional breakdown (default on when the MapZebrain masks exist; --no-regions to skip). Per fish and per region
(cell-level lookup of medoids_template_vox in the full-resolution masks, as in run_survey_by_regions.py; masks may be
nested, so a cell can count in several regions):
    N_r, n_dz_r, n_glm_r, n_both_r    valid cells in the region, set members and intersection
    overlap share                     n_both_r / n_both  (where the shared cells are)
    cell share                        N_r / N_valid      (what a density-proportional spread would give)
The figure shows, for the regions holding most of the overlap, the overlap share per fish against the region's cell share:
a region well above its cell share is where the two methods agree beyond cell density. CSV rows are per fish and region
(group comparisons there are exploratory and uncorrected).

Files (saved in dir_analysis/comparisons/<COMPARISON_TAG>/figures/, parameters in names and titles):
    tonic_method_overlap_dz_top{p}_vs_glm_{NULL_TAG}_nullp{N}.npz   the table (step 1)
    tonic_method_overlap_dz_top{p}_vs_glm_{NULL_TAG}_nullp{N}.csv
    tonic_method_overlap_dz_top{p}_vs_glm_{NULL_TAG}_nullp{N}.png   drawn from the npz (step 2)
    tonic_method_overlap_regions_dz_top{p}_vs_glm_{NULL_TAG}_nullp{N}.{npz,csv,png}   regional breakdown

Usage:
    python chemogenetic/run/run_tonic_overlap.py --config config_hcrt_trpv1_csn_120min
    python chemogenetic/run/run_tonic_overlap.py --config … --plot-only        # redraw from the saved npz files
    python chemogenetic/run/run_tonic_overlap.py --config … --no-regions       # global overlap only
    python chemogenetic/run/run_tonic_overlap.py --config … --top-regions 25
"""
import argparse
import importlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True, help="Config module under chemogenetic/config/")
parser.add_argument("--no-regions", action="store_true", help="skip the regional breakdown")
parser.add_argument("--plot-only", action="store_true", help="redraw PNGs from the saved npz files")
parser.add_argument("--top-regions", type=int, default=20, help="regions shown per sign (default 20)")
args = parser.parse_args()
cfg = importlib.import_module(f"chemogenetic.config.{args.config}")

from chemogenetic.tonic_dz import ptag, responder_paths, tonic_dz_params     # noqa: E402
from chemogenetic.region_lookup import (BRAIN_SHAPE, coords_and_valid, load_region_masks,   # noqa: E402
                                        masks_dir)
from utils.data_io import fish_dir                                           # noqa: E402

P       = tonic_dz_params(cfg)["top_percent"]
GLM_N   = int(cfg.RESPONDER_NULL_THRESH)
NULL    = cfg.NULL_TAG
FIG_DIR = cfg.comparison_fig_dir(cfg.dir_analysis, cfg.COMPARISON_TAG)
STEM    = f"tonic_method_overlap_dz_top{ptag(P)}_vs_glm_{NULL}_nullp{GLM_N}"
GROUPS  = [(cfg.CTRL_TAG, cfg.ctrl_fish, "#4477aa"), (cfg.EXPT_TAG, cfg.expt_fish, "#cc6677")]
MASKS_DIR   = masks_dir(cfg)
MIN_REGION_CELLS = 200                # regions with fewer valid cells (all fish pooled per fish median) are not shown
MIN_OVERLAP_FOR_SHARE = 30            # a fish needs this many overlap cells for its overlap share to be drawn
STEM_R  = STEM.replace("tonic_method_overlap_", "tonic_method_overlap_regions_")
TITLE   = f"tonic ΔZ top {P:g}%  vs  GLM ΔR² {NULL} null p{GLM_N}  |  {args.config}"


def _n_cells(d):
    """Cell count from the mask (always present after stage C), else from the medoids."""
    for name in ("cell_valid.npy", "medoids_template_vox.npy"):
        if (d / name).exists():
            return np.load(str(d / name), mmap_mode="r").shape[0]
    return None


def _n_valid(d):
    m = d / "cell_valid.npy"
    return int(np.load(str(m)).sum()) if m.exists() else _n_cells(d)


def _one(fish):
    d = fish_dir(cfg.dir_analysis, fish)
    dz_p, dz_n = responder_paths(d, P)
    gl_p = d / f"tonic_pos_glm_{NULL}_nullp{GLM_N}_idxs.npy"
    gl_n = d / f"tonic_neg_glm_{NULL}_nullp{GLM_N}_idxs.npy"
    miss = [p.name for p in (dz_p, dz_n, gl_p, gl_n) if not p.exists()]
    if miss:
        print(f"  ⚠️  {fish[1]}: missing {miss} — skipped")
        return None
    S = {k: set(np.load(str(p)).astype(np.int64).tolist())
         for k, p in (("dzP", dz_p), ("dzN", dz_n), ("glP", gl_p), ("glN", gl_n))}
    N = _n_valid(d)
    row = {"N_valid": N}
    for sign, a, b in (("pos", "dzP", "glP"), ("neg", "dzN", "glN")):
        nd, ng, nb = len(S[a]), len(S[b]), len(S[a] & S[b])
        union = nd + ng - nb
        exp = nd * ng / N if N else np.nan
        row[f"n_dz_{sign}"], row[f"n_glm_{sign}"], row[f"n_both_{sign}"] = nd, ng, nb
        row[f"jaccard_{sign}"] = nb / union if union else np.nan
        row[f"enrich_{sign}"] = nb / exp if exp and exp > 0 else np.nan
    row["conflict_dzPos_glmNeg"] = len(S["dzP"] & S["glN"])
    row["conflict_dzNeg_glmPos"] = len(S["dzN"] & S["glP"])
    return row


def compute():
    rows = []
    for tag, fish_list, _ in GROUPS:
        for fish in fish_list:
            r = _one(fish)
            if r is not None:
                r.update(group=tag, fish=fish[1])
                rows.append(r)
    return rows


def save(rows):
    out = Path(FIG_DIR); out.mkdir(parents=True, exist_ok=True)
    keys = ["group", "fish"] + [k for k in rows[0] if k not in ("group", "fish")]
    np.savez_compressed(str(out / f"{STEM}.npz"), **{k: np.array([r[k] for r in rows]) for k in keys})
    with open(out / f"{STEM}.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    print(f"  → saved: {STEM}.npz / .csv")


def plot():
    z = np.load(str(Path(FIG_DIR) / f"{STEM}.npz"))
    grp = z["group"]
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.5))
    for i, sign in enumerate(("pos", "neg")):
        for j, (key, lab, log) in enumerate((
                (f"n_dz_{sign}", "set size (dz = solid, glm = open)", True),
                (f"jaccard_{sign}", "Jaccard (dz ∩ glm / dz ∪ glm)", False),
                (f"enrich_{sign}", "enrichment over chance (1 = chance)", True))):
            ax = axs[i, j]
            for k, (tag, _, col) in enumerate(GROUPS):
                m = grp == tag
                x = k + (np.random.default_rng(0).random(m.sum()) - 0.5) * 0.25
                if j == 0:
                    ax.scatter(x - 0.0, z[f"n_dz_{sign}"][m], color=col, s=22)
                    ax.scatter(x + 0.0, z[f"n_glm_{sign}"][m], facecolor="none", edgecolor=col, s=22)
                else:
                    ax.scatter(x, z[key][m], color=col, s=26)
                    if np.isfinite(z[key][m]).any():
                        ax.hlines(np.nanmedian(z[key][m]), k - 0.3, k + 0.3, color="k", lw=1.5)
            if log:
                ax.set_yscale("log")
            if j == 2:
                ax.axhline(1, color="grey", ls=":")
            ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels([g[0] for g in GROUPS], fontsize=8)
            ax.set_ylabel(lab, fontsize=8); ax.tick_params(labelsize=7)
            ax.set_title(f"{'▲ POS' if sign == 'pos' else '▼ NEG'}", fontsize=9,
                         color="#cc2222" if sign == "pos" else "#1155cc", loc="left")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    conf = z["conflict_dzPos_glmNeg"] + z["conflict_dzNeg_glmPos"]
    fig.suptitle(f"{TITLE}\nfish = unit (n={len(grp)}); sign-conflicting cells: median {np.median(conf):g}, max {conf.max():g}",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = Path(FIG_DIR) / f"{STEM}.png"
    fig.savefig(str(out), dpi=150, facecolor="white"); plt.close(fig)
    print(f"  → saved: {out.name}")


# ── regional breakdown ────────────────────────────────────────────────────────

def _regions_one(fish, regions):
    """-> counts (n_regions, 2 signs, 4) = [N_r, n_dz, n_glm, n_both] or None"""
    d = fish_dir(cfg.dir_analysis, fish)
    dz_p, dz_n = responder_paths(d, P)
    gl_p = d / f"tonic_pos_glm_{NULL}_nullp{GLM_N}_idxs.npy"
    gl_n = d / f"tonic_neg_glm_{NULL}_nullp{GLM_N}_idxs.npy"
    cv = coords_and_valid(d)
    if not all(p.exists() for p in (dz_p, dz_n, gl_p, gl_n)) or cv is None:
        print(f"  ⚠️  {fish[1]}: ΔZ / GLM responder files or medoids missing — skipped")
        return None
    coords, fv, valid = cv
    n = coords.shape[0]
    sets = {}
    for k, pth in (("dzP", dz_p), ("dzN", dz_n), ("glP", gl_p), ("glN", gl_n)):
        m = np.zeros(n, bool); m[np.load(str(pth)).astype(np.int64)] = True
        sets[k] = m & valid
    out = np.zeros((len(regions), 2, 4), dtype=np.int64)
    # tot rows: 0 overlap cells, 1 valid cells, 2 ΔZ set size, 3 GLM set size (whole brain, per sign)
    tot = np.array([[int((sets["dzP"] & sets["glP"]).sum()), int((sets["dzN"] & sets["glN"]).sum())],
                    [int(valid.sum())] * 2,
                    [int(sets["dzP"].sum()), int(sets["dzN"].sum())],
                    [int(sets["glP"].sum()), int(sets["glN"].sum())]])
    for r, (_, flat) in enumerate(regions):
        inr = flat[fv] & valid
        out[r, :, 0] = int(inr.sum())
        for si, (a, b) in enumerate((("dzP", "glP"), ("dzN", "glN"))):
            ia, ib = sets[a] & inr, sets[b] & inr
            out[r, si, 1], out[r, si, 2], out[r, si, 3] = int(ia.sum()), int(ib.sum()), int((ia & ib).sum())
    return out, tot            # see tot rows above


def compute_regions():
    try:
        regions = load_region_masks(cfg)
    except ImportError as e:
        print(f"  ⚠️  {e} — regional breakdown skipped")
        return False
    if not regions:
        print(f"  ⚠️  no region masks in {MASKS_DIR} — regional breakdown skipped "
              f"(registration/submit_mapzebrain_registration.sh writes them)")
        return False
    print(f"  {len(regions)} region masks; per-fish lookup")
    counts, totals, groups, fishes = [], [], [], []
    for tag, fish_list, _ in GROUPS:
        for fish in fish_list:
            res = _regions_one(fish, regions)
            if res is not None:
                counts.append(res[0]); totals.append(res[1]); groups.append(tag); fishes.append(fish[1])
    if not counts:
        return False
    out = Path(FIG_DIR); out.mkdir(parents=True, exist_ok=True)
    names = np.array([r[0] for r in regions])
    np.savez_compressed(str(out / f"{STEM_R}.npz"), counts=np.stack(counts), totals=np.stack(totals), group=np.array(groups),
                        fish=np.array(fishes), regions=names, cols=np.array(["N_r", "n_dz", "n_glm", "n_both"]),
                        signs=np.array(["pos", "neg"]))
    # CSV: one row per fish x region x sign
    C, T = np.stack(counts), np.stack(totals)
    with open(out / f"{STEM_R}.csv", "w") as f:
        f.write("group,fish,region,sign,N_r,n_dz,n_glm,n_both,overlap_share,cell_share,enrichment_within_region\n")
        for i in range(C.shape[0]):
            for r, nm in enumerate(names):
                for si, sg in enumerate(("pos", "neg")):
                    Nr, nd, ng, nb = C[i, r, si]
                    ov = nb / T[i, 0, si] if T[i, 0, si] >= MIN_OVERLAP_FOR_SHARE else float("nan")
                    exp = nd * ng / Nr if Nr else 0
                    en = nb / exp if exp > 0 else float("nan")
                    f.write(f"{groups[i]},{fishes[i]},{nm},{sg},{Nr},{nd},{ng},{nb},{ov:.4g},{Nr / T[i, 1, si]:.4g},{en:.4g}\n")
    print(f"  → saved: {STEM_R}.npz / .csv")
    return True


def plot_regions():
    z = np.load(str(Path(FIG_DIR) / f"{STEM_R}.npz"))
    C, grp, names = z["counts"].astype(float), z["group"], [str(x) for x in z["regions"]]
    fig, axs = plt.subplots(1, 2, figsize=(13, max(5.5, 0.34 * args.top_regions + 2)))
    for si, sg in enumerate(("pos", "neg")):
        ax = axs[si]
        nb = C[:, :, si, 3]                       # fish x region overlap cells
        both_tot, nvalid = z["totals"][:, 0, si].astype(float), z["totals"][:, 1, si].astype(float)
        share = np.where(both_tot[:, None] >= MIN_OVERLAP_FOR_SHARE, nb / np.maximum(both_tot[:, None], 1), np.nan)
        cshare = C[:, :, si, 0] / nvalid[:, None]
        big = np.nanmedian(C[:, :, si, 0], axis=0) >= MIN_REGION_CELLS
        score = np.where(big, np.nansum(nb, axis=0), -1)
        top = np.argsort(score)[::-1][:args.top_regions]
        top = top[score[top] > 0][::-1]
        for yi, r in enumerate(top):
            for k, (tag, _, col) in enumerate(GROUPS):
                m = grp == tag
                v = share[m, r] * 100
                v = v[np.isfinite(v)]
                if v.size:
                    ax.scatter(v, np.full(v.size, yi) + (k - 0.5) * 0.28, color=col, s=18, alpha=0.85,
                               label=tag if yi == 0 else None)
                    ax.plot([np.median(v)] * 2, [yi + (k - 0.5) * 0.28 - 0.13, yi + (k - 0.5) * 0.28 + 0.13], color=col, lw=2.2)
            ax.plot([np.nanmedian(cshare[:, r]) * 100] * 2, [yi - 0.4, yi + 0.4], color="k", lw=1.6, ls=":")
        ax.set_yticks(range(len(top))); ax.set_yticklabels([names[r][:38] for r in top], fontsize=7)
        ax.set_xlabel("share of overlap cells in region (%)  |  dotted = region's share of all valid cells", fontsize=8)
        ax.set_title(f"{'▲ POS' if sg == 'pos' else '▼ NEG'}   top {len(top)} regions by overlap cells", fontsize=9, loc="left",
                     color="#cc2222" if sg == "pos" else "#1155cc")
        ax.tick_params(axis="x", labelsize=7)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        if si == 0:
            ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"{TITLE}\nWhere the two tonic methods share cells | dots = fish (n={len(grp)}), bar = group median | "
                 f"fish with <{MIN_OVERLAP_FOR_SHARE} overlap cells not drawn", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = Path(FIG_DIR) / f"{STEM_R}.png"
    fig.savefig(str(out), dpi=150, facecolor="white"); plt.close(fig)
    print(f"  → saved: {out.name}")


def main():
    print(f"Config: {args.config}\n{TITLE}\nOutput → {FIG_DIR}\n")
    if not args.plot_only:
        rows = compute()
        if not rows:
            print("⚠️  no fish with both ΔZ (stage F1) and GLM (stage F2) responder files — nothing to compare")
            sys.exit(1)
        print(f"  {len(rows)} fish compared")
        save(rows)
    elif not (Path(FIG_DIR) / f"{STEM}.npz").exists():
        sys.exit(f"❌ {STEM}.npz not found — run without --plot-only first")
    plot()
    if not args.no_regions:
        print("\nRegional breakdown")
        ok = True if args.plot_only else compute_regions()
        if ok and (Path(FIG_DIR) / f"{STEM_R}.npz").exists():
            plot_regions()
        elif args.plot_only:
            print(f"  ⚠️  {STEM_R}.npz not found — run without --plot-only first")
    print("\nAll done.")


if __name__ == "__main__":
    main()
