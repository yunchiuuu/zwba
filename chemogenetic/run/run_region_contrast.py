"""
run_region_contrast.py   (follow-up to run_tonic_overlap.py regional breakdown)
=================================================================================
Does HCRT-TRPV1 change WHERE tonic responders sit, beyond what controls show?

Input (no recompute of responders): the counts that run_tonic_overlap.py saved,
    tonic_method_overlap_regions_dz_top{p}_vs_glm_{NULL}_nullp{N}.npz
(re-run run_tonic_overlap.py once if it was made before this stage: it must contain the whole-brain set sizes).

Statistic, per fish, region, tonic method (ΔZ top-p % or GLM) and sign:
    enrichment = (n responders in region / N valid cells in region) / (n responders in brain / N valid cells in brain)
1 = the region holds its density-proportional share of that fish's responders. Normalising by the fish's own
whole-brain rate removes the fact that the ΔZ rate is fixed by p (5 %) and that the GLM rate differs between fish.
Unit = fish (CTRL vs HCRT-TRPV1), rank-based (Mann-Whitney), effect = log2 ratio of group medians.

Per region and sign both methods are tested; a region is CONCORDANT when both methods point the same way
(EXPT above CTRL in both, or below in both) and both have |z| >= 1.96 (rank-sum z). The ΔZ and GLM sets are
not independent of each other (they share ~4x more cells than chance), so concordance is weaker evidence than two
independent replications. Regions are nested and neighbouring, so rows are not independent either.

Calibration of the whole table: group labels are permuted over all fish (exact, all C(n, n_ctrl) labelings, or
20 000 random ones if more) and the number of concordant regions is recounted each time. The permutation
p-value is for "this many concordant regions", which accounts for the correlation between regions.
Nothing here is corrected per region (q = BH within method and sign is listed for reference only).

Leave-out check: --exclude TEXT (repeatable) removes fish whose expt_ID contains TEXT (e.g. the two August-batch fish);
the output name gets an _excl-… suffix.

Files (dir_analysis/comparisons/<COMPARISON_TAG>/figures/):
    tonic_region_contrast_dz_top{p}_vs_glm_{NULL}_nullp{N}[_excl-…].npz   enrichment per fish/region/method/sign, statistics
    ….csv                                                                  one row per region and sign
    ….png                                                                  drawn from the npz

Usage:
    python chemogenetic/run/run_region_contrast.py --config config_hcrt_trpv1_csn_120min
    python chemogenetic/run/run_region_contrast.py --config … --exclude 260825 --exclude 260824
    python chemogenetic/run/run_region_contrast.py --config … --plot-only
"""
import argparse
import importlib
import itertools
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--exclude", action="append", default=[], help="drop fish whose expt_ID contains this text (repeatable)")
parser.add_argument("--min-cells", type=int, default=200, help="regions need this median number of valid cells per fish")
parser.add_argument("--n-perm", type=int, default=20000, help="random labelings when the exact number exceeds this")
parser.add_argument("--label-n", type=int, default=12, help="concordant regions labelled per panel")
parser.add_argument("--plot-only", action="store_true")
args = parser.parse_args()
cfg = importlib.import_module(f"chemogenetic.config.{args.config}")

from chemogenetic.tonic_dz import ptag, tonic_dz_params     # noqa: E402

P       = tonic_dz_params(cfg)["top_percent"]
GLM_N   = int(cfg.RESPONDER_NULL_THRESH)
NULL    = cfg.NULL_TAG
FIG_DIR = Path(cfg.comparison_fig_dir(cfg.dir_analysis, cfg.COMPARISON_TAG))
BASE    = f"dz_top{ptag(P)}_vs_glm_{NULL}_nullp{GLM_N}"
IN_NPZ  = FIG_DIR / f"tonic_method_overlap_regions_{BASE}.npz"
SUFFIX  = ("_excl-" + "-".join(args.exclude)) if args.exclude else ""
STEM    = f"tonic_region_contrast_{BASE}{SUFFIX}"
CTRL, EXPT = cfg.CTRL_TAG, cfg.EXPT_TAG
COL = {CTRL: "#4477aa", EXPT: "#cc6677"}
SIGNS = ("pos", "neg")
METHODS = (("dz", 1, "ΔZ"), ("glm", 2, "GLM"))
EPS = 0.05                      # added to medians before the log2 ratio
Z_CRIT = 1.96
TITLE = f"tonic ΔZ top {P:g}%  vs  GLM ΔR² {NULL} null p{GLM_N}  |  {args.config}"


def _rank_z(R, labels, nE):
    """Rank-sum z of the EXPT group for every region. R: (regions, fish) ranks, labels: (L, nE) fish indices of EXPT."""
    F = R.shape[1]
    nC = F - nE
    ind = np.zeros((F, labels.shape[0]))
    for k, row in enumerate(labels):
        ind[row, k] = 1.0
    W = R @ ind                                        # (regions, L)
    mu = nE * (F + 1) / 2.0
    sd = np.sqrt(nC * nE * (F + 1) / 12.0)
    return (W - mu) / sd


def compute():
    if not IN_NPZ.exists():
        sys.exit(f"❌ {IN_NPZ.name} not found — run run_tonic_overlap.py first (regional breakdown on)")
    z = np.load(str(IN_NPZ))
    if z["totals"].shape[1] < 4:
        sys.exit("❌ the regional npz has no whole-brain set sizes (made by an older run_tonic_overlap.py) — "
                 "re-run run_tonic_overlap.py once, then this script")
    counts, tot, grp = z["counts"].astype(float), z["totals"].astype(float), z["group"]
    fish, names = [str(x) for x in z["fish"]], [str(x) for x in z["regions"]]
    keep = np.array([not any(t in f for t in args.exclude) for f in fish])
    if args.exclude:
        print(f"  excluding {[f for f, k in zip(fish, keep) if not k]}")
    counts, tot, grp = counts[keep], tot[keep], grp[keep]
    fish = [f for f, k in zip(fish, keep) if k]
    nC, nE = int((grp == CTRL).sum()), int((grp == EXPT).sum())
    if min(nC, nE) < 3:
        sys.exit(f"❌ need at least 3 fish per group (CTRL {nC}, EXPT {nE})")
    Nr = counts[:, :, :, 0]                                            # fish x region x sign
    big = np.nanmedian(Nr[:, :, 0], axis=0) >= args.min_cells
    ridx = np.where(big)[0]
    print(f"  fish: CTRL {nC}, EXPT {nE} | regions ≥{args.min_cells} cells: {ridx.size}/{len(names)}")

    # enrichment[m][s] = fish x region
    enr = np.full((len(METHODS), 2, len(fish), ridx.size), np.nan)
    for mi, (_, col, _) in enumerate(METHODS):
        for si in range(2):
            n_r = counts[:, ridx, si, col]
            rate_r = n_r / np.maximum(Nr[:, ridx, si], 1)
            rate_b = (tot[:, 2 + mi, si] / tot[:, 1, si])[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                enr[mi, si] = np.where(rate_b > 0, rate_r / rate_b, np.nan)
    bad = np.isnan(enr).all(axis=3).any(axis=(0, 1))            # a fish whose whole-brain set is empty for some method/sign
    if bad.any():
        print(f"  ⚠️  dropping fish with an empty responder set in some method/sign: {[f for f, b in zip(fish, bad) if b]}")
        enr, grp, fish = enr[:, :, ~bad], grp[~bad], [f for f, b in zip(fish, bad) if not b]
        nC, nE = int((grp == CTRL).sum()), int((grp == EXPT).sum())
    ei = np.where(grp == EXPT)[0]
    F = len(fish)

    # observed statistics
    obs = {}
    for mi, (mk, _, _) in enumerate(METHODS):
        for si, sg in enumerate(SIGNS):
            e = enr[mi, si]                                            # fish x region
            R = np.apply_along_axis(stats.rankdata, 0, e).T            # region x fish (average ranks)
            zobs = _rank_z(R, ei[None, :], nE)[:, 0]
            pv = np.array([stats.mannwhitneyu(e[grp == EXPT, r], e[grp == CTRL, r], alternative="two-sided").pvalue
                           for r in range(e.shape[1])])
            order = np.argsort(pv); q = np.empty_like(pv)
            ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
            q[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
            mC, mE = np.nanmedian(e[grp == CTRL], axis=0), np.nanmedian(e[grp == EXPT], axis=0)
            obs[(mk, sg)] = dict(R=R, z=zobs, p=pv, q=q, medC=mC, medE=mE, lfc=np.log2((mE + EPS) / (mC + EPS)))

    # permutation of the group labels over fish
    n_exact = math.comb(F, nE)
    if n_exact <= args.n_perm:
        labels = np.array(list(itertools.combinations(range(F), nE)))
        perm_kind = f"exact, {len(labels)} labelings"
    else:
        rng = np.random.default_rng(0)
        labels = np.array([rng.choice(F, nE, replace=False) for _ in range(args.n_perm)])
        perm_kind = f"{len(labels)} random labelings"
    summary = {}
    for sg in SIGNS:
        zd = _rank_z(obs[("dz", sg)]["R"], labels, nE)
        zg = _rank_z(obs[("glm", sg)]["R"], labels, nE)
        conc = (np.abs(zd) >= Z_CRIT) & (np.abs(zg) >= Z_CRIT) & (np.sign(zd) == np.sign(zg))
        n_perm = conc.sum(axis=0)
        n_obs = int(((np.abs(obs[("dz", sg)]["z"]) >= Z_CRIT) & (np.abs(obs[("glm", sg)]["z"]) >= Z_CRIT) &
                     (np.sign(obs[("dz", sg)]["z"]) == np.sign(obs[("glm", sg)]["z"]))).sum())
        summary[sg] = dict(n_obs=n_obs, perm_median=float(np.median(n_perm)), perm_q95=float(np.quantile(n_perm, 0.95)),
                           p_global=float((1 + (n_perm >= n_obs).sum()) / (1 + len(n_perm))))
        print(f"  {sg.upper()}: concordant regions {n_obs} | permuted median {summary[sg]['perm_median']:.0f}, "
              f"95th pct {summary[sg]['perm_q95']:.0f} | p(global) = {summary[sg]['p_global']:.3g}")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    save = dict(enrichment=enr, group=grp, fish=np.array(fish), regions=np.array([names[i] for i in ridx]),
                median_cells=np.nanmedian(Nr[:, ridx, 0], axis=0), perm_kind=np.array(perm_kind),
                axes=np.array(["method(dz,glm)", "sign(pos,neg)", "fish", "region"]))
    for (mk, sg), o in obs.items():
        for k in ("z", "p", "q", "medC", "medE", "lfc"):
            save[f"{k}_{mk}_{sg}"] = o[k]
    for sg, sm in summary.items():
        for k, v in sm.items():
            save[f"{k}_{sg}"] = np.array(v)
    np.savez_compressed(str(FIG_DIR / f"{STEM}.npz"), **save)
    _write_csv(save)
    print(f"  → saved: {STEM}.npz / .csv")


def _write_csv(s):
    names = [str(x) for x in s["regions"]]
    with open(FIG_DIR / f"{STEM}.csv", "w") as f:
        f.write("region,sign,median_valid_cells," + ",".join(
            f"{k}_{m}" for m in ("dz", "glm") for k in ("median_ctrl", "median_expt", "log2_ratio", "z", "p", "q_bh")) +
            ",concordant\n")
        for r, nm in enumerate(names):
            for sg in SIGNS:
                zs = [s[f"z_{m}_{sg}"][r] for m in ("dz", "glm")]
                conc = int(all(abs(x) >= Z_CRIT for x in zs) and np.sign(zs[0]) == np.sign(zs[1]))
                vals = []
                for m in ("dz", "glm"):
                    vals += [s[f"medC_{m}_{sg}"][r], s[f"medE_{m}_{sg}"][r], s[f"lfc_{m}_{sg}"][r],
                             s[f"z_{m}_{sg}"][r], s[f"p_{m}_{sg}"][r], s[f"q_{m}_{sg}"][r]]
                f.write(f"{nm},{sg},{s['median_cells'][r]:.0f}," + ",".join(f"{v:.4g}" for v in vals) + f",{conc}\n")


def plot():
    s = np.load(str(FIG_DIR / f"{STEM}.npz"))
    names = [str(x) for x in s["regions"]]
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.8))
    for ai, sg in enumerate(SIGNS):
        ax = axs[ai]
        x, y = s[f"lfc_dz_{sg}"], s[f"lfc_glm_{sg}"]
        zx, zy = s[f"z_dz_{sg}"], s[f"z_glm_{sg}"]
        conc = (np.abs(zx) >= Z_CRIT) & (np.abs(zy) >= Z_CRIT) & (np.sign(zx) == np.sign(zy))
        size = 10 + 60 * np.sqrt(s["median_cells"] / s["median_cells"].max())
        ax.scatter(x[~conc], y[~conc], s=size[~conc], color="#bbbbbb", alpha=0.7, lw=0)
        ax.scatter(x[conc], y[conc], s=size[conc], color="#cc2222" if sg == "pos" else "#1155cc", alpha=0.9, lw=0)
        ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
        lim = max(np.nanmax(np.abs(x)), np.nanmax(np.abs(y)), 0.5) * 1.15
        ax.plot([-lim, lim], [-lim, lim], color="#888888", lw=0.6, ls=":")
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        top = np.where(conc)[0]
        top = top[np.argsort(-np.minimum(np.abs(zx[top]), np.abs(zy[top])))][:args.label_n]
        for r in top:
            ax.annotate(names[r][:30], (x[r], y[r]), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel(f"ΔZ method: log2 (HCRT-TRPV1 / CTRL) of median enrichment", fontsize=8)
        ax.set_ylabel(f"GLM method: log2 (HCRT-TRPV1 / CTRL)", fontsize=8)
        n_obs, med, q95, pg = (float(s[f"{k}_{sg}"]) for k in ("n_obs", "perm_median", "perm_q95", "p_global"))
        ax.set_title(f"{'▲ POS' if sg == 'pos' else '▼ NEG'}  concordant regions (both |z|≥{Z_CRIT}, same direction): {int(n_obs)}\n"
                     f"label-permuted: median {med:.0f}, 95th pct {q95:.0f}  →  p(global) = {pg:.3g}",
                     fontsize=8.5, loc="left", color="#cc2222" if sg == "pos" else "#1155cc")
        ax.tick_params(labelsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    g = s["group"]
    fig.suptitle(f"{TITLE}\nRegional enrichment of tonic responders, HCRT-TRPV1 vs CTRL | fish = unit "
                 f"(CTRL n={int((g == CTRL).sum())}, EXPT n={int((g == EXPT).sum())}) | {str(s['perm_kind'])}"
                 f"{' | excluded: ' + ', '.join(args.exclude) if args.exclude else ''}\n"
                 "enrichment = region responder rate / whole-brain rate of the same fish; dot size ~ region cells; "
                 "nested regions are not independent", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = FIG_DIR / f"{STEM}.png"
    fig.savefig(str(out), dpi=150, facecolor="white"); plt.close(fig)
    print(f"  → saved: {out.name}")


def main():
    print(f"Config: {args.config}\n{TITLE}\nOutput → {FIG_DIR}\n")
    if not args.plot_only:
        compute()
    elif not (FIG_DIR / f"{STEM}.npz").exists():
        sys.exit(f"❌ {STEM}.npz not found — run without --plot-only first")
    plot()
    print("\nAll done.")


if __name__ == "__main__":
    main()
