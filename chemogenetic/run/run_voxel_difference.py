"""
run_voxel_difference.py   (last test of the tonic analysis: is there anything HCRT-TRPV1-specific?)
=====================================================================================================
Voxelwise HCRT-TRPV1 − CTRL difference map of tonic responders, with a label-permutation null over FISH.

Why: the N-fish presence maps cannot answer this (binary per fish, scale with cell density, N differs between groups,
nothing tested). Here every fish contributes one smoothed map, the groups are compared voxel by voxel, and the
whole brain is corrected for multiple comparisons with a permutation null that keeps the spatial structure.

Per fish (valid cells only), on the coarse grid of the presence maps (DS = 5,5,2):
    n_valid[v], n_resp[v]  cells per voxel and responders per voxel, for each tonic method (ΔZ top-p %, GLM null-p) and sign
    both are smoothed with a Gaussian (default σ = 2,2,1 voxels), then
    rate[v]  = smoothed responders / smoothed valid cells
    enrichment[v] = rate[v] / (fish whole-brain responder rate)        (default; 1 = density- and rate-proportional)
                    or the plain rate with --stat frac.
Normalising by the fish's own whole-brain rate removes per-fish threshold calibration differences; it also means a brain-wide
shift in responder rate is NOT seen here (that is the responder-fraction figures' question).

Statistic: Welch t per voxel, HCRT-TRPV1 minus CTRL (red = more responders in HCRT-TRPV1). Only voxels where EVERY fish has
at least --min-support effective cells under the smoothing kernel are tested (so no fish is missing anywhere).

A "patch" here is a connected group of suprathreshold voxels (the standard statistics term is "cluster"; it has nothing to do with
grouping cells by trace similarity).

Inference (group labels permuted over fish; exact when ≤ --n-perm labelings, otherwise random):
    patch mass   suprathreshold voxels (|t| above the --cft two-sided p, 6-connected) summed as Σ(t − threshold);
                   patch p = fraction of labelings whose LARGEST patch mass is at least as big (family-wise over the brain)
    max |t|        voxel-level family-wise threshold, reported in the log
Three contrasts for each sign: ΔZ, GLM, and the CONJUNCTION (both methods exceed the threshold with the same sign; statistic
= the smaller of the two t values, permuted jointly so the dependence between the methods is kept). The conjunction is the
one to look at: a drug-specific effect should show in both methods.

Outputs (dir_analysis/comparisons/<COMPARISON_TAG>/figures/, parameters in names and titles):
    tonic_voxel_counts_dz_top{p}_glm_{NULL}_nullp{N}_DS5x5x2.npz   per-fish voxel counts (step 1)
    tonic_voxel_diff_<BASE>_<stat>_sm{σ}[_excl-…].npz              t maps, patch masks, permutation nulls (step 2)
    ….csv                                                           patch table (largest 10 per contrast and direction, significant or not)
    ….png                                                           projections, drawn from the npz (step 3)

Usage:
    python chemogenetic/run/run_voxel_difference.py --config config_hcrt_trpv1_csn_120min
    python chemogenetic/run/run_voxel_difference.py --config … --stat frac --smooth 3,3,1
    python chemogenetic/run/run_voxel_difference.py --config … --exclude 260825 --exclude 260824
    python chemogenetic/run/run_voxel_difference.py --config … --plot-only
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
from scipy import ndimage, stats

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--stat", choices=("enrich", "frac"), default="enrich")
parser.add_argument("--smooth", default="2,2,1", help="Gaussian σ in coarse voxels, x,y,z (default 2,2,1)")
parser.add_argument("--min-support", type=float, default=20.0, help="effective valid cells under the smoothing kernel that every fish needs in a voxel (default 20)")
parser.add_argument("--cft", type=float, default=0.01, help="patch-forming two-sided p for the t threshold (default 0.01)")
parser.add_argument("--n-perm", type=int, default=20000, help="random labelings when the exact number exceeds this")
parser.add_argument("--exclude", action="append", default=[], help="drop fish whose expt_ID contains this text (repeatable)")
parser.add_argument("--no-regions", action="store_true", help="skip the MapZebrain region annotation of patches")
parser.add_argument("--plot-only", action="store_true")
args = parser.parse_args()
cfg = importlib.import_module(f"chemogenetic.config.{args.config}")

from chemogenetic.brainmap import _coarse_shape                                # noqa: E402
from chemogenetic.region_lookup import (BRAIN_SHAPE, coords_and_valid, flat_voxel,   # noqa: E402
                                        load_region_masks)
from chemogenetic.tonic_dz import ptag, responder_paths, tonic_dz_params       # noqa: E402
from utils.data_io import fish_dir                                             # noqa: E402

DS      = (5, 5, 2)
SIGMA   = tuple(float(x) for x in args.smooth.split(","))
P       = tonic_dz_params(cfg)["top_percent"]
GLM_N   = int(cfg.RESPONDER_NULL_THRESH)
NULL    = cfg.NULL_TAG
FIG_DIR = Path(cfg.comparison_fig_dir(cfg.dir_analysis, cfg.COMPARISON_TAG))
BASE    = f"dz_top{ptag(P)}_glm_{NULL}_nullp{GLM_N}"
DS_TAG  = "x".join(str(d) for d in DS)
SUFFIX  = ("_excl-" + "-".join(args.exclude)) if args.exclude else ""
SM_TAG  = "-".join(f"{s:g}" for s in SIGMA)
KVOL    = (2 * math.pi) ** 1.5 * float(np.prod(SIGMA))      # effective number of voxels under the Gaussian kernel
COUNTS  = FIG_DIR / f"tonic_voxel_counts_{BASE}_DS{DS_TAG}{SUFFIX}.npz"
STEM    = f"tonic_voxel_diff_{BASE}_{args.stat}_sm{SM_TAG}{SUFFIX}"
CTRL, EXPT = cfg.CTRL_TAG, cfg.EXPT_TAG
GROUPS  = [(CTRL, cfg.ctrl_fish), (EXPT, cfg.expt_fish)]
CS      = _coarse_shape(BRAIN_SHAPE, DS)                      # (58, 114, 20)
METHODS = ("dz", "glm")
SIGNS   = ("pos", "neg")
CONTRASTS = ("dz", "glm", "conj")
TITLE   = (f"tonic ΔZ top {P:g}% / GLM {NULL} p{GLM_N}  |  {args.stat}, smoothing σ={SM_TAG}, "
           f"min support {args.min_support:g}, cft p={args.cft:g}  |  {args.config}")


# ── step 1: per-fish voxel counts ────────────────────────────────────────────

def _bin(coords, mask):
    c = coords[mask]
    cidx = np.floor(c / np.array(DS)).astype(int)
    for a in range(3):
        cidx[:, a] = np.clip(cidx[:, a], 0, CS[a] - 1)
    lin = (cidx[:, 0] * CS[1] + cidx[:, 1]) * CS[2] + cidx[:, 2]
    return np.bincount(lin, minlength=int(np.prod(CS))).reshape(CS).astype(np.float32)


def _fish_counts(fish):
    d = fish_dir(cfg.dir_analysis, fish)
    dz_p, dz_n = responder_paths(d, P)
    gl_p = d / f"tonic_pos_glm_{NULL}_nullp{GLM_N}_idxs.npy"
    gl_n = d / f"tonic_neg_glm_{NULL}_nullp{GLM_N}_idxs.npy"
    cv = coords_and_valid(d)
    if cv is None or not all(p.exists() for p in (dz_p, dz_n, gl_p, gl_n)):
        print(f"  ⚠️  {fish[1]}: responder files or medoids missing — skipped")
        return None
    coords, _, valid = cv
    n = coords.shape[0]
    inb = valid & np.all(coords < np.array(BRAIN_SHAPE), axis=1)
    out = {"valid": _bin(coords, inb)}
    for key, pth in (("dz_pos", dz_p), ("dz_neg", dz_n), ("glm_pos", gl_p), ("glm_neg", gl_n)):
        m = np.zeros(n, bool); m[np.load(str(pth)).astype(np.int64)] = True
        out[key] = _bin(coords, m & inb)
    return out


def compute_counts():
    fishes, groups, store = [], [], {k: [] for k in ("valid", "dz_pos", "dz_neg", "glm_pos", "glm_neg")}
    for tag, fish_list in GROUPS:
        for fish in fish_list:
            if any(t in fish[1] for t in args.exclude):
                print(f"  excluded: {fish[1]}"); continue
            r = _fish_counts(fish)
            if r is None:
                continue
            fishes.append(fish[1]); groups.append(tag)
            for k in store:
                store[k].append(r[k])
            print(f"  ✅ {fish[1]:<24} {tag:<12} cells {int(r['valid'].sum()):>7} | resp ΔZ +{int(r['dz_pos'].sum())}/-{int(r['dz_neg'].sum())}"
                  f"  GLM +{int(r['glm_pos'].sum())}/-{int(r['glm_neg'].sum())}")
    g = np.array(groups)
    if min((g == CTRL).sum(), (g == EXPT).sum()) < 3:
        sys.exit(f"❌ need at least 3 fish per group (CTRL {(g == CTRL).sum()}, EXPT {(g == EXPT).sum()})")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(COUNTS), fish=np.array(fishes), group=g, ds=np.array(DS), brain_shape=np.array(BRAIN_SHAPE),
                        **{k: np.stack(v) for k, v in store.items()})
    print(f"  → saved: {COUNTS.name}")


# ── step 2: statistics ───────────────────────────────────────────────────────

def _maps(cnt):
    """Per fish, method and sign: voxel statistic (F, X, Y, Z) after smoothing; plus the support mask."""
    F = cnt["valid"].shape[0]
    sm = lambda a: ndimage.gaussian_filter(a, sigma=SIGMA, mode="constant")
    sv = np.stack([sm(cnt["valid"][i]) for i in range(F)])          # smoothed density (kernel sums to 1)
    support = (sv * KVOL >= args.min_support).all(axis=0)           # × kernel volume = effective cells inside the kernel
    out = {}
    for m in METHODS:
        for sg in SIGNS:
            c = cnt[f"{m}_{sg}"]
            num = np.stack([sm(c[i]) for i in range(F)])
            with np.errstate(divide="ignore", invalid="ignore"):
                rate = num / np.maximum(sv, 1e-9)
                if args.stat == "enrich":
                    rb = (c.reshape(F, -1).sum(1) / np.maximum(cnt["valid"].reshape(F, -1).sum(1), 1))
                    rate = rate / np.maximum(rb, 1e-12)[:, None, None, None]
            out[(m, sg)] = rate.astype(np.float32)
    return out, support


def _welch(X, X2, E, C):
    nE, nC = len(E), len(C)
    mE, mC = X[E].mean(0), X[C].mean(0)
    vE = np.maximum(X2[E].mean(0) - mE ** 2, 0) * nE / (nE - 1)
    vC = np.maximum(X2[C].mean(0) - mC ** 2, 0) * nC / (nC - 1)
    return (mE - mC) / np.sqrt(np.maximum(vE / nE + vC / nC, 1e-12))


def _patch_masses(vol, thr, return_labels=False):
    m = vol > thr
    if not m.any():
        return (0.0, None, None) if return_labels else 0.0
    lab, n = ndimage.label(m)
    mass = ndimage.sum(vol - thr, lab, index=np.arange(1, n + 1))
    return (float(mass.max()), lab, mass) if return_labels else float(mass.max())


def _stats_from_t(t):
    """t: dict (m, sg) -> (V,). Returns dict (contrast, sg, tail) -> (V,) statistic (tail 'up' = more in EXPT)."""
    out = {}
    for sg in SIGNS:
        t1, t2 = t[("dz", sg)], t[("glm", sg)]
        out[("dz", sg, "up")], out[("dz", sg, "down")] = t1, -t1
        out[("glm", sg, "up")], out[("glm", sg, "down")] = t2, -t2
        out[("conj", sg, "up")], out[("conj", sg, "down")] = np.minimum(t1, t2), np.minimum(-t1, -t2)
    return out


def compute_stats():
    if not COUNTS.exists():
        sys.exit(f"❌ {COUNTS.name} not found — run without --plot-only first")
    cnt = np.load(str(COUNTS))
    grp = cnt["group"]
    maps, support = _maps(cnt)
    nvox = int(support.sum())
    print(f"  support: {nvox:,} / {support.size:,} voxels have ≥{args.min_support:g} smoothed cells in every fish "
          f"({100 * nvox / support.size:.0f}%)")
    if nvox == 0:
        sys.exit("❌ no voxel has enough cells in every fish — lower --min-support or increase --smooth")
    if nvox < 0.2 * support.size:
        print("  ⚠️  small tested area — lower --min-support or smooth more (--smooth 3,3,1)")
    F = len(grp)
    ei, ci = np.where(grp == EXPT)[0], np.where(grp == CTRL)[0]
    nE, nC = len(ei), len(ci)
    idx = np.flatnonzero(support.reshape(-1))
    X = {k: v.reshape(F, -1)[:, idx].astype(np.float64) for k, v in maps.items()}
    X2 = {k: v ** 2 for k, v in X.items()}
    df = F - 2
    thr = float(stats.t.ppf(1 - args.cft / 2, df))
    print(f"  patch-forming threshold |t| > {thr:.2f} (df={df}, two-sided p={args.cft:g})")

    t_obs = {k: _welch(X[k], X2[k], ei, ci) for k in X}
    S_obs = _stats_from_t(t_obs)
    vol = np.zeros(int(np.prod(CS)), dtype=np.float32)

    def _vol(stat):
        vol[:] = 0.0
        vol[idx] = stat
        return vol.reshape(CS)

    n_exact = math.comb(F, nE)
    if n_exact <= args.n_perm:
        labels = [np.array(c) for c in itertools.combinations(range(F), nE)]
        exact = True
        print(f"  permutations: exact, {len(labels)} labelings")
    else:
        rng = np.random.default_rng(0)
        labels = [rng.choice(F, nE, replace=False) for _ in range(args.n_perm)]
        exact = False
        print(f"  permutations: {len(labels)} random labelings")
    keys = list(S_obs.keys())
    max_mass = {k: np.zeros(len(labels)) for k in keys}
    max_stat = {k: np.zeros(len(labels)) for k in keys}
    allf = np.arange(F)
    for li, E in enumerate(labels):
        C = np.setdiff1d(allf, E)
        t = {k: _welch(X[k], X2[k], E, C) for k in X}
        S = _stats_from_t(t)
        for k in keys:
            max_stat[k][li] = S[k].max()
            max_mass[k][li] = _patch_masses(_vol(S[k]), thr)
        if (li + 1) % 1000 == 0:
            print(f"    {li + 1}/{len(labels)} labelings")

    def _p(null, v):
        return float(np.mean(null >= v)) if exact else float((1 + np.sum(null >= v)) / (1 + len(null)))

    res = {"support": support, "group": grp, "fish": cnt["fish"], "thr_t": np.array(thr),
           "exact": np.array(exact), "n_perm": np.array(len(labels))}
    patches = []
    for k in keys:
        cname, sg, tail = k
        v = _vol(S_obs[k]).copy()
        mmax, lab, mass = _patch_masses(v, thr, return_labels=True)
        res[f"stat_{cname}_{sg}_{tail}"] = np.where(support, v, np.nan).astype(np.float32)
        res[f"null_mass_{cname}_{sg}_{tail}"] = max_mass[k]
        res[f"null_stat_{cname}_{sg}_{tail}"] = max_stat[k]
        sigmask = np.zeros(CS, np.int8)
        res[f"tcrit_fwe_{cname}_{sg}_{tail}"] = np.array(float(np.quantile(max_stat[k], 0.95)))
        if lab is not None:
            order = np.argsort(mass)[::-1]
            for rank, ci_ in enumerate(order[:10], start=1):
                members = lab == (ci_ + 1)
                p = _p(max_mass[k], float(mass[ci_]))
                coords = np.argwhere(members)
                vals = v[members]
                pk = coords[int(np.argmax(vals))]
                patches.append(dict(contrast=cname, sign=sg, tail=tail, rank=rank, n_vox=int(members.sum()),
                                     mass=float(mass[ci_]), peak_stat=float(vals.max()), peak_vox=tuple(int(x) for x in pk),
                                     centroid_fullres=tuple(float(x) for x in (coords.mean(0) + 0.5) * np.array(DS)),
                                     p_fwe=p, members=members))
                if p < 0.05:
                    sigmask[members] = 1
        res[f"sig_{cname}_{sg}_{tail}"] = sigmask
    # report
    print("\n  Family-wise patch results (patch mass, permutation over fish):")
    for cname in CONTRASTS:
        for sg in SIGNS:
            for tail in ("up", "down"):
                cl = [c for c in patches if (c["contrast"], c["sign"], c["tail"]) == (cname, sg, tail)]
                nsig = sum(c["p_fwe"] < 0.05 for c in cl)
                big = cl[0] if cl else None
                label = {"up": "more in HCRT-TRPV1", "down": "more in CTRL"}[tail]
                print(f"    {cname:<5} {sg.upper()} responders, {label:<20}: {nsig} patch(es) p<0.05"
                      + (f" | largest {big['n_vox']} vox, p = {big['p_fwe']:.3g}" if big else " | no suprathreshold voxels"))
    return res, patches


def _annotate(patches):
    if args.no_regions:
        return
    try:
        masks = load_region_masks(cfg)
    except ImportError as e:
        print(f"  ⚠️  {e} — region annotation skipped"); return
    if not masks:
        print("  ⚠️  no region masks — region annotation skipped"); return
    for c in patches:
        pts = np.argwhere(c["members"])
        full = np.clip(((pts + 0.5) * np.array(DS)).astype(int), 0, np.array(BRAIN_SHAPE) - 1)
        fv = flat_voxel(full)
        fr = [(nm, float(flat[fv].mean())) for nm, flat in masks]
        fr = sorted([x for x in fr if x[1] >= 0.15], key=lambda x: -x[1])[:4]
        c["regions"] = "; ".join(f"{n} {100 * f:.0f}%" for n, f in fr)


def save(res, patches):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(FIG_DIR / f"{STEM}.npz"), **res)
    with open(FIG_DIR / f"{STEM}.csv", "w") as f:
        f.write("contrast,responder_sign,direction,rank,n_voxels,patch_mass,peak_stat,peak_vox_xyz_coarse,"
                "centroid_xyz_fullres,p_fwe_patch,regions\n")
        for c in patches:
            d = {"up": "more_in_EXPT", "down": "more_in_CTRL"}[c["tail"]]
            f.write(f"{c['contrast']},{c['sign']},{d},{c['rank']},{c['n_vox']},{c['mass']:.4g},{c['peak_stat']:.4g},"
                    f"\"{c['peak_vox']}\",\"({c['centroid_fullres'][0]:.0f}, {c['centroid_fullres'][1]:.0f}, {c['centroid_fullres'][2]:.0f})\","
                    f"{c['p_fwe']:.4g},\"{c.get('regions', '')}\"\n")
    print(f"  → saved: {STEM}.npz / .csv")


# ── step 3: figure ───────────────────────────────────────────────────────────

def _maxabs(vol, axis):
    a = np.where(np.isfinite(vol), np.abs(vol), -np.inf)
    idx = np.argmax(a, axis=axis)
    out = np.take_along_axis(vol, np.expand_dims(idx, axis), axis=axis).squeeze(axis)
    return out


def plot():
    z = np.load(str(FIG_DIR / f"{STEM}.npz"))
    support = z["support"]
    grp = z["group"]
    thr = float(z["thr_t"])
    cname_title = {"dz": "tonic ΔZ", "glm": "tonic GLM", "conj": "CONJUNCTION (both methods)"}
    fig = plt.figure(figsize=(15, 15.5))
    gs = fig.add_gridspec(2, 8, width_ratios=[1, 0.36, 0.08, 1, 0.36, 0.08, 1, 0.36], wspace=0.04, hspace=0.12,
                          left=0.03, right=0.91, top=0.87, bottom=0.03)
    cm = plt.get_cmap("RdBu_r")
    lim = 5.0
    im = None
    for ri, sg in enumerate(SIGNS):
        for ci, cname in enumerate(CONTRASTS):
            ax_xy = fig.add_subplot(gs[ri, ci * 3])
            ax_yz = fig.add_subplot(gs[ri, ci * 3 + 1])
            up, dn = z[f"stat_{cname}_{sg}_up"], z[f"stat_{cname}_{sg}_down"]
            signed = np.where(np.isfinite(up) & (up > 0), up, np.where(np.isfinite(dn) & (dn > 0), -dn, 0.0))
            signed = np.where(support, signed, np.nan)
            sig = (z[f"sig_{cname}_{sg}_up"] > 0) | (z[f"sig_{cname}_{sg}_down"] > 0)
            sig_signed = np.where(sig, signed, np.nan)
            for ax, axis in ((ax_xy, 2), (ax_yz, 0)):
                base = _maxabs(signed, axis)
                over = _maxabs(sig_signed, axis)
                cover = np.any(support, axis=axis).astype(float)
                tr = (lambda a: a.T) if axis == 2 else (lambda a: a)
                ax.imshow(np.where(tr(cover) > 0, 0.93, np.nan), cmap="gray", vmin=0, vmax=1, aspect="equal", origin="upper")
                im = ax.imshow(tr(base), cmap=cm, vmin=-lim, vmax=lim, aspect="equal", origin="upper",
                               interpolation="nearest", alpha=0.45)
                ax.imshow(tr(over), cmap=cm, vmin=-lim, vmax=lim, aspect="equal", origin="upper", interpolation="nearest")
                ax.axis("off")
            n_up = int((z[f"sig_{cname}_{sg}_up"] > 0).sum()); n_dn = int((z[f"sig_{cname}_{sg}_down"] > 0).sum())
            mx_up = float(np.nanmax(z[f"stat_{cname}_{sg}_up"])); mx_dn = float(np.nanmax(z[f"stat_{cname}_{sg}_down"]))
            ax_xy.set_title(f"{cname_title[cname]}\nsig. voxels (patch FWE<0.05): ▲EXPT {n_up}, ▲CTRL {n_dn}\n"
                            f"peak t: EXPT {mx_up:.1f} | CTRL {mx_dn:.1f}  (voxel-FWE |t|≈{float(z[f'tcrit_fwe_{cname}_{sg}_up']):.1f})",
                            fontsize=7.5, loc="left", color="#cc2222" if sg == "pos" else "#1155cc")
        fig.text(0.005, 0.69 if ri == 0 else 0.27, f"{'▲ POS' if sg == 'pos' else '▼ NEG'} responders",
                 rotation=90, fontsize=11, fontweight="bold", color="#cc2222" if sg == "pos" else "#1155cc", va="center")
    cax = fig.add_axes([0.93, 0.35, 0.012, 0.3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Welch t, HCRT-TRPV1 − CTRL\n(red: more responders in HCRT-TRPV1)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"{TITLE}\nVoxelwise tonic-responder difference | fish = unit (CTRL n={int((grp == CTRL).sum())}, EXPT n={int((grp == EXPT).sum())}) | "
                 f"{'exact' if bool(z['exact']) else 'random'} permutation, {int(z['n_perm'])} labelings | patch-forming |t| > {thr:.2f}"
                 f"{' | excluded: ' + ', '.join(args.exclude) if args.exclude else ''}\n"
                 "faint = whole tested map (max-|t| projection); opaque = patches with family-wise p < 0.05; grey = tested area", fontsize=8.5)
    out = FIG_DIR / f"{STEM}.png"
    fig.savefig(str(out), dpi=150, facecolor="white"); plt.close(fig)
    print(f"  → saved: {out.name}")


def main():
    print(f"Config: {args.config}\n{TITLE}\nOutput → {FIG_DIR}\n")
    if not args.plot_only:
        print("Step 1: per-fish voxel counts")
        compute_counts()
        print("\nStep 2: smoothed maps, Welch t, permutation over fish")
        res, patches = compute_stats()
        _annotate(patches)
        save(res, patches)
    elif not (FIG_DIR / f"{STEM}.npz").exists():
        sys.exit(f"❌ {STEM}.npz not found — run without --plot-only first")
    print("\nStep 3: figure")
    plot()
    print("\nAll done.")


if __name__ == "__main__":
    main()
