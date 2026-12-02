"""
run_responder_heatmaps.py   (generic: any responder type, any z planes, any MapZebrain regions)
================================================================================================
What do the traces of the responder cells of EACH FISH look like, region by region?

You choose
    the responder type   one flag:  --phasic-pos  --phasic-neg  --tonic-dz-pos  --tonic-dz-neg  --tonic-glm-pos  --tonic-glm-neg
                         (the pipeline's per-fish responder index files of stage G / F1 / F2; phasic traces for the phasic types,
                          F_tonic traces for the tonic types)
    the z planes         --z-bins 7,8,9   coarse-z bins exactly as in the z-plane PDFs (bin k = template planes DS_z·k … DS_z·k+DS_z−1;
                         DS_z = 2, so 7,8,9 = template planes 14–19); ranges work too (--z-bins 6-9); default = every plane
    the regions          --regions "medulla_oblongata,telencephalon"   MapZebrain mask names, exact or a unique part of the name
                         (--list-regions prints what exists; the name "wholebrain" = no region filter)

and get ONE PDF PER REGION (parameters in the file name). In each PDF
    page 1       overview: responders per fish, and every fish's mean trace (CTRL blue, HCRT-TRPV1 red, thick = group mean)
    next pages   one page per fish (CTRL first): heat map of example responder cells (rows; left strip = coarse-z bin of the cell),
                 below it the mean ± SD trace (black) over ALL responders of that fish in that region and those planes, and at the right
                 where those cells are: XY and YZ max projections of ALL the responders (cells per coarse voxel, DS = 5×5×2, ROSTRAL UP; the
                 fish's whole valid-cell outline in light grey; the chosen z bins are boxed on the YZ view). NB the temporal maps are drawn
                 with template y increasing downward, i.e. rostral at the BOTTOM; these projections are flipped to rostral up.

Cell selection per fish: responder index file ∩ valid cells (finite template coordinates and cell_valid.npy) ∩ chosen z bins ∩ region mask
(cell's template voxel, as in run_survey_by_regions.py). Regions are nested; each region has its own PDF, so a cell can appear in several.
Traces: the cell's own signal z-scored on its baseline window (baseline summary window of the epochs): z = (x − mean_baseline) / σ_baseline.
Heat-map rows: at most --max-rows cells, evenly spaced along the sort (--sort effect = d′ / ΔZ of the cell, strongest first; ap; z).
Mean ± SD use ALL responders, not only the shown rows: every cell's trace is first smoothed with a --smooth-second moving average (default 30 s; the
SD then shows how much the slow response differs between cells instead of 1-Hz noise, which is ≈ 1σ by construction); the heat map is only binned (--bin).

Two steps (as everywhere in the pipeline): the arrays go to an .npz, then the PDF is drawn from it (--plot-only changes the look without
touching the traces).

Files (dir_analysis/comparisons/<COMPARISON_TAG>/figures/):
    responder_heat_<type>_<region>_z<bins>_<criterion>_sm<S>s.npz / .pdf        <criterion> = nullp99 (phasic, GLM) or top5 (ΔZ)

Usage (repo root):
    python chemogenetic/run/run_responder_heatmaps.py --config config_hcrt_trpv1_csn_120min --phasic-pos --z-bins 7,8,9 \\
        --regions medulla_oblongata,telencephalon
    python chemogenetic/run/run_responder_heatmaps.py --config … --list-regions
"""
import argparse
import importlib
import re
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from scipy.ndimage import uniform_filter1d

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
g = parser.add_mutually_exclusive_group()
for flag, helptxt in (("phasic-pos", "phasic d′ responders, positive (stage G)"), ("phasic-neg", "phasic d′ responders, negative (stage G)"),
                      ("tonic-dz-pos", "tonic ΔZ responders, positive (stage F1)"), ("tonic-dz-neg", "tonic ΔZ responders, negative (stage F1)"),
                      ("tonic-glm-pos", "tonic GLM responders, positive (stage F2)"), ("tonic-glm-neg", "tonic GLM responders, negative (stage F2)")):
    g.add_argument(f"--{flag}", dest="rtype", action="store_const", const=flag.replace("-", "_"), help=helptxt)
parser.add_argument("--z-bins", default="all", help="coarse-z bins, e.g. 7,8,9 or 6-9 or all (default all)")
parser.add_argument("--regions", default="", help="comma-separated MapZebrain region names (exact or unique part); 'wholebrain' = no region filter")
parser.add_argument("--list-regions", action="store_true", help="print the region names that exist and stop")
parser.add_argument("--sort", default="effect", choices=["effect", "ap", "z"], help="order of the heat-map rows (default: strongest effect first)")
parser.add_argument("--max-rows", type=int, default=150, help="heat-map rows per fish (evenly spaced along the sort)")
parser.add_argument("--bin", type=int, default=5, help="heat-map column width, seconds")
parser.add_argument("--smooth", type=int, default=30, help="moving average (seconds) applied to EVERY CELL's trace before the mean ± SD over cells is taken "
                                                            "(so the SD shows the spread of the slow response, not 1-Hz noise); part of the file name, change needs step 1")
parser.add_argument("--vmax", type=float, default=3.0, help="heat-map colour limit (±, in baseline σ)")
parser.add_argument("--min-cells", type=int, default=5, help="fish with fewer responders in the region are listed but get no traces")
parser.add_argument("--spatial-origin", choices=["upper", "lower"], default="upper",
                    help="y origin of the XY/YZ spatial panels. upper (default) = same as brainmap.py and the temporal maps "
                         "(template y increases DOWNWARD, telencephalon at the bottom); lower = flipped (telencephalon at the top). "
                         "Grey outline and cells always share this origin. Display only.")
parser.add_argument("--plot-only", action="store_true")
args = parser.parse_args()
cfg = importlib.import_module(f"chemogenetic.config.{args.config}")

from chemogenetic.brainmap import _coarse_shape                                     # noqa: E402
from chemogenetic.epochs import get_epochs                                          # noqa: E402
from chemogenetic.region_lookup import BRAIN_SHAPE, coords_and_valid, find_region, load_region_masks   # noqa: E402
from chemogenetic.tonic_dz import ptag, responder_paths, tonic_dz_params            # noqa: E402
from utils.data_io import fish_dir                                                  # noqa: E402

EPOCHS = get_epochs(cfg)
NULL = cfg.NULL_TAG
DS = (5, 5, 2)                                # coarse grid of the temporal / z-plane maps
DS_Z = DS[2]                                  # coarse-z factor of the z-plane PDFs
CS = _coarse_shape(BRAIN_SHAPE, DS)
FIG_DIR = Path(cfg.comparison_fig_dir(cfg.dir_analysis, cfg.COMPARISON_TAG))
CTRL, EXPT = cfg.CTRL_TAG, cfg.EXPT_TAG
COL = {CTRL: "#4477aa", EXPT: "#cc6677"}
FISH = [(f, CTRL) for f in cfg.ctrl_fish] + [(f, EXPT) for f in cfg.expt_fish]


def _parse_bins(text):
    if text.strip().lower() == "all":
        return None
    out = []
    for tok in text.split(","):
        tok = tok.strip()
        if re.fullmatch(r"\d+-\d+", tok):
            a, b = (int(v) for v in tok.split("-"))
            out += list(range(min(a, b), max(a, b) + 1))
        elif re.fullmatch(r"\d+", tok):
            out.append(int(tok))
        else:
            sys.exit(f"❌ --z-bins: cannot read {tok!r} (use 7,8,9 or 6-9 or all)")
    return sorted(set(out))


SMOOTH_N = max(int(round(args.smooth * EPOCHS.sampling_rate_hz)), 1)
ZBINS = _parse_bins(args.z_bins)
ZTAG = "all" if ZBINS is None else "-".join(str(b) for b in ZBINS)
# all region files for one responder-type × z-planes run go in their own subfolder, e.g. figures/phasic-pos_z7-8-9/
OUT_DIR = (FIG_DIR / f"{args.rtype.replace('_', '-')}_z{ZTAG}") if args.rtype else FIG_DIR
ZTXT = ("all planes" if ZBINS is None else f"z bins {ZTAG} (template planes "
        + ", ".join(f"{DS_Z * b}–{DS_Z * b + DS_Z - 1}" for b in ZBINS) + ")")


def _type_info():
    """(signal file, effect file, responder index loader(dir) -> idx, criterion tag, label)"""
    t = args.rtype
    sign = "pos" if t.endswith("pos") else "neg"
    if t.startswith("phasic"):
        n = int(cfg.PHASIC_RESPONDER_NULL_THRESH)
        return ("f_phasic.npy", "phasic_dprime_cells_raw.npy",
                lambda d: np.load(str(d / f"phasic_{sign}_dprime_{NULL}_nullp{n}_idxs.npy")), f"nullp{n}",
                f"phasic d′ {sign} responders (per-fish IAAFT p{n})", "F_phasic")
    if t.startswith("tonic_dz"):
        P = tonic_dz_params(cfg)["top_percent"]
        return ("f_tonic.npy", "tonic_dz_max.npy",
                lambda d: np.load(str(responder_paths(d, P)[0 if sign == "pos" else 1])), f"top{ptag(P)}",
                f"tonic ΔZ {sign} responders (top {P:g}%)", "F_tonic")
    n = int(cfg.RESPONDER_NULL_THRESH)
    return ("f_tonic.npy", "tonic_dz_max.npy",
            lambda d: np.load(str(d / f"tonic_{sign}_glm_{NULL}_nullp{n}_idxs.npy")), f"glm-nullp{n}",
            f"tonic GLM {sign} responders (IAAFT p{n})", "F_tonic")


def _tag(text):
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")


def _stem(region):
    return f"responder_heat_{args.rtype.replace('_', '-')}_{_tag(region)}_z{ZTAG}_{CRIT}_sm{args.smooth}s"


def _extract(regions_all, region, fish_list):
    """-> dict of arrays for one region over all fish."""
    mask = None if region == "wholebrain" else regions_all[find_region(regions_all, region)][1]
    b0, b1 = EPOCHS.baseline
    store, ids, groups = {}, [], []
    for fish, grp in fish_list:
        d = fish_dir(cfg.dir_analysis, fish)
        need = [d / SIGNAL, d / EFFECT, d / "medoids_template_vox.npy"]
        miss = [p.name for p in need if not p.exists()]
        try:
            idx = RESP(d).astype(np.int64)
        except FileNotFoundError:
            miss.append("responder index file")
        if miss:
            print(f"    ⚠️  {fish[1]}: missing {', '.join(miss)} — skipped"); continue
        coords, flat, valid = coords_and_valid(d)
        sig = np.load(str(d / SIGNAL), mmap_mode="r")
        EPOCHS.check_recording(sig.shape[1], SIGNAL)
        if sig.shape[0] != valid.size:
            print(f"    ⚠️  {fish[1]}: {sig.shape[0]} signal rows vs {valid.size} medoids — skipped"); continue
        effect = np.load(str(d / EFFECT)).astype(np.float32)
        zbin = np.floor(np.nan_to_num(coords[:, 2]) / DS_Z).astype(int)
        keep = valid[idx]
        if ZBINS is not None:
            keep &= np.isin(zbin[idx], ZBINS)
        if mask is not None:
            keep &= mask[flat[idx]]
        sel = idx[keep]
        i = len(ids)
        ids.append(fish[1]); groups.append(grp)
        store[f"f{i:02d}_n"] = np.array(sel.size)
        # per-fish group-comparison stats: responder fraction (responders / all valid cells in the same region & z bins),
        # and mean effect size (d'/ΔZ) over ALL region cells — not just responders, so it isn't conditioned on the threshold
        inz = np.ones(valid.size, bool) if ZBINS is None else np.isin(zbin, ZBINS)
        inm = np.ones(valid.size, bool) if mask is None else mask[flat]
        regcells = valid & inz & inm
        store[f"f{i:02d}_nregion"] = np.array(int(regcells.sum()))
        store[f"f{i:02d}_dregion"] = np.array(float(np.nanmean(effect[regcells])) if regcells.any() else np.nan)
        print(f"    {fish[1]:<48} {grp:<11} responders in region/planes: {sel.size}")
        if sel.size < args.min_cells:
            continue
        # where the cells are: max projections of the responder count per coarse voxel, plus the outline of all valid cells
        ci = np.floor(np.nan_to_num(coords) / np.array(DS)).astype(int)
        for a_ in range(3):
            ci[:, a_] = np.clip(ci[:, a_], 0, CS[a_] - 1)
        occ = np.zeros(CS, bool); occ[ci[valid, 0], ci[valid, 1], ci[valid, 2]] = True
        vox = np.zeros(CS, np.int32); np.add.at(vox, (ci[sel, 0], ci[sel, 1], ci[sel, 2]), 1)
        store[f"f{i:02d}_cnt_xy"] = vox.max(axis=2).astype(np.int16); store[f"f{i:02d}_cnt_yz"] = vox.max(axis=0).astype(np.int16)
        store[f"f{i:02d}_occ_xy"] = occ.any(axis=2); store[f"f{i:02d}_occ_yz"] = occ.any(axis=0)
        T = sig.shape[1]
        s1, s2, cnt = np.zeros(T), np.zeros(T), np.zeros(T)
        srt = np.sort(sel)
        for s in range(0, srt.size, 2000):
            rows = srt[s:s + 2000]
            x = np.asarray(sig[rows], dtype=np.float32)
            mu, sd = np.nanmean(x[:, b0:b1], axis=1), np.nanstd(x[:, b0:b1], axis=1)
            z = (x - mu[:, None]) / np.where(~np.isfinite(sd) | (sd < 1e-6), 1e-6, sd)[:, None]
            ok = np.isfinite(z); z = np.where(ok, z, 0.0)
            if SMOOTH_N > 1:
                z = uniform_filter1d(z, size=SMOOTH_N, axis=1, mode="nearest")
            s1 += z.sum(axis=0); s2 += (z * z).sum(axis=0); cnt += ok.sum(axis=0)
        cnt = np.maximum(cnt, 1)
        mean = s1 / cnt
        store[f"f{i:02d}_mean"] = mean.astype(np.float32)
        store[f"f{i:02d}_sd"] = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 0)).astype(np.float32)
        # example rows
        key = {"effect": (-effect if args.rtype.endswith("pos") else effect), "ap": coords[:, 1], "z": coords[:, 2]}[args.sort]
        order = sel[np.argsort(key[sel])]
        show = order[np.unique(np.linspace(0, order.size - 1, min(args.max_rows, order.size)).astype(int))]
        x = np.asarray(sig[np.sort(show)], dtype=np.float32)[np.argsort(np.argsort(show))]
        mu, sd = np.nanmean(x[:, b0:b1], axis=1), np.nanstd(x[:, b0:b1], axis=1)
        z = (x - mu[:, None]) / np.where(~np.isfinite(sd) | (sd < 1e-6), 1e-6, sd)[:, None]
        nb = z.shape[1] // args.bin
        store[f"f{i:02d}_heat"] = np.nan_to_num(z[:, :nb * args.bin]).reshape(z.shape[0], nb, args.bin).mean(axis=2).astype(np.float16)
        store[f"f{i:02d}_zbin"] = zbin[show].astype(np.int16)
        store[f"f{i:02d}_effect"] = effect[show]
    return dict(ids=np.array(ids), groups=np.array(groups), bin_s=np.array(args.bin), sr=np.array(EPOCHS.sampling_rate_hz),
                baseline=np.array(EPOCHS.baseline), drug=np.array(EPOCHS.drug), drug_onset=np.array(int(cfg.drug_start)),
                region=np.array(region), **store)


def _shade(ax, z):
    sr = float(z["sr"])
    for (lo, hi), c in ((tuple(int(v) for v in z["baseline"]), "#e8eef7"), (tuple(int(v) for v in z["drug"]), "#f7e8e8")):
        ax.axvspan(lo / (60 * sr), hi / (60 * sr), color=c, zorder=0)
    ax.axvline(int(z["drug_onset"]) / (60 * sr), color="#555555", lw=0.8, ls="--", zorder=1)


def _stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "ns"


def _box_compare(ax, cvals, evals, ylabel, title):
    """Box plot of a per-fish quantity, CTRL vs HCRT-TRPV1, with a two-sided Mann-Whitney U test and significance stars.
    MWU (rank-based) is used rather than a t-test because the per-fish n is small and the quantities are not assumed normal."""
    from scipy.stats import mannwhitneyu
    cvals = np.asarray(cvals, float); evals = np.asarray(evals, float)
    cvals = cvals[np.isfinite(cvals)]; evals = evals[np.isfinite(evals)]
    data = [cvals, evals]
    bp = ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True, medianprops=dict(color="black"))
    for patch, c in zip(bp["boxes"], (COL[CTRL], COL[EXPT])):
        patch.set_facecolor(c); patch.set_alpha(0.35)
    rng = np.random.default_rng(0)
    for j, (vals, c) in enumerate(zip(data, (COL[CTRL], COL[EXPT])), start=1):
        if vals.size:
            ax.scatter(j + rng.uniform(-0.12, 0.12, vals.size), vals, s=14, color=c, zorder=3, edgecolor="white", linewidths=0.4)
    ax.set_xticks([1, 2]); ax.set_xticklabels([f"CTRL\n(n={cvals.size})", f"HCRT-TRPV1\n(n={evals.size})"], fontsize=7)
    ax.set_ylabel(ylabel, fontsize=8); ax.tick_params(labelsize=7); ax.spines[["top", "right"]].set_visible(False)
    allv = np.concatenate([cvals, evals]) if (cvals.size + evals.size) else np.array([0.0, 1.0])
    lo, hi = float(np.min(allv)), float(np.max(allv)); span = (hi - lo) or 1.0
    if cvals.size >= 2 and evals.size >= 2:
        _, p = mannwhitneyu(cvals, evals, alternative="two-sided")
        yb = hi + 0.12 * span
        ax.plot([1, 1, 2, 2], [yb, yb + 0.04 * span, yb + 0.04 * span, yb], lw=1.0, color="black")
        ax.text(1.5, yb + 0.05 * span, _stars(p), ha="center", va="bottom", fontsize=11)
        ax.set_ylim(lo - 0.10 * span, yb + 0.26 * span)
        ax.set_title(f"{title}  (p={p:.3g}, MWU)", fontsize=8.5, loc="left")
    else:
        ax.set_title(f"{title}  (n too small for a test)", fontsize=8.5, loc="left")


def _plot(region):
    z = np.load(str(OUT_DIR / f"{_stem(region)}.npz"))
    ids, grp, sr = z["ids"], z["groups"], float(z["sr"])
    title = f"{LABEL} | region: {region} | {ZTXT} | {args.config}"
    out = OUT_DIR / f"{_stem(region)}.pdf"
    with PdfPages(str(out)) as pdf:
        # overview: responders-per-fish bar, per-fish mean traces, then two group-comparison box plots (count, d')
        fig = plt.figure(figsize=(11, 11.5))
        ogs = fig.add_gridspec(3, 2, height_ratios=[1, 1.6, 1.25], hspace=0.6, wspace=0.28)
        a1 = fig.add_subplot(ogs[0, :]); a2 = fig.add_subplot(ogs[1, :])
        ab_n = fig.add_subplot(ogs[2, 0]); ab_d = fig.add_subplot(ogs[2, 1])
        n = np.array([int(z[f"f{i:02d}_n"]) for i in range(len(ids))])
        a1.bar(np.arange(len(ids)), n, color=[COL[g] for g in grp])
        a1.set_xticks(np.arange(len(ids))); a1.set_xticklabels([s[:22] for s in ids], rotation=70, ha="right", fontsize=5.5)
        a1.set_ylabel("responders in region / planes", fontsize=8); a1.tick_params(labelsize=7)
        a1.set_title("responders per fish (blue CTRL, red HCRT-TRPV1)", fontsize=9, loc="left")
        a1.spines[["top", "right"]].set_visible(False)
        _shade(a2, z)
        for g_ in (CTRL, EXPT):
            tr = []
            for i in range(len(ids)):
                if grp[i] == g_ and f"f{i:02d}_mean" in z.files:
                    x = z[f"f{i:02d}_mean"]
                    a2.plot(np.arange(x.size) / (60 * sr), x, color=COL[g_], lw=0.8, alpha=0.5); tr.append(x)
            if tr:
                a2.plot(np.arange(tr[0].size) / (60 * sr), np.mean(tr, axis=0), color=COL[g_], lw=2.6, label=f"{g_} mean (n={len(tr)} fish)")
        a2.axhline(0, color="#aaaaaa", lw=0.5); a2.legend(frameon=False, fontsize=8, loc="upper left")
        a2.set_xlabel("minutes (dashed = drug onset)", fontsize=8); a2.set_ylabel(f"mean baseline-z of {SIGNAME} (σ)", fontsize=8)
        a2.tick_params(labelsize=7)
        a2.set_title(f"mean trace of each fish's responders (cells smoothed {args.smooth} s); fish with < {args.min_cells} responders are left out", fontsize=9, loc="left")
        # group comparison: responder count and mean effect size per fish (CTRL vs HCRT-TRPV1)
        if all(f"f{i:02d}_dregion" in z.files for i in range(len(ids))):
            def _frac(i):
                nr = int(z[f"f{i:02d}_nregion"]); return (int(z[f"f{i:02d}_n"]) / nr) if nr > 0 else np.nan
            cF = [_frac(i) for i in range(len(ids)) if grp[i] == CTRL]
            eF = [_frac(i) for i in range(len(ids)) if grp[i] == EXPT]
            cD = [float(z[f"f{i:02d}_dregion"]) for i in range(len(ids)) if grp[i] == CTRL]
            eD = [float(z[f"f{i:02d}_dregion"]) for i in range(len(ids)) if grp[i] == EXPT]
            _box_compare(ab_n, cF, eF, "responder fraction of region cells", "responder fraction")
            _box_compare(ab_d, cD, eD, f"mean {SIGNAME} d′ over all region cells", "effect size (d′, whole region)")
        else:
            for ax_ in (ab_n, ab_d):
                ax_.text(0.5, 0.5, "re-run without --plot-only to compute the stats", transform=ax_.transAxes, ha="center", fontsize=8)
                ax_.set_xticks([]); ax_.set_yticks([])
        fig.suptitle(title, fontsize=9); pdf.savefig(fig, facecolor="white"); plt.close(fig)
        # one page per fish
        for i in range(len(ids)):
            fig = plt.figure(figsize=(14, 8.5))
            gs = fig.add_gridspec(2, 5, height_ratios=[3, 1.5], width_ratios=[0.25, 30, 0.7, 4.5, 11], hspace=0.12, wspace=0.05,
                                  left=0.07, right=0.97, top=0.9, bottom=0.08)
            fig.suptitle(f"{ids[i]}  ({grp[i]})  |  {int(z[f'f{i:02d}_n'])} responders\n{title}", fontsize=8.5)
            if f"f{i:02d}_heat" not in z.files:
                ax = fig.add_subplot(gs[:, 1]); ax.axis("off")
                ax.text(0.5, 0.5, f"fewer than {args.min_cells} responders in this region / these planes", ha="center", va="center")
                pdf.savefig(fig, facecolor="white"); plt.close(fig); continue
            h = z[f"f{i:02d}_heat"].astype(float)
            ax_z, ax_h, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
            t_max = h.shape[1] * int(z["bin_s"]) / 60
            im = ax_h.imshow(h, aspect="auto", cmap="RdBu_r", vmin=-args.vmax, vmax=args.vmax, extent=[0, t_max, h.shape[0], 0], interpolation="nearest")
            ax_h.axvline(int(z["drug_onset"]) / (60 * sr), color="k", lw=0.8, ls="--")
            ax_h.set_xticklabels([]); ax_h.set_yticks([]); ax_h.set_xlim(0, t_max)
            ax_h.set_title(f"{h.shape[0]} example cells (of {int(z[f'f{i:02d}_n'])}), sorted by {args.sort}"
                           f" | {args.bin}-s bins | ±{args.vmax:g}σ", fontsize=8, loc="left")
            zb = z[f"f{i:02d}_zbin"]
            present = sorted(set(int(v) for v in zb))
            ax_z.set_xticks([]); ax_z.set_yticks([])
            if len(present) <= 8:                      # one discrete colour per z bin, named in the legend above the heat map
                from matplotlib.colors import ListedColormap
                from matplotlib.patches import Patch
                pal = [plt.get_cmap("tab10")(k) for k in range(len(present))]
                ax_z.imshow(np.searchsorted(present, zb)[:, None], aspect="auto", cmap=ListedColormap(pal),
                            vmin=-0.5, vmax=len(present) - 0.5, interpolation="nearest")
                ax_h.legend(handles=[Patch(color=c, label=f"{b} (planes {DS_Z * b}–{DS_Z * b + DS_Z - 1})") for c, b in zip(pal, present)],
                            title="colour strip at the left = z bin of each row", loc="lower right", bbox_to_anchor=(1.0, 1.0),
                            ncol=len(present), fontsize=6, title_fontsize=6, frameon=False)
            else:
                ax_z.imshow(zb[:, None], aspect="auto", cmap="viridis", vmin=0, vmax=19, interpolation="nearest")
                ax_h.text(1.0, 1.01, "colour strip at the left = z bin of each row (viridis, 0–19)", transform=ax_h.transAxes,
                          ha="right", va="bottom", fontsize=6)
            fig.colorbar(im, cax=ax_c).set_label("baseline-z (σ)", fontsize=7); ax_c.tick_params(labelsize=6)
            ax_l = fig.add_subplot(gs[1, 1]); _shade(ax_l, z)
            m = z[f"f{i:02d}_mean"]; s = z[f"f{i:02d}_sd"]
            t = np.arange(m.size) / (60 * sr)
            ax_l.fill_between(t, m - s, m + s, color="0.55", alpha=0.35, lw=0, label=f"± SD across cells (cells smoothed {args.smooth} s)")
            ax_l.plot(t, m, color="black", lw=1.5, label="mean over all responders")
            ax_l.axhline(0, color="#aaaaaa", lw=0.5); ax_l.set_xlim(0, t_max); ax_l.legend(frameon=False, fontsize=7, loc="upper left")
            ax_l.set_xlabel("minutes (dashed = drug onset)", fontsize=8); ax_l.set_ylabel(f"baseline-z of {SIGNAME}", fontsize=7)
            ax_l.tick_params(labelsize=7)
            # spatial distribution of ALL responders of this fish in the region / planes (max projections, temporal-map orientation)
            sub = gs[:, 4].subgridspec(1, 2, width_ratios=[CS[0], CS[2]], wspace=0.12)
            ax_xy, ax_yz = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])
            cxy, cyz = z[f"f{i:02d}_cnt_xy"].T.astype(float), z[f"f{i:02d}_cnt_yz"].astype(float)
            vmx = max(2.0, float(cxy.max()), float(cyz.max()))
            yorig = args.spatial_origin                     # grey outline and cells share this origin — they are one layer, never flipped apart
            rtxt = "rostral up" if yorig == "lower" else "rostral down"
            for ax_, occ_, cnt_, name in ((ax_xy, z[f"f{i:02d}_occ_xy"].T, cxy, "XY"), (ax_yz, z[f"f{i:02d}_occ_yz"], cyz, "YZ")):
                ax_.imshow(occ_.astype(float) * 0.16, cmap="Greys", vmin=0, vmax=1, origin=yorig, aspect="equal", interpolation="nearest")
                imc = ax_.imshow(np.ma.masked_equal(cnt_, 0), cmap="inferno", vmin=1, vmax=vmx, origin=yorig, aspect="equal", interpolation="nearest")
                ax_.set_xticks([]); ax_.set_yticks([])
                ax_.set_title(f"{name} ({rtxt})", fontsize=7)
            if ZBINS is not None:
                for b_ in ZBINS:
                    ax_yz.axvspan(b_ - 0.5, b_ + 0.5, facecolor="none", edgecolor="#2a9d8f", lw=0.8)
            ax_xy.set_xlabel("x", fontsize=7); ax_yz.set_xlabel("z bin", fontsize=7)
            ax_xy.set_ylabel("caudal  →  rostral" if yorig == "lower" else "rostral  →  caudal", fontsize=7)
            cb = fig.colorbar(imc, ax=[ax_xy, ax_yz], orientation="horizontal", fraction=0.04, pad=0.06)
            cb.set_label(f"responders per coarse voxel (max proj.), all {int(z[f'f{i:02d}_n'])} cells; green box = chosen z bins", fontsize=6)
            cb.ax.tick_params(labelsize=6)
            from matplotlib.ticker import MaxNLocator
            cb.locator = MaxNLocator(integer=True, nbins=5); cb.update_ticks()
            pdf.savefig(fig, facecolor="white"); plt.close(fig)
    print(f"  → saved: {out}")


def main():
    if not args.rtype and not args.list_regions:
        sys.exit("❌ choose the responder type: --phasic-pos | --phasic-neg | --tonic-dz-pos | --tonic-dz-neg | --tonic-glm-pos | --tonic-glm-neg")
    if args.list_regions:
        print("\n".join(["wholebrain"] + [n for n, _ in load_region_masks(cfg)])); return
    names = [r.strip() for r in args.regions.split(",") if r.strip()]
    if not names:
        sys.exit("❌ give --regions (use --list-regions to see the names; 'wholebrain' = no region filter)")
    global SIGNAL, EFFECT, RESP, CRIT, LABEL, SIGNAME
    SIGNAL, EFFECT, RESP, CRIT, LABEL, SIGNAME = _type_info()
    print(f"Config: {args.config}\n{LABEL} | {ZTXT} | regions: {', '.join(names)}\nOutput → {OUT_DIR}\n")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    regions_all = [] if (args.plot_only or names == ["wholebrain"]) else load_region_masks(cfg)
    for region in names:
        npz = OUT_DIR / f"{_stem(region)}.npz"
        if not args.plot_only:
            print(f"── {region}")
            data = _extract(regions_all, region, FISH)
            if not len(data["ids"]):
                print("   no fish could be used for this region"); continue
            np.savez_compressed(str(npz), **data)
            print(f"  → saved: {npz.name}")
        elif not npz.exists():
            print(f"   ❌ {npz.name} not found — run without --plot-only first"); continue
        _plot(region)
    print("\nAll done.")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        main()
