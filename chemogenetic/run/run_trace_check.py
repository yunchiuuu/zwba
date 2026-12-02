"""
run_trace_check.py   (follow-up to the regional overlap breakdown)
====================================================================
Are the cells that BOTH tonic methods call responders (overlap cells) physiology, or drift / motion / a global
signal? Default region: rhombencephalon (hindbrain), where most overlap cells sit.

Per fish, inside the region (cells = valid cells whose template voxel lies in the mask):
    A  overlap POS   ΔZ-POS ∩ GLM-POS
    B  overlap NEG   ΔZ-NEG ∩ GLM-NEG
    C  controls      valid cells in the region that are in NO responder set (ΔZ or GLM, either sign), drawn to match the
                     baseline-σ distribution of A ∪ B (5 σ strata)
All traces are F_tonic z-scored with the cell's own baseline mean and σ (the pipeline's ΔZ convention).

What the figure and numbers answer
    - mean traces of A, B, C and of ALL valid cells: a step common to everything at one time = motion / global event;
      slow monotonic drift that starts before the drug = drift.
    - example traces and heat maps (sorted by the cell's ΔZ).
    - internal drug-free control (selection is on ΔZ against the baseline MEAN, so a baseline trend that continues into the
      drug epoch makes a cell look like a responder):
        base_shift   second-half minus first-half mean of the baseline epoch, in σ, signed by the cell's ΔZ sign
        trend_dz     baseline linear trend extrapolated to the middle of the drug epoch, in σ, signed likewise
        drug_dz      the cell's own max-window ΔZ (tonic_dz_max.npy), |·|
      trend_dz / drug_dz is the fraction of the "response" that the pre-drug trend alone predicts. Read A and B against C.
    - coherence: mean pairwise correlation inside the set, and the median squared correlation of each cell with the mean
      F_tonic of all valid cells (global-signal share).
    - largest 30-s step of the mean trace (σ) and when it happens.

Two steps (as for the maps): the numbers and traces go to an .npz, then the PDF and the summary PNG are drawn from it.

Files (dir_analysis/comparisons/<COMPARISON_TAG>/figures/):
    tonic_trace_check_<region>_dz_top{p}_vs_glm_{NULL}_nullp{N}.npz            traces and per-fish statistics
    ….csv                                                                       per fish and set
    ….pdf                                                                       one page per fish
    …_summary.png                                                               CTRL vs HCRT-TRPV1 per set

Usage:
    python chemogenetic/run/run_trace_check.py --config config_hcrt_trpv1_csn_120min
    python chemogenetic/run/run_trace_check.py --config … --region medulla_oblongata
    python chemogenetic/run/run_trace_check.py --config … --fish 260825      # only fish whose expt_ID contains the text
    python chemogenetic/run/run_trace_check.py --config … --plot-only
"""
import argparse
import importlib
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--region", default="rhombencephalon_(hindbrain)", help="MapZebrain mask name (exact, else unique substring)")
parser.add_argument("--fish", action="append", default=[], help="only fish whose expt_ID contains this text (repeatable)")
parser.add_argument("--n-example", type=int, default=8, help="example traces per set")
parser.add_argument("--n-heat", type=int, default=150, help="cells per heat map")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--plot-only", action="store_true")
args = parser.parse_args()
cfg = importlib.import_module(f"chemogenetic.config.{args.config}")

from chemogenetic.epochs import get_epochs                                   # noqa: E402
from chemogenetic.region_lookup import coords_and_valid, find_region, load_region_masks   # noqa: E402
from chemogenetic.tonic_dz import ptag, responder_paths, tonic_dz_params     # noqa: E402
from utils.data_io import fish_dir                                           # noqa: E402

EPOCHS  = get_epochs(cfg)
P       = tonic_dz_params(cfg)["top_percent"]
GLM_N   = int(cfg.RESPONDER_NULL_THRESH)
NULL    = cfg.NULL_TAG
FIG_DIR = Path(cfg.comparison_fig_dir(cfg.dir_analysis, cfg.COMPARISON_TAG))
BASE    = f"dz_top{ptag(P)}_vs_glm_{NULL}_nullp{GLM_N}"
RTAG    = re.sub(r"[^A-Za-z0-9]+", "-", args.region).strip("-")
STEM    = f"tonic_trace_check_{RTAG}_{BASE}"
GROUPS  = [(cfg.CTRL_TAG, cfg.ctrl_fish, "#4477aa"), (cfg.EXPT_TAG, cfg.expt_fish, "#cc6677")]
COL     = {g: c for g, _, c in GROUPS}
SETS    = ("A", "B", "C")
SET_NAME = {"A": "overlap POS", "B": "overlap NEG", "C": "controls (no responder set)"}
SET_COL  = {"A": "#cc2222", "B": "#1155cc", "C": "#777777"}
BIN     = 10                                  # volumes per heat-map column
STEP    = 30                                  # volumes for the step statistic
CHUNK   = 20000
TITLE   = f"{args.region}  |  tonic ΔZ top {P:g}% ∩ GLM {NULL} p{GLM_N}  |  {args.config}"


# ── computation ───────────────────────────────────────────────────────────────

def _baseline_vectors(ft, valid):
    """One pass over all cells: baseline mean / σ, half shift, extrapolated trend (all in σ units, unsigned),
    and the running sum of z over valid cells (global mean trace)."""
    n, T = ft.shape
    b0, b1 = EPOCHS.baseline
    d0, d1 = EPOCHS.drug
    mid = (b0 + b1 - 1) / 2.0
    tb = np.arange(b0, b1, dtype=np.float64) - mid
    tdrug = (d0 + d1 - 1) / 2.0 - mid
    h = (b1 - b0) // 2
    mu = np.empty(n, np.float32); sd = np.empty(n, np.float32)
    shift = np.empty(n, np.float32); trend = np.empty(n, np.float32)
    gsum = np.zeros(T, np.float64); gn = 0
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        x = np.asarray(ft[s:e], dtype=np.float32)
        seg = x[:, b0:b1]
        m, sg = seg.mean(axis=1), seg.std(axis=1)
        sg = np.where(sg < 1e-6, 1e-6, sg)
        mu[s:e], sd[s:e] = m, sg
        shift[s:e] = (seg[:, h:].mean(axis=1) - seg[:, :h].mean(axis=1)) / sg
        slope = ((seg - m[:, None]) @ tb) / np.sum(tb * tb)
        trend[s:e] = slope * tdrug / sg
        v = valid[s:e] & np.isfinite(x).all(axis=1)
        if v.any():
            gsum += ((x[v] - m[v, None]) / sg[v, None]).sum(axis=0)
            gn += int(v.sum())
    return mu, sd, shift, trend, (gsum / max(gn, 1)).astype(np.float32)


def _set_mean_and_rows(ft, idx, mu, sd):
    """Mean z trace of a set (chunked) and the z traces of the cells at positions given later by the caller."""
    T = ft.shape[1]
    acc = np.zeros(T, np.float64)
    for s in range(0, idx.size, 2000):
        j = idx[s:s + 2000]
        acc += ((np.asarray(ft[j], dtype=np.float32) - mu[j, None]) / sd[j, None]).sum(axis=0)
    return (acc / max(idx.size, 1)).astype(np.float32)


def _rows(ft, idx, mu, sd):
    """z traces of the cells in `idx`, in the order given."""
    idx = np.asarray(idx)
    order = np.argsort(idx)                                        # read in file order, return in the requested order
    z = np.empty((idx.size, ft.shape[1]), np.float32)
    z[order] = (np.asarray(ft[idx[order]], dtype=np.float32) - mu[idx[order], None]) / sd[idx[order], None]
    return z


def _step(mean_trace):
    """Largest |mean[t+STEP] - mean[t]| in σ and its time (min)."""
    d = mean_trace[STEP:] - mean_trace[:-STEP]
    k = int(np.nanargmax(np.abs(d)))
    return float(abs(d[k])), EPOCHS.minutes(k + STEP // 2)


def _binned(x):
    T = x.shape[-1] // BIN * BIN
    return x[..., :T].reshape(*x.shape[:-1], T // BIN, BIN).mean(axis=-1).astype(np.float16)


def _fish_stats(rng, fish, region_flat):
    d = fish_dir(cfg.dir_analysis, fish)
    dz_p, dz_n = responder_paths(d, P)
    gl_p = d / f"tonic_pos_glm_{NULL}_nullp{GLM_N}_idxs.npy"
    gl_n = d / f"tonic_neg_glm_{NULL}_nullp{GLM_N}_idxs.npy"
    ft_path, dzmax_path = d / "f_tonic.npy", d / "tonic_dz_max.npy"
    cv = coords_and_valid(d)
    need = [dz_p, dz_n, gl_p, gl_n, ft_path, dzmax_path]
    if cv is None or not all(p.exists() for p in need):
        print(f"  ⚠️  {fish[1]}: responder files, f_tonic, tonic_dz_max or medoids missing — skipped")
        return None
    _, fv, valid = cv
    ft = np.load(str(ft_path), mmap_mode="r")
    EPOCHS.check_recording(ft.shape[1], "f_tonic")
    n = ft.shape[0]
    if n != valid.size:
        print(f"  ⚠️  {fish[1]}: f_tonic has {n} cells but medoids {valid.size} — skipped"); return None
    dzmax = np.load(str(dzmax_path)).astype(np.float32)

    sets = {}
    for k, p in (("dzP", dz_p), ("dzN", dz_n), ("glP", gl_p), ("glN", gl_n)):
        m = np.zeros(n, bool); m[np.load(str(p)).astype(np.int64)] = True
        sets[k] = m & valid
    inr = region_flat[fv] & valid
    members = {"A": np.where(sets["dzP"] & sets["glP"] & inr)[0], "B": np.where(sets["dzN"] & sets["glN"] & inr)[0]}
    anyresp = sets["dzP"] | sets["dzN"] | sets["glP"] | sets["glN"]

    mu, sd, shift, trend, gmean = _baseline_vectors(ft, valid)
    # controls: same baseline-σ strata as A ∪ B
    pool = np.where(inr & ~anyresp & np.isfinite(dzmax))[0]
    ab = np.r_[members["A"], members["B"]]
    if ab.size and pool.size:
        edges = np.quantile(sd[inr & valid], np.linspace(0, 1, 6)); edges[-1] += 1e-9
        ctrl = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            want = int(((sd[ab] >= lo) & (sd[ab] < hi)).sum())
            cand = pool[(sd[pool] >= lo) & (sd[pool] < hi)]
            if want and cand.size:
                ctrl.append(rng.choice(cand, min(want, cand.size), replace=False))
        members["C"] = np.sort(np.concatenate(ctrl)) if ctrl else np.array([], int)
    else:
        members["C"] = np.array([], int)

    out = {"n_cells_region": int(inr.sum()), "gmean": gmean}
    sig = np.sign(dzmax)
    sub = rng.choice
    for k in SETS:
        idx = members[k]
        out[f"n_{k}"] = int(idx.size)
        if idx.size == 0:
            continue
        out[f"mean_{k}"] = _set_mean_and_rows(ft, idx, mu, sd)
        out[f"drug_dz_{k}"] = float(np.nanmedian(np.abs(dzmax[idx])))
        out[f"base_shift_{k}"] = float(np.nanmedian(shift[idx] * sig[idx]))
        out[f"trend_dz_{k}"] = float(np.nanmedian(trend[idx] * sig[idx]))
        pick = np.sort(sub(idx, min(300, idx.size), replace=False))
        Z = np.nan_to_num(_rows(ft, pick, mu, sd))
        c = np.corrcoef(Z) if Z.shape[0] > 1 else np.array([[np.nan]])
        out[f"coherence_{k}"] = float(np.nanmean(c[np.triu_indices_from(c, 1)])) if Z.shape[0] > 1 else np.nan
        gz = (gmean - gmean.mean()) / max(gmean.std(), 1e-9)
        Zc = (Z - Z.mean(axis=1, keepdims=True)) / np.maximum(Z.std(axis=1, keepdims=True), 1e-9)
        out[f"r2_global_{k}"] = float(np.median((Zc @ gz / Z.shape[1]) ** 2))
        out[f"step_{k}"], out[f"step_min_{k}"] = _step(out[f"mean_{k}"])
        # example / heat-map rows, sorted by the cell's ΔZ
        order = idx[np.argsort(dzmax[idx])]
        ex = order[np.linspace(0, order.size - 1, min(args.n_example, order.size)).astype(int)]
        out[f"examples_{k}"] = _rows(ft, ex, mu, sd)
        hp = order[np.unique(np.linspace(0, order.size - 1, min(args.n_heat, order.size)).astype(int))]
        out[f"heat_{k}"] = _binned(np.nan_to_num(_rows(ft, hp, mu, sd)))
    return out


def compute():
    masks = load_region_masks(cfg)
    if not masks:
        sys.exit("❌ no region masks found — registration/submit_mapzebrain_registration.sh writes them")
    ri = find_region(masks, args.region)
    print(f"  region: {masks[ri][0]}")
    flat = masks[ri][1]
    rng = np.random.default_rng(args.seed)
    store, fishes, groups = {}, [], []
    for tag, fish_list, _ in GROUPS:
        for fish in fish_list:
            if args.fish and not any(t in fish[1] for t in args.fish):
                continue
            r = _fish_stats(rng, fish, flat)
            if r is None:
                continue
            i = len(fishes)
            fishes.append(fish[1]); groups.append(tag)
            for k, v in r.items():
                store[f"f{i:02d}_{k}"] = np.asarray(v)
            print(f"  ✅ {fish[1]:<22} {tag:<12} cells in region {r['n_cells_region']:>6} | n A/B/C = "
                  f"{r.get('n_A', 0)}/{r.get('n_B', 0)}/{r.get('n_C', 0)}")
    if not fishes:
        sys.exit("❌ no fish processed")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(FIG_DIR / f"{STEM}.npz"), fish=np.array(fishes), group=np.array(groups),
                        region=np.array(masks[ri][0]), sampling_rate_hz=np.array(EPOCHS.sampling_rate_hz),
                        baseline=np.array(EPOCHS.baseline), drug=np.array(EPOCHS.drug),
                        windows=np.array([[s, e] for _, s, e in EPOCHS.windows]), bin=np.array(BIN), **store)
    _write_csv(np.load(str(FIG_DIR / f"{STEM}.npz")))
    print(f"  → saved: {STEM}.npz / .csv")


METRICS = ("n", "drug_dz", "base_shift", "trend_dz", "coherence", "r2_global", "step", "step_min")


def _write_csv(z):
    with open(FIG_DIR / f"{STEM}.csv", "w") as f:
        f.write("group,fish,set," + ",".join(METRICS) + ",trend_over_drug,base_shift_over_drug\n")
        for i, (fish, g) in enumerate(zip(z["fish"], z["group"])):
            for k in SETS:
                if f"f{i:02d}_n_{k}" not in z.files or int(z[f"f{i:02d}_n_{k}"]) == 0:
                    continue
                v = [float(z[f"f{i:02d}_{m}_{k}"]) for m in METRICS]
                dd = v[METRICS.index("drug_dz")]
                f.write(f"{g},{fish},{k}," + ",".join(f"{x:.4g}" for x in v) +
                        f",{v[METRICS.index('trend_dz')] / dd:.4g},{v[METRICS.index('base_shift')] / dd:.4g}\n")


# ── figures ───────────────────────────────────────────────────────────────────

def _page(z, i):
    sr = float(z["sampling_rate_hz"])
    b0, b1 = (int(x) for x in z["baseline"]); d0, d1 = (int(x) for x in z["drug"])
    g = z[f"f{i:02d}_gmean"]
    t = np.arange(g.size) / (60.0 * sr)
    fig = plt.figure(figsize=(11, 14))
    gs = fig.add_gridspec(5, 3, height_ratios=[2.0, 1.6, 1.5, 1.5, 0.9], hspace=0.55, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    for lo, hi, c in ((b0, b1, "#e8eef7"), (d0, d1, "#f7e8e8")):
        ax.axvspan(lo / (60 * sr), hi / (60 * sr), color=c, zorder=0)
    for s_, _ in z["windows"]:
        ax.axvline(s_ / (60 * sr), color="#cccccc", lw=0.5)
    ax.plot(t, g, color="k", lw=1.0, label="all valid cells (mean z)")
    for k in SETS:
        key = f"f{i:02d}_mean_{k}"
        if key in z.files:
            ax.plot(t, z[key], color=SET_COL[k], lw=1.3, label=f"{SET_NAME[k]} (n={int(z[f'f{i:02d}_n_{k}'])})")
    ax.axhline(0, color="#aaaaaa", lw=0.5)
    ax.set_xlabel("minutes", fontsize=8); ax.set_ylabel("mean baseline-z of F_tonic (σ)", fontsize=8)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left"); ax.tick_params(labelsize=7)
    ax.set_title("population means; blue band = baseline epoch, red band = drug epoch, grey lines = temporal-window starts", fontsize=8, loc="left")
    for j, k in enumerate(SETS):
        ax = fig.add_subplot(gs[1, j])
        key = f"f{i:02d}_examples_{k}"
        if key in z.files:
            ex = z[key]
            for r, tr in enumerate(ex):
                ax.plot(t, np.clip(tr, -8, 8) + 6 * r, color=SET_COL[k], lw=0.7)
            ax.set_yticks([])
        else:
            ax.text(0.5, 0.5, "none", ha="center", transform=ax.transAxes)
        ax.axvspan(d0 / (60 * sr), d1 / (60 * sr), color="#f7e8e8", zorder=0, lw=0)
        ax.set_title(f"example cells, {SET_NAME[k]} (sorted by ΔZ)", fontsize=7.5, loc="left"); ax.tick_params(labelsize=6)
    for j, k in enumerate(SETS):
        ax = fig.add_subplot(gs[2, j])
        key = f"f{i:02d}_heat_{k}"
        if key in z.files:
            h = z[key].astype(float)
            ax.imshow(h, aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4,
                      extent=[0, h.shape[1] * int(z["bin"]) / (60 * sr), h.shape[0], 0], interpolation="nearest")
            ax.axvline(b1 / (60 * sr), color="k", lw=0.6)
        ax.set_title(f"heat map, {SET_NAME[k]} (rows sorted by ΔZ, ±4σ)", fontsize=7.5, loc="left"); ax.tick_params(labelsize=6)
        ax.set_xlabel("minutes", fontsize=7)
    ax = fig.add_subplot(gs[3, :])
    ax.axis("off")
    lines = [f"{'set':<28}{'n':>6}{'|ΔZ| drug':>11}{'base shift':>12}{'trend→drug':>12}{'trend/ΔZ':>10}{'coherence':>11}{'R² glob':>9}{'max step':>10}{'@min':>7}"]
    for k in SETS:
        if f"f{i:02d}_n_{k}" in z.files and int(z[f"f{i:02d}_n_{k}"]) > 0:
            v = {m: float(z[f"f{i:02d}_{m}_{k}"]) for m in METRICS}
            lines.append(f"{SET_NAME[k]:<28}{v['n']:>6.0f}{v['drug_dz']:>11.2f}{v['base_shift']:>12.2f}{v['trend_dz']:>12.2f}"
                         f"{v['trend_dz'] / v['drug_dz']:>10.2f}{v['coherence']:>11.2f}{v['r2_global']:>9.2f}{v['step']:>10.2f}{v['step_min']:>7.0f}")
    ax.text(0, 1, "\n".join(lines), family="monospace", fontsize=7.5, va="top")
    ax.text(0, 0.35, "base shift / trend→drug: pre-drug movement of the cell in the direction of its own ΔZ sign (σ), median over cells.\n"
                     "trend/ΔZ: share of the drug-epoch change that the baseline trend alone predicts. Compare A and B with C.\n"
                     "coherence: mean pairwise correlation (≤300 cells). R² glob: median squared correlation with the all-cell mean.\n"
                     "max step: largest 30-s change of the mean trace (σ).", fontsize=7, va="top", color="#444444")
    fig.suptitle(f"{z['fish'][i]}  ({z['group'][i]})\n{TITLE}", fontsize=9)
    return fig


def _summary(z):
    labels = [(k, g) for k in SETS for g, _, _ in GROUPS]
    panels = [("drug_dz", "|ΔZ| at the cell's best window (σ)"),
              ("base_shift", "baseline half-shift in direction of ΔZ (σ)"),
              ("trend_dz", "baseline trend extrapolated to drug epoch (σ)"),
              ("r2_global", "R² with all-cell mean (median per fish)")]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.6))
    for ax, (m, ylabel) in zip(axs, panels):
        for xi, (k, g) in enumerate(labels):
            vals = [float(z[f"f{i:02d}_{m}_{k}"]) for i in range(len(z["fish"]))
                    if z["group"][i] == g and f"f{i:02d}_{m}_{k}" in z.files]
            if not vals:
                continue
            jit = (np.random.default_rng(xi).random(len(vals)) - 0.5) * 0.25
            ax.scatter(xi + jit, vals, s=22, color=COL[g], facecolor=COL[g] if k != "C" else "white", lw=1.2, zorder=3)
            ax.plot([xi - 0.25, xi + 0.25], [np.median(vals)] * 2, color="k", lw=2)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([f"{SET_NAME[k].split(' (')[0]}\n{'CTRL' if g == cfg.CTRL_TAG else 'EXPT'}" for k, g in labels],
                           fontsize=6.5, rotation=30, ha="right")
        ax.axhline(0, color="#aaaaaa", lw=0.6); ax.set_ylabel(ylabel, fontsize=8); ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"{TITLE}\nTrace check, one dot per fish (n={len(z['fish'])}), bar = median | controls are baseline-σ matched cells in the same region that no method called",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = FIG_DIR / f"{STEM}_summary.png"
    fig.savefig(str(out), dpi=150, facecolor="white"); plt.close(fig)
    print(f"  → saved: {out.name}")


def plot():
    z = np.load(str(FIG_DIR / f"{STEM}.npz"))
    _summary(z)
    out = FIG_DIR / f"{STEM}.pdf"
    with PdfPages(str(out)) as pdf:
        for i in range(len(z["fish"])):
            fig = _page(z, i)
            pdf.savefig(fig, facecolor="white"); plt.close(fig)
    print(f"  → saved: {out.name}")


def main():
    print(f"Config: {args.config}\n{TITLE}\nOutput → {FIG_DIR}\n")
    if not args.plot_only:
        try:
            compute()
        except ImportError as e:
            sys.exit(f"❌ {e}")
    elif not (FIG_DIR / f"{STEM}.npz").exists():
        sys.exit(f"❌ {STEM}.npz not found — run without --plot-only first")
    plot()
    print("\nAll done.")


if __name__ == "__main__":
    main()
