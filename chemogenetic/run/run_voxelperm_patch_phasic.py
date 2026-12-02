"""
run_voxelperm_patch_phasic.py   (companion of run_voxelperm_patch_traces.py; no MapZebrain masks involved)
=========================================================================================================
What does the PHASIC signal (F_phasic, the fast residual after removing F_tonic) of the cells in a significant voxel patch do
over the whole recording, in each fish?

The patch and the cell sets are exactly those of run_voxelperm_patch_traces.py (same --patch / --result / --seed → same cells):
    R   GLM responders of the patch's sign (default: NEG, more in HCRT-TRPV1)
    N   cells in the patch that are in NO responder set (any method, any sign), baseline-σ matched to R
        (σ matching uses the TONIC baseline σ, as in the tonic figure, so R and N are the same cells in both figures)
    A   all valid cells in the patch
Cells are assigned to the patch by template coordinates only (floor(coords / DS)).

Signal: F_phasic z-scored with the cell's own baseline mean and σ (baseline summary window, the same convention as phasic d′).
Because F_phasic fluctuates around zero, a MEAN across cells only shows what the cells do together (a shared transient or
shift). Changes in how strongly the cells fluctuate are invisible in a mean, so the figure also shows the rolling RMS of z
(sqrt of the cell-averaged z² in a --rms-win window; 1 = baseline-like, >1 = more phasic activity than at baseline).
Rows sorted by the cell's tonic ΔZ (as in the tonic figure), so a row is the same cell in both figures.
Events to look at: t = 0 (start of imaging / laser on) and drug onset (dashed line; capsaicin arrives with the CSTR ramp).

Two steps: the numbers and traces go to an .npz, then the PNG/PDF are drawn from it.

Files (dir_analysis/comparisons/<COMPARISON_TAG>/figures/):
    tonic_voxelperm_patch_phasic_<patch>_<BASE>_<result>.npz / .csv     per-fish statistics, mean/RMS traces, example and heat-map rows
    ….png     CTRL vs HCRT-TRPV1: mean and RMS traces of R and N, pooled heat maps, per-fish statistics
    ….pdf     one page per fish: mean traces (R, N, A), example cells and heat maps of R and N

Usage:
    python chemogenetic/run/run_voxelperm_patch_phasic.py --config config_hcrt_trpv1_csn_120min
    python chemogenetic/run/run_voxelperm_patch_phasic.py --config … --patch dz,neg,down --result frac_sm2-2-1
    python chemogenetic/run/run_voxelperm_patch_phasic.py --config … --mark 260825 --mark 260824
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
parser.add_argument("--patch", default="glm,neg,up",
                    help="method,sign,direction of the significant patches to use: glm|dz|conj , pos|neg , up (more in EXPT)|down (more in CTRL)")
parser.add_argument("--result", default="enrich_sm2-2-1", help="tag of the voxel-difference result file (stat_smoothing)")
parser.add_argument("--mark", action="append", default=[], help="mark fish whose expt_ID contains this text (repeatable)")
parser.add_argument("--n-example", type=int, default=10)
parser.add_argument("--n-heat", type=int, default=150, help="heat-map rows per fish and cell set")
parser.add_argument("--n-pool", type=int, default=30, help="rows per fish in the pooled heat maps of the summary PNG")
parser.add_argument("--smooth", type=int, default=10, help="display smoothing of the mean traces, seconds")
parser.add_argument("--rms-win", type=int, default=60, help="window of the rolling RMS, seconds")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--plot-only", action="store_true")
args = parser.parse_args()
cfg = importlib.import_module(f"chemogenetic.config.{args.config}")

from chemogenetic.brainmap import _coarse_shape                               # noqa: E402
from chemogenetic.epochs import get_epochs                                    # noqa: E402
from chemogenetic.region_lookup import BRAIN_SHAPE, coords_and_valid          # noqa: E402
from chemogenetic.tonic_dz import ptag, responder_paths, tonic_dz_params      # noqa: E402
from utils.data_io import fish_dir                                            # noqa: E402

EPOCHS  = get_epochs(cfg)
P       = tonic_dz_params(cfg)["top_percent"]
GLM_N   = int(cfg.RESPONDER_NULL_THRESH)
NULL    = cfg.NULL_TAG
FIG_DIR = Path(cfg.comparison_fig_dir(cfg.dir_analysis, cfg.COMPARISON_TAG))
BASE    = f"dz_top{ptag(P)}_glm_{NULL}_nullp{GLM_N}"
DS      = (5, 5, 2)
CS      = _coarse_shape(BRAIN_SHAPE, DS)
CM, CSIGN, CTAIL = args.patch.split(",")
VOX_NPZ = FIG_DIR / f"tonic_voxel_diff_{BASE}_{args.result}.npz"
CTAG    = re.sub(r"[^A-Za-z0-9]+", "-", args.patch)
STEM    = f"tonic_voxelperm_patch_phasic_{CTAG}_{BASE}_{args.result}"
CTRL, EXPT = cfg.CTRL_TAG, cfg.EXPT_TAG
GROUPS  = [(CTRL, cfg.ctrl_fish, "#4477aa"), (EXPT, cfg.expt_fish, "#cc6677")]
BIN     = 10
TITLE   = (f"PHASIC activity of patch {args.patch} cells ({'more in HCRT-TRPV1' if CTAIL == 'up' else 'more in CTRL'}, "
           f"{CSIGN.upper()} tonic responders) | {args.result} | tonic ΔZ top {P:g}% / GLM {NULL} p{GLM_N} | {args.config}")


def _stats(seg):
    """Per-cell baseline mean and σ (NaN-safe), σ floored."""
    mu = np.nanmean(seg, axis=1)
    sd = np.nanstd(seg, axis=1)
    return np.nan_to_num(mu), np.where(~np.isfinite(sd) | (sd < 1e-6), 1e-6, sd)


def _zrows(fp, idx, mu, sd):
    idx = np.asarray(idx)
    order = np.argsort(idx)
    z = np.empty((idx.size, fp.shape[1]), np.float32)
    z[order] = (np.asarray(fp[idx[order]], dtype=np.float32) - mu[order, None]) / sd[order, None]
    return z


def _mean_msq(fp, idx, mu, sd):
    """Cell-averaged z and z² per time point (NaN-safe), over idx in chunks."""
    T = fp.shape[1]
    s1, s2, cnt = np.zeros(T), np.zeros(T), np.zeros(T)
    for s in range(0, idx.size, 2000):
        j = np.arange(s, min(s + 2000, idx.size))
        z = _zrows(fp, idx[j], mu[j], sd[j])
        ok = np.isfinite(z)
        z = np.where(ok, z, 0.0)
        s1 += z.sum(axis=0); s2 += (z * z).sum(axis=0); cnt += ok.sum(axis=0)
    cnt = np.maximum(cnt, 1)
    return (s1 / cnt).astype(np.float32), (s2 / cnt).astype(np.float32)


def _binned(x):
    T = x.shape[-1] // BIN * BIN
    return x[..., :T].reshape(*x.shape[:-1], T // BIN, BIN).mean(axis=-1).astype(np.float16)


def _fish(rng, fish, cmask):
    d = fish_dir(cfg.dir_analysis, fish)
    dz_p, dz_n = responder_paths(d, P)
    gl_p = d / f"tonic_pos_glm_{NULL}_nullp{GLM_N}_idxs.npy"
    gl_n = d / f"tonic_neg_glm_{NULL}_nullp{GLM_N}_idxs.npy"
    ft_path, fp_path, dzmax_path = d / "f_tonic.npy", d / "f_phasic.npy", d / "tonic_dz_max.npy"
    cv = coords_and_valid(d)
    if cv is None or not all(p.exists() for p in (dz_p, dz_n, gl_p, gl_n, ft_path, fp_path, dzmax_path)):
        print(f"  ⚠️  {fish[1]}: responder files, f_tonic, f_phasic, tonic_dz_max or medoids missing — skipped")
        return None
    coords, _, valid = cv
    ft = np.load(str(ft_path), mmap_mode="r")
    fp = np.load(str(fp_path), mmap_mode="r")
    EPOCHS.check_recording(ft.shape[1], "f_tonic")
    EPOCHS.check_recording(fp.shape[1], "f_phasic")
    n = ft.shape[0]
    if n != valid.size or fp.shape[0] != n:
        print(f"  ⚠️  {fish[1]}: f_tonic {n} / f_phasic {fp.shape[0]} cells vs medoids {valid.size} — skipped"); return None
    dzmax = np.load(str(dzmax_path)).astype(np.float32)
    ci = np.floor(np.nan_to_num(coords) / np.array(DS)).astype(int)
    for a in range(3):
        ci[:, a] = np.clip(ci[:, a], 0, CS[a] - 1)
    inC = cmask[ci[:, 0], ci[:, 1], ci[:, 2]] & valid
    sets = {}
    for k, p in (("dzP", dz_p), ("dzN", dz_n), ("glP", gl_p), ("glN", gl_n)):
        m = np.zeros(n, bool); m[np.load(str(p)).astype(np.int64)] = True
        sets[k] = m & valid
    sg = "P" if CSIGN == "pos" else "N"
    anyresp = sets["dzP"] | sets["dzN"] | sets["glP"] | sets["glN"]
    out = {"n_patch": int(inC.sum())}
    members = {"A": np.where(inC)[0], "R": np.where(inC & sets["gl" + sg])[0]}
    out["n_R"] = int(members["R"].size)
    if members["R"].size < 5:
        print(f"  ⚠️  {fish[1]}: only {members['R'].size} GLM responders in the patch — traces not drawn")
        return out
    # σ-matched non-responders in the patch (identical to run_voxelperm_patch_traces.py: tonic baseline σ, same rng order)
    b0, b1 = EPOCHS.baseline
    segA = np.asarray(ft[members["A"], b0:b1], dtype=np.float32) if members["A"].size else np.zeros((0, 1))
    sdA = np.where(segA.std(axis=1) < 1e-6, 1e-6, segA.std(axis=1))
    sd_of = dict(zip(members["A"].tolist(), sdA))
    pool = np.array([i for i in members["A"] if not anyresp[i] and np.isfinite(dzmax[i])])
    sdR = np.array([sd_of[i] for i in members["R"]])
    if pool.size:
        edges = np.quantile(sdR, np.linspace(0, 1, 6)); edges[-1] += 1e-9
        sdP = np.array([sd_of[i] for i in pool]); pick = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            want = int(((sdR >= lo) & (sdR < hi)).sum()); cand = pool[(sdP >= lo) & (sdP < hi)]
            if want and cand.size:
                pick.append(rng.choice(cand, min(want, cand.size), replace=False))
        members["N"] = np.sort(np.concatenate(pick)) if pick else np.array([], int)
    else:
        members["N"] = np.array([], int)
    out["n_N"] = int(members["N"].size)
    T = fp.shape[1]
    drug = slice(EPOCHS.drug[0], EPOCHS.drug[1])
    wash = slice(int(cfg.drug_end), T)
    for k in ("A", "R", "N"):
        idx = members[k]
        if idx.size == 0:
            continue
        seg = np.asarray(fp[np.sort(idx), b0:b1], dtype=np.float32)
        order = np.argsort(np.argsort(idx))
        mu, sd = _stats(seg[order])
        out[f"mean_{k}"], out[f"msq_{k}"] = _mean_msq(fp, idx, mu, sd)
        if k in ("R", "N"):
            m1, m2 = out[f"mean_{k}"], out[f"msq_{k}"]
            out[f"rms_drug_{k}"] = float(np.sqrt(np.nanmean(m2[drug])))
            out[f"rms_wash_{k}"] = float(np.sqrt(np.nanmean(m2[wash])))
            out[f"dmean_drug_{k}"] = float(np.nanmean(m1[drug]))
            # example and heat-map rows, sorted by tonic ΔZ (idx is sorted: position of each selected cell inside the set)
            order_dz = idx[np.argsort(dzmax[idx])]
            ex = order_dz[np.linspace(0, order_dz.size - 1, min(args.n_example, order_dz.size)).astype(int)]
            hp = order_dz[np.unique(np.linspace(0, order_dz.size - 1, min(args.n_heat, order_dz.size)).astype(int))]
            for name, sel in (("examples", ex), ("heat", hp)):
                where = np.searchsorted(idx, sel)
                z = _zrows(fp, sel, mu[where], sd[where])
                out[f"{name}_{k}"] = z if name == "examples" else _binned(np.nan_to_num(z))
                if name == "heat":
                    out[f"heatdz_{k}"] = dzmax[sel].astype(np.float32)
    return out


def compute():
    if not VOX_NPZ.exists():
        sys.exit(f"❌ {VOX_NPZ.name} not found — run run_voxel_difference.py first (or pass --result)")
    v = np.load(str(VOX_NPZ))
    key = f"sig_{CM}_{CSIGN}_{CTAIL}"
    if key not in v.files:
        sys.exit(f"❌ {key} not in {VOX_NPZ.name}")
    cmask = v[key] > 0
    if not cmask.any():
        sys.exit(f"❌ no significant patch in {key} (family-wise p < 0.05) — nothing to extract")
    print(f"  patch mask {key}: {int(cmask.sum())} coarse voxels")
    rng = np.random.default_rng(args.seed)
    store, fishes, groups = {}, [], []
    for tag, fish_list, _ in GROUPS:
        for fish in fish_list:
            r = _fish(rng, fish, cmask)
            if r is None:
                continue
            i = len(fishes)
            fishes.append(fish[1]); groups.append(tag)
            for k, val in r.items():
                store[f"f{i:02d}_{k}"] = np.asarray(val)
            print(f"  ✅ {fish[1]:<24} {tag:<12} patch cells {r['n_patch']:>5} | R {r.get('n_R', 0):>4} N {r.get('n_N', 0):>4} | "
                  f"RMS in drug epoch R {r.get('rms_drug_R', float('nan')):.2f} N {r.get('rms_drug_N', float('nan')):.2f}")
    if not fishes:
        sys.exit("❌ no fish processed")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(FIG_DIR / f"{STEM}.npz"), fish=np.array(fishes), group=np.array(groups),
                        marked=np.array([any(t in f for t in args.mark) for f in fishes]),
                        sampling_rate_hz=np.array(EPOCHS.sampling_rate_hz), baseline=np.array(EPOCHS.baseline),
                        drug=np.array(EPOCHS.drug), drug_onset=np.array(int(cfg.drug_start)), bin=np.array(BIN),
                        n_patch_voxels=np.array(int(cmask.sum())), **store)
    _csv(np.load(str(FIG_DIR / f"{STEM}.npz")))
    print(f"  → saved: {STEM}.npz / .csv")


COLS = ("n_patch", "n_R", "n_N", "rms_drug_R", "rms_drug_N", "rms_wash_R", "rms_wash_N", "dmean_drug_R", "dmean_drug_N")


def _csv(z):
    with open(FIG_DIR / f"{STEM}.csv", "w") as f:
        f.write("group,fish,marked," + ",".join(COLS) + "\n")
        for i, (fish, g) in enumerate(zip(z["fish"], z["group"])):
            vals = [float(z[f"f{i:02d}_{c}"]) if f"f{i:02d}_{c}" in z.files else float("nan") for c in COLS]
            f.write(f"{g},{fish},{int(z['marked'][i])}," + ",".join(f"{v:.4g}" for v in vals) + "\n")


def _val(z, i, key):
    k = f"f{i:02d}_{key}"
    return float(z[k]) if k in z.files else np.nan


def _smooth(x, sec, sr):
    w = max(int(round(sec * sr)), 1)
    if w <= 1:
        return np.asarray(x, float)
    k = np.ones(w) / w
    xp = np.pad(np.asarray(x, float), (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(xp, k, mode="valid")


def _rms(msq, sr):
    return np.sqrt(_smooth(msq, args.rms_win, sr))


def _shade(ax, z):
    sr = float(z["sampling_rate_hz"])
    for lo, hi, c in ((*[int(x) for x in z["baseline"]], "#e8eef7"), (*[int(x) for x in z["drug"]], "#f7e8e8")):
        ax.axvspan(lo / (60 * sr), hi / (60 * sr), color=c, zorder=0)
    ax.axvline(int(z["drug_onset"]) / (60 * sr), color="#555555", lw=0.8, ls="--", zorder=1)


def _group_lines(ax, z, key, fn, ylabel, title):
    grp, fish, marked = z["group"], z["fish"], z["marked"]
    sr = float(z["sampling_rate_hz"])
    _shade(ax, z)
    for g, _, col in GROUPS:
        arr = []
        for i in range(len(fish)):
            if grp[i] == g and f"f{i:02d}_{key}" in z.files:
                x = fn(z[f"f{i:02d}_{key}"])
                ax.plot(np.arange(x.size) / (60 * sr), x, color=col, lw=0.8, alpha=0.5, ls="--" if marked[i] else "-")
                arr.append(x)
        if arr:
            ax.plot(np.arange(arr[0].size) / (60 * sr), np.mean(arr, axis=0), color=col, lw=2.4, label=f"{g} mean (n={len(arr)})")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xlabel("minutes", fontsize=8); ax.set_ylabel(ylabel, fontsize=8); ax.tick_params(labelsize=7)
    ax.set_title(title + ("  | dashed = marked fish" if marked.any() else ""), fontsize=9, loc="left")


def _pooled_heat(z, g, key):
    rows, dz = [], []
    for i in range(len(z["fish"])):
        if z["group"][i] == g and f"f{i:02d}_heat_{key}" in z.files:
            h = z[f"f{i:02d}_heat_{key}"].astype(np.float32)
            d = z[f"f{i:02d}_heatdz_{key}"]
            sel = np.unique(np.linspace(0, h.shape[0] - 1, min(args.n_pool, h.shape[0])).astype(int))
            rows.append(h[sel]); dz.append(d[sel])
    if not rows:
        return None
    H, D = np.concatenate(rows), np.concatenate(dz)
    return H[np.argsort(D)]


def plot():
    z = np.load(str(FIG_DIR / f"{STEM}.npz"))
    grp, fish, marked = z["group"], z["fish"], z["marked"]
    sr = float(z["sampling_rate_hz"])
    fig = plt.figure(figsize=(15, 21))
    gs = fig.add_gridspec(6, 4, height_ratios=[1.4, 1.4, 1.1, 1.5, 1.5, 0.9], hspace=0.6, wspace=0.32)
    sm = lambda x: _smooth(x, args.smooth, sr)
    _group_lines(fig.add_subplot(gs[0, :]), z, "mean_R", sm, "mean baseline-z of F_phasic (σ)",
                 f"R (tonic GLM responders in the patch): mean phasic z per fish, {args.smooth}-s smoothing")
    _group_lines(fig.add_subplot(gs[1, :]), z, "mean_N", sm, "mean baseline-z of F_phasic (σ)",
                 f"N (non-responders in the same patch, σ-matched): mean phasic z per fish, {args.smooth}-s smoothing")
    for c, (key, name) in enumerate((("msq_R", "R"), ("msq_N", "N"))):
        ax = fig.add_subplot(gs[2, 2 * c:2 * c + 2])
        _group_lines(ax, z, key, lambda x: _rms(x, sr), "RMS of phasic z (1 = baseline-like)",
                     f"{name}: rolling RMS of phasic z ({args.rms_win}-s window)")
        ax.axhline(1, color="#aaaaaa", lw=0.5)
    # pooled heat maps (rows: R, N; columns: CTRL, EXPT)
    for r, (key, name) in enumerate((("R", "R"), ("N", "N"))):
        for c, (g, _, col) in enumerate(GROUPS):
            ax = fig.add_subplot(gs[3 + r, 2 * c:2 * c + 2])
            H = _pooled_heat(z, g, key)
            if H is not None:
                im = ax.imshow(H, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest",
                               extent=[0, H.shape[1] * int(z["bin"]) / (60 * sr), H.shape[0], 0])
                ax.axvline(int(z["drug_onset"]) / (60 * sr), color="k", lw=0.8, ls="--")
            ax.set_title(f"{g}: {name} cells, {args.n_pool}/fish pooled, sorted by tonic ΔZ (±3σ, {BIN}-s bins)",
                         fontsize=8.5, loc="left", color=col)
            ax.set_xlabel("minutes", fontsize=8); ax.tick_params(labelsize=7)
    panels = [("rms_drug_R", "RMS in drug epoch, R"), ("rms_drug_N", "RMS in drug epoch, N"),
              ("dmean_drug_R", "mean phasic z in drug epoch, R (σ)"), ("dmean_drug_N", "mean phasic z in drug epoch, N (σ)")]
    for k, (key, ylabel) in enumerate(panels):
        ax = fig.add_subplot(gs[5, k])
        for xi, (g, _, col) in enumerate(GROUPS):
            ii = [i for i in range(len(fish)) if grp[i] == g]
            vals = np.array([_val(z, i, key) for i in ii])
            jit = (np.random.default_rng(xi).random(len(ii)) - 0.5) * 0.25
            for j, i in enumerate(ii):
                if np.isfinite(vals[j]):
                    ax.scatter(xi + jit[j], vals[j], s=46 if marked[i] else 24, marker="*" if marked[i] else "o", color=col, zorder=3)
            ok = np.isfinite(vals)
            if ok.any():
                ax.plot([xi - 0.25, xi + 0.25], [np.median(vals[ok])] * 2, color="k", lw=2)
        ax.axhline(1 if key.startswith("rms") else 0, color="#aaaaaa", lw=0.6, ls=":")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["CTRL", "HCRT-TRPV1"], fontsize=8)
        ax.set_title(ylabel, fontsize=8, loc="left"); ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"{TITLE}\ncells assigned to the patch by template coordinates only ({int(z['n_patch_voxels'])} coarse voxels); "
                 f"same R / N cells as the tonic patch-trace figure; dashed vertical line = drug onset; star/dashed = marked fish",
                 fontsize=9)
    fig.subplots_adjust(top=0.93, left=0.05, right=0.98, bottom=0.03)
    out = FIG_DIR / f"{STEM}.png"
    fig.savefig(str(out), dpi=150, facecolor="white"); plt.close(fig)
    print(f"  → saved: {out.name}")
    # per-fish PDF
    out = FIG_DIR / f"{STEM}.pdf"
    with PdfPages(str(out)) as pdf:
        for i in range(len(fish)):
            fg = plt.figure(figsize=(11, 14))
            g2 = fg.add_gridspec(4, 2, height_ratios=[1.2, 1.5, 1.4, 1.4], hspace=0.5, wspace=0.22)
            ax = fg.add_subplot(g2[0, :]); _shade(ax, z)
            for key, col, lab in (("R", "#1155cc" if CSIGN == "neg" else "#cc2222", "R (tonic GLM responders)"),
                                  ("N", "#777777", "N (non-responders)"), ("A", "#222222", "all patch cells")):
                if f"f{i:02d}_mean_{key}" in z.files:
                    x = sm(z[f"f{i:02d}_mean_{key}"]); ax.plot(np.arange(x.size) / (60 * sr), x, color=col, lw=1.0, label=lab)
            ax.legend(frameon=False, fontsize=8, ncol=3); ax.axhline(0, color="#aaaaaa", lw=0.5); ax.tick_params(labelsize=7)
            ax.set_xlabel("minutes", fontsize=8); ax.set_ylabel("mean phasic z (σ)", fontsize=8)
            ax.set_title(f"mean phasic z ({args.smooth}-s smoothing) | RMS in drug epoch R {_val(z, i, 'rms_drug_R'):.2f}, "
                         f"N {_val(z, i, 'rms_drug_N'):.2f} | cells: patch {int(_val(z, i, 'n_patch'))}, R {int(_val(z, i, 'n_R'))}, "
                         f"N {int(_val(z, i, 'n_N')) if np.isfinite(_val(z, i, 'n_N')) else 0}", fontsize=8, loc="left")
            for c, (key, name) in enumerate((("R", "R"), ("N", "N"))):
                ax = fg.add_subplot(g2[1, c]); _shade(ax, z)
                if f"f{i:02d}_examples_{key}" in z.files:
                    for r_, tr in enumerate(z[f"f{i:02d}_examples_{key}"]):
                        ax.plot(np.arange(tr.size) / (60 * sr), np.clip(np.nan_to_num(tr), -6, 6) + 8 * r_, color="#444444", lw=0.4)
                ax.set_yticks([]); ax.set_title(f"example {name} cells (phasic z), sorted by tonic ΔZ", fontsize=8, loc="left")
                ax.tick_params(labelsize=7); ax.set_xlabel("minutes", fontsize=8)
            for r, (key, name) in enumerate((("R", "R"), ("N", "N"))):
                ax = fg.add_subplot(g2[2 + r, :])
                if f"f{i:02d}_heat_{key}" in z.files:
                    h = z[f"f{i:02d}_heat_{key}"].astype(float)
                    ax.imshow(h, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3,
                              extent=[0, h.shape[1] * int(z["bin"]) / (60 * sr), h.shape[0], 0], interpolation="nearest")
                    ax.axvline(int(z["drug_onset"]) / (60 * sr), color="k", lw=0.8, ls="--")
                ax.set_title(f"heat map, {name} cells sorted by tonic ΔZ (phasic z, ±3σ, {BIN}-s bins)", fontsize=8, loc="left")
                ax.tick_params(labelsize=7); ax.set_xlabel("minutes", fontsize=8)
            fg.suptitle(f"{fish[i]}  ({grp[i]}){'  ★ marked' if marked[i] else ''}\n{TITLE}", fontsize=8.5)
            pdf.savefig(fg, facecolor="white"); plt.close(fg)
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
