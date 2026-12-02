"""
run_voxelperm_patch_traces.py   (follow-up to run_voxel_difference.py; no MapZebrain masks involved)
===============================================================================================
What are the cells in a significant voxel patch actually doing, in each fish?

The patch is read from the voxelwise difference result (default: GLM, NEG responders, more in HCRT-TRPV1) as a mask on the
coarse grid; each fish's cells are assigned to it by their template coordinates only (floor(coords / DS)), so registration-to-
atlas problems do not matter, only that the fish are registered to the same template.

Per fish, inside the patch (valid cells only):
    R   GLM responders of the patch's sign        (the cells that make the group difference)
    D   ΔZ responders of the patch's sign
    N   cells in the patch that are in NO responder set (any method, any sign), baseline-σ matched to R
    A   all valid cells in the patch
Traces are F_tonic z-scored with the cell's own baseline mean and σ (the pipeline's ΔZ convention).

Questions it answers
    1. Do HCRT-TRPV1 and CTRL fish differ in the SHAPE of the R mean trace, or only in how many cells qualify?
       Each fish's R mean trace is compared with the CTRL template (mean R trace of the CTRL fish; leave-one-out for CTRL fish):
       correlation (same time course?) and regression slope (same amplitude?). Same shape and larger slope in HCRT-TRPV1 means
       the same population with a bigger response; a different shape would be a different signal.
    2. Is the patch a feature of every HCRT-TRPV1 fish or of a few? Per fish: cells in the patch, responder fraction and
       enrichment over the fish's whole-brain rate (GLM and ΔZ), drug-epoch |ΔZ|, pre-drug shift of R.
    3. Do the non-responding cells N in the same volume move too (a local artefact would move them as well)?
    --mark TEXT (repeatable) marks fish whose expt_ID contains TEXT (e.g. the August batch) with a star; nothing is excluded.

Two steps: the numbers and traces go to an .npz, then the PNG/PDF are drawn from it.

Files (dir_analysis/comparisons/<COMPARISON_TAG>/figures/):
    tonic_voxelperm_patch_traces_<patch>_<BASE>_<result>.npz / .csv      per-fish statistics, mean traces, example and heat-map rows
    ….png                                                         CTRL vs HCRT-TRPV1 mean traces, per-fish statistics
    ….pdf                                                         one page per fish: mean traces, example cells, heat maps

Usage:
    python chemogenetic/run/run_voxelperm_patch_traces.py --config config_hcrt_trpv1_csn_120min
    python chemogenetic/run/run_voxelperm_patch_traces.py --config … --patch dz,neg,down        # another patch of the same result file
    python chemogenetic/run/run_voxelperm_patch_traces.py --config … --result frac_sm2-2-1        # patch from the --stat frac run
    python chemogenetic/run/run_voxelperm_patch_traces.py --config … --mark 260825 --mark 260824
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
parser.add_argument("--n-heat", type=int, default=150)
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
STEM    = f"tonic_voxelperm_patch_traces_{CTAG}_{BASE}_{args.result}"
CTRL, EXPT = cfg.CTRL_TAG, cfg.EXPT_TAG
GROUPS  = [(CTRL, cfg.ctrl_fish, "#4477aa"), (EXPT, cfg.expt_fish, "#cc6677")]
COL     = {g: c for g, _, c in GROUPS}
BIN     = 10
TITLE   = (f"patch {args.patch} ({'more in HCRT-TRPV1' if CTAIL == 'up' else 'more in CTRL'}, {CSIGN.upper()} responders) | "
           f"{args.result} | tonic ΔZ top {P:g}% / GLM {NULL} p{GLM_N} | {args.config}")


def _zrows(ft, idx, mu, sd):
    idx = np.asarray(idx)
    order = np.argsort(idx)
    z = np.empty((idx.size, ft.shape[1]), np.float32)
    z[order] = (np.asarray(ft[idx[order]], dtype=np.float32) - mu[order, None]) / sd[order, None]
    return z


def _mean_trace(ft, idx, mu, sd):
    acc = np.zeros(ft.shape[1], np.float64)
    for s in range(0, idx.size, 2000):
        j = np.arange(s, min(s + 2000, idx.size))
        acc += _zrows(ft, idx[j], mu[j], sd[j]).sum(axis=0)
    return (acc / max(idx.size, 1)).astype(np.float32)


def _binned(x):
    T = x.shape[-1] // BIN * BIN
    return x[..., :T].reshape(*x.shape[:-1], T // BIN, BIN).mean(axis=-1).astype(np.float16)


def _fish(rng, fish, cmask):
    d = fish_dir(cfg.dir_analysis, fish)
    dz_p, dz_n = responder_paths(d, P)
    gl_p = d / f"tonic_pos_glm_{NULL}_nullp{GLM_N}_idxs.npy"
    gl_n = d / f"tonic_neg_glm_{NULL}_nullp{GLM_N}_idxs.npy"
    ft_path, dzmax_path = d / "f_tonic.npy", d / "tonic_dz_max.npy"
    cv = coords_and_valid(d)
    if cv is None or not all(p.exists() for p in (dz_p, dz_n, gl_p, gl_n, ft_path, dzmax_path)):
        print(f"  ⚠️  {fish[1]}: responder files, f_tonic, tonic_dz_max or medoids missing — skipped")
        return None
    coords, _, valid = cv
    ft = np.load(str(ft_path), mmap_mode="r")
    EPOCHS.check_recording(ft.shape[1], "f_tonic")
    n = ft.shape[0]
    if n != valid.size:
        print(f"  ⚠️  {fish[1]}: f_tonic has {n} cells but medoids {valid.size} — skipped"); return None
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
    nvalid = int(valid.sum())
    out = {"n_valid": nvalid, "n_patch": int(inC.sum())}
    members = {"A": np.where(inC)[0], "R": np.where(inC & sets["gl" + sg])[0], "D": np.where(inC & sets["dz" + sg])[0]}
    for k, m_ in (("gl", "R"), ("dz", "D")):
        rate_b = sets[k + sg].sum() / max(nvalid, 1)
        rate_c = len(members[m_]) / max(len(members["A"]), 1)
        out[f"n_{m_}"] = int(len(members[m_]))
        out[f"frac_{m_}"] = float(rate_c)
        out[f"enrich_{m_}"] = float(rate_c / rate_b) if rate_b > 0 else np.nan
    if members["R"].size < 5:
        print(f"  ⚠️  {fish[1]}: only {members['R'].size} GLM responders in the patch — traces not drawn")
        return out
    # σ-matched non-responders in the patch
    b0, b1 = EPOCHS.baseline
    d0, d1 = EPOCHS.drug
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
    mu_sd = {}
    for k in ("A", "R", "N"):
        idx = members[k]
        if idx.size == 0:
            continue
        seg = np.asarray(ft[np.sort(idx), b0:b1], dtype=np.float32)
        order = np.argsort(np.argsort(idx))
        mu, sd = seg.mean(axis=1)[order], seg.std(axis=1)[order]
        sd = np.where(sd < 1e-6, 1e-6, sd)
        mu_sd[k] = (mu, sd)
        out[f"mean_{k}"] = _mean_trace(ft, idx, mu, sd)
    # per-cell statistics of R
    idx = members["R"]; mu, sd = mu_sd["R"]
    sign = np.sign(dzmax[idx])
    h = (b1 - b0) // 2
    seg = np.asarray(ft[np.sort(idx), b0:b1], dtype=np.float32)[np.argsort(np.argsort(idx))]
    out["drug_dz_R"] = float(np.nanmedian(np.abs(dzmax[idx])))
    out["base_shift_R"] = float(np.nanmedian(((seg[:, h:].mean(1) - seg[:, :h].mean(1)) / sd) * sign))
    # example and heat-map rows, sorted by ΔZ
    order = idx[np.argsort(dzmax[idx])]
    ex = order[np.linspace(0, order.size - 1, min(args.n_example, order.size)).astype(int)]
    hp = order[np.unique(np.linspace(0, order.size - 1, min(args.n_heat, order.size)).astype(int))]
    for name, sel in (("examples", ex), ("heat", hp)):
        where = np.searchsorted(idx, sel)                     # idx is sorted: position of each selected cell inside R
        z = _zrows(ft, sel, mu[where], sd[where])
        out[f"{name}_R"] = z if name == "examples" else _binned(np.nan_to_num(z))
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
            print(f"  ✅ {fish[1]:<24} {tag:<12} patch cells {r['n_patch']:>5} | GLM resp {r.get('n_R', 0):>4} "
                  f"(frac {100 * r.get('frac_R', 0):.0f}%, enrich {r.get('enrich_R', float('nan')):.2f}) | ΔZ resp {r.get('n_D', 0):>4} "
                  f"(enrich {r.get('enrich_D', float('nan')):.2f})")
    if not fishes:
        sys.exit("❌ no fish processed")
    # template comparison from the saved mean traces
    sr = EPOCHS.sampling_rate_hz
    drug = slice(EPOCHS.drug[0], EPOCHS.drug[1])
    have = [i for i in range(len(fishes)) if f"f{i:02d}_mean_R" in store]
    ctrl_i = [i for i in have if groups[i] == CTRL]
    tm = {}
    for i in have:
        others = [j for j in ctrl_i if j != i]
        if not others:
            continue
        T = np.mean([store[f"f{j:02d}_mean_R"] for j in others], axis=0)
        x = store[f"f{i:02d}_mean_R"]
        for tag, sl in (("all", slice(None)), ("drug", drug)):
            xs, Ts = x[sl] - x[sl].mean(), T[sl] - T[sl].mean()
            tm[f"corr_{tag}_{i}"] = float(np.corrcoef(xs, Ts)[0, 1])
            tm[f"slope_{tag}_{i}"] = float((xs @ Ts) / max(Ts @ Ts, 1e-12))
    for i in range(len(fishes)):
        for tag in ("all", "drug"):
            store[f"f{i:02d}_corr_{tag}"] = np.array(tm.get(f"corr_{tag}_{i}", np.nan))
            store[f"f{i:02d}_slope_{tag}"] = np.array(tm.get(f"slope_{tag}_{i}", np.nan))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(FIG_DIR / f"{STEM}.npz"), fish=np.array(fishes), group=np.array(groups),
                        marked=np.array([any(t in f for t in args.mark) for f in fishes]),
                        sampling_rate_hz=np.array(sr), baseline=np.array(EPOCHS.baseline), drug=np.array(EPOCHS.drug),
                        windows=np.array([[s, e] for _, s, e in EPOCHS.windows]), bin=np.array(BIN),
                        n_patch_voxels=np.array(int(cmask.sum())), **store)
    _csv(np.load(str(FIG_DIR / f"{STEM}.npz")))
    print(f"  → saved: {STEM}.npz / .csv")


COLS = ("n_patch", "n_R", "frac_R", "enrich_R", "n_D", "enrich_D", "n_N", "drug_dz_R", "base_shift_R",
        "corr_all", "slope_all", "corr_drug", "slope_drug")


def _csv(z):
    with open(FIG_DIR / f"{STEM}.csv", "w") as f:
        f.write("group,fish,marked," + ",".join(COLS) + "\n")
        for i, (fish, g) in enumerate(zip(z["fish"], z["group"])):
            vals = [float(z[f"f{i:02d}_{c}"]) if f"f{i:02d}_{c}" in z.files else float("nan") for c in COLS]
            f.write(f"{g},{fish},{int(z['marked'][i])}," + ",".join(f"{v:.4g}" for v in vals) + "\n")


def _val(z, i, key):
    k = f"f{i:02d}_{key}"
    return float(z[k]) if k in z.files else np.nan


def _shade(ax, z):
    sr = float(z["sampling_rate_hz"])
    for lo, hi, c in ((*[int(x) for x in z["baseline"]], "#e8eef7"), (*[int(x) for x in z["drug"]], "#f7e8e8")):
        ax.axvspan(lo / (60 * sr), hi / (60 * sr), color=c, zorder=0)


def plot():
    z = np.load(str(FIG_DIR / f"{STEM}.npz"))
    grp, fish, marked = z["group"], z["fish"], z["marked"]
    sr = float(z["sampling_rate_hz"])
    fig = plt.figure(figsize=(15, 16))
    gs = fig.add_gridspec(4, 4, height_ratios=[1.5, 1.5, 1, 1], hspace=0.55, wspace=0.32)
    for r, (key, title) in enumerate((("mean_R", "GLM responders in the patch (R): mean z-trace per fish"),
                                      ("mean_N", "non-responding cells in the same patch (N), σ-matched"))):
        ax = fig.add_subplot(gs[r, :])
        _shade(ax, z)
        for g, _, col in GROUPS:
            arr = []
            for i in range(len(fish)):
                if grp[i] == g and f"f{i:02d}_{key}" in z.files:
                    x = z[f"f{i:02d}_{key}"]
                    t = np.arange(x.size) / (60 * sr)
                    ax.plot(t, x, color=col, lw=0.8, alpha=0.55, ls="--" if marked[i] else "-")
                    arr.append(x)
            if arr:
                ax.plot(np.arange(arr[0].size) / (60 * sr), np.mean(arr, axis=0), color=col, lw=2.6,
                        label=f"{g} mean (n={len(arr)})")
        ax.axhline(0, color="#aaaaaa", lw=0.5); ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.set_xlabel("minutes", fontsize=8); ax.set_ylabel("baseline-z (σ)", fontsize=8); ax.tick_params(labelsize=7)
        ax.set_title(title + ("  | dashed = marked fish" if marked.any() else ""), fontsize=9, loc="left")
    panels = [("n_patch", "valid cells in the patch"), ("enrich_R", "GLM responder enrichment in the patch"),
              ("enrich_D", "ΔZ responder enrichment in the patch"), ("drug_dz_R", "|ΔZ| of R (σ)"),
              ("corr_drug", "R trace vs CTRL template, r (drug epoch)"), ("slope_drug", "R trace vs CTRL template, slope (drug epoch)"),
              ("base_shift_R", "pre-drug half-shift of R in ΔZ direction (σ)"), ("corr_all", "R trace vs CTRL template, r (whole recording)")]
    for k, (key, ylabel) in enumerate(panels):
        ax = fig.add_subplot(gs[2 + k // 4, k % 4])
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
        ax.set_xticks([0, 1]); ax.set_xticklabels(["CTRL", "HCRT-TRPV1"], fontsize=8)
        if key.startswith("enrich"):
            ax.axhline(1, color="#aaaaaa", lw=0.6, ls=":")
        ax.set_title(ylabel, fontsize=8, loc="left"); ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"{TITLE}\ncells assigned to the patch by template coordinates only ({int(z['n_patch_voxels'])} coarse voxels); "
                 f"one line / dot per fish, thick = group mean, star/dashed = marked fish", fontsize=9)
    fig.subplots_adjust(top=0.9, left=0.05, right=0.98, bottom=0.05)
    out = FIG_DIR / f"{STEM}.png"
    fig.savefig(str(out), dpi=150, facecolor="white"); plt.close(fig)
    print(f"  → saved: {out.name}")
    # per-fish PDF
    out = FIG_DIR / f"{STEM}.pdf"
    with PdfPages(str(out)) as pdf:
        for i in range(len(fish)):
            fg = plt.figure(figsize=(11, 10))
            g2 = fg.add_gridspec(3, 2, height_ratios=[1.3, 1.3, 1.5], hspace=0.5, wspace=0.25)
            ax = fg.add_subplot(g2[0, :]); _shade(ax, z)
            for key, col, lab in (("mean_R", "#1155cc" if CSIGN == "neg" else "#cc2222", "GLM responders R"),
                                  ("mean_N", "#777777", "non-responders N"), ("mean_A", "#222222", "all patch cells")):
                if f"f{i:02d}_{key}" in z.files:
                    x = z[f"f{i:02d}_{key}"]; ax.plot(np.arange(x.size) / (60 * sr), x, color=col, lw=1.2, label=lab)
            ax.legend(frameon=False, fontsize=8); ax.axhline(0, color="#aaaaaa", lw=0.5); ax.tick_params(labelsize=7)
            ax.set_xlabel("minutes", fontsize=8); ax.set_ylabel("baseline-z (σ)", fontsize=8)
            ax = fg.add_subplot(g2[1, 0]); _shade(ax, z)
            if f"f{i:02d}_examples_R" in z.files:
                for r_, tr in enumerate(z[f"f{i:02d}_examples_R"]):
                    ax.plot(np.arange(tr.size) / (60 * sr), np.clip(tr, -8, 8) + 6 * r_, color="#444444", lw=0.7)
            ax.set_yticks([]); ax.set_title("example R cells, sorted by ΔZ", fontsize=8, loc="left"); ax.tick_params(labelsize=7)
            ax = fg.add_subplot(g2[1, 1]); ax.axis("off")
            ax.text(0, 1, "\n".join([f"patch cells {int(_val(z, i, 'n_patch'))}",
                                      f"GLM responders {int(_val(z, i, 'n_R'))} (enrichment {_val(z, i, 'enrich_R'):.2f})",
                                      f"ΔZ responders {int(_val(z, i, 'n_D'))} (enrichment {_val(z, i, 'enrich_D'):.2f})",
                                      f"|ΔZ| of R {_val(z, i, 'drug_dz_R'):.2f} σ, pre-drug shift {_val(z, i, 'base_shift_R'):.2f} σ",
                                      f"vs CTRL template (drug epoch): r {_val(z, i, 'corr_drug'):.2f}, slope {_val(z, i, 'slope_drug'):.2f}",
                                      f"vs CTRL template (whole recording): r {_val(z, i, 'corr_all'):.2f}, slope {_val(z, i, 'slope_all'):.2f}"]),
                    family="monospace", fontsize=8, va="top")
            ax = fg.add_subplot(g2[2, :])
            if f"f{i:02d}_heat_R" in z.files:
                h = z[f"f{i:02d}_heat_R"].astype(float)
                ax.imshow(h, aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4,
                          extent=[0, h.shape[1] * int(z["bin"]) / (60 * sr), h.shape[0], 0], interpolation="nearest")
            ax.set_title("heat map, R cells sorted by ΔZ (±4σ)", fontsize=8, loc="left"); ax.tick_params(labelsize=7)
            ax.set_xlabel("minutes", fontsize=8)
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
