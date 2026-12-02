"""
run_check_orientation.py
========================
Which end of the template is rostral?  Draws the MapZebrain atlas masks THEMSELVES (not cells) on the outline of one fish's valid cells, so the
atlas and the cells can be compared by eye, and prints the mean template y of each mask.
Both use the same template voxel grid (region_lookup.flat_voxel), so a cell that is in a mask by index is drawn inside that mask here.

The DECISIVE check for the responder heat maps: add --phasic-pos (and --z-bins) and it ALSO overplots the selected responder
cells as black dots, in the SAME orientation as run_responder_heatmaps.py (origin="upper"). The outline, the atlas mask and the
responder dots are all drawn with one identical transform, so if the dots do NOT fall inside their own region's mask, the voluseg
coordinates and the MapZebrain masks disagree on the A–P axis (a registration/rotation issue), which no panel flip can fix.

Usage (repo root):
    python chemogenetic/run/run_check_orientation.py --config config_hcrt_trpv1_csn_120min \\
        [--regions telencephalon,midbrain,medulla_oblongata] [--axis-up high|low]
    # decisive overlay (mask + responder dots on the outline, responder-map orientation):
    python chemogenetic/run/run_check_orientation.py --config config_hcrt_trpv1_csn_120min \\
        --regions telencephalon,medulla_oblongata --phasic-pos --z-bins 7,8,9
    By default the view matches brainmap / the temporal maps / the responder heat maps (origin="upper", rostral down,
    telencephalon at the bottom). Pass --axis-up high only to deliberately flip to a rostral-up view.
Output: dir_analysis/comparisons/<COMPARISON_TAG>/figures/check_orientation.png
"""
import argparse, importlib, re, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--regions", default="telencephalon,midbrain,medulla_oblongata")
ap.add_argument("--axis-up", default="low", choices=["high", "low"],
                help="viewing orientation. Default (low) renders origin='upper' — the SAME as brainmap / the temporal maps / the "
                     "responder heat maps (template y downward, telencephalon at the bottom). Pass 'high' to flip to rostral-up.")
ap.add_argument("--phasic-pos", action="store_true", help="overplot phasic-pos responder cells (the responder-map selection) as dots")
ap.add_argument("--z-bins", default="all", help="coarse-z bins for the responder overlay, e.g. 7,8,9 (default all)")
ap.add_argument("--fix", default="none", choices=["none", "y", "xy"],
                help="apply a trial correction to the ATLAS MASK before overlay, to test what re-aligns it to the cells: "
                     "none = as-is; y = flip A-P only (template y); xy = 180 deg, flip x AND y (matches rotate_medoids k=2). "
                     "The cells/outline are NEVER changed — only the mask is transformed, so you can see which correction puts "
                     "telencephalon back at the rostral (wide) end. Whichever works is the fix to put in region_lookup.load_region_masks.")
args = ap.parse_args()
cfg = importlib.import_module(f"chemogenetic.config.{args.config}")
from chemogenetic.region_lookup import BRAIN_SHAPE, coords_and_valid, find_region, load_region_masks   # noqa: E402
from utils.data_io import fish_dir                                                                      # noqa: E402

fish = (list(cfg.ctrl_fish) + list(cfg.expt_fish))[0]            # first CTRL fish
d = fish_dir(cfg.dir_analysis, fish)
coords, flat, valid = coords_and_valid(d)
X, Y, Z = BRAIN_SHAPE
outline = np.zeros((X, Y), bool)
ci = np.rint(coords[valid]).astype(int)
outline[np.clip(ci[:, 0], 0, X - 1), np.clip(ci[:, 1], 0, Y - 1)] = True

resp_idx = None
if args.phasic_pos:                                             # same selection as run_responder_heatmaps.py --phasic-pos
    n = int(cfg.PHASIC_RESPONDER_NULL_THRESH)
    resp_idx = np.load(str(d / f"phasic_pos_dprime_{cfg.NULL_TAG}_nullp{n}_idxs.npy")).astype(np.int64)
    zb = np.floor(np.nan_to_num(coords[:, 2]) / 2).astype(int)   # DS_z = 2
    keep = valid[resp_idx]
    if args.z_bins != "all":
        bins = [int(t) for t in re.split(r"[,\s]+", args.z_bins) if t]
        keep &= np.isin(zb[resp_idx], bins)
    resp_idx = resp_idx[keep]
    print(f"phasic-pos responders over z-bins {args.z_bins}: {resp_idx.size}")

regs = load_region_masks(cfg)
names = [r.strip() for r in args.regions.split(",") if r.strip()]
# default origin="upper" — matches brainmap, the temporal maps and the responder heat maps (rostral down, telencephalon at the
# bottom); --phasic-pos keeps that too. Pass --axis-up high only if you deliberately want a rostral-up view.
origin = "lower" if args.axis_up == "high" else "upper"
fig, axs = plt.subplots(1, len(names), figsize=(3.2 * len(names), 6), squeeze=False)
def _fix_mask(m3):
    if args.fix == "y":
        return m3[:, ::-1, :]
    if args.fix == "xy":
        return m3[::-1, ::-1, :]
    return m3

for ax, nm in zip(axs[0], names):
    k = find_region(regs, nm)
    m = _fix_mask(regs[k][1].reshape(BRAIN_SHAPE))
    yy = np.nonzero(m.any(axis=(0, 2)))[0]
    zz = np.nonzero(m.any(axis=(0, 1)))[0]                     # template z planes the region occupies
    zbins = sorted({int(p) // 2 for p in zz})                 # coarse-z bins (bin k = planes 2k, 2k+1) — pass these to --z-bins
    print(f"{regs[k][0]:<35} y {yy.min()}–{yy.max()} (mean {np.nonzero(m)[1].mean():.0f}, runs 0–{Y - 1}) | "
          f"z planes {zz.min()}–{zz.max()} → coarse-z bins {','.join(str(b) for b in zbins)}")
    ax.imshow(outline.T * 0.25, cmap="Greys", vmin=0, vmax=1, origin=origin, aspect="equal")
    ax.imshow(np.ma.masked_equal(m.any(axis=2).T, 0), cmap="autumn", alpha=0.6, origin=origin, aspect="equal")
    if resp_idx is not None:
        sel = resp_idx[m.reshape(-1)[flat[resp_idx]]]            # responders whose template voxel is in this mask
        cc = np.rint(coords[sel]).astype(int)
        ax.scatter(np.clip(cc[:, 0], 0, X - 1), np.clip(cc[:, 1], 0, Y - 1), s=2, color="black", linewidths=0)
        ax.set_xlabel(f"{sel.size} {nm} responders (black)", fontsize=7)
    ax.set_title(regs[k][0], fontsize=8); ax.set_xticks([]); ax.set_yticks([])
fig.suptitle(f"atlas masks{' + phasic-pos responder dots' if args.phasic_pos else ''} on the outline of {fish[1]}; "
             f"origin={origin} ({'rostral up' if origin == 'lower' else 'rostral down — as the responder maps / temporal maps'}); "
             f"mask correction --fix {args.fix}", fontsize=9)
out = Path(cfg.comparison_fig_dir(cfg.dir_analysis, cfg.COMPARISON_TAG)); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "check_orientation.png", dpi=130, bbox_inches="tight")
print(f"  → saved: {out / 'check_orientation.png'}")
