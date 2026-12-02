"""
region_lookup.py
================
Shared helpers for stages that need MapZebrain regions at the CELL level
(run_tonic_overlap.py regional breakdown, run_region_contrast.py, run_trace_check.py).

Masks: dir_registration/300um_template/mapzebrain_in_template/<region>_in_template.nii.gz, the same files
run_survey_by_regions.py reads. Only masks that have the full-resolution template shape (BRAIN_SHAPE) and are
not empty are used. Regions are nested (e.g. rhombencephalon ⊃ medulla_oblongata ⊃ …): a cell can belong
to several, so region rows are NOT independent of each other.

Cell → region: the cell's template voxel (medoids_template_vox, rounded and clipped to the template), as in
run_survey_by_regions.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

BRAIN_SHAPE = (288, 568, 40)          # full-resolution template


def masks_dir(cfg) -> Path:
    return Path(cfg.dir_registration) / "300um_template" / "mapzebrain_in_template"


def load_region_masks(cfg, brain_shape=BRAIN_SHAPE):
    """[(region name, flat bool mask over brain_shape)]; [] when the directory has no masks.
    Raises ImportError (with a clear message) when `ants` is not importable."""
    try:
        import ants
    except ImportError as e:                                       # pragma: no cover
        raise ImportError("`ants` (antspyx) is needed to read the region masks — run in the same "
                          "environment as run_survey_by_regions.py") from e
    files = sorted(masks_dir(cfg).glob("*_in_template.nii.gz"))
    out = []
    for mf in files:
        arr = ants.image_read(str(mf), pixeltype="float").numpy()
        if arr.shape != tuple(brain_shape):
            continue
        # A-P/L-R alignment: the MapZebrain masks come out of register_mapzebrain_to_template.py 180 deg rotated in XY
        # relative to the cell coordinates (which get rot90 k=2 via rotate_medoids / load_volume_mean). Undo that here so a
        # cell's flat_voxel indexes the right mask. Verified with run_check_orientation.py --phasic-pos --fix xy (telencephalon
        # mask lands on the rostral forebrain, medulla on the caudal hindbrain). Applied once here => every region analysis is correct.
        arr = arr[::-1, ::-1, :]
        m = arr > 0
        if m.any():
            out.append((mf.name.replace("_in_template.nii.gz", ""), m.reshape(-1)))
    return out


def flat_voxel(coords, brain_shape=BRAIN_SHAPE):
    """Template voxel of every cell as a flat index (rounded, clipped to the template)."""
    X, Y, Z = brain_shape
    ci = np.rint(np.asarray(coords)).astype(np.int64)
    ci[:, 0] = np.clip(ci[:, 0], 0, X - 1)
    ci[:, 1] = np.clip(ci[:, 1], 0, Y - 1)
    ci[:, 2] = np.clip(ci[:, 2], 0, Z - 1)
    return (ci[:, 0] * Y + ci[:, 1]) * Z + ci[:, 2]


def coords_and_valid(f_dir):
    """(coords, flat voxel index, valid) for one fish; valid = finite, non-negative coordinates and cell_valid.npy.
    Returns None when medoids_template_vox.npy is missing."""
    f_dir = Path(f_dir)
    cpath = f_dir / "medoids_template_vox.npy"
    if not cpath.exists():
        return None
    coords = np.load(str(cpath))
    n = coords.shape[0]
    valid = np.all(np.isfinite(coords), axis=1) & np.all(coords >= 0, axis=1)
    vpath = f_dir / "cell_valid.npy"
    if vpath.exists():
        cv = np.load(str(vpath)).astype(bool)
        if cv.shape[0] == n:
            valid &= cv
    return coords, flat_voxel(np.nan_to_num(coords)), valid


def find_region(regions, text):
    """Index of the region whose name equals `text`, else the one containing it (case-insensitive); error if 0 or >1."""
    names = [r[0] for r in regions]
    exact = [i for i, n in enumerate(names) if n.lower() == text.lower()]
    if len(exact) == 1:
        return exact[0]
    part = [i for i, n in enumerate(names) if text.lower() in n.lower()]
    if len(part) == 1:
        return part[0]
    raise ValueError(f"region '{text}' matches {len(part)} masks: {[names[i] for i in part][:8]}")
