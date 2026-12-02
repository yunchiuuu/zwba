# zwba — REFERENCE

Deep notes for the pipeline. `README.md` is the run-sheet; this is everything else: setup, concepts, quantity
definitions, the three responder methods (nulls and pros/cons), per-stage and per-script detail, result caveats,
the GLM regressor, QC tools, and troubleshooting. Everything runs from the repo root (`~/zwba`).

---

## Setup — paths and names

A fish is a `(proj_ID, expt_ID)` tuple; all paths resolve through `utils.data_io.fish_dir(base, fish) = base/proj_ID/expt_ID`.
Three path trees, all set in the config:

- `dir_voluseg` — raw HDF5 in, voluseg out (`input/volume1000.h5…`, `output/cells0_clean.hdf5`, `output/volume0.hdf5`)
- `dir_registration` — ANTs warps/affines and the shared template
- `dir_analysis` — everything the analysis writes (`f_tonic.npy`, GLM folders, figures)

| What | Where | Set to |
|---|---|---|
| `dir_voluseg`, `dir_registration`, `dir_analysis` | every `chemogenetic/config/config_*.py` | your `/resnick/groups/Proberlab/<name>/lightsheet/...` |
| `PYTHON_BIN` | every config (default `~/miniconda3/envs/voluseg/bin/python`) | your conda env |
| `regressor_files` | every config | your regressor CSVs (see §GLM regressor) |
| `dir_voluseg`, `dir_registration`, `PYTHON_BIN` | `registration/config/config_registration.py` | same as above |
| `BASE` | `run_voluseg.py` | your `lightsheet/` folder (also holds the shared ANTs install) |
| ANTs scratch | the registration scripts | automatic: `/resnick/scratch/<login>/tmp_ants` |

**Controls are processed once and reused.** Control fish live under their own `proj_ID`; any config that lists them reads the
same outputs. If your drug protocol matches an existing control cohort, list those fish as `ctrl_fish` instead of re-imaging.

`chemogenetic/*.py` are modules (one fish). `chemogenetic/run/run_*.py` loop over the config's fish and are the sbatch targets.
`chemogenetic/submit/submit_*.sh` wrap them and read `PYTHON_BIN` from the `--config` you pass. `--config` is always a module
name, no folder, no `.py`.

---

## Status table (`status.sh`)

```bash
bash chemogenetic/submit/status.sh --config config_<exp>            # all fish
bash chemogenetic/submit/status.sh --config config_<exp> --fish fish3   # only expt_IDs containing "fish3"
bash chemogenetic/submit/status.sh --config config_<exp> --strict   # exit 1 if anything missing/stale
bash chemogenetic/submit/status.sh --config config_<exp> --glm      # also show optional GLM columns
```
Read-only. One row per fish, one column per stage:

| Column | Stage | Done when |
|---|---|---|
| `vol` | voluseg | `cells0_clean.hdf5` + `volume0.hdf5` |
| `reg` | registration | warp + affine + registered image, and `registration_meta.json` records the current template |
| `dec` | decompose | `f_dark_scalar.npy`, `f_tonic.npy`, `f_phasic.npy` |
| `cell` | cell filter | `cell_valid.npy` current with `f_tonic.npy`, epochs and `CELL_*` (⚠ = changed; does not block) |
| `med` | medoids | `medoids_all/rot_all/template_vox.npy` |
| `tdz` | tonic ΔZ (F1) | `tonic_dz_*` + `tonic_{pos,neg}_dz_top<p>_idxs.npy` current with epochs, filter, `TONIC_DZ_*` |
| `fit`,`null`,`resp` | GLM (F2, `--glm` only) | files in `glm/<param_folder>/` and `tonic_*_glm_…_nullp<N>_idxs.npy` |
| `dpr`,`dnul`,`dres` | d′, its null, responders | `phasic_dprime_cells_*`; null + sidecar (**every fish, ctrl and expt**); `phasic_*_dprime_…_idxs.npy` + meta |
| `map` | epoch maps | `epoch_dz.npy` + `epoch_dprime.npy` current with epochs |

Symbols: ✔ done · ✗ missing and next to run · `·` blocked by an earlier stage · ⚠ stale/unverifiable (the Details list says why).
`tdz`, `dpr`, `dnul`, `map` recompute themselves on ⚠; the GLM needs the command under §Stage F2.

---

## Concepts & quantity definitions

### What the data must look like
Timing is read from the config (`volume_per_sec`, `baseline_start/end`, `drug_start/end`, `wash_end`, `EPOCH_DISCARD_MIN`);
nothing assumes 1 vol/s or 120 min. The 120-min CSN design is 1 vol/s, 45 min baseline / 45 min drug / 30 min washout
(drug onset at vol 2700). Scripts refuse to run when the recording is shorter than the windows need. Imaging constants
(`n_slices=40`, `depth=250`, `res_x/y=1.52`, `rotation_k=2`) are per-setup; `run_voluseg.py` has its own copy at the top.

### Quantities (from the code)
1. **`F_dark`** — one scalar/fish: pooled median of 10×10 corner patches (top-left, bottom-left, all z), 100 evenly spaced volumes.
2. **`F_corrected`** = `clip(F_raw − F_dark, min=0)`.
3. **`F_tonic`** — per cell, centered `percentile_filter` of `F_corrected`, `mode="reflect"`, window `f_tonic_window_size` (600 s), percentile `f_tonic_percentile` (20), in counts.
4. **`F_phasic`** = `(F_corrected − F_tonic) / F_tonic`. Default `DENOM_MODE="legacy"` (NaN where `F_tonic==0`, no floor); `"fixed_floor"` available for new experiments.
5. **Nothing z-scores raw traces.** Normalisation is per cell, per fish, inside the effect-size step.

### One epoch rule (`chemogenetic/epochs.py`)
First `EPOCH_DISCARD_MIN` (20) minutes of each phase are discarded.

| Epoch | Frames (120-min) | Minutes |
|---|---|---|
| Baseline window | 1200–2700 | 20–45 |
| Drug window | 3900–5400 | 65–90 |
| Temporal windows (`epoch_dz/dprime.npy`) | seven 15-min windows, 10-min step, **from drug onset (not discarded)** | 0–15, 10–25, … 60–75 after onset |

All effect sizes are `(μ_window − μ_baseline) / σ_baseline` per cell. For the epoch path **"d′" is not a true d′** — baseline SD
only, i.e. ΔZ on `F_phasic`. The **GLM fit window** follows the same rule: `INCLUDED_BASELINE` baseline minutes before onset
enter the fit (set it to baseline length − `EPOCH_DISCARD_MIN` = 25). Epoch arrays cache per fish with an `epoch_meta.json`
sidecar; changing the timing recomputes them; caches with no sidecar are recomputed once.

---

## Methods — F1, F2, G

Three methods call "responders". They answer different questions, use different references, and their counts mean different
things. The two nulls (F2, G) are **per fish and pooled over cells**: one fish's surrogate × sampled-cell values form one
distribution and one scalar threshold T per fish; neither is per cell nor borrows from controls.

| | **F1 tonic ΔZ** | **F2 tonic GLM** | **G phasic d′** |
|---|---|---|---|
| Question | biggest slow-level shift, either direction | slow level follows HCRT better than drift-only | fast activity changes baseline→drug |
| Trace | `F_tonic` | `F_tonic` | `F_phasic` |
| Statistic | max \|ΔZ\| over 7 windows (sign from argmax) | ΔR² = R²(reg+drift) − R²(drift) | d′ = (drug−baseline mean) / pooled SD |
| Supervised | No | **Yes** (needs regressor) | No |
| Null | none (rank in σ stratum) | IAAFT of the **regressor**, cells refit | IAAFT shuffle of the **baseline/drug label**, d′ recomputed |
| Cutoff | top 5 % of each σ stratum | T = p99 of pooled null ΔR² | T = p99 of pooled \|null d′\| |
| Fraction | **fixed by p — no info** | ≈(100−p)% if no effect → can carry info | ≈(100−p)% if null right → can carry info |
| Cost | seconds/fish | hours (24 h walltime) | minutes/fish |
| Stage | F1 / H1 | F2 / H2 | G / G2 |

### F1 — tonic ΔZ (rank-based top-p %)
`ΔZ_w = (mean F_tonic in window w − baseline mean)/baseline σ`; `max ΔZ` keeps the sign of the largest-|ΔZ| window. Valid cells
split into `TONIC_DZ_N_STRATA` (5) quantile strata of baseline σ; top `TONIC_DZ_TOP_PERCENT` (5 %) of |max ΔZ| per stratum are
responders. 2.5 % and 10 % sets saved too. **Per fish, rank-based, no null, no control group.** Fraction is a design constant →
controls always have "responders".
- *Pros:* unsupervised (finds non-HCRT-like responses), cheap, deterministic, equal set size across fish, σ strata stop low-noise cells dominating.
- *Watch:* cannot say whether anything responded (compare ECDFs/region composition/maps, fish = unit); `max` includes washout windows 6–7 and window 5 (check argmax shares, H1); baseline σ is mostly slow drift so ΔZ isn't a pure noise-normalised effect size; the 20th-percentile filter makes pos/neg tails asymmetric; first 16-fish maps were diffuse (property of unsupervised top-5 %, not a bug). *Not built:* a control-calibrated cutoff that would make the fraction informative.

### F2 — tonic GLM + IAAFT null on the regressor
Each cell's `F_tonic` fit with the HCRT regressor (ridge + drift basis) over `[drug_start − INCLUDED_BASELINE, end]`;
ΔR² = full − drift-only. Null: replace the regressor with IAAFT surrogates, refit sampled cells, pool ΔR²; T = p99, one per fish.
Responders ΔR² > T, sign from the predicted drug−baseline. **Supervised, per fish, not control-pooled.**
- *Pros:* looks for a specific time course (sharper, more regional); has a false-positive control (control fraction ≈1 %); drift modelled explicitly.
- *Watch:* circular for "does the drug drive HCRT-like activity" (the regressor defines a responder); many parameters (K, λ, lag, drift order, fit window); slow; one T per fish for very different noise; fraction comparable between groups only if the T values are; not comparable to pre-cell-filter GLM maps — rebuild.

### G — phasic d′ + per-fish IAAFT null on the epoch label (default for phasic)
`d′ = (drug mean − baseline mean)/pooled SD` on `F_phasic` (baseline 20–45, drug 65–90, variance floor 1e-4). Every fish
(ctrl and expt) gets its own null: IAAFT-shuffle the 0/1 baseline/drug label, recompute d′ for `N_CELLS_NULL` (20000) sampled
cells × `N_SURROGATES` (200); T = p99 of |null d′|, one per fish. Responder if real d′ > +T or < −T **of its own fish**. The
ctrl-pooled T is only printed/drawn as a reference. **Unsupervised, per fish, not control-pooled.**
- *Pros:* no regressor, no response-shape assumption; each fish's own noise sets its bar (imaging-noise differences don't create group false-positive differences); two-sided, fast; another percentile derived from the saved null without re-running surrogates.
- *Watch (all seen in the 16-fish run):* the label-shuffle null assumes stationarity, so a whole-brain onset-locked component gives control fish one-sided "responders" (1.4–3.8 %, not ~1 %) → read controls as the empirical floor; T can be inflated by real effects (expt T median ≈0.37 vs 0.30, MWU p=0.31, n=6/10) → check G2 before reading a fraction difference as biology; one T per fish while per-cell null SD varies 4–7×; a bilateral anterolateral band of POS/NEG in both groups (possible edge/high-variance artefact).

### Which to use
| You want to… | Use |
|---|---|
| Where the biggest slow-level shifts are, no time-course assumption | F1 (maps, region composition, ECDFs) |
| Test an HCRT-like tonic response | F2 |
| Fast-activity changes | G (only method on `F_phasic`) |
| Compare a responder *fraction* between groups | G or F2 only, and only with the T values checked (F1's is fixed) |
| Whether two tonic methods agree | `submit_tonic_overlap.sh` |

**Fish is the unit, never cells. Controls have responders under all three — the question is the size and location of the difference.**

---

## Stage detail

### B — voluseg
One job per fish (Spark — never more than one fish per process). Writes `output/cells0_clean.hdf5`, `output/volume0.hdf5`.

### C — registration
`bash registration/submit_registration_syn.sh --config config_registration` — one job per fish in `all_fish` (32 CPUs,
`MEM="24G"`, raise if OOM-killed). Fish already registered with the current template are skipped. `--dry-run` lists
SUBMIT/SKIP + reason; `--overwrite` redoes all; `--trust-existing` also skips old fish with no meta.
Writes `expt_to_mean_{warp.nii.gz,affine.mat}`, a QC overlay PDF, and `registration_meta.json` (template sha256, SyN params, git commit).
**Open every `qc_registration_overlay.pdf`.**

Old fish with no `registration_meta.json` (⚠ in status) that used the current template can be stamped without re-registering:
```bash
ls -l --time-style=long-iso <original template file>   # mtime of e.g. zstack_template/template_mean_brain.nii.gz
python3 registration/backfill_registration_meta.py --config config_registration --registered-after "YYYY-MM-DD HH:MM"          # dry run
python3 registration/backfill_registration_meta.py --config config_registration --registered-after "YYYY-MM-DD HH:MM" --write  # write
```
A fish is stamped only if its warp was written at/after that time and its log loaded a file with the current template's sha256;
failures are listed BLOCKED and left to re-register. **Do not regenerate the template** — it is read-only and shared;
`generate_template.py` and `register_mapzebrain_to_template.py` were one-time. If the template ever changes, re-register all
fish and re-run medoids with `--overwrite`.

### D — decompose + cell filter
`submit_decompose.sh` writes `f_dark_scalar/f_tonic/f_phasic.npy`, `cell_valid.npy`, `QC_figures/decompose_QC.png`. Skips fish with
existing outputs (flip `OVERWRITE_*` in the run script to redo). Warns when >5 % of samples clip at `F_dark` or >2 % of `F_phasic`
is non-finite. **Open `decompose_QC.png` for every fish.**

**Cell filter** (`cell_valid.npy`, True = keep) uses the **baseline epoch only** so it can't depend on the drug effect. Later stages
set excluded cells' results to NaN (rows kept, indices still match medoids); they can never be responders and the IAAFT nulls sample
only valid cells.

| Config (default) | Excludes a cell when |
|---|---|
| `CELL_MAX_ZERO_FRAC = 0.10` | >10 % of baseline `F_tonic ≤ 0` (dim cells clipped by `F_dark`) |
| `CELL_MIN_BASELINE_SD = 1e-3` | baseline SD of `F_tonic` below this (ΔZ divides by it) |
| `CELL_MIN_BASELINE_MEAN = 1.0` | baseline mean below this many counts |
| non-finite | any NaN/inf in the baseline epoch (always on) |
| `CELL_MAX_ABS_DZ = 200` | backstop: max over windows of \|tonic ΔZ\| exceeds this (`None` = off) |

The mask rebuilds automatically when the thresholds, epochs or `f_tonic.npy` change; its fingerprint travels with every downstream
output so stale results are detected (d′/null/maps recompute themselves; the GLM stops and prints the command to rebuild).

### E — medoids
`submit_medoids.sh` → `medoids_all/rot_all/template_vox.npy`. Needs C. Every map needs `medoids_template_vox.npy`.

### F1 — tonic ΔZ
`submit_tonic_dz.sh`. Outputs: `tonic_dz_windows/max/argmax_window/sigma_baseline/stratum.npy`, `tonic_{pos,neg}_dz_top{p}_idxs.npy`,
`tonic_dz_meta.json`. Skipped when meta matches current epochs/filter/`TONIC_DZ_*`; `--overwrite`, `--fish`, `--exclude`, `--n-jobs`.
Every run prints a per-fish argmax-window table and warns when >½ of a fish's cells peak in the last two (washout) windows.

### F2 — tonic GLM
`submit_glm.sh` (default walltime 24 h). `run_glm.py` stages `cv, refit, ablation, null, responders` (default
`refit,ablation,null,responders`, overwrite `responders`); `--overwrite`, `--exclude`, `--fish`. Needs `f_tonic.npy` for every
fish (stops exit 2 if missing). Outputs under `glm/in{input_tag}_K{K}_drift{d}_lam{λ}_lag{l}/` + `tonic_{pos,neg}_glm_iaaft_nullp{N}_idxs.npy`.
After changing `INCLUDED_BASELINE` or the regressor, rebuild (the folder name doesn't encode the fit window; `run_glm.py` reads
`RUN_META.json` and stops on mismatch):
```bash
bash chemogenetic/submit/submit_glm.sh --config config_<exp> \
  --stages cv,refit,ablation,null,responders --overwrite refit,ablation,null,responders
```

### G — phasic d′
`submit_dprime.sh` (stages `dprime, null, responders, figures`; `--stages responders,figures` to redo calls). Outputs:
`phasic_dprime_cells_*.npy`, `phasic_dprime_null__iaaft.npy`, `phasic_dprime_iaaft_nullp{N}_thresh.npy`, meta, and
`phasic_{pos,neg}_dprime_iaaft_nullp{N}_idxs.npy`. Null reused only if filter + settings match; new percentile derived from the
saved null. The log lists every fish's T — check they are in a similar range.

### G2 / H1 / H2 — figures
- **G2** `submit_figures_dprime_null.sh`: T per fish, real vs null |d′| survival curves, per-cell null-SD heterogeneity (p95/p5 > ~3 means one T per fish is too lenient for noisy / too strict for quiet cells).
- **H1** `submit_figures_tonic_dz.sh`: argmax-window histogram (washout-dominated?), σ-vs-|max ΔZ| density (flat-baseline cloud?), per-fish ECDFs of |max ΔZ| and signed max ΔZ — **this, not the count, is the group comparison.**
- **H2** `submit_figures_glm.sh`: mean traces, responder-fraction and ΔZ-amplitude boxplots; control fraction should be ≈ 1 − p/100.

### Run options
| Script | Stages | Default `--stages` | Default `--overwrite` |
|---|---|---|---|
| `run_glm.py` | `cv, refit, ablation, null, responders` | `refit,ablation,null,responders` | `responders` |
| `run_dprime.py` | `dprime, null, responders, figures` | all four | `responders` |
| `run_tonic_dz.py` | single | — | skips current; `--overwrite` redoes all |

### When something fails (all stages)
Every run script uses `utils/run_guard.py`: config/input problems are checked first and reported together as `❌ … (exit 2)`;
per-fish failures are caught, printed with a traceback, the batch continues, and the job exits 1 with a summary of failures.
A clean run ends `✅ complete: N ok, 0 failed`. `grep -n "❌" logs/<stage>/<config>.log` shows failures.

---

## Maps & group analyses (stage I)

Figures go to `{dir_analysis}/{proj}/{expt}/figures/` (per fish) and `{dir_analysis}/comparisons/{COMPARISON_TAG}/figures/` (group).
All need `medoids_template_vox.npy`. **Run `submit_temporal_intensity_map.sh` first** (`epoch_dz.npy`, `epoch_dprime.npy`,
per-window maps) — the other maps read its caches and recompute stale ones.

**Temporal / presence / combined-fish.** `submit_presence_maps.sh` → `tonic_dz_presence_map_top{p}.png`,
`tonic_glm_presence_map_…png` (F2), `phasic_dprime_presence_map_…png` (G), each in two steps (`_counts.npz` then PNG), `--plot-only`,
`--tonic-source dz|glm|both`. `submit_combined_fish_map.sh` → `temporal_{dz,dprime}_combined_fish.{png,pdf}`: every fish one row
(CTRL first, dashed separator), 7 windows, z-mean projection; fixed scales ΔZ ±3, d′ ±0.6. Reads each fish's `epoch_*.npy` +
medoids and does **not** re-check the epochs, so run the temporal intensity map first. Row label = `expt_ID` + count of cells with
valid template coords (not the `cell_valid` count).

**Single z-plane temporal maps.** `submit_temporal_zplanes.sh` — the group temporal maps average over z (signed effects in
different planes cancel). This draws the same figure per z plane (one PDF page each), tonic ΔZ and phasic d′. `--z-bins 3,6,9` (bin
k = template planes 2k, 2k+1) or `all`, `--n-planes`, `--slab N` (average N bins), `--plot-only`. `--per-fish` adds a per-fish PDF
(rows = fish, one page per plane); `--skip-group` drops the group pages. Two steps (group + per-fish `.npz`, then pages).

**Responder heat maps.** `submit_responder_heatmaps.sh` — what the responder cells of each fish look like, region by region.
`--phasic-pos|--phasic-neg|--tonic-dz-pos|…|--tonic-glm-pos|…` (one flag), `--z-bins 7,8,9` (default `all`), `--regions A,B,C`
(MapZebrain names, `--list-regions` to see them; `wholebrain` = no filter). One PDF per region. **Page 1:** responders per fish,
every fish's mean trace, and two group boxplots — **responder fraction** (fish's responders ÷ its valid cells in that region and z
bins) and **mean d′ over all region cells** (not just responders, so not conditioned on the threshold) — CTRL vs HCRT-TRPV1 with
per-fish points and a two-sided Mann-Whitney U (stars `***`<.001 `**`<.01 `*`<.05 `ns`). **Per-fish pages:** heat map of example
cells (left strip = coarse-z bin with a legend), mean ± SD trace (black/grey), and XY + YZ max projections of all the responders on
the fish's valid-cell outline (DS 5×5×2; chosen z bins boxed on YZ). `--spatial-origin upper|lower` (default `upper` = brainmap /
temporal-map orientation, telencephalon at the bottom; `lower` flips grey + cells together), `--sort effect|ap|z`, `--max-rows`,
`--bin` s, `--vmax`, `--smooth` s (default 30; in the filename). `--min-cells` (5) fish get no traces. Two steps (`.npz` → PDF, `--plot-only`).
Each run writes a subfolder per responder-type × z-planes combo: `comparisons/<TAG>/figures/<type>_z<bins>/` (e.g. `phasic-pos_z7-8-9/`), holding every region's `responder_heat_<type>_<region>_z<bins>_<criterion>_sm<S>s.{npz,pdf}`. To pick z bins for a ventral region (e.g. the hypothalamus), read its coarse-z bins off `run_check_orientation.py --regions <region>` (it prints each region's z-plane range → coarse-z bins), then pass those to `--z-bins`.

**Overlap** (`run_tonic_overlap.py`): per fish and sign, set sizes, Jaccard, enrichment over chance, sign-conflicting cells.
Regional breakdown on by default (`--no-regions`, `--plot-only`, `--top-regions N`): share of a fish's overlap cells per region
vs the region's share of all valid cells. Fish < 30 overlap cells / regions < 200 valid cells not drawn.

**Region contrast** (`submit_region_contrast.sh`; after overlap): does HCRT-TRPV1 change *where* tonic responders sit? Per fish,
region, method, sign: enrichment = region responder rate / whole-brain rate of that fish. CTRL vs EXPT per region (rank-sum z, MWU
p, uncorrected per region); *concordant* = both methods same way, |z| ≥ 1.96. The table is calibrated by permuting group labels over
fish and counting concordant regions → **p(global)**. Read p(global) first. `--exclude TEXT`.

**Trace check** (`submit_trace_check.sh`): are a region's overlap cells physiology or drift/motion/global signal? Per fish three
sets: A = overlap POS, B = overlap NEG, C = σ-matched controls. Read A and B **against C**, not zero (a pre-drug trend that
continues inflates ΔZ). `base_shift`, `trend→drug`, `trend/ΔZ`, `coherence`, `R² glob`, biggest 30-s step. `--region NAME`.

### Mask orientation (important)
Shared region code is `chemogenetic/region_lookup.py` (mask loading + cell→region lookup). The MapZebrain masks come out of
`register_mapzebrain_to_template.py` **rotated 180° in XY** relative to the cell coordinates (which get `rot90(k=2)` via
`rotate_medoids`), so `load_region_masks` undoes it with `arr = arr[::-1, ::-1, :]` on every mask. **Without it, rostral/caudal
(and L–R) are swapped and every region analysis — survey, overlap, region contrast, trace check, responder heat maps — selects the
wrong cells.** If the flip is ever fixed at source in `register_mapzebrain_to_template.py`, delete that line or it re-inverts.

**QC it with** `run_check_orientation.py`: draws the atlas masks — and, with `--phasic-pos --z-bins …`, the selected responder dots
— on one fish's valid-cell outline, all in one transform. `--regions A,B,C`; `--fix none|y|xy` applies a trial A–P/180° flip for
testing (leave `none` once the loader fix is in). Correct result: telencephalon on the rostral forebrain, medulla on the caudal
hindbrain. **Re-run after any registration or template change.** (This bug, found 2026-12, had silently swapped region labels in all
earlier region outputs; everything region-based was regenerated after the fix.)

### Voxelwise difference maps (the group test; fish = unit)
Two scripts, identical statistics: binning (DS 5,5,2), Gaussian smoothing (`--smooth`, default σ 2,2,1), rate = responders / valid
cells, **enrichment** = rate / the fish's whole-brain rate (`--stat enrich` default; `--stat frac` = plain rate), Welch t
(red = more in HCRT-TRPV1), patch = connected suprathreshold voxels (`--cft` two-sided p, default 0.01), family-wise p from the
largest-patch-mass null under label permutation over fish (exact ≤ 20000 labelings; all 8008 for 6 vs 10). `--min-support` (20)
effective cells/voxel in every fish; `--exclude TEXT`; `--plot-only`. **Mask-independent** — cells are binned by raw coordinates, so
the atlas/orientation conventions never touch it. Outputs `*_voxel_counts_*` + `*_voxel_diff_*` (`.npz` t maps / patch masks /
nulls; `.csv` the 10 largest patches with centroid, FWE p, region overlap; `.png` max-|t| projections, opaque = FWE p < 0.05).

- `submit_voxel_difference.sh` — **tonic** (ΔZ + GLM + their conjunction; look at the conjunction first).
- `submit_voxel_difference_phasic.sh` — **phasic d′**, single method, pos/neg, no conjunction. Statistical twin of the tonic script.

*Caveats:* with `enrich`, a strong local effect lowers that fish's enrichment elsewhere → cross-check with `--stat frac`; smoothing
and `--cft` change patch extent (try `--smooth 3,3,1`, `--cft 0.005`); whole-brain FWE is conservative, so a null means a weak/focal
effect may be missed, not that it's impossible; **don't rescue a null by restricting to a region you picked from the same data
(double-dipping)** — any ROI must come from independent data (leave-fish-out, split-half).

**Patch traces.** `submit_voxelperm_patch_traces.sh` (tonic) and `submit_voxelperm_patch_phasic.sh` (phasic) show what a patch's
cells do per fish, **assigning cells to the patch by template coordinates only** (no atlas mask). `--patch glm,neg,up` (method
glm|dz|conj, sign pos|neg, direction up = more in HCRT-TRPV1), `--result enrich_sm2-2-1`, `--mark TEXT` (star a fish; nothing is
excluded). R = patch responders, N = σ-matched non-responders in the patch, A = all. Tonic version compares each fish's R trace to a
leave-one-out CTRL template (correlation = same shape, slope = same amplitude). Phasic version shows F_phasic over 120 min + its
rolling RMS (`--rms-win`, default 60 s); dashed line = drug onset, t=0 = imaging/laser start — a t=0 or onset response also in N is a
volume property (sensory/arousal/imaging), one only in HCRT-TRPV1 R is the candidate group difference. (Early F_phasic can reflect
the 600-s F_tonic start-up — check t=0 against N.)

`submit_survey_by_regions.sh` without `--config` submits the three configs at the top of the script. `run_glm_brainmap.py` /
`submit_individual_fish_map.sh` have no working path in the repo.

---

## Results & caveats

### Tonic / general
- **Baseline contamination** — the centered `F_tonic` filter pulls drug-period fluorescence into the last baseline minutes (within half a filter window of onset), inflating μ/σ_baseline.
- **Edge effects** — reflect padding makes `F_tonic` non-independent near the recording end; windows 5–6 worst.
- **Tonic σ_baseline is mostly slow drift** → ΔZ isn't a pure noise-normalised effect size and can differ between fish non-biologically.
- **Washout windows are inside the |ΔZ| max** — a late shift can set `max ΔZ`; check the H1 argmax histogram.
- **Tonic ΔZ is asymmetric** — compare signed `max ΔZ` ECDFs, not only |ΔZ|.
- **Top-p % always returns p %** — judge a group by the ECDF shift and region composition, never the count.
- **Signed averaging cancels** at the voxel mean, cross-fish mean and Z/X projection — opposite-sign responders can look flat.
- **No N-support masking in the N-fish presence/difference maps** — a voxel backed by 2 fish looks like one backed by 9 (the voxelwise difference scripts DO require `--min-support` in every fish; the presence maps do not).
- **`clip_min=0`** truncates the lower tail of dim cells near `F_dark`.

### The phasic "sausage" pattern — outcome (2026-12)
A phasic (vsx-like) response was visible in raw F in HCRT-TRPV1 fish and in the per-fish z-plane d′ maps, and appeared absent in
CTRL. It was tested two ways, fish = unit:
- **Region level** (responder heat-map boxplots, fraction and whole-region d′, MWU across the nine regions): **no region significant.**
- **Whole-brain voxelwise** (`run_voxel_difference_phasic.py`, phasic d′, all 8008 exact labelings): **no family-wise-significant patch** in either direction or sign. The symmetric bidirectional peak voxels (t≈6.5 up and down) with no significant cluster are the signature of single-voxel / single-fish noise, not a coherent effect.

**Dose-response within HCRT-TRPV1 is not available here** — the HCRT regressor was recorded in a separate hcrt:G8m cohort, not in
these HuC-H2B-G8m HCRT-TRPV1 fish, so there is no per-fish activation axis to correlate against. **Status: the phasic pattern is a
per-fish observation without group-level statistical support in this dataset.** Region-level non-significance alone doesn't kill a
focal effect (a whole-region average dilutes it), which is why the voxelwise test was run — but it too is null, and whole-brain FWE,
while conservative, is the honest bar. Do not re-litigate by carving an ROI out of the maps that suggested the pattern.

---

## GLM regressor (F2 only; you define it in the config)

F1 doesn't use it; F2 has no fallback. In the config:
```python
regressor_files = ["/resnick/.../<fish>/hcrt_all.csv", ...]   # one CSV per reference recording
regressor_column         = "Mean"            # raw trace column, one value per volume
regressor_preprocess     = "tonic_zscore"    # or "none"
regressor_tonic_window   = 600               # volumes
regressor_tonic_quantile = 0.20
```
`tonic_zscore`: each trace → centered rolling 20th-percentile (F_tonic), z-scored on `[0, drug_start)` (ddof=1), averaged across
files (reproduces the original `run_glm.py` regressor). Each file must exist, have the column, be NaN-free, and cover `wash_end`
volumes; problems are listed together and the run stops before fitting. `input_tag` stays `"HCRT"` (it names the `glm/inHCRT_K…`
folder). The same files draw the temporal-map reference row (z-scored on the baseline window, ddof=0).

---

## QC tools (not part of the analysis)

**`chemogenetic/run/run_voluseg_segment_overlay.py`** and **`voluseg_segment_overlay.ipynb`** — overlay voluseg cell segments on
`volume0` in raw voluseg space (pre-registration), to check segmentation. Script: `--dir-voluseg … --proj … --expt … [--plane Z]`
(X-Y max projection by default; a single plane with `--plane`). Notebook: set `FISH_DIR`, run — max projection, single plane (filled),
single plane (per-cell colors, so individual segments are visible), and **click/pick a cell to plot its `cell_timeseries`**
(`plot_cell_trace(x, y)`; optional click handler needs `ipympl`). Both load with the same axis conventions as `utils/data_io.read_data`.
Needs only numpy/h5py/matplotlib (no `ants`). This is QC of segmentation, not anatomy — axes are X/Y voluseg, not registered.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `could not read PYTHON_BIN from …` | run from the repo root; pass the config module name; config needs `PYTHON_BIN` |
| `PYTHON_BIN does not exist` | point `PYTHON_BIN` at your conda env's `bin/python` |
| `❌ <config> is missing required setting(s)` | copy the listed names from `config_template.py` |
| `TONIC_DZ_N_STRATA must be >= 1` (etc.) | `0 < TONIC_DZ_TOP_PERCENT < 50`, `TONIC_DZ_N_STRATA >= 1` |
| `no usable cells` (F1) | the cell filter removed everything — check `cell_valid_meta.json` and `CELL_*` |
| `⚠ > 50 % of cells peak in the last two windows` (F1) | washout/late shift dominates `max ΔZ` — inspect the argmax histogram first |
| `the d′ null was sampled without / with a different cell filter` | `submit_dprime.sh` stages `null,responders` |
| Status `dres` ⚠ (old ctrl-pooled threshold) | rerun `submit_dprime.sh` — responders redone with each fish's own T |
| `Cannot load the GLM regressor` | the message lists each bad file (missing / no column / NaN / too short) |
| `recording has N volumes but epochs need M` | wrong fish or wrong `wash_end`/timing in the config |
| Job `FAILED` in `sacct` | exit 1 = some fish failed (log summary); exit 2 = bad config/input |
| Registration submits 0 jobs | all fish already registered with the current template (`--dry-run`), or commented out |
| Registered fish look misaligned | check `registration_meta.json` sha256 vs the current template; affine z-scale far from ~1.0 is suspect |
| `Existing GLM outputs were fit with a different window` | `INCLUDED_BASELINE` changed — rebuild (§Stage F2) |
| `Existing GLM outputs were made without / with a different cell filter` | `run_glm.py --stages ablation,null,responders --overwrite ablation,null,responders` |
| `cell_valid.npy is missing` | run `run_decompose.py` (existing `f_tonic/f_phasic` skipped; only the filter is built) |
| Region figure looks rostral/caudal-flipped | run `run_check_orientation.py --fix none`; confirm `region_lookup.load_region_masks` still has the `[::-1, ::-1, :]` flip (§Mask orientation) |

---

## Maintainer TODO

- Commit the missing preprocessing scripts (`run_preprocess_batch.py`, `tif_to_h5.py`, `apply_voluseg_patch.py`) and `run_individual_fish_map.py`.
- Read remaining hardcoded timing in `run_combined_fish_map.py` / `run_kernel_map.py` / `run_glm_brainmap.py` from the config.
- Add `--overwrite` CLI flags to `run_decompose.py` and `run_medoids.py` (still `OVERWRITE_*` constants).
- Add N-support masks to the presence/difference maps.
- *Open, not built:* control-calibrated cutoffs for ΔZ and d′; a global/local split of the whole-brain onset-locked component; per-cell or circular-shift d′ null; an edge-distance check for the anterolateral band.
- Stop tracking `__pycache__/`, `.ipynb_checkpoints/`, `logs/` (`git rm -r --cached`; `.gitignore` updated).
- If the MapZebrain→template registration is ever redone, re-verify the mask flip in `region_lookup.load_region_masks` with `run_check_orientation.py`.

Legacy Spearman / permutation pipeline was removed (superseded by GLM + IAAFT); recover from git tag `pre-spearman-removal`.
