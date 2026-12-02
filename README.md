# zwba — zebrafish whole-brain analysis

Whole-brain light-sheet GCaMP imaging in larval zebrafish with a chemogenetic / pharmacological
perturbation (baseline → drug → washout). Takes raw volumes to per-cell effect sizes, responder
calls, and registered brain maps, and compares an experimental group against controls.

```
raw TIFF → HDF5 volumes → voluseg (cells + traces) → ANTs SyN to shared template
                                                         │
  brain maps ← responders (tonic ΔZ; phasic d′) ← F_tonic / F_phasic ←┘
```

Built for the Prober-lab Resnick HPC (SLURM). **Every command runs from the repo root (`~/zwba`).**
Deep method notes, options, caveats and troubleshooting are in **`REFERENCE.md`** — this file is the run-sheet.

---

## 1. Where am I?

Read-only, takes seconds. Prints every fish × stage (✔ done · ✗ next to run · `·` blocked · ⚠ stale)
and the next command:

```bash
bash chemogenetic/submit/status.sh --config config_<exp>               # all fish
bash chemogenetic/submit/status.sh --config config_<exp> --fish fish3   # only expt_IDs containing "fish3"
bash chemogenetic/submit/status.sh --config config_<exp> --strict       # exit 1 if anything missing/stale
bash chemogenetic/submit/status.sh --config config_<exp> --glm          # also show the optional GLM columns
```
`<exp>` = your config module name (e.g. `config_hcrt_trpv1_csn_120min`). One row per fish, one column per stage:

| Column | Stage | Done when |
|---|---|---|
| `vol` | voluseg | `cells0_clean.hdf5` + `volume0.hdf5` |
| `reg` | registration | warp + affine + registered image, and `registration_meta.json` records the current template |
| `dec` | decompose | `f_dark_scalar.npy`, `f_tonic.npy`, `f_phasic.npy` |
| `cell` | cell filter | `cell_valid.npy` current with `f_tonic.npy`, epochs and `CELL_*` (⚠ = changed; does not block) |
| `med` | medoids | `medoids_all/rot_all/template_vox.npy` |
| `tdz` | tonic ΔZ (F1) | `tonic_dz_*` + `tonic_{pos,neg}_dz_top<p>_idxs.npy` current with epochs, filter, `TONIC_DZ_*` |
| `fit`,`null`,`resp` | GLM (F2, `--glm` only) | files in `glm/<param_folder>/` and `tonic_*_glm_…_nullp<N>_idxs.npy` |
| `dpr`,`dnul`,`dres` | d′, its null, responders | `phasic_dprime_cells_*`; null + sidecar (every fish, ctrl and expt); `phasic_*_dprime_…_idxs.npy` + meta |
| `map` | epoch maps | `epoch_dz.npy` + `epoch_dprime.npy` current with epochs |

| Symbol | Meaning |
|---|---|
| ✔ | done and current |
| ✗ | missing, everything before it done — **this is what to run next** |
| `·` | blocked: an earlier stage in that row isn't done |
| ⚠ | exists but stale/unverifiable; the "Details" list below the table says why |

Below the table, **Next** lists the command for each ✗/⚠ stage; **Details** explains each ⚠. `tdz`, `dpr`, `dnul`, `map`
recompute themselves on ⚠; the GLM needs the rebuild command (REFERENCE §Stage F2).

---

## 2. First time

```bash
cd ~ && git clone git@github.com:yunchiuuu/zwba.git zwba && cd ~/zwba
```
You need: a Resnick account with `/resnick/groups/Proberlab/` access, the `voluseg` conda env, and raw volumes.

Make your config once:
1. `cp chemogenetic/config/config_template.py chemogenetic/config/config_<exp>.py`, fill every `TODO`
   (project folders, fish tuples, `drug_uM`, epoch windows, group tags, `PYTHON_BIN`).
2. Add the same fish to `registration/config/config_registration.py` (`all_fish`).

Everything lab-specific lives in the config (`dir_voluseg`, `dir_registration`, `dir_analysis`, `PYTHON_BIN`,
`regressor_files`). Set them to your `/resnick/groups/Proberlab/<name>/lightsheet/...`. Details: REFERENCE §Setup.

---

## 3. Main analysis run (stages A–H)

Each stage is one command (`<exp>` = your config module name). Stages with existing outputs are skipped (`--overwrite` to redo).
A failed fish never stops the batch; the job exits 1 and the end of the log lists failures. **C and D are independent (run
together); F1 and G are independent.** F2 (GLM) needs the HCRT regressor set in the config (REFERENCE §GLM regressor).
Method notes (F1/F2/G): the one-liners below / REFERENCE §Methods.

|  | Stage — what it does | Command | Needs | Check before moving on |
|---|---|---|---|---|
| **A** | TIFF → HDF5 (analysis PC, not HPC) | `tif_to_h5.py` (not in repo yet) | raw volumes | `input/volume1000.h5…` complete |
| **B** | voluseg: cells + traces (**one fish per job**) | `sbatch … run_voluseg.py --proj_ID P --expt_ID E` (full line below) | A | `output/cells0_clean.hdf5`, `volume0.hdf5` exist |
| **C** | register each fish to the shared template | `bash registration/submit_registration_syn.sh --config config_registration` | B | **open every `qc_registration_overlay.pdf`** |
| **D** | decompose → `F_tonic` / `F_phasic` + cell filter | `bash chemogenetic/submit/submit_decompose.sh --config config_<exp>` | B | **open every `decompose_QC.png`**; filter counts sane |
| **E** | medoids → template coordinates | `bash chemogenetic/submit/submit_medoids.sh --config config_<exp>` | C | status ✔ in `med` |
| **F1** | tonic ΔZ responders (top-5 % \|max ΔZ\|) | `bash chemogenetic/submit/submit_tonic_dz.sh --config config_<exp>` | D | log ends `✅ … 0 failed`; argmax shares not washout-dominated |
| **F2** | tonic GLM responders (HCRT regressor + IAAFT null) | `bash chemogenetic/submit/submit_glm.sh --config config_<exp>` | D + regressor | log ends `✅ … 0 failed` |
| **G** | phasic d′ responders (per-fish IAAFT null) + figures | `bash chemogenetic/submit/submit_dprime.sh --config config_<exp>` | D | log ends `✅ …`; per-fish T in a similar range |
| **G2** | d′ null diagnostics | `bash chemogenetic/submit/submit_figures_dprime_null.sh --config config_<exp>` | G | real \|d′\| tail above null in expt not ctrl; null-SD spread <~3 |
| **H1** | tonic ΔZ figures (ECDFs — the group comparison) | `bash chemogenetic/submit/submit_figures_tonic_dz.sh --config config_<exp>` | F1 | argmax histogram not washout-dominated; no flat-baseline σ cloud |
| **H2** | GLM figures | `bash chemogenetic/submit/submit_figures_glm.sh --config config_<exp>` | F2 | control responder fraction ≈ 1 − p/100 |
| **I** | maps + group statistics (see §4) | several — §4 | E, F1, G | per-fish N shown on the maps |

Stage B is one job per fish (never more than one fish per process — Spark):
```bash
sbatch --job-name=voluseg_<fish> --cpus-per-task=24 --mem=200G --time=8:00:00 \
  --output=logs/voluseg/<expt_ID>.log \
  --wrap="<PYTHON_BIN> run_voluseg.py --proj_ID <proj_ID> --expt_ID <expt_ID>"
```

The three responder methods, one line each (full notes: REFERENCE §Methods):
- **F1 tonic ΔZ** — top 5 % of |max ΔZ| per baseline-σ stratum, **per fish, rank-based, no null**. Fraction is fixed by p → carries no information; compare groups by ECDF / region composition / maps, never by count.
- **F2 tonic GLM** — supervised by the HCRT regressor, per-fish IAAFT null, one threshold per fish.
- **G phasic d′** — per-fish IAAFT null on the baseline/drug label, one threshold per fish. Control fish sit above the nominal 1 % (label-shuffle assumes stationarity) — read them as the empirical floor.

---

## 4. Plots, analysis maps & group analyses (stage I)

All need `medoids_template_vox.npy` (stage E). Optional unless noted. Full descriptions, options and caveats: REFERENCE §Maps.

```bash
# Core maps
bash chemogenetic/submit/submit_temporal_intensity_map.sh --config config_<exp>   # epoch_dz/dprime.npy + per-window maps (run FIRST; others read its caches)
bash chemogenetic/submit/submit_presence_maps.sh          --config config_<exp>   # N-fish presence maps (ΔZ, GLM, phasic d′)
bash chemogenetic/submit/submit_combined_fish_map.sh      --config config_<exp>   # recommended: every fish one row, 7 windows (ΔZ + d′)

# Look closer: single z-planes, per-fish, responder-cell traces
bash chemogenetic/submit/submit_temporal_zplanes.sh  --config config_<exp> [--per-fish] [--skip-group] [--z-bins 6,7,8,9]
bash chemogenetic/submit/submit_responder_heatmaps.sh --config config_<exp> --phasic-pos --z-bins 7,8,9 --regions <region,…>

# Region assignment + QC  (masks are corrected on load — see REFERENCE §Mask orientation)
bash chemogenetic/submit/submit_survey_by_regions.sh  --config config_<exp>
python chemogenetic/run/run_check_orientation.py --config config_<exp> --regions telencephalon,medulla_oblongata --phasic-pos --z-bins 7,8,9

# Group statistics (fish = unit)
bash chemogenetic/submit/submit_voxel_difference.sh        --config config_<exp>   # tonic: voxelwise EXPT−CTRL, patch FWE
bash chemogenetic/submit/submit_voxel_difference_phasic.sh --config config_<exp>   # phasic: voxelwise EXPT−CTRL, patch FWE (mask-free)
bash chemogenetic/submit/submit_tonic_overlap.sh    --config config_<exp>          # ΔZ vs GLM overlap (needs F1+F2)
bash chemogenetic/submit/submit_region_contrast.sh  --config config_<exp>          # does EXPT change WHERE tonic responders sit? (after overlap)
bash chemogenetic/submit/submit_voxelperm_patch_traces.sh --config config_<exp> --patch glm,neg,up   # what a patch's cells do (tonic)
bash chemogenetic/submit/submit_voxelperm_patch_phasic.sh --config config_<exp> --patch glm,neg,up   # the same cells' F_phasic over 120 min
bash chemogenetic/submit/submit_kernel_map.sh       --config config_<exp>          # kernel maps (needs F2)
```

**Rule for every group comparison: the fish is the unit, never the cell. Controls have responders under all three
methods — judge a group by the size and location of the difference, not by whether responders exist.**

---

## 5. Repo layout

```
run_voluseg.py                    voluseg steps, one fish per job
registration/                     SyN per fish (+ QC, meta sidecar), the shared template, atlas→template (one-time)
chemogenetic/
  config/config_<exp>.py          per-experiment config (copy config_template.py)
  run/  submit/                   run_*.py loop over the config's fish; submit_*.sh wrap them for SLURM
  epochs.py                       the single epoch definition (all stages read it)
  cell_filter.py                  valid-cell mask used by every stage after decompose
  tonic_dz.py  dprime.py  glm.py  the three responder methods
  region_lookup.py                mask loading + cell→region lookup (applies the 180° mask fix — REFERENCE §Mask orientation)
  brainmap.py kernel_map.py …     map builders
utils/  data_io.py  run_guard.py  loaders; shared failure railings used by every run script
tools/  (QC)                      run_voluseg_segment_overlay.py, voluseg_segment_overlay.ipynb — segment-on-volume0 QC (pre-registration)
```

Everything not here — concepts, quantity definitions, the three method nulls and pros/cons, per-script options and
outputs, result caveats, the GLM regressor, and troubleshooting — is in **`REFERENCE.md`**.

---

## 6. Figure lookup

Where figures land: **per-fish** in `{dir_analysis}/{proj}/{expt}/figures/` (or `QC_figures/`); **group-level** in
`{dir_analysis}/comparisons/{COMPARISON_TAG}/figures/`. Patterns: `{p}` = ΔZ top-percent (`5`), `{N}` = IAAFT percentile (`99`),
`{S}` slab/smoothing, `{σ}` smoothing, `{region}`/`{type}`/`{patch}` as you pass them. Full descriptions: REFERENCE §Maps.

**QC — open these by eye before trusting the stage**

| File | Stage / script | Shows |
|---|---|---|
| `qc_registration_overlay.pdf` | C registration | each fish warped onto the template — check the alignment |
| `QC_figures/decompose_QC.png` | D decompose | `F_raw` / `F_tonic` / `F_phasic` for sample cells + `F_dark` clipping |
| `check_orientation.png` | `run_check_orientation.py` | atlas masks (± responder dots) on the cell outline — telencephalon rostral, medulla caudal |

**Responder diagnostics (per fish)**

| File | Stage | Shows |
|---|---|---|
| tonic ΔZ figures (3 PNGs) | H1 | argmax-window histogram, σ-vs-\|max ΔZ\| density, per-fish \|max ΔZ\| / signed ECDFs (**the group comparison**) |
| `phasic_dprime_null_thresholds_p{N}.png` | G2 | T per fish, T vs the width of real d′, fraction vs T |
| `phasic_dprime_null_vs_real_p{N}.png` | G2 | per fish, real vs null \|d′\| survival curves |
| `phasic_dprime_null_heterogeneity_p{N}.png` | G2 | spread of the per-cell null SD (p95/p5 > ~3 = one T per fish too coarse) |
| GLM figures | H2 | mean traces, responder-fraction boxplot, ΔZ-amplitude boxplot (control fraction ≈ 1 − p/100) |

**Maps (group level)**

| File | Script | Shows |
|---|---|---|
| per-window ΔZ / d′ maps | `submit_temporal_intensity_map.sh` | reference row + CTRL \| EXPT \| EXPT−CTRL across the 7 windows (z-averaged) |
| `temporal_{dz,dprime}_combined_fish.{png,pdf}` | `submit_combined_fish_map.sh` | every fish as one row, 7 windows — spot effects carried by a few fish |
| `temporal_{dz,dprime}_zplanes_DS…_z{bins}.pdf` | `submit_temporal_zplanes.sh` | the temporal maps per single z plane (one page/plane); `…_perfish_…pdf` = rows are fish |
| `tonic_dz_presence_map_top{p}.png` | `submit_presence_maps.sh` | N-fish count of ΔZ responders per voxel (F1) |
| `tonic_glm_presence_map_…nullp{N}.png` | `submit_presence_maps.sh` | same for GLM responders (F2) |
| `phasic_dprime_presence_map_…nullp{N}.png` | `submit_presence_maps.sh` | same for phasic d′ responders (G) |
| `{type}_z{bins}/responder_heat_{type}_{region}_z{bins}_{crit}_sm{S}s.pdf` | `submit_responder_heatmaps.sh` | per region: page 1 = per-fish counts, mean traces, fraction + whole-region d′ boxplots (MWU); then one page/fish = heat map + mean±SD + XY/YZ projections |
| survey-by-regions figures | `submit_survey_by_regions.sh` | per-region ΔZ / d′ summaries + quadrant plots (`survey_by_regions/`) |
| kernel maps | `submit_kernel_map.sh` | GLM kernel-shape maps (needs F2) |

**Group statistics (fish = unit)**

| File | Script | Shows |
|---|---|---|
| `tonic_voxel_diff_…_{stat}_sm{σ}.png` | `submit_voxel_difference.sh` | voxelwise EXPT−CTRL (ΔZ, GLM, conjunction), patch FWE; opaque = p<0.05 |
| `phasic_voxel_diff_…_{stat}_sm{σ}.png` | `submit_voxel_difference_phasic.sh` | same for phasic d′ (single method, mask-free) |
| `tonic_method_overlap_…png` / `…_regions_…png` | `submit_tonic_overlap.sh` | ΔZ vs GLM set overlap per fish; regional breakdown |
| `tonic_region_contrast_…[_excl-…].png` | `submit_region_contrast.sh` | does EXPT change *where* tonic responders sit (p(global) + per-region) |
| `tonic_trace_check_{region}_….pdf` / `_summary.png` | `submit_trace_check.sh` | are a region's cells physiology vs drift/motion (sets A/B vs matched control C) |
| `tonic_voxelperm_patch_traces_{patch}_….{png,pdf}` | `submit_voxelperm_patch_traces.sh` | what a voxel patch's cells do per fish (R vs N, vs CTRL template) |
| `tonic_voxelperm_patch_phasic_{patch}_….{png,pdf}` | `submit_voxelperm_patch_phasic.sh` | the same cells' `F_phasic` over 120 min + rolling RMS |
