# `bench` — single-cell benchmark of pathology foundation models

One config (`configs/bench.yaml`), one CLI (`bench`), one storage layout, one static site.
Stage 1 compares UNI2-h, CONCH v1.5, Virchow2, H-optimus-1, LEMON and GenBio-PathFM, plus two references from
outside pathology foundation models: TIPSv2 (Google DeepMind's natural-image vision-language encoder) and
CellViT-SAM-H (a nucleus-segmentation encoder). Each has two readouts, on cell-type classification and
gene-expression prediction. Stage 2 varies input size and tests a multicell
readout for the Gate-1 model. Stage 3 scales the training data and probe capacity.

Every command takes `--dry-run` (print jobs, estimates, done flags; run nothing), `--smoke` (smoke slides
only, outputs in `$BENCH_ROOT/smoke`), `--models`, `--datasets` (cohorts or slide patterns) and `--config`.
Job commands also take `--local` (run the bins in this process instead of submitting a SLURM array).

## Environment

Paths come from the repo's `.env` (the same file as the rest of the repo, see `.env.example`). bench needs:

```bash
BENCH_ROOT=/path/to/bench_outputs                     # everything bench writes
WSI_RAW_ROOT=/path/to/HE_images                        # {slide}_he_image.ome.tif etc. (quote paths with & or spaces)
WSI_CONVERTED_ROOT=/path/to/HE_images_converted        # re-encoded copies of unreadable files
XENIUM_PROCESSED_OUTPUT_ROOT=/path/to/xenium_processed # {slide}/patch_coordinates.h5, {slide}/adata.h5ad
HF_HOME=/path/to/hf_cache                              # HF cache with the weights in hub/; only read (read-only is fine)
ALIGNMENT_MATRIX_ROOT=/path/to/alignments              # {slide}_he_imagealignment.csv; pixel size of slides whose file
                                                       #   has none (converted copies, MCCORD) + cross-check of all others
XENIUM_OUTPUT_ROOT=/path/to/xenium_raw                 # {slide}_out/nucleus_boundaries.parquet: only for the 2a
                                                       #   nucleus readout (`bench nuclei`; layout: nuclei.sources)
CELLVIT_CACHE=/path/to/cellvit_checkpoints             # CellViT-SAM-H-x40-AMP.pth (not on Hugging Face; the same
                                                       #   folder the repo's older CellViT extractor reads)
# optional: BENCH_WSI_MANIFEST=/path/to/wsi_manifest.csv  (dataset, converted, wsi_filename[, status])
```

First run, with a cluster that has no internet (but a PyPI mirror) and sees a client-filled folder read-only
(e.g. customapps; `scripts/cluster/`, run from the repo root):

```bash
# on the client WITH internet, writing into the folder the cluster reads:
hf auth login                                          # once; accept the gated models' terms first
bash scripts/cluster/download_weights.sh $HF_HOME      # `hf download` of the HF checkpoints into $HF_HOME/hub
                                                       #   (CellViT: a Google Drive file, see the script's header)
pip wheel --no-deps -w DIR "git+https://github.com/mahmoodlab/TRIDENT.git@<commit in requirements-bench.txt>"

# on the cluster:
TRIDENT=DIR/trident-0.3.2-py3-none-any.whl bash scripts/cluster/00_install.sh
                                                 # login node: conda env `bench` = clone of cellViT (cellViT is
                                                 #   not modified) + bench's packages + `bench`
sbatch scripts/cluster/00_check.sbatch           # CPU node: versions, unit tests, synthetic end-to-end smoke
                                                 #   (torch's CUDA libraries do not load on login nodes)
bash   scripts/cluster/01_weights.sh             # offline: checks every weight file, records the snapshot shas
sbatch scripts/cluster/02_prepare.sbatch         # CPU: inspect -> darkspots -> manifest for every slide
sbatch scripts/cluster/03_smoke.sbatch           # 1 GPU: real smoke + parity + calibration (runs alongside 02)
source scripts/cluster/bench_env.sh              # interactive shell: env + .env, then any `bench ...` command
```

No PyPI mirror either: `bash scripts/cluster/download_wheels.sh DIR_W` where there is internet (it also builds
the TRIDENT wheel), then `WHEELS=DIR_W bash scripts/cluster/00_install.sh`.

bench never writes to `HF_HOME`: `bench_env.sh` sets `HF_HUB_OFFLINE=1` (set `HF_HUB_OFFLINE=0` in `.env` if
the cluster has internet) and moves transformers' module cache (GenBio's remote code, by default
`$HF_HOME/modules`) to `$TMPDIR` per job, `$BENCH_ROOT/.hf_modules` otherwise. With internet on the cluster,
`bash scripts/cluster/00_install.sh` (no `WHEELS`) and `bench fetch-weights` download directly.

Every array task sources `scripts/cluster/bench_env.sh` (`slurm.setup` in `configs/bench.yaml`). Check `slurm.partition` / `gres` / `account` / `cpu_partition` there: the GPU
type name (`gpu:rtx4090:1`) must match your cluster's, in the config and in `03_smoke.sbatch`.

## Commands, in order

```bash
# ── 0. checks and data preparation (CPU) ──
bench smoke --synthetic            # anywhere, ~30 s: generated slides + tiny ViT through the whole CLI
bench fetch-weights --offline      # weights already in $HF_HOME/hub (download_weights.sh): checks every file, prints
                                   #   the `hf download` command for anything missing, records the snapshot shas in
                                   #   $BENCH_ROOT/weights_revisions.json (jobs pin them). Without --offline it downloads
bench inspect                      # slide table: WSI path, size, pixel size, scale -> $BENCH_ROOT/manifest/slides_inspect.csv
                                   #   pixel size: override > file > raw original (converted copies) > alignment
                                   #   matrix > xenium_metadata; the other sources are cross-checks. Stops on a missing
                                   #   file or coordinates. Unknown / disagreeing pixel sizes are printed as NOTE
                                   #   (slides are used at their stored resolution, so the value is only reported)
bench crops                        # visual check: 3 cells per slide at every model input size, read with the
                                   #   extraction code (centroid cross, nested boxes, um scale bar)
                                   #   -> $BENCH_ROOT/qc/crops/<slide>.png + crops_all.pdf
bench overview --workers 8          # visual check: one PDF page per slide, whole slide plain and with its cells,
                                   #   + cells outside the image / on glass / on black -> $BENCH_ROOT/qc/overview/
bench darkspots                    # CPU array: black / no-data / unreadable block maps
                                   #   review $BENCH_ROOT/darkspots/*.png (red = dark, blue = unreadable, grey = scanned)
bench manifest                     # global cell manifest + per-cohort drop counts (unknown label, border, dark spot)

# ── 1. real smoke (1 GPU, ~30–60 min) ──
srun --gres=gpu:rtx4090:1 --cpus-per-task=16 --mem=64G --time=02:00:00 bench smoke
#   inspect -> darkspots -> manifest -> extract -> classify -> genexp -> 2a/2b -> scaling -> report on the 7 smoke
#   slides (<= 300 cells each) for every model, plus:
#   * parity: each model's `cls` (bf16, our loader) vs its model-card forward (fp32); PASS = mean cos >= 0.999
#   * centring overlays: $BENCH_ROOT/smoke/centring/{model}__{slide}.png (red cross = centroid, blue = central tokens)
#   * calibration: GPU throughput per model/input size -> $BENCH_ROOT/calibration.json (used by every --dry-run)

# ── 2. Stage 1, one model at a time (repeat for uni2 conch15 virchow2 hoptimus1 lemon genbio tipsv2 cellvit) ──
bench extract  --stage 1 --models uni2 --dry-run   # per-slide jobs, GPU-h, GB, bins
bench extract  --stage 1 --models uni2             # SLURM array; prints the plan id
bench classify --stage 1 --models uni2             # within / cross_loco / single_cohort x cls / central
bench genexp           --models uni2               # DeepSpot leave-one-patient-out, PRIME (9 folds) + VANNAN (14)
bench status --deletable                           # YES = every Stage-1 consumer of that model is done
#   rm -r $BENCH_ROOT/embeddings/stage1/uni2       # your call; keep the Gate-1 model's files (2a/3 reuse them)
bench report                                       # $BENCH_ROOT/site/index.html

#   >>> GATE 1 <<<  Overview page: ranking of every model x readout by the gate rule (mean test macro F1 over
#   present classes, over the within-cohort tasks). Write your choice into configs/bench.yaml:
#       gate1:
#         chosen: {model: <model>, readout: <cls|central>}
#   Stage 2 and 3 commands refuse to run until it is set.

# ── 3. Stage 2 (Gate-1 model, SPLIT + VANNAN, within-cohort) ──
bench nuclei                       # CPU array: Xenium nucleus polygons -> nuclei/{slide}.npz (only with nucleus_fov_px)
bench nuclei --qc                  # per slide: cells with a polygon, fitted um/px vs the slide's, nucleus-to-centre
                                   #   offset; check before extracting (a slide fails above nuclei.max_median_offset_um)
bench extract  --stage 2a          # crops of 56/112/224/448 px; the model's own size reuses Stage 1 (not with nucleus)
bench classify --stage 2a
bench report
#   stage2.inputs picks how a crop reaches the model (every listed mode runs):
#     as_is   -> fov{F}: fed at F px (rounded up to the patch), position embeddings interpolated to the F/patch grid
#     resized -> fov{F}_in{N}: resized to the model's input N (UNI2 224): native token grid, um per input px x F/N
#   stage2.readouts: readouts classified at 2a, every variant (default: the Gate-1 one). Adding cls/central later needs
#   no re-extraction (the 2a files store both) -- only `bench classify --stage 2a` before you delete them.
#   stage2.nucleus_fov_px: crop sizes (every input mode) whose 2a files also store `nucleus` = mean of the tokens
#     overlapping the cell's Xenium nucleus polygon (positive-area overlap; central 2x2 when it has none, h5
#     nucleus_tokens = 0). Polygons: um -> slide px fitted per slide on the cells (no alignment file). A listed size
#     equal to the model input gets its own 2a file (the stage-1 one has no nucleus readout).
#   >>> GATE 2 <<<  Overview page, "Gate 2": 224 vs 448, from the Gate-1 readout. Set in configs/bench.yaml:
#       stage2:
#         multicell: {tile_px: <224|448>}
bench extract  --stage 2b          # multicell tiles, central readout (mc{T}, and mc{T}_in{N} with resized)
bench classify --stage 2b

# ── 4. Stage 3 (Gate-1 model) ──
bench scaling --dry-run            # 12 fractions 0.02 % .. 100 % x 3 seeds; one trainer run per fraction
bench scaling --probe linear       # within + cross_loco (the 100 % point is the Stage-1 run, not re-run)
bench scaling --probe mlp          # 2-layer MLP, cross_loco (100 % once, first seed)
bench report
```

Housekeeping:

```bash
bench status [--stage 1 2 3] [-v]  # every job the config implies: done / running / failed / missing
bench retry --plan <plan_id>       # resubmit only the bins with failed or missing jobs ($BENCH_ROOT/jobs/<plan_id>)
                                   #   with the config saved in the plan: after a config change (e.g. a smaller
                                   #   batch_size after an OOM) rerun the original command instead (new plan,
                                   #   finished jobs skipped)
bench calibrate --from-status      # refresh throughput from finished extraction jobs (better than the smoke benchmark)
```

Error analysis against the neighbourhood (CPU, after `bench classify` with `classify.save_predictions`):

```bash
bench neighbourhood --stage 1 2a [--schemes within] [--workers 8]
#   per test cell: the labelled cells in the crop the model saw (L-inf box of half the crop, from the manifest's ex/ey),
#   their purity (share with the cell's own label) and majority label; per (fold, slide, class, purity bin):
#   accuracy, and how often the prediction is the neighbourhood majority vs the same rate with majorities shuffled
#   within (slide, class) = "pull". -> $BENCH_ROOT/analysis/neighbourhood/summary.{parquet,csv} + printed table
```
Listing a stage in `classify.save_predictions` re-runs that stage's finished classify jobs once (the inputs hash
is unchanged; only the done check asks for the prediction files) and rewrites their fold JSONs from the new run.

UMAPs of the Stage-1 embeddings by cohort, cell type and tissue (CPU, any time after `bench extract --stage 1`;
run it before deleting a model's embeddings -- saved UMAPs are kept and reused afterwards):

```bash
bench umap --dry-run                                  # per (model, readout): to compute / saved / SKIP (files missing)
sbatch scripts/cluster/umap.sbatch                    # all models with complete Stage-1 files, cls and central
sbatch scripts/cluster/umap.sbatch --models uni2 tipsv2 --readouts cls --formats png pdf
#   the same <= 1000 labelled cells per slide for every model (--per-slide, --seed); per (model, readout):
#   z-score -> PCA 50 -> UMAP (n_neighbors 15, min_dist 0.3, seeded: reruns give the same picture).
#   Tissue = xenium_metadata.csv tissue_of_origin. Small multiples: each panel shows one category's cells
#   in blue over all sampled cells in grey.
#   -> $BENCH_ROOT/analysis/umap/figures/by_{cohort,cell_type,tissue}__{cls,central}.png   (rows = models)
#      $BENCH_ROOT/analysis/umap/figures/models/{model}__{readout}.png                    (one model, all three)
```

Every job command is idempotent. Re-running it, or resubmitting a plan, skips jobs whose outputs are valid for
the current manifest and config. A worker re-checks each job before running it.

## What runs where

| Command | Resources | Unit of work | Done when |
|---|---|---|---|
| darkspots | CPU array (`slurm.cpu_*`) | slide | npz exists with the current filter parameters |
| extract | GPU array, LPT bins per (model, input size) | (stage, model, variant, slide) | h5 `complete`, row count and manifest hash match |
| classify / scaling | GPU array, one job per bin, memory = largest job | (stage, scheme, model, readout, variant[, probe]) | every `_DONE.json` has the current inputs hash |
| genexp | GPU array, one fold per task | (model, slide set, fold) | `_DONE.json` has the current inputs hash |

Bins pack jobs longest-first so each bin fits within `slurm.max_hours`. Embeddings are kept as fp16 in host RAM;
cross-cohort GenBio needs about 190 GB. Lower `--max-mem-gb` if the partition can't provide it.

## Outputs (`$BENCH_ROOT`)

```
manifest/slides_inspect.{parquet,csv}  slides.parquet  cells/{slide}.parquet  class_counts*.json  provenance_*/
darkspots/{slide}.npz|.png   nuclei/{slide}.{npz,json}            # nucleus polygons (extraction px) + QC
embeddings/stage{1,2a,2b}/{model}/{native|fov056|...|fov448_in224|mc448}/{slide}/embeddings_dataset.h5
results/{stage}/classify/{scheme}/{model}/{readout}/{variant}/[frac_{f}/seed_{s}/{probe}/]fold_{k}.json + _DONE.json
    .../predictions/fold_{k}.npz      # classify.save_predictions: per test cell slide, mrow, label, pred, prob
analysis/neighbourhood/summary.{parquet,csv}  features/half{h}/{slide}.npz   # bench neighbourhood
analysis/umap/cells.parquet  coords/{model}__{readout}.npz  figures/          # bench umap
results/3/subsets/{scheme}/{fold}/frac_{f}_seed_{s}[_val{floor}].npz   # Stage-3 train / validation subsets as (slide, manifest row) pairs
results/1/genexp/{set}/{model}/{readout}/native/fold_{k}/{result.json, _DONE.json, deepspot/}
genexp/hvgs/{set}/fold_{k}/split_0.csv                             # train-donor HVGs, shared by all models
jobs/{plan_id}/{plan.json, array.sbatch, logs/task_*.log}   status/{kind}/{job}.json   failed.jsonl
calibration.json   weights_revisions.json   site/index.html
```

h5 datasets are `embeddings_cls`, `embeddings_central`, `cell_ids`, `cell_labels` (raw), `labels` (mapped),
`manifest_row`, `x`, `y`. The key names are the ones `deepspot_training` and `utils/loading_functions` read.
The attributes record the model revision, input/patch/grid, scale and pixel sizes, readout definitions, the
manifest and config hashes, the git commit, package versions and throughput. Each result JSON and
`_DONE.json` carries provenance: the resolved config, the git commit (and diff size), package versions,
hardware and model revisions.

## Definitions

- **Geometry.**
  - Every slide is used at its stored pixel size (`resolution.resample_below_mpp: null`) and every model at its
    native input size in px, so the field of view in µm varies per slide: a 224-px crop is 31 µm on three 10X
    slides (0.137 µm/px), about 47 µm on SPLIT and VANNAN (~0.21), 61 µm on most 10X, 113 µm on JOHNSON.
  - SPLIT: the crops bench reads carry no pixel size. The GEO originals are 0.08625 (Zeiss) and 0.2211
    (NanoZoomer), but cell density and same-patient section sizes put every crop at ~0.21 µm/px, so
    `xenium_metadata.csv` is only a cross-check in `bench inspect`, never the value.
    `resample_below_mpp: 0.2` would instead area-resample finer slides to `target_mpp` (0.25).
  - The crop is centred on the Xenium centroid, `patch_coordinates` `x_start + 112`. Its origin is
    `floor(e + 0.5) − N/2` in extraction pixels.
  - Crops come from tile-aligned region reads. They are pixel-identical to direct reads; after resampling they
    differ by at most 1 grey level (tested).
- **Readouts.** Both come from the same forward pass.
  - `cls` is the model-card standard embedding:
    - UNI2: CLS
    - CONCH v1.5: attentional pool + LN
    - Virchow2: CLS ‖ mean of patch tokens
    - H-optimus-1: CLS
    - LEMON: CLS
    - GenBio: 3 × CLS
    - TIPSv2: CLS (pixels in [0, 1], no mean/std, as on the model card; 1 register token, not used)
    - CellViT: no CLS token; the mean of SAM's 256-channel neck output over the grid (the token CellViT's
      tissue classifier reads). Its `central` is the 1280-d last-block tokens: CellViT++ embeds a cell as the
      mean of those tokens under its bounding box.
  - `central` is the mean of the 2×2 patch tokens that meet at the centroid, or the single central token
    for odd grids.
- **Cell filter.** One manifest is shared by every model, readout and stage. It drops:
  - `Unknown` labels (classification only);
  - cells within 224 extraction px of the image edge;
  - cells within an L∞ box of 224 extraction px around a dark or unreadable 16-px block.
- **Classification.**
  - Linear probe on z-scored embeddings (statistics fit on train). The grid is lr {1e-3, 1e-4} × wd {1e-4, 1e-2}
    × loss weighting {none, by_cell_type}, with early stopping on val. All trials of all folds train in lockstep
    with `train_linear_jointly`.
  - **Within**: leave one donor out; val = the cohort's fixed val donors.
  - **cross_loco**: leave one cohort out; label space = classes present in both training and held-out cohorts.
  - **single_cohort**: train on one cohort, test on each other cohort.
  - Trials are selected on val. Selection is slide-mean macro F1, cohort-balanced for cross-cohort.
  - Reported metric: test macro F1 over present classes, plus balanced accuracy and others; per slide, per
    donor and per cohort; 95 % bootstrap CIs over test donors.
  - Site, Stage 1: every heatmap cell shows the mean over folds and the 95 % CI over test donors; a table under
    it adds the s.d. over folds. Clicking a result also plots, per cell type, its training cells (manifest
    counts over the fold's training slides, mean over folds) against its test F1.
  - Site, cross-cohort transfer, per held-out cohort: within − cross_loco, and cross_loco − the best single training
    cohort (single_cohort). Shared classes only: both sides are scored on the same donors and cells (true class in
    both label spaces), over those classes; per donor = its slides' confusion matrices summed; CI over donors. Best
    single = the cohort with the lowest cross − single on its shared classes (picked on test), not the highest
    score (scores over different class sets are not comparable).
  - Site, Compare page: pick two settings (model · readout · input/extraction/probe; Stage-3 seeds pooled) within one
    scheme and the tasks to compare on (a result's detail view opens it with that result as A; the URL keeps the
    selection). Folds are paired by (task, fold, seed) and donors inside them. Shown: A − B in the chosen metric per
    task and over tasks (mean over tasks), per cell type F1 (with every fold), and the row-normalised confusion
    matrices summed over the paired folds (A − B in percentage points, or A / B). CIs: paired bootstrap over test
    donors, from the per-donor confusion matrices `bench report` stores (`donor_cm`; older reports: over folds).
- **Gene expression.** DeepSpot DeepCell, with the template's fixed hyperparameters and early stopping on the
  val donor; the best epoch is restored.
  - Training uses the 300 HVGs of the training donors.
  - Reported: Pearson and Spearman per gene, as means over all genes and over the top 50 and 100 HVGs.
  - `readout: auto` uses that model's best readout under the Gate-1 rule (needs its Stage-1 within results).
- **Stage 3.** Subsets are class-stratified draws from each fold's training pool,
  `n_c = max(1, round(f · N_c))`. They are saved once as (slide, manifest row) pairs, so every probe and model
  sees identical cells. The seed controls the subset, the validation subset and the initialisation.
  - Fractions: 12, about 2–3 per decade from 0.02 % to 100 %. At 100 % the seed changes no data, so it runs once:
    the MLP with the first seed; the linear probe not at all, since its 100 % point is the Stage-1 run (same folds,
    grid and training).
  - Updates: an epoch has at least `stage3.min_rows_per_epoch` rows (50 000). A smaller subset is repeated whole
    and reshuffled each pass, so class proportions, z-score statistics and class weights are unchanged and every
    size gets a similar number of optimizer steps per epoch. Validation and early stopping stay per epoch. Without
    this, a 0.5 % within-JOHNSON subset (2 200 cells) had 3 steps per epoch.
  - Validation: the same fraction of the fold's validation pool, at least 1 cell per slide × class (the selection
    metrics are slide-level) and at least `stage3.val_min_cells` (500); the whole set at 100 %
    (`stage3.subsample_val: false` keeps the whole set everywhere). Saved as `frac_{f}_seed_{s}_val{floor}.npz`.
  - Cost: one trainer run per fraction (all seeds). The trainer pads every stream to the largest one, so mixing
    sizes would mostly stream padding.
  - Site (Stage 3): x = training cells per fold (median over folds, log); points = mean over seeds; bars = 95 % CI
    over test donors (each donor averaged over seeds). With ≥ 5 fractions, a fit `a − b·N^−α` (dashed) and the
    cells needed for 95 % of the full-data score, read off the observed curve (interpolated in log cells) and off
    the fit. "best epoch = last" flags folds still improving when training stopped.

## Estimates (RTX 4090, bf16; priors until `bench smoke` writes calibration.json)

About 15.5 M cells to extract (14.1 M labelled plus unlabelled cells on the gene-expression slides).
`--dry-run` re-derives every number from the manifest and the calibration.

| Stage | GPU-hours | Disk |
|---|---|---|
| 0 inspect / darkspots / manifest | 0 (≈ 20–40 CPU-h, I/O bound) | < 5 GB |
| 1 extract | ≈ 173 + ≈ 13 slide overhead: UNI2 14 · Virchow2 13 · H-opt 23 · CONCH 22 · LEMON 2 · GenBio 54 · TIPSv2-L 29 (g/14 ≈ 100) · CellViT 17 | ≈ 790 GB if all kept: UNI2 95 · Virchow2 119 · H-opt 95 · CONCH 56 · LEMON 24 · GenBio 286 · TIPSv2-L 64 · CellViT 48 |
| 1 classify (8 models × 2 readouts × 3 schemes) | ≈ 13–40 (mostly loading) | < 5 GB |
| 1 gene expression (23 folds per model) | ≈ 74 (0.4 h per fold prior) | < 5 GB |
| 2a extract (3 new sizes on SPLIT + VANNAN) | ≈ 18 (UNI2) … 68 (GenBio) | 66–200 GB |
| 2b multicell | ≈ 2–15 | 10–35 GB |
| 2 classify | ≈ 3–6 | small |
| 3 scaling (UNI2, worst case: every trial runs 30 epochs) | ≈ 8.5: within linear 2.3 · cross linear 1.1 · cross MLP 5 | small |
| **Total** | **≈ 325–460** | peak ≈ 300–400 GB when deleting per model |

## Tests

```bash
python -m pytest tests/bench          # 44 tests, CPU, ~40 s (incl. the synthetic end-to-end run)
```

Covered:
- crop centring and central tokens for every (input size, patch) used;
- region reads vs direct reads, at native and resampled resolution;
- the dark-spot and L∞ filter;
- LPT packing (≤ 4/3 of optimal);
- Stage-3 subsets: deterministic, order-independent, min 1 cell per class; filled epochs, validation subsets
  (every slide × class, floor), 100 % run once; the scaling summary (seeds per donor, Stage-1 100 % point, fit);
- atomic writes and `is_valid`;
- fold definitions on the real registry (43 within, 5 cross, 9 + 14 gene-expression folds);
- the gate rules;
- the full CLI chain, with site build and resumability.

## Changes to shared code (backward compatible)

- `classifier_training/trainer.py`: `FoldData.z_stats`. This is an optional precomputed z-score fit, which
  avoids gathering every training row at once for cross-cohort folds.
- `deepspot_training/trainer.py`:
  - opt-in `restore_best_epoch` (off by default);
  - per-gene Spearman alongside Pearson.
- `deepspot_training/experiment.py`:
  - optional `data.embeddings_dir`;
  - `training.restore_best_epoch`;
  - Spearman columns in `per_gene_pearson.csv` and `results_summary.yaml`.
