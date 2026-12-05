#!/bin/bash
# UMAPs of the Stage-1 embeddings by cohort, cell type and tissue (CPU only). Submit from the repo root:
#   sbatch scripts/cluster/umap.sbatch                                  # every model with complete Stage-1 files
#   sbatch scripts/cluster/umap.sbatch --models uni2 tipsv2 --readouts cls
#   sbatch scripts/cluster/umap.sbatch --per-slide 2000 --formats png pdf
# Any `bench umap` option passes through (bench umap -h). Check first what will be computed:
#   bench umap --dry-run
#
# Same 1000 labelled cells per slide for every model (~98k cells); per (model, readout): z-score -> PCA 50 -> UMAP,
# 4 side by side. UMAPs already saved are reused (a rerun only redraws), and kept for models whose embeddings
# you have deleted since. Figures: $BENCH_ROOT/analysis/umap/figures/
#   by_cohort__cls.png  by_cell_type__cls.png  by_tissue__cls.png  (+ __central): rows = models
#   models/<model>__<readout>.png: one model, all three
#SBATCH --job-name=bench-umap
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=./bench_umap_%j.out.txt
#SBATCH --error=./bench_umap_%j.err.txt

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/cluster/bench_env.sh || exit 1
set -eo pipefail
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) args: $*"
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_$SLURM_JOB_ID"     # numba's default cache sits next to the package

bench umap --workers "$(( ${SLURM_CPUS_PER_TASK:-8} / 2 ))" "$@"
echo "end=$(date -Is)"
