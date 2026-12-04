#!/bin/bash -l
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
# Submit with: sbatch -A "$EPIC_ACCOUNT" scripts/run_probe_suite_hybrid.slurm
#SBATCH --job-name=m2-hyb-suite
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${VSC_DATA:-$HOME}/.cache}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export EPIC_PROJECT="${EPIC_PROJECT:-$PWD}"
export EPIC_WORK="${EPIC_WORK:?Set EPIC_WORK to the EPIC-KITCHENS workspace}"
export EPIC_TEAM="${EPIC_TEAM:-$EPIC_WORK/team}"

FEAT_DIR="$EPIC_WORK/team/features/vjepa21_vitl384_f16"
MANIFEST_DIR="manifests/hybrid-v3"
RESULTS_ROOT="$EPIC_WORK/team/results/member2_probe_hybrid"

module load Python/3.13.5-GCCcore-14.3.0

source "${EPIC_VENV:?Set EPIC_VENV to your Python virtualenv}/bin/activate"
cd "$EPIC_PROJECT"


for SEED in 42 1 2; do
    for MODE in mean_pool split_mean_mlp full_attn factorized; do
        python -X faulthandler scripts/train_probe.py \
          --manifest-dir "$MANIFEST_DIR" \
          --feature-dir "$FEAT_DIR" \
          --out-dir "$RESULTS_ROOT/AR_${MODE}_seed${SEED}" \
          --task AR --mode "$MODE" --epochs 20 --batch-size 256 --lr 3e-4 --num-workers 0 --seed "$SEED"
    done

    for MODE in mean_pool split_mean_mlp full_attn factorized_pred; do
        python -X faulthandler scripts/train_probe.py \
          --manifest-dir "$MANIFEST_DIR" \
          --feature-dir "$FEAT_DIR" \
          --out-dir "$RESULTS_ROOT/STA_${MODE}_seed${SEED}" \
          --task STA --mode "$MODE" --epochs 20 --batch-size 256 --lr 3e-4 --num-workers 0 --seed "$SEED"
    done
done
