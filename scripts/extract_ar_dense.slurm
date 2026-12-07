#!/bin/bash -l
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
# Submit with: sbatch -A "$EPIC_ACCOUNT" --chdir="$(pwd -P)" scripts/extract_ar_dense.slurm
#SBATCH --job-name=m2-ar-dense-ex
#SBATCH --array=0-7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export EPIC_PROJECT="${EPIC_PROJECT:-$PWD}"
export EPIC_WORK="${EPIC_WORK:?Set EPIC_WORK}"
export AR_DENSE_DIR="${AR_DENSE_DIR:?Set AR_DENSE_DIR}"

module load Python/3.13.5-GCCcore-14.3.0
source "${EPIC_VENV:?Set EPIC_VENV}/bin/activate"
cd "$EPIC_PROJECT"

python scripts/extract_ar_dense.py extract \
  --train-csv "$EPIC_WORK/EPIC-KITCHENS/annotations/EPIC_100_train.csv" \
  --manifest-dir "manifests/hybrid-v3" \
  --video-root "$EPIC_WORK/EPIC-KITCHENS/videos_640x360" \
  --vjepa-repo "${VJEPA_REPO:?Set VJEPA_REPO}" \
  --ckpt "${VJEPA_CKPT:?Set VJEPA_CKPT}" \
  --out-dir "$AR_DENSE_DIR" \
  --img-size 384 \
  --batch-size 16 \
  --rank "$SLURM_ARRAY_TASK_ID" \
  --world-size 8 \
  --device cuda
