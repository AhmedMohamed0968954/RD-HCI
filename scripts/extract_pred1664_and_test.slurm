#!/bin/bash -l
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
# Submit with: sbatch -A "$EPIC_ACCOUNT" scripts/extract_pred1664_and_test.slurm
#SBATCH --job-name=vjepa-p1664-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --array=0-7
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${VSC_DATA:-$HOME}/.cache}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export EPIC_PROJECT="${EPIC_PROJECT:-$PWD}"
export EPIC_WORK="${EPIC_WORK:?Set EPIC_WORK to the EPIC-KITCHENS workspace}"
export EPIC_TEAM="${EPIC_TEAM:-$EPIC_WORK/team}"

module load Python/3.13.5-GCCcore-14.3.0

source "${EPIC_VENV:?Set EPIC_VENV to your Python virtualenv}/bin/activate"
cd "$EPIC_PROJECT"


python -X faulthandler scripts/extract_pred1664_and_test.py extract \
  --manifest-dir "manifests/hybrid-v3" \
  --video-root "$EPIC_WORK/EPIC-KITCHENS/videos_640x360" \
  --vjepa-repo "${VJEPA_REPO:?Set VJEPA_REPO}" \
  --ckpt "${VJEPA_CKPT:?Set VJEPA_CKPT}" \
  --out-dir "$EPIC_WORK/team/features/vjepa21_vitl384_f16" \
  --img-size 384 \
  --batch-size 32 \
  --rank "${SLURM_ARRAY_TASK_ID}" \
  --world-size 8 \
  --device cuda
