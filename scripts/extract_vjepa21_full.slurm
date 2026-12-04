#!/bin/bash -l
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
# Submit with: sbatch -A "$EPIC_ACCOUNT" scripts/extract_vjepa21_full.slurm
#SBATCH --job-name=vjepa-ext
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${VSC_DATA:-$HOME}/.cache}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export EPIC_PROJECT="${EPIC_PROJECT:-$PWD}"
export EPIC_WORK="${EPIC_WORK:?Set EPIC_WORK to the EPIC-KITCHENS workspace}"
export EPIC_TEAM="${EPIC_TEAM:-$EPIC_WORK/team}"

VJEPA_REPO="${VJEPA_REPO:?Set VJEPA_REPO to the vjepa2 repository}"
CKPT="${VJEPA_CKPT:?Set VJEPA_CKPT to vjepa2_1_vitl_384.pt}"
OUT_DIR="$EPIC_WORK/team/features/vjepa21_vitl384_f16"

module load Python/3.13.5-GCCcore-14.3.0

source "${EPIC_VENV:?Set EPIC_VENV to your Python virtualenv}/bin/activate"
cd "$EPIC_PROJECT"


TEST_ARGS=()
if [[ -f "$EPIC_WORK/EPIC-KITCHENS/annotations/EPIC_100_test.csv" ]]; then
    TEST_ARGS=(--test-csv "$EPIC_WORK/EPIC-KITCHENS/annotations/EPIC_100_test.csv")
fi

echo "=== [Rank ${SLURM_ARRAY_TASK_ID}/8] Resuming V-JEPA 2.1 extraction on $(hostname) ==="
python -X faulthandler scripts/extract_vjepa21_tokens.py extract \
  --train-csv "$EPIC_WORK/EPIC-KITCHENS/annotations/EPIC_100_train.csv" \
  "${TEST_ARGS[@]}" \
  --video-root "$EPIC_WORK/EPIC-KITCHENS/videos_640x360" \
  --vjepa-repo "$VJEPA_REPO" \
  --ckpt "$CKPT" \
  --out-dir "$OUT_DIR" \
  --img-size 384 \
  --batch-size 32 \
  --rank "${SLURM_ARRAY_TASK_ID}" \
  --world-size 8 \
  --include-all-disk-videos \
  --device cuda

echo "=== [Rank ${SLURM_ARRAY_TASK_ID}/8] FINISHED ==="
