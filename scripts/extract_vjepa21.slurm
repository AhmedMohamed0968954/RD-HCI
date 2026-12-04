#!/bin/bash -l
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
# Submit with: sbatch -A "$EPIC_ACCOUNT" scripts/extract_vjepa21.slurm
#SBATCH --job-name=vjepa-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

export EPIC_PROJECT="${EPIC_PROJECT:-$PWD}"
export EPIC_WORK="${EPIC_WORK:?Set EPIC_WORK to the EPIC-KITCHENS workspace}"
export EPIC_TEAM="${EPIC_TEAM:-$EPIC_WORK/team}"
VJEPA_REPO="${VJEPA_REPO:?Set VJEPA_REPO to the vjepa2 repository}"
CKPT="${VJEPA_CKPT:?Set VJEPA_CKPT to vjepa2_1_vitl_384.pt}"
OUT_DIR="$EPIC_WORK/team/features/vjepa21-smoke-${SLURM_JOB_ID}"

cd "$EPIC_PROJECT"
module load Python/3.13.5-GCCcore-14.3.0
source "${EPIC_VENV:?Set EPIC_VENV to your Python virtualenv}/bin/activate"

test -r "$EPIC_WORK/EPIC-KITCHENS/annotations/EPIC_100_train.csv"
test -d "$EPIC_WORK/EPIC-KITCHENS/videos_640x360"
test -r "$CKPT"
test -d "$VJEPA_REPO"
mkdir -p "$OUT_DIR"

python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"

python scripts/extract_vjepa21_tokens.py extract \
  --train-csv "$EPIC_WORK/EPIC-KITCHENS/annotations/EPIC_100_train.csv" \
  --video-root "$EPIC_WORK/EPIC-KITCHENS/videos_640x360" \
  --vjepa-repo "$VJEPA_REPO" \
  --ckpt "$CKPT" \
  --out-dir "$OUT_DIR" \
  --img-size 384 \
  --batch-size 1 \
  --rank 0 \
  --world-size 1 \
  --max-videos 2 \
  --device cuda

python scripts/extract_vjepa21_tokens.py consolidate --out-dir "$OUT_DIR" --img-size 384
echo "VJEPA_SMOKE_COMPLETE: $OUT_DIR"
