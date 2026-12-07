#!/bin/bash -l
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
#SBATCH --job-name=m2-ar-dense-val
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export EPIC_PROJECT="${EPIC_PROJECT:-$PWD}"
export EPIC_WORK="${EPIC_WORK:?Set EPIC_WORK}"
export EPIC_TEAM="${EPIC_TEAM:-$EPIC_WORK/team}"
export AR_DENSE_DIR="${AR_DENSE_DIR:?Set AR_DENSE_DIR}"
export AR_DENSE_RES="${AR_DENSE_RES:?Set AR_DENSE_RES}"

module load Python/3.13.5-GCCcore-14.3.0
source "${EPIC_VENV:?Set EPIC_VENV}/bin/activate"
cd "$EPIC_PROJECT"

# 1. Re-extract only the missing shards (skips existing .npz), then consolidate
if [[ ! -f "$AR_DENSE_DIR/meta.json" ]]; then
  python scripts/extract_ar_dense.py extract \
    --train-csv "$EPIC_WORK/EPIC-KITCHENS/annotations/EPIC_100_train.csv" \
    --manifest-dir "manifests/hybrid-v3" \
    --video-root "$EPIC_WORK/EPIC-KITCHENS/videos_640x360" \
    --vjepa-repo "${VJEPA_REPO:?Set VJEPA_REPO}" \
    --ckpt "${VJEPA_CKPT:?Set VJEPA_CKPT}" \
    --out-dir "$AR_DENSE_DIR" \
    --img-size 384 --batch-size 16 --rank 0 --world-size 1 --device cuda

  python scripts/extract_ar_dense.py consolidate \
    --ref-feature-dir "$EPIC_TEAM/features/vjepa21_vitl384_f16" \
    --out-dir "$AR_DENSE_DIR"
  rm -rf "$AR_DENSE_DIR/shards_ar_dense"
fi

# 2. 3-seed hybrid-v3 validation ablation (factorized + full_attn)
for MODE in factorized full_attn; do
  for SEED in 42 1 2; do
    OUT="$AR_DENSE_RES/AR_dense152_${MODE}_seed${SEED}"
    if [[ -f "$OUT/best.pt" ]]; then echo "already done: $OUT"; continue; fi
    echo "=== AR dense-152 $MODE seed $SEED ($(date +%H:%M)) ==="
    python -X faulthandler scripts/train_probe.py \
      --manifest-dir "manifests/hybrid-v3" \
      --feature-dir "$AR_DENSE_DIR" \
      --out-dir "$OUT" \
      --task AR --mode "$MODE" \
      --epochs 20 --batch-size 256 --lr 3e-4 --num-workers 0 --seed "$SEED"
  done
done
echo "=== ALL AR DENSE-152 VAL RUNS DONE ($(date +%H:%M)) ==="
