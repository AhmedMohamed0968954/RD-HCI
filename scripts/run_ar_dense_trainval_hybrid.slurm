#!/bin/bash -l
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
# Submit with: sbatch -A "$EPIC_ACCOUNT" --chdir="$(pwd -P)" scripts/run_ar_dense_trainval_hybrid.slurm
#SBATCH --job-name=m2-ar-dense-tv
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${VSC_DATA:-$HOME}/.cache}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export EPIC_PROJECT="${EPIC_PROJECT:-$PWD}"
export AR_DENSE_DIR="${AR_DENSE_DIR:?Set AR_DENSE_DIR to the 152-token AR feature directory}"
export AR_DENSE_RES="${AR_DENSE_RES:?Set AR_DENSE_RES to the 152-token AR results directory}"

MANIFEST_DIR="manifests/hybrid-v3"

module load Python/3.13.5-GCCcore-14.3.0
source "${EPIC_VENV:?Set EPIC_VENV to your Python virtualenv}/bin/activate"
cd "$EPIC_PROJECT"

for MODE in factorized full_attn; do
    for SEED in 42 1 2; do
        SRC="$AR_DENSE_RES/AR_dense152_${MODE}_seed${SEED}"
        OUT="$AR_DENSE_RES/AR_dense152_${MODE}_trainval_seed${SEED}"
        if [[ -f "$OUT/best.pt" ]]; then echo "already done: $OUT"; continue; fi
        EPOCH=$(python -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['epoch'])" "$SRC/best.pt")
        EPOCHS=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['epochs'])" "$SRC/config.json")
        echo "=== AR dense-152 $MODE seed $SEED: train + validation, $EPOCH of $EPOCHS epochs ($(date +%H:%M)) ==="
        python -X faulthandler scripts/train_probe.py \
          --manifest-dir "$MANIFEST_DIR" --feature-dir "$AR_DENSE_DIR" --out-dir "$OUT" \
          --task AR --mode "$MODE" --epochs "$EPOCHS" --stop-after "$EPOCH" \
          --batch-size 256 --lr 3e-4 --num-workers 0 --seed "$SEED" --train-on-val
    done
done
echo "=== done ($(date +%H:%M)) ==="
