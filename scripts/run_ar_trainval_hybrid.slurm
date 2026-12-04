#!/bin/bash -l
#SBATCH --clusters=mindwell
#SBATCH --partition=gpu_b200
# Submit with: sbatch -A "$EPIC_ACCOUNT" scripts/run_ar_trainval_hybrid.slurm
#SBATCH --job-name=m2-ar-trainval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out

# Final AR probes for the submission: the hybrid-v3 runs used for the AR ensemble (factorized and full_attn,
# seeds 42 / 1 / 2), retrained on train + validation events (the three held-out participants included) for
# the epoch each run selected on validation, with the same 20-epoch schedule. No validation set is left, so
# these models are not scored locally; the calibration tuned on the validation runs is reused. Output:
# $EPIC_TEAM/results/member2_probe_hybrid/AR_<mode>_trainval_seed<s>/best.pt (package with --ar-runs).

set -euo pipefail

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${VSC_DATA:-$HOME}/.cache}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export EPIC_PROJECT="${EPIC_PROJECT:-$PWD}"
export EPIC_WORK="${EPIC_WORK:?Set EPIC_WORK to the EPIC-KITCHENS workspace}"
export EPIC_TEAM="${EPIC_TEAM:-$EPIC_WORK/team}"

FEAT_DIR="$EPIC_TEAM/features/vjepa21_vitl384_f16"
MANIFEST_DIR="manifests/hybrid-v3"
RESULTS_ROOT="$EPIC_TEAM/results/member2_probe_hybrid"

module load Python/3.13.5-GCCcore-14.3.0
source "${EPIC_VENV:?Set EPIC_VENV to your Python virtualenv}/bin/activate"
cd "$EPIC_PROJECT"

for MODE in factorized full_attn; do
    for SEED in 42 1 2; do
        SRC="$RESULTS_ROOT/AR_${MODE}_seed${SEED}"
        OUT="$RESULTS_ROOT/AR_${MODE}_trainval_seed${SEED}"
        if [[ -f "$OUT/best.pt" ]]; then echo "already done: $OUT"; continue; fi
        EPOCH=$(python -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['epoch'])" "$SRC/best.pt")
        EPOCHS=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['epochs'])" "$SRC/config.json")
        echo "=== AR $MODE seed $SEED: train + validation, $EPOCH of $EPOCHS epochs ($(date +%H:%M))"
        python -X faulthandler scripts/train_probe.py \
          --manifest-dir "$MANIFEST_DIR" --feature-dir "$FEAT_DIR" --out-dir "$OUT" \
          --task AR --mode "$MODE" --epochs "$EPOCHS" --stop-after "$EPOCH" \
          --batch-size 256 --lr 3e-4 --num-workers 0 --seed "$SEED" --train-on-val
    done
done
echo "=== done ($(date +%H:%M))"
