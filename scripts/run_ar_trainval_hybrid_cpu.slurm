#!/bin/bash -l
#SBATCH --clusters=wice
#SBATCH --partition=batch_icelake
#SBATCH --job-name=ar-trainval-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=06:00:00
#SBATCH --array=0-5

# CPU version of scripts/run_ar_trainval_hybrid.slurm (same models, same settings), one array task per
# model: 0-2 factorized seeds 42 / 1 / 2, 3-5 full_attn seeds 42 / 1 / 2. Uses the data environment of
# scripts/sta_memory_env.sh (no GPU needed).
#   sbatch -A "$EPIC_ACCOUNT" -o "$EPIC_PROJECT/logs/ar-trainval-%A_%a.out" scripts/run_ar_trainval_hybrid_cpu.slurm
set -euo pipefail
source scripts/sta_memory_env.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-18}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
MODES=(factorized factorized factorized full_attn full_attn full_attn)
SEEDS=(42 1 2 42 1 2)
MODE="${MODES[$TASK]}"; SEED="${SEEDS[$TASK]}"
RESULTS_ROOT="$EPIC_TEAM/results/member2_probe_hybrid"
SRC="$RESULTS_ROOT/AR_${MODE}_seed${SEED}"
OUT="$RESULTS_ROOT/AR_${MODE}_trainval_seed${SEED}"
if [[ -f "$OUT/best.pt" ]]; then echo "already done: $OUT"; exit 0; fi
EPOCH=$(python -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['epoch'])" "$SRC/best.pt")
EPOCHS=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['epochs'])" "$SRC/config.json")
echo "=== AR $MODE seed $SEED: train + validation, $EPOCH of $EPOCHS epochs ($(date +%H:%M))"
python scripts/train_probe.py \
  --manifest-dir manifests/hybrid-v3 --feature-dir "$EPIC_TEAM/features/vjepa21_vitl384_f16" --out-dir "$OUT" \
  --task AR --mode "$MODE" --epochs "$EPOCHS" --stop-after "$EPOCH" \
  --batch-size 256 --lr 3e-4 --num-workers 0 --seed "$SEED" --train-on-val
echo "=== done ($(date +%H:%M))"
