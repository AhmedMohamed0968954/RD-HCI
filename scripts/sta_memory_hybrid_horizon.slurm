#!/bin/bash -l
#SBATCH --job-name=sta-memory-horizon
#SBATCH --clusters=wice
#SBATCH --partition=batch_icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=03:00:00
#SBATCH --array=0-2

# Member 3: history-length ablation on the team split (hybrid-v3), same setting as the main row
# decoupled_S16_seed<s>_psteps_warm_frozenmem of scripts/sta_memory_hybrid.slurm (5.13 +- 0.04),
# only S changes. Each array task runs both stages (memory only, then frozen memory on the frozen probe).
#   0  S = 4    decoupled_S4_seed<s>_psteps_{memonly,warm_frozenmem}
#   1  S = 8    decoupled_S8_seed<s>_psteps_{memonly,warm_frozenmem}
#   2  S = 30   decoupled_S30_seed<s>_psteps_{memonly,warm_frozenmem}
# S = 16 is the existing row. Needs the probe steps written by sta_memory_hybrid.slurm (step 0) for the
# same seed; it does not recompute them. Paths match sta_memory_hybrid.slurm, NOT the split_seed42
# defaults of sta_memory_env.sh (a split_seed42 probe on hybrid-v3 val would inflate the scores).
#   for s in 42 1 2; do sbatch -A "$EPIC_ACCOUNT" -o "$EPIC_PROJECT/logs/sta-horizon-%A_%a.out" scripts/sta_memory_hybrid_horizon.slurm $s; done
# Then: python scripts/sta_memory_summary.py --runs-dir "$EPIC_TEAM/results/sta_memory_hybrid-v3" (compute node).
set -euo pipefail
SEED="${1:-42}"
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "seed must be an integer, got '$SEED'"; exit 1; }
TASK="${SLURM_ARRAY_TASK_ID:-0}"
case "$TASK" in
    0) S=4 ;;
    1) S=8 ;;
    2) S=30 ;;
    *) echo "unknown array task $TASK"; exit 1 ;;
esac
source scripts/sta_memory_env.sh
SPLIT="${STA_SPLIT:-hybrid-v3}"
MANIFESTS="${STA_MANIFESTS:-$EPIC_TEAM/manifests/$SPLIT}"
[[ -f "$MANIFESTS/train_sta.jsonl" ]] || MANIFESTS="$PWD/manifests/$SPLIT"     # Member 1's copy in the repo
STEPS="${STA_PROBE_STEPS_ROOT:-$EPIC_TEAM/cache/probe_steps}/${SPLIT}_seed${SEED}"
RESULTS="${STA_RESULTS:-$EPIC_TEAM/results/sta_memory_$SPLIT}"
for need in "$MANIFESTS/train_sta.jsonl" "$MANIFESTS/test_sta.jsonl" "$STEPS/meta.json"; do
    [[ -r "$need" ]] || { echo "Missing $need (run scripts/sta_memory_hybrid.slurm $SEED first)"; exit 1; }
done
echo "split $SPLIT ($MANIFESTS), S $S, steps $STEPS, results $RESULTS"

run() {   # same restart rules as sta_memory_hybrid.slurm
    local name="$1"; shift
    local out="$RESULTS/$name"
    echo "=== run $name ($(date +%H:%M))"
    if [[ -f "$out/metrics.json" ]] && grep -q '"best_val":' "$out/metrics.json"; then
        echo "already done: $out"; return 0
    fi
    if [[ -d "$out" && -n "$(find "$out" -type f -mmin -20 -print -quit)" ]]; then
        echo "$out was updated in the last 20 min (another job running it?); stopping"; exit 1
    fi
    rm -rf "$out"
    python scripts/train_sta_memory.py --manifest-dir "$MANIFESTS" --step-features "$STEPS" \
        --num-workers 4 --mode decoupled --steps "$S" --seed "$SEED" "$@" --out-dir "$out"
}

B="decoupled_S${S}_seed${SEED}_psteps"
run "${B}_memonly" --present-encoder none
run "${B}_warm_frozenmem" --present-encoder cached --memory-init "$RESULTS/${B}_memonly/best.pt" --freeze-memory
echo "=== done ($(date +%H:%M))"
