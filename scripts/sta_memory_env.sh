# Shared setup for the STA memory Slurm jobs (Member 3). Sourced, not run.
# Set EPIC_TEAM (the shared team folder: features/, cache/, results/, manifests/) once in ~/.bashrc,
#   export EPIC_TEAM=<team scratch folder>/epic-kitchens/team
# or EPIC_WORK, in which case EPIC_TEAM defaults to $EPIC_WORK/team (as in Member 2's scripts).
export EPIC_PROJECT="${EPIC_PROJECT:-${VSC_DATA:?VSC_DATA is not set}/epic-kitchens}"
export EPIC_TEAM="${EPIC_TEAM:-${EPIC_WORK:+$EPIC_WORK/team}}"
: "${EPIC_TEAM:?Set EPIC_TEAM (shared team folder) or EPIC_WORK in ~/.bashrc, see scripts/sta_memory_env.sh}"
export EPIC_FEATURES="${EPIC_FEATURES:-$EPIC_TEAM/features/vjepa21_vitl384_f16}"
# Team split (Member 1's hybrid-v3) and Member 2's probe trained on it (seed 42). The probe, its probe
# steps and the manifests must come from the same split: train_sta_memory.py refuses a probe trained on
# another split (a split_seed42 probe has seen most videos of hybrid-v3's unseen participants).
# Legacy split_seed42 runs: EPIC_MANIFESTS=$EPIC_TEAM/manifests/split_seed42,
# EPIC_PROBE_CKPT=$EPIC_TEAM/results/member2_probe_full/STA_factorized/best.pt,
# EPIC_PROBE_STEPS=$EPIC_TEAM/cache/probe_steps/vjepa21_vitl384_f16 (all three together).
export EPIC_MANIFESTS="${EPIC_MANIFESTS:-$EPIC_TEAM/manifests/hybrid-v3}"
export EPIC_PROBE_CKPT="${EPIC_PROBE_CKPT:-$EPIC_TEAM/results/member2_probe_hybrid/STA_factorized_seed42/best.pt}"
# Member 2's probe over every bank clip (scripts/precompute_probe_steps.slurm), for --step-features
export EPIC_PROBE_STEPS="${EPIC_PROBE_STEPS:-$EPIC_TEAM/cache/probe_steps/hybrid-v3_seed42}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
[[ -f "$EPIC_MANIFESTS/train_sta.jsonl" ]] || EPIC_MANIFESTS="$PWD/manifests/$(basename "$EPIC_MANIFESTS")"  # repo copy
for need in "$EPIC_FEATURES/bank_tokens.npy" "$EPIC_FEATURES/events_index.csv" "$EPIC_MANIFESTS/train_sta.jsonl"; do
    [[ -r "$need" ]] || { echo "Missing $need (check EPIC_FEATURES / EPIC_MANIFESTS)"; exit 1; }
done
if [[ -n "${EPIC_GPU_ENV:-}" ]]; then
    source "$EPIC_GPU_ENV/bin/activate"            # optional CUDA environment for GPU partitions
else
    module load Python/3.13.1-GCCcore-14.2.0       # the data environment from check_data.slurm (CPU)
    source "$EPIC_PROJECT/envs/epic-data-20261009/bin/activate"
fi
# CPU threads: the training script uses the cores Slurm gave this job (minus data workers).
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
STA_TEST_ARGS=()
if [[ -f "$EPIC_PROJECT/annotations/EPIC_100_test.csv" ]]; then
    STA_TEST_ARGS=(--test-csv "$EPIC_PROJECT/annotations/EPIC_100_test.csv")
fi
# The probe starts from Member 2's checkpoint and stays FROZEN by default: training it further
# overfits (first full run: best 7.86 at epoch 0, then down to 6.8), while a frozen probe lets
# the memory improve on it. sbatch --export=ALL,EPIC_TRAIN_PRESENT=1 keeps it trainable.
STA_INIT_ARGS=()
if [[ -f "$EPIC_PROBE_CKPT" ]]; then
    STA_INIT_ARGS=(--present-init "$EPIC_PROBE_CKPT")
    [[ "${EPIC_TRAIN_PRESENT:-0}" == "1" ]] || STA_INIT_ARGS+=(--freeze-present)
else
    echo "NOTE: $EPIC_PROBE_CKPT not found; the present probe is trained from scratch."
fi
sta_run_done() {   # sta_run_done OUT [train_sta_memory.py arguments...]: finished, and not older than its
    local out="$1"; shift   # --memory-init (a redone stage 1 makes the stage-2 run stale)
    [[ -f "$out/metrics.json" ]] && grep -q '"best_val":' "$out/metrics.json" || return 1
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == "--memory-init" && -n "${2:-}" && "$2" -nt "$out/metrics.json" ]]; then
            echo "$out is older than its --memory-init $2 (stage 1 was redone): rerunning"; return 1
        fi
        shift
    done
}
python -c "import torch, numpy; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
