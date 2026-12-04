# STA memory (Member 3): interface, model and how to run it

The STA model is **Member 2's factorized probe on the present clip + an AGA memory over the
last S seconds**. The probe (initialised from Member 2's STA checkpoint) gives the base
prediction; the memory retrieves relevant past seconds and adds a correction, so every result
is directly "probe alone" vs "probe + memory". In the final model (docs/MEMBER4_HYBRID_RESULTS.md)
this memory is the history branch of Member 4's three-way gate.

**Final numbers on the team split: [Results on hybrid-v3](#results-on-the-team-split-hybrid-v3).**
Results marked split_seed42 come from the earlier random video split and are not comparable.

## Inputs this module reads

**Events** — `epic_starter.data.events.Event` (narration_id, participant_id, video_id,
start, stop, sta_cutoff = start − 1, verb, noun), from the shared manifests
(`$EPIC_TEAM/manifests/hybrid-v3`, Member 1's team split, or the repository copy in `manifests/`)
or a CSV.

**Features (Member 2)** — `$EPIC_TEAM/features/vjepa21_vitl384_f16/` (V-JEPA 2.1 ViT-L/384,
24 tokens × 1024 per clip, bank stride 1 s):

| file | content |
|---|---|
| `bank_tokens.npy` + `bank_index.csv` | dense memory bank, all 700 videos (`video_id, t_end_s, row`) |
| `sta_obs_tokens.npy` + `events_index.csv` | exact clip ending at each event's STA cutoff (`sta_clip_end_s`, `sta_use_prior`) |
| `meta.json` | provenance; `bank_stride_s` is checked against the memory stride |

Checks on read: an STA clip ending after the cutoff raises an error; a legacy ambiguous
`clip_end_s` column is rejected (MEMBER4_FORMAT_CONTRACT.md); bank rows with `t_end_s = -1`
(undecodable) or a repeated end time (video end) are skipped and counted; events with
`sta_use_prior = True` never use their zero block.

**Probe checkpoint (Member 2)** — `$EPIC_TEAM/results/member2_probe_hybrid/STA_factorized_seed<s>/best.pt`
(one per seed; memory seed s uses probe seed s). The probe, its probe steps and the manifests must
come from the same split: `train_sta_memory.py` reads the split from the `config.json` next to each
probe checkpoint (`--present-init`, `--future-init`, the probe of `--step-features`) and refuses a
mismatch (a split_seed42 probe has seen most videos of hybrid-v3's unseen participants). It also
refuses training events from the split's unseen participants (`summary.json`).

## What the loader guarantees (`epic_starter/memory/history.py`)

- Memory steps `tau_k = cutoff − (S − k)·stride`, k = 1..S; the last step is the cutoff.
- Each step takes the latest bank clip ending **at or before** `tau_k` (snap down), so no step
  reads video after its own time or the cutoff; `build_history` raises if it would.
- Steps before the video start, without a clip, or with a clip older than `tolerance`
  (= stride) are masked and contribute nothing. Events with no valid step get `use_prior`
  (training prior scores).
- **Present clip** (all 24 tokens, for the probe): the exact STA clip when it was extracted,
  otherwise the bank clip used for the last step (ends ≤ 1 s before the cutoff). Hidden-test
  events therefore always get a legal present clip, even without extracted STA clips.
- Auxiliary step labels: the first action starting in `[tau + 0.5, tau + 2.5]` s, training only.
- The bank is token-averaged once for the memory (`[M,24,D] → [M,1,D]`, ~0.7 GB in RAM, cached
  in `$EPIC_TEAM/cache/<version>/`, keyed by the source file so regenerated features are never
  mixed with an old cache). The present clip keeps all 24 tokens.

## Model (`epic_starter/models/aga.py`)

- Memory: AGA attention whose queries/keys are the model's own detached verb/noun predictions
  (EMA query, α = 0.8) and whose values are the past steps' features.
  `--mode single` (one memory over the 397-dim verb+noun prediction) or `decoupled`
  (separate verb and noun memories).
- Present: `--present-encoder probe` (default, Member 2's `FactorizedAttentiveProbe`, separate
  verb/noun embeddings) or `mean` (ablation: the memory's own last-step token mean).
- Fusion: per field a 2-way gate (history vs present), or Member 4's three-way gate
  (`--fusion three_way`). Its future branch reads the V-JEPA predictor tokens of the exact STA
  clip (`--future-encoder mean|probe`, see docs/MEMBER4_PREDICTOR_GATE.md); `--branches` keeps
  only some gate branches for ablations.
- With the probe, output = probe logits + memory correction (zero-initialised): with
  `--present-init` the model starts exactly at Member 2's probe score. Every run is scored once
  before training (`init` in `metrics.json`); for these runs that is the probe alone in this
  same pipeline, and the report prints it as the baseline row (one per seed). The Slurm jobs also
  **freeze** the probe (`--freeze-present`). Decoupled S = 16, split_seed42 (val action MT5R;
  probe alone 7.63):

  | probe | best | epochs after the best | early stop |
  |---|---|---|---|
  | trainable | 7.86 (epoch 0) | falls to 6.6–7.1 (overfits) | epoch 8 |
  | frozen | **8.20** (epoch 2) | stays at 7.75–8.04 | epoch 10 |

  `sbatch --export=ALL,EPIC_TRAIN_PRESENT=1 ...` keeps it trainable (wICE jobs do not receive
  variables set only on the command line, hence `--export`).
- `model.encode(...)` returns `verb_history`, `noun_history`, `verb_present`, `noun_present`
  (`[B, d]`), `history_available`, `present_available` — the inputs of Member 4's gate.
- Loss: cross-entropy with label smoothing 0.1 (as Member 2) + 0.5 × auxiliary step loss; no
  class reweighting by default, so Member 1's post-hoc logit adjustment stays valid.

## Member 1 integration (works before and after `member1-split-eval` is merged)

- **Split:** any manifest folder in the `prepare` / `prepare-hybrid` JSONL format. The default
  (`scripts/sta_memory_env.sh`) is the team split `hybrid-v3` with Member 2's hybrid probe; for the
  legacy split_seed42 runs set `EPIC_MANIFESTS`, `EPIC_PROBE_CKPT` and `EPIC_PROBE_STEPS` together
  (see the header of `sta_memory_env.sh`).
- **Cold start:** events without frames get Member 1's `cold_start_prior.json` when the split
  folder has it (training actions in the first 5 s), else the training class prior. They are
  flagged `use_prior` in `val_outputs.npz` / `test_outputs.npz`, so Member 1 can recalibrate them.
- **Official numbers:** at the end of each run, `epic_metrics.evaluate_breakdown` (overall / seen /
  unseen / tail, tail classes from `tail_classes.json`) is printed and saved as
  `best_val_breakdown` in `metrics.json`; the report's Unseen / Tail columns use it. Per-epoch
  model selection uses Overall Action MT5R (same as Member 2), on the same validation set that is
  reported (see the caveats below the results).
- **Leakage cross-check:** a test checks that this loader and Member 1's `leakage.history_rows`
  pick exactly the same bank clips (skipped until Member 1's branch is merged).

## Run (CPU, the data environment from `check_data.slurm`; no GPU needed)

Set `EPIC_TEAM` (the shared team folder) once in `~/.bashrc`; the other paths default to folders inside it (`scripts/sta_memory_env.sh`). Submit
from the repository root:

```bash
# 1) one run (also builds the pooled bank cache, a few minutes the first time)
sbatch -A "$EPIC_ACCOUNT" -o "$EPIC_PROJECT/logs/sta-memory-%j.out" scripts/train_sta_memory.slurm \
       --mode decoupled --steps 16
# 2) the ablation (11 runs, 3 at a time): see the header of the script for the rows
sbatch -A "$EPIC_ACCOUNT" -o "$EPIC_PROJECT/logs/sta-ablation-%A_%a.out" scripts/sta_memory_ablation.slurm
sbatch --array=4-7%3 -A "$EPIC_ACCOUNT" -o "$EPIC_PROJECT/logs/sta-ablation-%A_%a.out" \
       scripts/sta_memory_ablation.slurm 1      # extra seed (argument, default 42) for error bars
# 3) report material (tables always; figures where matplotlib is installed)
python scripts/report_sta_memory.py --runs-dir "$EPIC_TEAM/results/sta_memory" --out-dir report_sta
```

### Memory pre-training (gate collapse, plan item 5)

With a memory trained from scratch, the gates hand everything to the frozen probe within the first
epochs (AGA gate ~0.07 for the history, three-way gate ≥ 0.98 on the present,
docs/MEMBER4_GATE_ABLATION.md): the memory starts as noise while the probe has already converged.
Pre-training gives the memory a head start:

1. **Stage 1, memory only** (`--present-encoder none`): no probe and no gate. The verb/noun heads
   read the retrieved history `h` directly, so the STA action has to be predicted from the past
   steps' features (the query still sees the model's own prediction for the last step, as in AGA).
   The auxiliary per-step loss is unchanged.
2. **Stage 2, warm start** (`--memory-init <stage 1>/best.pt`): the usual model with Member 2's
   frozen probe; the memory part (`fx`, `aux_verb` / `aux_noun`, `mem_v` / `mem_n`) is loaded
   from stage 1, the gate and the correction head start fresh (correction = 0, so the score
   before training is still the probe alone). `--freeze-memory` keeps the loaded memory fixed.
   Works with both gates (`--fusion aga` and `three_way`).

```bash
# one job per seed: stage 1, then the stage-2 rows (see the script header for the comparisons)
for s in 42 1 2; do
  sbatch -A "$EPIC_ACCOUNT" -o "$EPIC_PROJECT/logs/sta-pretrain-%j.out" scripts/sta_memory_pretrain.slurm $s
done
python scripts/member4_gate_summary.py --runs-dir "$EPIC_TEAM/results/sta_memory" \
       --out "$EPIC_TEAM/results/sta_memory_pretrain.md"    # pre-trained rows next to the scratch rows
```

What answers the question: `_3way_warm` against `_3way_P` (history off) with the same seed, and
the gate weights for history. Pre-trained runs get their own rows in both report scripts
(`memory` column; `[memory pre-trained]` labels), so they are never averaged with scratch runs.

First results (split_seed42, 3 seeds): AGA gate 8.09 → **8.28 ± 0.11** with the pre-trained memory
(8.27 frozen), history share of the gate 0.09 → ~0.5; three-way H+P 8.00 → 8.18 (noun gate then
selects the history, 0.99). On the team split the same effect holds (history 0.18 / 0.30 from
scratch → 0.47 / 0.64 pre-trained), see the results below.

### Probe outputs as memory steps (`--step-features`)

The memory summarised each past second by its token mean, while the present clip goes through
Member 2's probe. Since that probe is frozen, `scripts/precompute_probe_steps.slurm` runs it once over
all 360k bank clips and the STA clips (`epic_starter/memory/probe_steps.py`, ~1.8 GB, same rows and
times as the feature folder). With `--step-features "$EPIC_PROBE_STEPS"` each memory step is then
Member 2's probe on that second's clip: the verb memory's **values** are the probe's verb embeddings
and its **keys** the probe's verb probabilities (AGA's "the model's own predictions" with the strong
model), likewise for nouns; the auxiliary heads stay as a training signal. Training reads the stored
rows, so it is as fast as before. The run refuses step features computed from another feature bank or
with another probe than `--present-init` (regenerate after Member 2 retrains the probe).

```bash
J=$(sbatch --parsable -A "$EPIC_ACCOUNT" -o "$EPIC_PROJECT/logs/probe-steps-%j.out" scripts/precompute_probe_steps.slurm)
for s in 42 1 2; do
  sbatch --dependency=afterok:${J%%;*} -A "$EPIC_ACCOUNT" -o "$EPIC_PROJECT/logs/sta-pretrain-%j.out" \
         scripts/sta_memory_pretrain.slurm $s probe
done
```

Run names get `_psteps` (e.g. `decoupled_S16_seed42_psteps_warm`); `decoupled_S16_seed<N>_psteps` is the
memory from scratch on probe steps, which separates the effect of the steps from pre-training. Caveat:
the probe was trained on the training events, so its predictions (keys) are more confident on training
clips than on validation clips; the present branch has the same property.

Results (split_seed42, 3 seeds): memory only 4.28 → 7.46 with probe steps; best row **probe steps,
pre-trained, frozen: 8.42 ± 0.02** (fine-tuned 8.37 ± 0.23 overfits; from scratch 8.18).

Follow-ups on that configuration (split_seed42), `scripts/sta_memory_next.slurm <seed>` (array of 5, both stages each):
S = 8 / 30 / 60, `--no-anchor` (test-like; its test predictions are the submission) and the
plain-attention baseline `--step-keys features` (keys and query from the probe's embeddings instead of
its predictions, nothing else changed). One row per configuration, mean ± sd over seeds and gate
weights: `scripts/sta_memory_summary.py --runs-dir "$EPIC_TEAM/results/sta_memory" [--match psteps]`
(on a compute node; see its header).

### Team split (hybrid-v3)

`scripts/sta_memory_hybrid.slurm <seed>`: probe steps of Member 2's `STA_factorized_seed<s>`
(including the hidden-test STA clips from Member 2's `*_test` files), then stage 1, the frozen stage-2
AGA row, the present-only control, the scratch memory and the plain-attention baseline. Paths match
`member4_gate_fix.slurm` (`$EPIC_TEAM/cache/probe_steps/hybrid-v3_seed<s>`,
`$EPIC_TEAM/results/sta_memory_hybrid-v3`). `--present-encoder cached` reads the frozen probe's stored
outputs for the present clip from the last memory step instead of running the probe again (same result,
see `test_cached_present_equals_frozen_probe_and_reads_test_clips`); with it the run needs only the
probe-steps folder (~2 GB), not the 17 GB token bank. The present branch (`probe`) and the memory steps
now both read the hidden-test STA clips, so test events no longer fall back to the last bank clip.
History length on the same setting: `scripts/sta_memory_hybrid_horizon.slurm <seed>` (S = 4 / 8 / 30,
both stages; S = 16 is the main row). Results: next section.

Measured cost: data loading ~0.25 ms/event; with the probe ~1.4 s per batch of 256 on 2 cores,
i.e. about a minute per epoch on an 18-core Ice Lake node. Optional GPU: add
`-p gpu_p100 --gpus-per-node=1` to `sbatch` and `export EPIC_GPU_ENV=<CUDA venv>`.

## Results on the team split (hybrid-v3)

Member 1's `hybrid-v3` (validation 9,466 events: 4,767 seen and 4,699 from the unseen participants
P08 / P11 / P29). Probe steps of Member 2's `STA_factorized_seed<s>`, decoupled memory, present read
from the stored probe outputs (`--present-encoder cached`). Action MT5R on the full validation set with
Member 1's evaluator, mean ± sd over seeds 42 / 1 / 2 (probe seed = memory seed). Runs:
`$EPIC_TEAM/results/sta_memory_hybrid-v3`; table: `sta_memory_summary.py --match psteps`.

| Model (S = 16) | Action MT5R | Seen | Unseen | Verb | Noun | Tail | History (v / n) |
|---|---|---|---|---|---|---|---|
| Probe alone (Member 2) | 5.06 | | | | | | – |
| Present-only control (`_3way_P`) | 5.01 ± 0.07 | 9.28 ± 0.49 | 4.18 ± 0.24 | 20.76 | 17.51 | 2.71 | 0 / 0 |
| Memory from scratch (`_psteps`) | 5.08 ± 0.15 | 9.53 ± 0.54 | 4.11 ± 0.21 | 20.76 | 17.62 | 2.79 | 0.18 / 0.30 |
| **Pre-trained memory, frozen** (`_psteps_warm_frozenmem`) | **5.13 ± 0.04** | 9.50 ± 0.43 | 4.14 ± 0.13 | 21.00 | 17.71 | 2.87 | 0.47 / 0.64 |
| Plain attention, pre-trained, frozen (`_fkeys_warm_frozenmem`) | 5.04 ± 0.19 | 9.59 ± 0.44 | 3.71 ± 0.17 | 22.96 | 18.55 | 3.08 | 0.48 / 0.53 |
| Memory only, stage 1 (`_memonly`) | 4.56 ± 0.16 | 8.47 ± 0.25 | 3.73 ± 0.36 | 14.77 | 16.02 | 2.42 | – |
| Plain attention, memory only (`_fkeys_memonly`) | 4.44 ± 0.12 | 8.22 ± 0.39 | 3.72 ± 0.06 | 17.75 | 17.31 | 2.38 | – |

**History length** (same setting, only S changes; `sta_memory_hybrid_horizon.slurm`):

| S (s of history) | Memory only (stage 1) | Pre-trained memory, frozen | Seen | Unseen | History (v / n) |
|---|---|---|---|---|---|
| 4 | 4.25 ± 0.22 | 5.17 ± 0.13 | 9.81 ± 0.57 | 4.07 ± 0.23 | 0.42 / 0.54 |
| 8 | 4.52 ± 0.15 | 5.05 ± 0.05 | 9.57 ± 0.29 | 3.91 ± 0.20 | 0.44 / 0.62 |
| **16** | 4.56 ± 0.16 | **5.13 ± 0.04** | 9.50 ± 0.43 | 4.14 ± 0.13 | 0.47 / 0.64 |
| 30 | 4.54 ± 0.16 | 5.12 ± 0.10 | 9.43 ± 0.20 | 4.11 ± 0.12 | 0.50 / 0.66 |

What this shows:

- **Pre-training makes the gate use the history** (0.18 / 0.30 from scratch → 0.47 / 0.64), and the
  pre-trained frozen memory is the best and most stable memory row (5.13 ± 0.04). Its gain over the
  present-only control (+0.12) is within seed noise.
- **The gain is on seen participants only** (9.50 vs 9.28); on unseen participants the memory adds
  nothing (4.14 vs 4.18). The larger split_seed42 gains (+0.40) came from knowing the participants:
  that split had no unseen-participant validation.
- **Action-guided keys beat plain attention** on action MT5R (5.13 vs 5.04) and clearly on unseen
  participants (4.14 vs 3.71), with ~5× fewer key/query parameters; plain attention has higher verb and
  noun MT5R taken separately.
- **History length:** alone, the memory improves from 4 s to 8–16 s of history (4.25 → 4.56, more than
  one sd) and then saturates, so it does retrieve information from the past. With the present clip, S
  no longer matters (5.05–5.17, all within one sd) although the gate gives the history slightly more
  weight as S grows (0.42 → 0.50 for verbs). S = 16 is kept: the most stable row and the best on unseen
  participants; S = 4's higher mean (5.17) comes with three times the spread.
- In the final model this memory is the history branch of Member 4's gate (H+P+F with the gate fixes,
  5.23 ± 0.03, and the submitted variant with `factorized_pred_1664`, 5.19 ± 0.11): a tie with this row.
  With logit adjustment, Member 2's 5-fold out-of-fold check on the 3-seed ensembles gives 6.72 ± 0.11
  for this memory and 6.63 ± 0.14 for the submitted model (docs/MEMBER4_HYBRID_RESULTS.md).

### STA action scores with PMI (submission)

Codabench ranks actions from the verb × noun product unless each event carries exactly 100
`'<verb>,<noun>': score` entries in `action_output`; it then uses those (AR and STA files alike).
`calibrate_scores` (`epic_starter/calibration.py`) is the one function that is tuned on validation and
applied to the hidden test: logit adjustment on the verb / noun scores, and w · log p_v + log p_n + γ · PMI(v, n)
for the action scores (w: verb weight; candidates: each event's top-30 verbs × top-30 nouns, or all
29,100 actions), with the class prior and the PMI from training labels only and the STA cold-start
events left at their training prior. `scripts/tune_calibration.py --task STA|AR` tunes (τ_v, τ_n, γ) for
the task's leaderboard metric (STA Action MT5R, AR Action Top-1) on the 3-seed validation ensemble, out of
fold (video halves stratified by seen / unseen participants, metric once over all 9,466 events, 5 random
halvings), and refits them on all of validation for the hidden test. Several runs (`--runs A B`) are
ensembled as in the packager (seed average per model, then the mean of the models' log-softmax).
`predict_test_probes.py` takes the same runs and parameters (`--ar-runs`, `--ar-tau-v/-n`,
`--ar-pmi-gamma`, `--ar-verb-weight`, `--ar-all-actions`, and the same for `--sta-*`), writes the
`action_output` and a `submission_info.json`.

Submitted model (H+P+F `factorized_pred_1664`, all three gate fixes), Action MT5R out of fold:

| Calibration | Action | Seen | Unseen | Tail | Verb | Noun |
|---|---|---|---|---|---|---|
| Uncalibrated | 5.61 | 10.83 | 4.43 | 3.17 | 22.12 | 20.08 |
| Logit adjustment | 6.63 ± 0.14 | 12.88 ± 0.20 | 4.77 ± 0.11 | 4.81 ± 0.20 | 26.53 ± 1.01 | 23.21 ± 0.39 |
| Logit adjustment + PMI | **7.18 ± 0.20** | 14.10 ± 0.33 | 5.25 ± 0.06 | 5.27 ± 0.42 | 23.27 ± 1.17 | 23.41 ± 0.88 |

The PMI term improves every action column; the verb MT5R drops because the jointly tuned τ_v is lower
(the pair term then corrects the actions). Refit on all of validation: τ_v = 0.2, τ_n = 0.6, γ = 0.25.
The logit-adjustment row reproduces Member 2's out-of-fold number (6.63 ± 0.14).

Caveats (also for the report):

- **Selection on validation:** the best epoch of every run (stage 1 and stage 2) and the configuration
  (S, keys, pre-training) were chosen on the same validation set that is reported, so all gains are
  slightly optimistic; differences of about 0.1 are ties.
- **The frozen probe is in-sample on training events:** its predictions (memory keys, present branch,
  base logits) are more confident on training clips than on validation and test clips. This plausibly
  pushes the gate towards the present branch during training and is one explanation for the gate
  collapse; out-of-fold probe outputs for the training events would remove it.
- **Cached present = probe up to float16:** `--present-encoder cached` reads the probe outputs stored in
  float16, so its "probe alone" score can differ from Member 2's float32 number in the second decimal.
- The ± values are over seeds only, on one fixed split.

## Outputs per run (`$EPIC_TEAM/results/sta_memory_<split>/<run>/`, legacy split_seed42: `sta_memory/`)

| file | for whom | content |
|---|---|---|
| `metrics.json` | everyone | per-epoch scores (all / `unseen` / `tail` as Member 2), best epoch, Member 1's official breakdown |
| `config.json` | report | arguments, git commit, feature `meta.json`, probe and memory init, split sizes |
| `best.pt` | Member 4 | weights + constructor arguments of the best epoch |
| `val_outputs.npz` | Member 1 | raw verb/noun logits, labels, `use_prior`, prior, attention, gates, present source |
| `test_outputs.npz` | Member 1 | raw hidden-test logits (calibrate, then package with AR) |
| `submission_sta.pt` | Member 1 | uncalibrated STA predictions in Codabench format, every test event exactly once |

## Verification

- Unit tests in `tests/test_history.py` and `tests/test_sta_training.py`: no clip after the
  cutoff, masking, extractor edge rows, present-clip source (hidden test included), probe
  initialisation (model starts exactly at the probe's logits), frozen probe unchanged by training,
  full training runs, agreement with Member 1's `history_rows`, refusal of a probe from another split
  and of unseen participants in training. `python -m pytest -q tests` runs the whole suite (120 tests).
- Stage-2 runs record the identity of their `--memory-init`; the Slurm jobs rerun a finished stage-2
  run when its stage-1 checkpoint is newer (`sta_run_done` in `sta_memory_env.sh`). A non-finite
  validation score stops the run with an error instead of leaving no `best.pt`.
- Synthetic check with a signal placed **only 5–8 s before** each action (nothing in the
  present clip): S = 4 stays at chance (action MT5R 2.7%), S = 16 reaches 92.9%. The memory
  really retrieves information from the past, and the horizon matters.

## Status of the earlier requests to the team

Resolved:

- **Member 2 — hidden-test STA clips:** extracted into separate files (`test_events_index.csv`,
  `sta_obs_test_tokens.npy`, ...). The present branch, the memory steps and Member 4's future branch
  read them, so only the 27 cold-start test events use the training prior.
- **Member 1:** `member1-split-eval` and the final packager (`--sta-runs`, `--mem-tau-v/-n`) are merged;
  the submission averages the three seeds' `test_outputs.npz` and applies logit adjustment.
- **Member 4:** future latents per field and the three-way gate (`FutureBranch`, `--future-encoder`,
  gate fixes; docs/MEMBER4_PREDICTOR_GATE.md and MEMBER4_HYBRID_RESULTS.md).

Still open:

- **Member 2 — provenance check:** record the sha256 of the V-JEPA 2.1 checkpoint used for extraction
  and confirm that only the self-supervised encoder/predictor weights are loaded (no EK-100 probe or
  classifier weights).
