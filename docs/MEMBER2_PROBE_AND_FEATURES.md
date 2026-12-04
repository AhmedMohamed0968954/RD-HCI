# Member 2: V-JEPA 2.1 Feature Bank, Factorized Probe & Post-Hoc Calibration

## 1. Consolidated Feature Bank & Provenance (`$EPIC_TEAM/features/vjepa21_vitl384_f16`)

All 700 EPIC-KITCHENS videos (`67,217` train/val events, `9,668` hidden-test events, and `360,451` 1.0s-strided memory bank clips) are extracted using a **frozen self-supervised V-JEPA 2.1 ViT-L/384** backbone (16 frames at 8 fps, aspect-preserving resize + bottom-centered `384x384` crop):

- **Checkpoint file:** `vjepa2_1_vitl_384.pt` (4.8 GB; local copy of the official ViT-G-distilled V-JEPA 2.1 ViT-L/384 checkpoint referenced as `vjepa2_1_vitl_dist_vitG_384.pt` in feasibility logs).
- **SHA-256:** `7ea9b7cb4a75d10644a8a8d42cff9e177b10dca8f02173f0eaf2b0bed82838c6`
- **No EK-100 leakage verified:** Top-level checkpoint keys are `['encoder', 'predictor', 'opt', 'scaler', 'ema_encoder', 'epoch', 'loss', 'batch_size', 'world_size', 'lr']`. Inspection of all nested state dicts confirms zero `classifier`, `verb`, `noun`, `action`, `probe`, or `head` weights (only ViT backbone and predictor transformer blocks).
- **Zero train/test extraction skew verified:** `scripts/extract_pred1664_and_test.py` re-extracts `sta_obs_tokens` alongside `sta_pred17_1664` and hidden-test anchors. Auditing 5,060 train/val events across 40 videos against `sta_obs_tokens.npy` yields **5,060/5,060 (100.0%) bit-identical tensors** (cosine similarity `1.000000`, max abs diff `0.000000`, `0` prior-flag mismatches). The script also enforces `is_corrupt`/`when < 0` frame guards, PTS-leakage assertions, and atomic `.tmp.npz` shard writes.

| File | Shape & Dtype | Description |
|---|---|---|
| `ar_tokens.npy` / `ar_test_tokens.npy` | `[67217 / 9668, 24, 1024] float16` | Action Recognition clips (`[start, stop)`) |
| `sta_obs_tokens.npy` / `sta_obs_test_tokens.npy` | `[67217 / 9668, 24, 1024] float16` | Exact STA clips ending at `sta_cutoff = start - 1.0s` |
| `sta_pred_tokens.npy` / `sta_pred_test_tokens.npy` | `[67217 / 9668, 24, 1024] float16` | V-JEPA 2.1 predictor tokens (`1.0s` ahead, 1024-ch slice) |
| `sta_pred17_1664.npy` / `sta_pred17_1664_test.npy` | `[67217 / 9668, 17, 1664] float16` | Full 1664-D ViT-G-aligned predictor tokens (1 temporal + 4x4 spatial) |
| `bank_tokens.npy` | `[360451, 24, 1024] float16` | Dense `1.0s`-strided video memory bank across all 700 videos |
| `events_index.csv` / `test_events_index.csv` | `67,217` / `9,668` rows | Event alignment, clip end timestamps, and `sta_use_prior` flags |
| `bank_index.csv` | `360,451` rows | `video_id, t_end_s, row` |

### Compact 24-Token Layout (`[24, 1024]`)
- **Tokens `0..7` (`E_temp`):** 8 temporal tubelet spatial-mean tokens capturing motion progression.
- **Tokens `8..23` (`E_spat`):** $4 \times 4$ adaptive spatial grid pooled over the final 2 temporal tubelets (`0.5s`) capturing active hand-object interactions.

---

## 2. Official `hybrid-v3` 3-Seed Results (Paper Numbers)

Evaluated on Member 1's `manifests/hybrid-v3` split (`57,751` train / `9,466` val: `4,767` seen + `4,699` unseen participants `P08, P11, P29`) using Member 1's `epic_starter.epic_metrics.evaluate_breakdown` (tail = events with a tail verb or tail noun from `tail_classes.json`). Mean ± sample SD (`ddof=1`) across seeds `42, 1, 2`. Artifacts: `$EPIC_TEAM/results/member2_probe_hybrid/`.

### Action Recognition (AR — Primary: Action Top-1 %)

| Mode | Params | All Top-1 | Seen | Unseen | Verb Top-1 | Noun Top-1 | Tail Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_pool` | 0.44M | 13.53 ± 0.06 | 16.11 ± 0.24 | 10.90 ± 0.28 | 44.77 ± 0.16 | 23.17 ± 0.04 | 3.33 ± 0.08 |
| `split_mean_mlp` *(param-matched)* | 15.16M | 20.89 ± 0.09 | 26.04 ± 0.26 | 15.66 ± 0.09 | 53.46 ± 0.14 | 29.76 ± 0.13 | 5.93 ± 0.28 |
| `full_attn` *(JFAA baseline)* | 10.95M | 26.96 ± 0.31 | 32.75 ± 0.17 | 21.08 ± 0.55 | 57.35 ± 0.35 | 37.17 ± 0.35 | 9.76 ± 0.13 |
| **`factorized` *(Ours)*** | **15.16M** | **29.07 ± 0.10** | **35.19 ± 0.31** | **22.85 ± 0.12** | **59.10 ± 0.04** | **38.80 ± 0.22** | **11.48 ± 0.25** |
| **`factorized` (3-seed ensemble, submitted AR)** | 3 × 15.16M | **31.68** | **37.95** | **25.32** | **61.16** | **41.59** | **12.73** |

### Short-Term Action Anticipation (STA — Primary: Action MT5R %)

| Mode | Params | All MT5R | Seen | Unseen | Verb MT5R | Noun MT5R | Tail MT5R |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_pool` | 0.44M | 2.95 ± 0.05 | 5.10 ± 0.10 | 2.53 ± 0.05 | 12.74 ± 0.18 | 12.86 ± 0.11 | 1.16 ± 0.05 |
| `split_mean_mlp` *(param-matched)* | 15.16M | 3.86 ± 0.09 | 7.92 ± 0.58 | 2.55 ± 0.10 | 17.72 ± 0.48 | 15.38 ± 0.36 | 1.90 ± 0.17 |
| `full_attn` *(JFAA baseline)* | 10.95M | 4.92 ± 0.13 | 9.23 ± 0.58 | 3.74 ± 0.20 | 18.58 ± 0.62 | 17.98 ± 0.21 | 2.68 ± 0.18 |
| `pred_17_only` *(1664-D future only)* | 12.68M | 4.37 ± 0.10 | 8.57 ± 0.15 | 3.03 ± 0.36 | 16.71 ± 1.34 | 16.75 ± 0.37 | 2.35 ± 0.04 |
| `factorized_pred` *(1024-ch slice)* | 25.69M | 4.37 ± 0.14 | 8.71 ± 0.07 | 2.94 ± 0.33 | 18.10 ± 0.48 | 16.80 ± 0.39 | 2.45 ± 0.13 |
| `factorized_pred_1664` *(1664→1024 adapter)* | 28.45M | 5.02 ± 0.36 | 9.44 ± 0.65 | 3.99 ± 0.32 | 18.63 ± 2.02 | 17.84 ± 0.31 | 2.66 ± 0.25 |
| **`factorized` *(Ours, obs-only)*** | **15.16M** | **5.06 ± 0.19** | **9.10 ± 0.17** | **4.34 ± 0.13** | **19.60 ± 1.16** | **17.18 ± 0.62** | **2.77 ± 0.33** |

---

## 3. Post-Hoc Calibration (2-Fold OOF on Full 9,466-Event Validation)

This table covers **marginal logit adjustment** ($\tau_v, \tau_n$) on the verb and noun vectors. The pairwise PMI term can also be submitted, through Codabench's optional per-event `action_output` (100 `'<verb>,<noun>'` scores): see *STA action scores with PMI* in `docs/MEMORY_INTERFACE.md` and `scripts/tune_calibration.py --task STA`. All calibration numbers below use Member 1's `evaluate_breakdown` over **all 9,466 validation events** via stratified 2-fold video out-of-fold (OOF) tuning (5 random split seeds, mean ± SD), with cold-start rows (`sta_cutoff < 0`, 30 val / 27 test events) kept unadjusted to match the submission packager. Note: `class_log_prior` applies additive smoothing `delta=1e-4`, so classes with zero training counts receive the largest $-\tau \log \pi$ shift.

| 3-Seed STA Ensemble | Raw All | Fixed `(0.30, 0.40)` | OOF All (5-split) | OOF Seen | OOF Unseen | OOF Tail | Median $(\tau_v, \tau_n)$ |
|---|---:|---:|---:|---:|---:|---:|---|
| M2 `STA_factorized` | 5.44 | 6.68 | 6.61 ± 0.13 | 12.23 | 5.21 | 4.65 | (0.25, 0.50) |
| M3 `H+P frozenmem` | 5.51 | 6.62 | 6.72 ± 0.11 | 12.75 | 4.99 | 4.84 | (0.20, 0.50) |
| M4 `H+P+F probe gfix` | 5.65 | 6.72 | 6.57 ± 0.06 | 12.62 | 4.62 | 4.83 | (0.30, 0.40) |
| **M4 `H+P+F p1664 gfix` *(Submitted STA)*** | **5.61** | **6.77** | **6.63 ± 0.14** | **12.88** | **4.77** | **4.81** | **(0.30, 0.40)** |

*Note on half-val diagnostic (`scripts/eval_posthoc_calibration.py`):* That script imports the same `epic_starter.epic_metrics.scores_for` and `action_top5` functions as Member 1. The higher baseline (`~7.3–7.6%` raw, `~9.1–9.5%` with Smoothed PMI) occurs solely because a 50% validation half contains fewer single-instance classes with zero training examples (`~19%` vs `27%` on full val), reducing the class-mean denominator.

---

## 4. Reproducing Extraction, Probes & Calibration

Set `EPIC_PROJECT`, `EPIC_WORK`, `EPIC_TEAM`, `EPIC_VENV`, `EPIC_ACCOUNT`, `VJEPA_REPO`, and `VJEPA_CKPT` before submitting:

```bash
# 1. Extract train/val + bank shards (8x GPU array) and consolidate
sbatch -A "$EPIC_ACCOUNT" scripts/extract_vjepa21_full.slurm
sbatch -A "$EPIC_ACCOUNT" scripts/consolidate_vjepa21.slurm

# 2. Non-destructive 1664-D predictor & hidden-test extraction + consolidation
sbatch -A "$EPIC_ACCOUNT" scripts/extract_pred1664_and_test.slurm
python scripts/extract_pred1664_and_test.py consolidate \
  --manifest-dir manifests/hybrid-v3 \
  --out-dir "$EPIC_TEAM/features/vjepa21_vitl384_f16"

# 3. Train 3-seed hybrid-v3 probe suite
sbatch -A "$EPIC_ACCOUNT" scripts/run_sta_factorized_hybrid.slurm
sbatch -A "$EPIC_ACCOUNT" scripts/run_probe_suite_hybrid.slurm
sbatch -A "$EPIC_ACCOUNT" scripts/run_pred1664_hybrid.slurm

# 4. Full-val unified audit & OOF calibration check
python scripts/audit_final_results.py

5. Legacy Reference: Early split_seed42 Single-Seed Numbers (Not Comparable to hybrid-v3)Kept strictly for historical continuity with mid-term artifacts ($EPIC_TEAM/results/member2_probe_full/, 55,136 train / 12,081 val, seen participants only—do not mix with hybrid-v3 tables):TaskProbe ModeVerb Top-1Noun Top-1Action Top-1Action MT5RARmean_pool48.52%27.77%16.14%8.08%ARfull_attn64.66%43.65%32.60%23.28%ARfactorized65.47%45.07%34.58%24.80%STAmean_pool30.92%15.95%4.95%3.71%STAfull_attn33.29%19.90%8.50%7.39%STAfactorized32.82%20.97%8.92%7.63%STAfactorized_pred32.73%18.74%8.16%7.23%EOF
