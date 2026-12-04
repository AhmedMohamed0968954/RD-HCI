# Member 4: gate-collapse fixes and future probes on hybrid-v3

Results of `scripts/member4_gate_fix.slurm` (team plan Spec 5 and Spec 2), run 24–27 November 2026.

**Setup.** Member 1's `hybrid-v3` split (validation: 9,466 events, unseen participants P08 / P11 / P29).
Every row uses Member 3's decoupled memory (S = 16, Member 2's probe outputs as steps, pre-trained without
the probe and kept frozen), Member 2's `STA_factorized_seed<s>` probe frozen as the present encoder, and the
three-way gate. Memory seed s goes with probe seed s; seeds 42, 1 and 2. Fixes: `--gate-dropout 0.3`,
`--gate-entropy 0.1`, `--gate-uncertainty`. CPU runs on wICE (`batch_icelake`), about 8 minutes per run.
Runs: `$EPIC_TEAM/results/sta_memory_hybrid-v3/decoupled_S16_seed<s>_psteps_3way*_warm_frozenmem*`.
The best epoch of each run is chosen on the same validation set reported below.

## Full validation (Member 1's evaluator)

Mean ± sd over the three seeds. Δ: against H+P+F `factorized_pred` without fixes, same seed.

| Model | Action MT5R | Δ (same seed) | Verb MT5R | Noun MT5R | Unseen action | Tail action |
|---|---|---|---|---|---|---|
| Present only (`_3way_P`, Member 3) | 5.01 ± 0.07 | −0.11 ± 0.16 | 20.76 ± 0.82 | 17.51 ± 0.38 | 4.18 ± 0.24 | 2.71 ± 0.13 |
| History + present, frozen memory (Member 3) | 5.13 ± 0.04 | 0.00 ± 0.11 | 21.00 ± 0.86 | 17.71 ± 0.31 | 4.14 ± 0.13 | 2.87 ± 0.05 |
| H+P, all three fixes | 5.15 ± 0.06 | 0.03 ± 0.10 | 20.86 ± 0.86 | 17.88 ± 0.26 | 4.16 ± 0.25 | 2.94 ± 0.09 |
| H+P+F `factorized_pred`, no fix | 5.12 ± 0.10 | – | 20.84 ± 1.03 | 17.77 ± 0.37 | 4.01 ± 0.22 | 2.98 ± 0.11 |
| H+P+F `factorized_pred`, dropout | 5.22 ± 0.03 | 0.09 ± 0.13 | 21.17 ± 0.61 | 17.76 ± 0.32 | 4.09 ± 0.17 | 3.06 ± 0.08 |
| H+P+F `factorized_pred`, entropy | 5.16 ± 0.08 | 0.03 ± 0.14 | 21.34 ± 0.68 | 17.82 ± 0.25 | 4.11 ± 0.16 | 2.90 ± 0.06 |
| H+P+F `factorized_pred`, uncertainty | 5.16 ± 0.05 | 0.03 ± 0.05 | 21.09 ± 0.83 | 17.84 ± 0.34 | 4.12 ± 0.19 | 2.92 ± 0.10 |
| **H+P+F `factorized_pred`, all three fixes** | **5.23 ± 0.03** | 0.11 ± 0.10 | 21.32 ± 0.73 | 17.97 ± 0.31 | 4.10 ± 0.05 | 2.94 ± 0.09 |
| H+P+F `pred_17_only`, no fix | 5.17 ± 0.07 | 0.05 ± 0.04 | 21.12 ± 0.75 | 18.01 ± 0.29 | 4.10 ± 0.25 | 2.98 ± 0.08 |
| H+P+F `pred_17_only`, all three fixes | 5.21 ± 0.09 | 0.09 ± 0.16 | 21.20 ± 1.04 | 17.87 ± 0.15 | 4.09 ± 0.16 | 3.06 ± 0.11 |
| H+P+F `factorized_pred_1664`, no fix | 5.12 ± 0.13 | −0.01 ± 0.07 | 21.18 ± 0.70 | 17.79 ± 0.50 | 4.07 ± 0.17 | 2.99 ± 0.19 |
| H+P+F `factorized_pred_1664`, all three fixes | 5.19 ± 0.11 | 0.07 ± 0.14 | 21.06 ± 0.58 | 18.26 ± 0.68 | 4.11 ± 0.22 | 3.00 ± 0.04 |

## Gate weights (validation, history / present / future)

| Model | Verb gate | Noun gate |
|---|---|---|
| H+P, all three fixes | 0.56 / 0.44 / – | 0.68 / 0.32 / – |
| H+P+F `factorized_pred`, no fix | 0.99 / 0.00 / 0.00 | 0.98 / 0.00 / 0.02 |
| H+P+F `factorized_pred`, dropout | 0.80 / 0.01 / 0.18 | 0.97 / 0.00 / 0.03 |
| H+P+F `factorized_pred`, entropy | 0.35 / 0.29 / 0.35 | 0.49 / 0.21 / 0.30 |
| H+P+F `factorized_pred`, uncertainty | 0.81 / 0.07 / 0.12 | 0.99 / 0.00 / 0.00 |
| H+P+F `factorized_pred`, all three fixes | 0.39 / 0.25 / 0.36 | 0.51 / 0.19 / 0.30 |
| H+P+F `pred_17_only`, no fix → all three | 0.87 / 0.00 / 0.12 → 0.42 / 0.26 / 0.32 | 0.99 / 0.00 / 0.01 → 0.53 / 0.19 / 0.28 |
| H+P+F `factorized_pred_1664`, no fix → all three | 0.99 / 0.01 / 0.00 → 0.45 / 0.35 / 0.19 | 0.98 / 0.01 / 0.01 → 0.61 / 0.26 / 0.12 |

## With Member 2's post-hoc calibration

`scripts/eval_posthoc_calibration.py --res-root $EPIC_TEAM/results/sta_memory_hybrid-v3 --sta-run <run with {seed}>`:
parameters tuned on `val_tune`, scores on `val_test` (mean ± sd over seeds 42 / 1 / 2, in %; full log:
`$EPIC_TEAM/results/member4/pmi_calibration_3seed.txt`). The script uses the same MT5R code as Member 1's
evaluator (`scores_for`). Scores are higher than in the table above only because `val_test` is half of
validation and fewer of its classes have no training example (about 19% vs 27%), so compare them only
within this table. PMI is a bonus per verb–noun pair; it reaches the leaderboard through Codabench's
optional `action_output` field (100 action scores per event), see *STA action scores with PMI* in
docs/MEMORY_INTERFACE.md.

| Model | Raw | + Smoothed PMI | PMI seen | PMI unseen | PMI tail |
|---|---|---|---|---|---|
| Present only (`_3way_P`, Member 3) | 7.35 ± 0.30 | 9.26 ± 0.12 | 14.02 ± 0.54 | 8.47 ± 0.41 | 6.40 ± 0.12 |
| History + present, frozen memory (Member 3) | 7.42 ± 0.16 | 9.32 ± 0.29 | 14.19 ± 0.74 | 8.43 ± 0.47 | 6.61 ± 0.26 |
| H+P, all three fixes | 7.60 ± 0.17 | 9.09 ± 0.13 | 13.80 ± 0.41 | 8.39 ± 0.69 | 6.21 ± 0.19 |
| H+P+F `factorized_pred`, no fix | 7.27 ± 0.12 | 8.66 ± 0.27 | 13.55 ± 0.59 | 7.52 ± 0.29 | 5.76 ± 0.26 |
| H+P+F `factorized_pred`, dropout | 7.32 ± 0.11 | 8.69 ± 0.06 | 13.60 ± 0.41 | 7.55 ± 0.18 | 5.71 ± 0.28 |
| H+P+F `factorized_pred`, entropy | 7.55 ± 0.12 | 9.33 ± 0.14 | 14.27 ± 0.25 | 8.28 ± 0.38 | 6.42 ± 0.75 |
| H+P+F `factorized_pred`, uncertainty | 7.39 ± 0.11 | 9.11 ± 0.35 | 13.93 ± 0.70 | 8.07 ± 0.32 | 6.29 ± 0.26 |
| H+P+F `factorized_pred`, all three fixes | 7.58 ± 0.03 | 9.50 ± 0.17 | 14.36 ± 0.28 | 8.43 ± 0.15 | 6.43 ± 0.42 |
| H+P+F `pred_17_only`, no fix | 7.40 ± 0.15 | 8.73 ± 0.29 | 13.30 ± 0.64 | 7.75 ± 0.62 | 6.12 ± 0.24 |
| H+P+F `pred_17_only`, all three fixes | 7.32 ± 0.07 | 8.89 ± 0.32 | 13.88 ± 0.16 | 7.74 ± 0.86 | 6.18 ± 0.26 |
| H+P+F `factorized_pred_1664`, no fix | 7.38 ± 0.06 | 8.58 ± 0.32 | 13.09 ± 0.85 | 7.61 ± 0.30 | 6.05 ± 0.05 |
| H+P+F `factorized_pred_1664`, all three fixes | 7.51 ± 0.12 | 9.16 ± 0.06 | 13.92 ± 0.47 | 8.22 ± 0.45 | 6.38 ± 0.13 |

## What this shows

- **The gate collapses onto whichever branch starts with the lowest loss.** With the memory pre-trained,
  that is now history (0.98–0.99 of the weight without fixes, for the `factorized_pred` and
  `factorized_pred_1664` probes), so the future branch is unused and H+P+F without fixes scores the same
  as the frozen-memory baseline (5.12 vs 5.13).
- **Only the entropy reward really spreads the weights**; dropout and the uncertainty input alone move
  some weight to the future branch, for verbs only. With all three fixes H+P+F with `factorized_pred`
  scores 5.23 ± 0.03, +0.11 ± 0.10 over the same model without fixes and +0.10 over Member 3's frozen
  memory. This gain is **small**: the best epoch and the configuration were chosen on this same
  validation set, so differences of about 0.1 are ties, not improvements. Before PMI, H+P with all three
  fixes even scores slightly higher than H+P+F on `val_test` (7.60 vs 7.58).
- **The three predictor probes tie** with all three fixes (5.23 / 5.21 / 5.19).
- **No gain on unseen participants** (4.10 vs 4.14 on full validation; 8.43 for both after PMI), and the
  calibrated tail score is lower than with the frozen memory (6.43 vs 6.61).

## Submission

Member 1's packager (`scripts/predict_test_probes.py --sta-runs <..._3way_HPF_p1664_warm_frozenmem_gfix>
--mem-tau-v 0.30 --mem-tau-n 0.40`) builds the
Codabench STA file from H+P+F with `factorized_pred_1664` and all three fixes: the average of the three
seeds' `test_outputs.npz`, with logit adjustment tau = (0.30, 0.40) on the verb and noun scores, and
the training prior for the 27 cold-start events. Member 2's out-of-fold check on all 9,466 validation
events (5 folds by video, 3-seed ensembles) gives 6.63 ± 0.14 Action MT5R for this model and
6.72 ± 0.11 for Member 3's frozen memory with logit adjustment: a tie. The H+P+F model was kept so
that the submission contains all four members' parts. The taus were tuned per seed, so 6.63 is close
to, not exactly, the submitted file's validation score.

On the hidden test, all three inputs (present clip, predictor tokens, the memory's last step) are found
for 9,641 of the 9,668 events; the other 27 are the cold-start events (checked on 30/11).

## Reproduce and files

```bash
for s in 42 1 2; do
  sbatch -A lp_deeplearning_gt_2026b -o "$EPIC_PROJECT/logs/m4-fix-%A_%a.out" scripts/member4_gate_fix.slurm $s
done
python scripts/member4_gate_summary.py --runs-dir "$EPIC_TEAM/results/sta_memory_hybrid-v3" \
    --out "$EPIC_TEAM/results/member4/gate_fix.md" \
    --reference "three_way H+P+F (future: probe) [memory probe steps, pre-trained (frozen)]"
```

Summary tables: `$EPIC_TEAM/results/member4/gate_fix.md`. Hidden-test predictions of the best configuration,
one per seed: `decoupled_S16_seed<s>_psteps_3way_HPF_probe_warm_frozenmem_gfix/test_outputs.npz` and
`submission_sta.pt` in `$EPIC_TEAM/results/sta_memory_hybrid-v3`.
