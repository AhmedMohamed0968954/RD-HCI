"""
Member 2 Final Hidden-Test Inference & Codabench Packaging:
Runs 3-seed ensemble of AR_factorized and STA_factorized on extracted hidden-test tokens,
applies Member 1's marginal logit adjustment + cold_start_prior.json for cutoff < 0 events,
and saves a validated submission.zip via epic_starter.epic_metrics.save_submission().

Final submission (Member 1): pass --sta-runs to take STA from Member 4's best memory model instead
(H+P+F factorized_pred, all three gate fixes; docs/MEMBER4_HYBRID_RESULTS.md). The test_outputs.npz
of each seed is averaged; cold-start rows already hold the training prior. AR stays the probe ensemble.

Ensembles: --ar-runs / --sta-runs take one or more run folders (with {seed}); each model is the average
of its seeds' logits, several models are combined by the mean of their log-softmax
(``calibration.combine_models``). AR runs are Member 2 probe runs (best.pt, mode read from it).

With --ar-pmi-gamma / --sta-pmi-gamma > 0 the file also carries Codabench's optional ``action_output``
(the 100 best (verb, noun) scores per event, w * log p_v + log p_n + gamma * PMI), which the scorer then
uses for the action metrics (AR Action Top-1, STA Action MT5R). The calibration is
``epic_starter.calibration.calibrate_scores``, the function ``scripts/tune_calibration.py`` tunes out of
fold on validation for each task's leaderboard metric; take the runs, taus and gamma from its output.
Every package also writes ``submission_info.json`` (sources, parameters, commit) next to the zip.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import json.encoder
json.encoder.c_make_encoder = None
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epic_starter.calibration import (NUM_VERBS, NUM_NOUNS, action_output_dicts, adjust, calibrate_scores,
                                      class_log_prior, cold_start_logits, combine_models, pair_pmi)
from epic_starter.data.manifests import read_manifest
from epic_starter.epic_metrics import save_submission
from epic_starter.models.factorized_probe import FactorizedAttentiveProbe


@torch.no_grad()
def predict_ensemble(
    tokens_npy: Path,
    ckpt_paths: list[Path],
    mode: str | None,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Average logits of probe checkpoints; mode=None reads each checkpoint's own probe mode."""
    arr = np.load(tokens_npy, mmap_mode="r")
    n = len(arr)
    v_sum = np.zeros((n, NUM_VERBS), dtype=np.float64)
    n_sum = np.zeros((n, NUM_NOUNS), dtype=np.float64)

    for ckpt_p in ckpt_paths:
        state = torch.load(ckpt_p, map_location=device, weights_only=False)
        model = FactorizedAttentiveProbe(mode=mode or state["mode"], num_spat_tokens=state.get("num_spat_tokens", 16)).to(device)
        model.load_state_dict(state["model"])
        model.eval()

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x = torch.from_numpy(np.array(arr[start:end], dtype=np.float32)).to(device)
            out = model(x)
            v_sum[start:end] += out["verb_output"].cpu().numpy()
            n_sum[start:end] += out["noun_output"].cpu().numpy()

    k = float(len(ckpt_paths))
    return (v_sum / k).astype(np.float32), (n_sum / k).astype(np.float32)


def load_sta_runs(run_pattern: str, seeds: list[int], expected_ids: list[str]):
    """Average Member 4's per-seed hidden-test STA logits (test_outputs.npz)."""
    v_sum = n_sum = cold = None
    for s in seeds:
        path = Path(run_pattern.format(seed=s)) / "test_outputs.npz"
        z = np.load(path, allow_pickle=False)
        if [str(i) for i in z["narration_id"]] != expected_ids:
            raise ValueError(f"{path}: narration_id order differs from test_sta.jsonl")
        v, n, c = z["verb_logits"].astype(np.float64), z["noun_logits"].astype(np.float64), z["use_prior"].astype(bool)
        if v_sum is None:
            v_sum, n_sum, cold = np.zeros_like(v), np.zeros_like(n), c
        elif not np.array_equal(cold, c):
            raise ValueError(f"{path}: cold-start rows differ between seeds")
        v_sum += v
        n_sum += n
    k = float(len(seeds))
    return (v_sum / k).astype(np.float32), (n_sum / k).astype(np.float32), cold


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-dir", default="manifests/hybrid-v3")
    p.add_argument("--feature-dir", required=True)
    p.add_argument("--results-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    p.add_argument("--ar-runs", nargs="+", default=None,
                   help="AR probe run folder(s) with {seed} (best.pt); several = ensemble "
                        "(default: <results-root>/AR_factorized_seed{seed})")
    p.add_argument("--ar-tau-v", type=float, default=0.0, help="logit adjustment on AR (default none)")
    p.add_argument("--ar-tau-n", type=float, default=0.0)
    p.add_argument("--ar-pmi-gamma", type=float, default=0.0,
                   help="weight of the training PMI in the AR action scores (action_output); 0 = none")
    p.add_argument("--ar-verb-weight", type=float, default=1.0, help="w in the AR action scores")
    p.add_argument("--sta-runs", nargs="+", default=None,
                   help="memory run folder(s) with {seed} (test_outputs.npz), e.g. $EPIC_TEAM/results/"
                        "sta_memory_hybrid-v3/decoupled_S16_seed{seed}_psteps_3way_HPF_p1664_warm_frozenmem_gfix; "
                        "several = ensemble. Without it: Member 2's STA_factorized probes")
    p.add_argument("--sta-tau-v", type=float, default=None,
                   help="STA logit adjustment (default 0.25 for the probes, 0 with --sta-runs)")
    p.add_argument("--sta-tau-n", type=float, default=None, help="(default 0.50 for the probes, 0 with --sta-runs)")
    p.add_argument("--mem-tau-v", type=float, default=None, help="older name of --sta-tau-v for --sta-runs")
    p.add_argument("--mem-tau-n", type=float, default=None, help="older name of --sta-tau-n for --sta-runs")
    p.add_argument("--sta-pmi-gamma", type=float, default=0.0,
                   help="with --sta-runs: weight of the training PMI in the STA action scores (action_output); "
                        "0 = no action_output, actions from the verb x noun product")
    p.add_argument("--sta-verb-weight", type=float, default=1.0, help="w in the STA action scores")
    p.add_argument("--pmi-alpha", type=float, default=0.05, help="PMI count smoothing (as in tuning)")
    for task in ("ar", "sta"):
        p.add_argument(f"--{task}-all-actions", action="store_true",
                       help=f"{task.upper()}: rank all 29,100 actions per event instead of the top-30 verbs x top-30 nouns")
    for task in ("ar", "sta"):
        p.add_argument(f"--{task}-calibration", default=None,
                       help=f"JSON written by scripts/tune_calibration.py --task {task.upper()}: takes its runs and "
                            f"final parameters (overrides the other --{task}-* options)")
    args = p.parse_args()
    for task in ("ar", "sta"):
        path = getattr(args, f"{task}_calibration")
        if path:
            tuned = json.loads(Path(path).read_text(encoding="utf-8"))
            if tuned.get("task") != task.upper():
                p.error(f"{path} was tuned for {tuned.get('task')}, not {task.upper()}")
            final = tuned["final"]
            setattr(args, f"{task}_runs", tuned["runs"])
            for key, value in (("tau_v", final["tau_v"]), ("tau_n", final["tau_n"]), ("pmi_gamma", final["gamma"]),
                               ("verb_weight", final["verb_weight"]), ("all_actions", final["all_actions"])):
                setattr(args, f"{task}_{key}", value)
            if task == "sta":
                args.mem_tau_v = args.mem_tau_n = None
            if tuned["pmi_alpha"] != args.pmi_alpha:
                p.error(f"{path} used --pmi-alpha {tuned['pmi_alpha']}, not {args.pmi_alpha}")
            print(f"{task.upper()} calibration from {path}: runs {tuned['runs']}, {final}")
    if (args.sta_pmi_gamma or args.sta_verb_weight != 1.0 or args.sta_all_actions) and not args.sta_runs:
        p.error("--sta-pmi-gamma / --sta-verb-weight / --sta-all-actions need --sta-runs")
    for new, old in (("sta_tau_v", "mem_tau_v"), ("sta_tau_n", "mem_tau_n")):
        if getattr(args, old) is not None:
            if getattr(args, new) is not None and getattr(args, new) != getattr(args, old):
                p.error(f"--{new.replace('_', '-')} and --{old.replace('_', '-')} disagree")
            setattr(args, new, getattr(args, old))
    default_tau = (0.0, 0.0) if args.sta_runs else (0.25, 0.50)
    args.sta_tau_v = default_tau[0] if args.sta_tau_v is None else args.sta_tau_v
    args.sta_tau_n = default_tau[1] if args.sta_tau_n is None else args.sta_tau_n
    args.ar_runs = args.ar_runs or [str(Path(args.results_root) / "AR_factorized_seed{seed}")]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_dir = Path(args.manifest_dir)
    f_dir = Path(args.feature_dir)
    r_root = Path(args.results_root)

    train_sta = read_manifest(m_dir / "train_sta.jsonl")
    test_rows = read_manifest(m_dir / "test_sta.jsonl")
    expected_ids = [r["narration_id"] for r in test_rows]

    test_idx = pd.read_csv(f_dir / "test_events_index.csv")
    assert list(test_idx["narration_id"]) == expected_ids, "test_events_index.csv order mismatch!"
    use_prior = test_idx["sta_use_prior"].astype(bool).to_numpy()

    log_pi_v = class_log_prior([r["verb"] for r in train_sta], NUM_VERBS)
    log_pi_n = class_log_prior([r["noun"] for r in train_sta], NUM_NOUNS)
    pmi = pair_pmi([r["verb"] for r in train_sta], [r["noun"] for r in train_sta], alpha=args.pmi_alpha)

    # 1. AR: seed ensemble per probe run, models combined, then calibrate_scores (as tuned on validation)
    train_ar = read_manifest(m_dir / "train_ar.jsonl")
    log_pi_v_ar = class_log_prior([r["verb"] for r in train_ar], NUM_VERBS)
    log_pi_n_ar = class_log_prior([r["noun"] for r in train_ar], NUM_NOUNS)
    pmi_ar = pair_pmi([r["verb"] for r in train_ar], [r["noun"] for r in train_ar], alpha=args.pmi_alpha)
    models = [predict_ensemble(f_dir / "ar_test_tokens.npy",
                               [Path(run.format(seed=s)) / "best.pt" for s in args.seeds], None, device)
              for run in args.ar_runs]
    ar_v, ar_n, ar_ids, ar_scores = calibrate_scores(
        combine_models([m[0] for m in models]), combine_models([m[1] for m in models]),
        log_pi_v_ar, log_pi_n_ar, pmi_ar, tau_v=args.ar_tau_v, tau_n=args.ar_tau_n, gamma=args.ar_pmi_gamma,
        verb_weight=args.ar_verb_weight, k=None if args.ar_all_actions else 30)
    ar_v, ar_n = ar_v.astype(np.float32), ar_n.astype(np.float32)
    ar_custom = args.ar_pmi_gamma or args.ar_verb_weight != 1.0 or args.ar_all_actions
    ar_actions = action_output_dicts(ar_ids, ar_scores) if ar_custom else None

    sta_actions = None
    if args.sta_runs:
        # 2. Final STA: memory model(s), seed average per run (cold-start rows = training prior)
        runs = [load_sta_runs(run, args.seeds, expected_ids) for run in args.sta_runs]
        cold = runs[0][2]
        if any(not np.array_equal(r[2], cold) for r in runs) or not np.array_equal(cold, use_prior):
            raise ValueError("cold-start rows differ between runs or from test_events_index.csv")
        sta_v, sta_n, act_ids, act_scores = calibrate_scores(
            combine_models([r[0] for r in runs]), combine_models([r[1] for r in runs]), log_pi_v, log_pi_n, pmi,
            tau_v=args.sta_tau_v, tau_n=args.sta_tau_n, gamma=args.sta_pmi_gamma, cold=cold,
            verb_weight=args.sta_verb_weight, k=None if args.sta_all_actions else 30)
        sta_v, sta_n = sta_v.astype(np.float32), sta_n.astype(np.float32)
        if args.sta_pmi_gamma or args.sta_verb_weight != 1.0 or args.sta_all_actions:
            sta_actions = action_output_dicts(act_ids, act_scores)
    else:
        # 2. STA 3-seed ensemble + marginal logit adjustment + cold-start prior (tau=0 for cutoff < 0)
        sta_ckpts = [r_root / f"STA_factorized_seed{s}" / "best.pt" for s in args.seeds]
        sta_v, sta_n = predict_ensemble(f_dir / "sta_obs_test_tokens.npy", sta_ckpts, "factorized", device)

        sta_v = adjust(sta_v, log_pi_v, tau=args.sta_tau_v).astype(np.float32)
        sta_n = adjust(sta_n, log_pi_n, tau=args.sta_tau_n).astype(np.float32)

        cs_prior = json.loads((m_dir / "cold_start_prior.json").read_text(encoding="utf-8"))
        cs_v, cs_n = cold_start_logits(cs_prior, log_pi_v, log_pi_n, tau_v=0.0, tau_n=0.0)
        sta_v[use_prior] = cs_v
        sta_n[use_prior] = cs_n

    ar_preds = [{"narration_id": nid, "verb_output": ar_v[i], "noun_output": ar_n[i]} for i, nid in enumerate(expected_ids)]
    if ar_actions is not None:
        for row, actions in zip(ar_preds, ar_actions):
            row["action_output"] = actions
    sta_preds = [{"narration_id": nid, "verb_output": sta_v[i], "noun_output": sta_n[i]} for i, nid in enumerate(expected_ids)]
    if sta_actions is not None:
        for row, actions in zip(sta_preds, sta_actions):
            row["action_output"] = actions

    zip_path = save_submission(ar_preds, sta_preds, expected_ids, args.out_dir)
    write_record(Path(args.out_dir) / "submission_info.json", args, len(expected_ids), int(use_prior.sum()),
                 ar_actions is not None, sta_actions is not None)
    extras = [name for name, on in (("AR action_output", ar_actions), ("STA action_output", sta_actions)) if on is not None]
    print(f"Validated Codabench submission saved to: {zip_path} ({len(expected_ids)} events, {use_prior.sum()} cold-start STA"
          + "".join(", " + e for e in extras) + ")")


def write_record(path: Path, args, events: int, cold: int, ar_action_output: bool, sta_action_output: bool):
    """What went into the zip, so a leaderboard entry can be traced back to its sources."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[1], check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    sta = ({"source": args.sta_runs, "seeds": args.seeds, "tau_v": args.sta_tau_v, "tau_n": args.sta_tau_n,
            "pmi_gamma": args.sta_pmi_gamma, "verb_weight": args.sta_verb_weight, "pmi_alpha": args.pmi_alpha,
            "all_actions": args.sta_all_actions, "action_output": sta_action_output}
           if args.sta_runs else
           {"source": str(Path(args.results_root) / "STA_factorized_seed{seed}"), "seeds": args.seeds,
            "tau_v": args.sta_tau_v, "tau_n": args.sta_tau_n, "action_output": False})
    path.write_text(json.dumps({
        "events": events, "cold_start_sta_events": cold, "git_commit": commit,
        "calibration_files": {"ar": args.ar_calibration, "sta": args.sta_calibration},
        "manifest_dir": args.manifest_dir, "feature_dir": args.feature_dir,
        "ar": {"source": args.ar_runs, "seeds": args.seeds, "tau_v": args.ar_tau_v, "tau_n": args.ar_tau_n,
               "pmi_gamma": args.ar_pmi_gamma, "verb_weight": args.ar_verb_weight, "pmi_alpha": args.pmi_alpha,
               "all_actions": args.ar_all_actions, "action_output": ar_action_output},
        "sta": sta}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
