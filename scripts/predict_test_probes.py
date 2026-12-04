"""
Member 2 Final Hidden-Test Inference & Codabench Packaging:
Runs 3-seed ensemble of AR_factorized and STA_factorized on extracted hidden-test tokens,
applies Member 1's marginal logit adjustment + cold_start_prior.json for cutoff < 0 events,
and saves a validated submission.zip via epic_starter.epic_metrics.save_submission().

Final submission (Member 1): pass --sta-runs to take STA from Member 4's best memory model instead
(H+P+F factorized_pred, all three gate fixes; docs/MEMBER4_HYBRID_RESULTS.md). The test_outputs.npz
of each seed is averaged; cold-start rows already hold the training prior. AR stays the probe ensemble.

With --sta-pmi-gamma > 0 the STA file also carries Codabench's optional ``action_output`` (the 100
best (verb, noun) scores per event, log p_v + log p_n + gamma * PMI), which the scorer then uses for
the action metrics. The calibration is ``epic_starter.calibration.calibrate_sta``, the function that
``scripts/tune_sta_calibration.py`` tunes out of fold on validation; take tau / gamma from there.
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
from epic_starter.calibration import (NUM_VERBS, NUM_NOUNS, action_output_dicts, adjust, calibrate_sta,
                                      class_log_prior, cold_start_logits, pair_pmi)
from epic_starter.data.manifests import read_manifest
from epic_starter.epic_metrics import save_submission
from epic_starter.models.factorized_probe import FactorizedAttentiveProbe


@torch.no_grad()
def predict_ensemble(
    tokens_npy: Path,
    ckpt_paths: list[Path],
    mode: str,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.load(tokens_npy, mmap_mode="r")
    n = len(arr)
    v_sum = np.zeros((n, NUM_VERBS), dtype=np.float64)
    n_sum = np.zeros((n, NUM_NOUNS), dtype=np.float64)

    for ckpt_p in ckpt_paths:
        model = FactorizedAttentiveProbe(mode=mode).to(device)
        state = torch.load(ckpt_p, map_location=device, weights_only=False)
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
    p.add_argument("--sta-tau-v", type=float, default=0.25)
    p.add_argument("--sta-tau-n", type=float, default=0.50)
    p.add_argument("--sta-runs", default=None,
                   help="memory run folder with {seed}, e.g. $EPIC_TEAM/results/sta_memory_hybrid-v3/"
                        "decoupled_S16_seed{seed}_psteps_3way_HPF_probe_warm_frozenmem_gfix")
    p.add_argument("--mem-tau-v", type=float, default=0.0, help="logit adjustment on memory STA (default raw)")
    p.add_argument("--mem-tau-n", type=float, default=0.0)
    p.add_argument("--sta-pmi-gamma", type=float, default=0.0,
                   help="with --sta-runs: weight of the training PMI in the submitted STA action scores "
                        "(action_output); 0 = no action_output, actions from the verb x noun product")
    p.add_argument("--pmi-alpha", type=float, default=0.05, help="PMI count smoothing (as in tuning)")
    args = p.parse_args()
    if args.sta_pmi_gamma and not args.sta_runs:
        p.error("--sta-pmi-gamma needs --sta-runs")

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

    # 1. AR 3-seed ensemble (tau = 0, 0)
    ar_ckpts = [r_root / f"AR_factorized_seed{s}" / "best.pt" for s in args.seeds]
    ar_v, ar_n = predict_ensemble(f_dir / "ar_test_tokens.npy", ar_ckpts, "factorized", device)

    sta_actions = None
    if args.sta_runs:
        # 2. Final STA: Member 4's memory model, 3-seed average (cold-start rows = training prior)
        sta_v, sta_n, cold = load_sta_runs(args.sta_runs, args.seeds, expected_ids)
        if not np.array_equal(cold, use_prior):
            raise ValueError("cold-start rows differ from test_events_index.csv")
        log_pi_v = class_log_prior([r["verb"] for r in train_sta], NUM_VERBS)
        log_pi_n = class_log_prior([r["noun"] for r in train_sta], NUM_NOUNS)
        pmi = pair_pmi([r["verb"] for r in train_sta], [r["noun"] for r in train_sta], alpha=args.pmi_alpha)
        sta_v, sta_n, act_ids, act_scores = calibrate_sta(
            sta_v, sta_n, cold, log_pi_v, log_pi_n, pmi,
            tau_v=args.mem_tau_v, tau_n=args.mem_tau_n, gamma=args.sta_pmi_gamma)
        sta_v, sta_n = sta_v.astype(np.float32), sta_n.astype(np.float32)
        if args.sta_pmi_gamma:
            sta_actions = action_output_dicts(act_ids, act_scores)
    else:
        # 2. STA 3-seed ensemble + marginal logit adjustment + cold-start prior (tau=0 for cutoff < 0)
        sta_ckpts = [r_root / f"STA_factorized_seed{s}" / "best.pt" for s in args.seeds]
        sta_v, sta_n = predict_ensemble(f_dir / "sta_obs_test_tokens.npy", sta_ckpts, "factorized", device)

        log_pi_v = class_log_prior([r["verb"] for r in train_sta], NUM_VERBS)
        log_pi_n = class_log_prior([r["noun"] for r in train_sta], NUM_NOUNS)
        sta_v = adjust(sta_v, log_pi_v, tau=args.sta_tau_v).astype(np.float32)
        sta_n = adjust(sta_n, log_pi_n, tau=args.sta_tau_n).astype(np.float32)

        cs_prior = json.loads((m_dir / "cold_start_prior.json").read_text(encoding="utf-8"))
        cs_v, cs_n = cold_start_logits(cs_prior, log_pi_v, log_pi_n, tau_v=0.0, tau_n=0.0)
        sta_v[use_prior] = cs_v
        sta_n[use_prior] = cs_n

    ar_preds = [{"narration_id": nid, "verb_output": ar_v[i], "noun_output": ar_n[i]} for i, nid in enumerate(expected_ids)]
    sta_preds = [{"narration_id": nid, "verb_output": sta_v[i], "noun_output": sta_n[i]} for i, nid in enumerate(expected_ids)]
    if sta_actions is not None:
        for row, actions in zip(sta_preds, sta_actions):
            row["action_output"] = actions

    zip_path = save_submission(ar_preds, sta_preds, expected_ids, args.out_dir)
    write_record(Path(args.out_dir) / "submission_info.json", args, len(expected_ids), int(use_prior.sum()),
                 sta_actions is not None)
    print(f"Validated Codabench submission saved to: {zip_path} ({len(expected_ids)} events, {use_prior.sum()} cold-start STA"
          f"{', STA action_output' if sta_actions is not None else ''})")


def write_record(path: Path, args, events: int, cold: int, action_output: bool):
    """What went into the zip, so a leaderboard entry can be traced back to its sources."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[1], check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    sta = ({"source": args.sta_runs, "seeds": args.seeds, "tau_v": args.mem_tau_v, "tau_n": args.mem_tau_n,
            "pmi_gamma": args.sta_pmi_gamma, "pmi_alpha": args.pmi_alpha, "action_output": action_output}
           if args.sta_runs else
           {"source": str(Path(args.results_root) / "STA_factorized_seed{seed}"), "seeds": args.seeds,
            "tau_v": args.sta_tau_v, "tau_n": args.sta_tau_n, "action_output": False})
    path.write_text(json.dumps({
        "events": events, "cold_start_sta_events": cold, "git_commit": commit,
        "manifest_dir": args.manifest_dir, "feature_dir": args.feature_dir,
        "ar": {"source": str(Path(args.results_root) / "AR_factorized_seed{seed}"), "seeds": args.seeds,
               "tau_v": 0.0, "tau_n": 0.0},
        "sta": sta}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
