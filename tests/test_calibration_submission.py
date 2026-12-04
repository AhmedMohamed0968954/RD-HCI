"""Calibrated AR / STA action scores (logit adjustment, PMI pair term, model ensembles), submitted
through Codabench's ``action_output``."""
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pytest
import torch

from epic_starter.calibration import (NUM_NOUNS, NUM_VERBS, action_output_dicts, action_scores, adjust,
                                      calibrate_scores, class_log_prior, combine_models, pair_pmi)
from epic_starter.data.manifests import read_manifest
from epic_starter.epic_metrics import action_top5, probabilities, save_submission, validate_predictions


def logits(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, NUM_VERBS)) * 2, rng.normal(size=(n, NUM_NOUNS)) * 2


def test_pair_pmi_from_training_pairs():
    v = np.array([0, 0, 0, 1, 1, 2])
    n = np.array([5, 5, 5, 7, 7, 9])
    pmi = pair_pmi(v, n)
    assert pmi.shape == (NUM_VERBS, NUM_NOUNS) and np.isfinite(pmi).all()
    assert pmi[0, 5] > 0 > pmi[0, 7]                       # co-occurring pair up, unseen pair down
    with pytest.raises(ValueError):
        pair_pmi([0, 97], [0, 0])
    with pytest.raises(ValueError):
        pair_pmi([0], [0], alpha=0)


def test_action_scores_without_bonus_match_the_product_ranking():
    zv, zn = logits(64)
    ids, scores = action_scores(zv, zn, top=100)
    assert ids.shape == scores.shape == (64, 100)
    assert np.all(np.diff(scores, axis=1) <= 1e-12)        # sorted, best first
    expected = action_top5(probabilities(zv, NUM_VERBS, "logits"), probabilities(zn, NUM_NOUNS, "logits"))
    assert np.array_equal(ids[:, :5], expected)
    assert all(len(set(row)) == 100 for row in ids)


def test_all_actions_and_verb_weight_match_a_full_sort():
    zv, zn = logits(300, seed=5)
    rng = np.random.default_rng(6)
    pmi = pair_pmi(rng.integers(0, NUM_VERBS, 4000), rng.integers(0, NUM_NOUNS, 4000))
    ids, scores = action_scores(zv, zn, 0.5 * pmi, k=None, verb_weight=1.5, chunk=128)
    lv = zv - np.log(np.exp(zv - zv.max(1, keepdims=True)).sum(1, keepdims=True)) - zv.max(1, keepdims=True)
    ln = zn - np.log(np.exp(zn - zn.max(1, keepdims=True)).sum(1, keepdims=True)) - zn.max(1, keepdims=True)
    full = (1.5 * lv[:, :, None] + ln[:, None, :] + 0.5 * pmi[None]).reshape(300, -1)
    expected = np.lexsort((np.broadcast_to(np.arange(full.shape[1]), full.shape), -full), axis=1)[:, :100]
    assert np.array_equal(ids, expected) and np.allclose(scores, np.take_along_axis(full, expected, axis=1))
    grid, _ = action_scores(zv, zn, None, k=30)                          # without a pair term the grid
    assert np.array_equal(grid[:, :30], action_scores(zv, zn, None, k=None)[0][:, :30])   # is exact


def test_pmi_bonus_lifts_the_pair_seen_in_training():
    zv = np.zeros((1, NUM_VERBS))
    zn = np.zeros((1, NUM_NOUNS))
    zv[0, [3, 4]] = 5.0                                     # verbs 3 and 4 tie, so do nouns 10 and 11
    zn[0, [10, 11]] = 5.0
    bonus = np.zeros((NUM_VERBS, NUM_NOUNS))
    bonus[4, 11] = 1.0
    ids, _ = action_scores(zv, zn, bonus, top=100)
    assert ids[0, 0] == 4 * NUM_NOUNS + 11
    ids0, _ = action_scores(zv, zn, None, top=100)
    assert ids0[0, 0] == 3 * NUM_NOUNS + 10                 # without it: lowest ID wins the tie


def test_calibrate_scores_leaves_cold_start_rows_at_their_prior():
    zv, zn = logits(20, seed=1)
    cold = np.zeros(20, dtype=bool)
    cold[[2, 7]] = True
    rng = np.random.default_rng(2)
    lpv = class_log_prior(rng.integers(0, NUM_VERBS, 500), NUM_VERBS)
    lpn = class_log_prior(rng.integers(0, NUM_NOUNS, 500), NUM_NOUNS)
    pmi = pair_pmi(rng.integers(0, NUM_VERBS, 500), rng.integers(0, NUM_NOUNS, 500))
    v, n, ids, scores = calibrate_scores(zv, zn, lpv, lpn, pmi, tau_v=0.3, tau_n=0.4, gamma=0.5, cold=cold)
    assert np.allclose(v[cold], zv[cold]) and np.allclose(n[cold], zn[cold])
    assert np.allclose(v[~cold], adjust(zv[~cold], lpv, 0.3)) and np.allclose(n[~cold], adjust(zn[~cold], lpn, 0.4))
    plain, _ = action_scores(zv[cold], zn[cold], None)
    assert np.array_equal(ids[cold], plain)                # no pair term on cold-start rows
    with_pmi, _ = action_scores(v[~cold], n[~cold], 0.5 * pmi)
    assert np.array_equal(ids[~cold], with_pmi)
    _, _, ids0, _ = calibrate_scores(zv, zn, lpv, lpn, pmi, gamma=0.0, cold=cold)
    assert np.array_equal(ids0, action_scores(zv, zn)[0])


def prediction(event_id, actions=None):
    row = {"narration_id": event_id, "verb_output": np.zeros(NUM_VERBS, np.float32),
           "noun_output": np.zeros(NUM_NOUNS, np.float32)}
    if actions is not None:
        row["action_output"] = actions
    return row


def test_action_output_is_validated_and_saved(tmp_path):
    zv, zn = logits(2, seed=3)
    ids, scores = action_scores(zv, zn)
    acts = action_output_dicts(ids, scores)
    assert len(acts[0]) == 100 and all(k.count(",") == 1 for k in acts[0])
    good = [prediction("a", acts[0]), prediction("b", acts[1])]
    assert validate_predictions(good, ["a", "b"])[0]["action_output"] == acts[0]
    bad_key = dict(list(acts[0].items())[:99], **{"97,0": 1.0})
    for broken, message in (([prediction("a", dict(list(acts[0].items())[:99])), prediction("b", acts[1])], "exactly 100"),
                            ([prediction("a", bad_key), prediction("b", acts[1])], "class range"),
                            ([prediction("a", {**acts[0], next(iter(acts[0])): float("nan")}), prediction("b", acts[1])], "finite"),
                            ([prediction("a", acts[0]), prediction("b")], "all or none")):
        with pytest.raises(ValueError, match=message):
            validate_predictions(broken, ["a", "b"])
    save_submission([prediction("a"), prediction("b")], good, ["a", "b"], tmp_path / "zip")
    sta = torch.load(tmp_path / "zip" / "submission_sta.pt", weights_only=False)
    ar = torch.load(tmp_path / "zip" / "submission.pt", weights_only=False)
    assert sta[0]["action_output"] == acts[0] and "action_output" not in ar[0]


def test_combine_models_averages_log_probabilities():
    zv, _ = logits(8, seed=4)
    assert np.array_equal(combine_models([zv]), zv)                     # one model: unchanged
    both = combine_models([zv, 10 * zv])                                # scale no longer decides
    p1 = zv - np.log(np.exp(zv).sum(1, keepdims=True))
    p2 = 10 * zv - np.log(np.exp(10 * zv).sum(1, keepdims=True))
    assert np.allclose(both, (p1 + p2) / 2)
    with pytest.raises(ValueError):
        combine_models([zv, zv[:4]])


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M_DIR = ROOT / "manifests" / "hybrid-v3"
needs_manifests = pytest.mark.skipif(not (M_DIR / "val_sta.jsonl").is_file(), reason="needs manifests")


def write_val_outputs(rows, folder, seed, with_prior):
    """Informative synthetic validation logits for one run and seed."""
    y_v = np.array([r["verb"] for r in rows])
    y_n = np.array([r["noun"] for r in rows])
    zv, zn = logits(len(rows), seed=seed)
    zv[np.arange(len(rows)), y_v] += 2.5
    zn[np.arange(len(rows)), y_n] += 2.5
    folder.mkdir(parents=True, exist_ok=True)
    extra = {"use_prior": np.array([r["sta_cutoff"] < 0 for r in rows])} if with_prior else {}
    np.savez(folder / "val_outputs.npz", narration_id=np.array([r["narration_id"] for r in rows]),
             verb_logits=zv.astype(np.float32), noun_logits=zn.astype(np.float32), **extra)


@needs_manifests
@pytest.mark.parametrize("task", ["STA", "AR"])
def test_tuning_script_runs_out_of_fold_for_each_leaderboard_metric(task, tmp_path, capsys):
    rows = read_manifest(M_DIR / f"val_{task.lower()}.jsonl")
    runs = []
    for model in ("a", "b") if task == "AR" else ("a",):              # AR: two-model ensemble
        for seed in (1, 2):
            write_val_outputs(rows, tmp_path / f"{model}_seed{seed}", seed + (10 if model == "b" else 0), task == "STA")
        runs.append(str(tmp_path / f"{model}_seed{{seed}}"))
    out = tmp_path / "calibration.json"
    script("tune_calibration").main(["--task", task, "--runs", *runs, "--seeds", "1", "2", "--n-splits", "2",
                                     "--taus", "0", "0.3", "--gammas", "0", "0.5", "--verb-weights", "1", "1.5",
                                     "--out", str(out)])
    res = json.loads(out.read_text())
    cold = sum(r["sta_cutoff"] < 0 for r in rows) if task == "STA" else 0
    assert res["events"] == len(rows) and res["cold_start_events"] == cold
    assert res["metric"] == ("Action Top-1" if task == "AR" else "Action MT5R")
    assert set(res["rows"]) == {"Uncalibrated", "Logit adjustment (OOF)", "Logit adjustment + PMI (OOF)",
                                "+ verb weight (OOF)", "+ verb weight, all 29,100 actions (OOF)"}
    assert len(res["fold_choices"]["+ verb weight (OOF)"]) == 4
    assert res["final"]["verb_weight"] in (1, 1.5) and res["final"]["gamma"] in (0, 0.5)
    assert f"--{task.lower()}-pmi-gamma" in capsys.readouterr().out


@needs_manifests
def test_packager_ensembles_and_writes_action_output_for_both_tasks(tmp_path, monkeypatch):
    """End to end on a small hidden-test subset: AR probe ensemble of two modes, STA memory runs."""
    from epic_starter.models.factorized_probe import FactorizedAttentiveProbe
    m_dir = tmp_path / "manifests"
    m_dir.mkdir()
    test = (M_DIR / "test_sta.jsonl").read_text().splitlines()[:12]
    for name in ("train_sta.jsonl", "train_ar.jsonl", "cold_start_prior.json"):
        (m_dir / name).write_text((M_DIR / name).read_text())
    (m_dir / "test_sta.jsonl").write_text("\n".join(test) + "\n")
    ids = [json.loads(line)["narration_id"] for line in test]
    cold = np.array([json.loads(line)["sta_cutoff"] < 0 for line in test])
    feat = tmp_path / "features"
    feat.mkdir()
    (feat / "test_events_index.csv").write_text("narration_id,sta_use_prior\n" +
                                                "".join(f"{i},{c}\n" for i, c in zip(ids, cold)))
    np.save(feat / "ar_test_tokens.npy", np.random.default_rng(0).normal(size=(12, 24, 1024)).astype(np.float16))
    results = tmp_path / "results"
    for mode in ("factorized", "full_attn"):
        for seed in (1, 2):
            torch.manual_seed(seed)
            d = results / f"AR_{mode}_seed{seed}"
            d.mkdir(parents=True)
            torch.save({"model": FactorizedAttentiveProbe(mode=mode).state_dict(), "mode": mode}, d / "best.pt")
    for model in ("m3", "m4"):
        for seed in (1, 2):
            zv, zn = logits(12, seed=seed + (5 if model == "m4" else 0))
            d = results / f"{model}_seed{seed}"
            d.mkdir(parents=True)
            np.savez(d / "test_outputs.npz", narration_id=np.array(ids), verb_logits=zv, noun_logits=zn, use_prior=cold)
    out = tmp_path / "zip"
    monkeypatch.setattr(sys, "argv", [
        "predict_test_probes.py", "--manifest-dir", str(m_dir), "--feature-dir", str(feat),
        "--results-root", str(results), "--seeds", "1", "2", "--out-dir", str(out),
        "--ar-runs", str(results / "AR_factorized_seed{seed}"), str(results / "AR_full_attn_seed{seed}"),
        "--ar-tau-v", "0.1", "--ar-pmi-gamma", "0.25", "--ar-verb-weight", "1.25",
        "--sta-runs", str(results / "m3_seed{seed}"), str(results / "m4_seed{seed}"),
        "--sta-tau-v", "0.2", "--sta-tau-n", "0.6", "--sta-pmi-gamma", "0.25", "--sta-all-actions"])
    script("predict_test_probes").main()
    ar = torch.load(out / "submission.pt", weights_only=False)
    sta = torch.load(out / "submission_sta.pt", weights_only=False)
    assert [r["narration_id"] for r in ar] == ids and all(len(r["action_output"]) == 100 for r in ar + sta)
    info = json.loads((out / "submission_info.json").read_text())
    assert info["ar"]["pmi_gamma"] == 0.25 and len(info["ar"]["source"]) == 2 and info["ar"]["action_output"]
    assert info["sta"]["tau_v"] == 0.2 and len(info["sta"]["source"]) == 2 and info["sta"]["action_output"]
    assert info["ar"]["verb_weight"] == 1.25 and info["sta"]["all_actions"] and not info["ar"]["all_actions"]
    # the same package from tune_calibration.py JSON files instead of flags
    for task, runs, final in (("AR", ["AR_factorized_seed{seed}", "AR_full_attn_seed{seed}"],
                               {"tau_v": 0.1, "tau_n": 0.0, "gamma": 0.25, "verb_weight": 1.25, "all_actions": False}),
                              ("STA", ["m3_seed{seed}", "m4_seed{seed}"],
                               {"tau_v": 0.2, "tau_n": 0.6, "gamma": 0.25, "verb_weight": 1.0, "all_actions": True})):
        (tmp_path / f"{task}.json").write_text(json.dumps({"task": task, "runs": [str(results / r) for r in runs],
                                                           "pmi_alpha": 0.05, "final": final}))
    monkeypatch.setattr(sys, "argv", [
        "predict_test_probes.py", "--manifest-dir", str(m_dir), "--feature-dir", str(feat),
        "--results-root", str(results), "--seeds", "1", "2", "--out-dir", str(tmp_path / "zip2"),
        "--ar-calibration", str(tmp_path / "AR.json"), "--sta-calibration", str(tmp_path / "STA.json")])
    script("predict_test_probes").main()
    for name in ("submission.pt", "submission_sta.pt"):
        a_, b_ = (torch.load(d / name, weights_only=False) for d in (out, tmp_path / "zip2"))
        assert all(x["action_output"] == y["action_output"] for x, y in zip(a_, b_))
    assert json.loads((tmp_path / "zip2" / "submission_info.json").read_text())["calibration_files"]["sta"]

    # cold-start rows keep the runs' prior scores (no logit adjustment); the others are adjusted
    runs = [np.load(results / f"{m}_seed{s}" / "test_outputs.npz") for m in ("m3", "m4") for s in (1, 2)]
    seed_avg = [(runs[0]["verb_logits"] + runs[1]["verb_logits"]) / 2, (runs[2]["verb_logits"] + runs[3]["verb_logits"]) / 2]
    combined = combine_models(seed_avg)
    verbs = np.stack([r["verb_output"].numpy() for r in sta])
    assert np.allclose(verbs[cold], combined[cold], atol=1e-4)
    assert not np.allclose(verbs[~cold], combined[~cold], atol=1e-4)
