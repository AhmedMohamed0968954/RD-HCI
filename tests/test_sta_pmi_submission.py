"""STA action scores with a PMI pair term, submitted through Codabench's ``action_output``."""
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
                                      calibrate_sta, class_log_prior, pair_pmi)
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


def test_calibrate_sta_leaves_cold_start_rows_at_their_prior():
    zv, zn = logits(20, seed=1)
    cold = np.zeros(20, dtype=bool)
    cold[[2, 7]] = True
    rng = np.random.default_rng(2)
    lpv = class_log_prior(rng.integers(0, NUM_VERBS, 500), NUM_VERBS)
    lpn = class_log_prior(rng.integers(0, NUM_NOUNS, 500), NUM_NOUNS)
    pmi = pair_pmi(rng.integers(0, NUM_VERBS, 500), rng.integers(0, NUM_NOUNS, 500))
    v, n, ids, scores = calibrate_sta(zv, zn, cold, lpv, lpn, pmi, tau_v=0.3, tau_n=0.4, gamma=0.5)
    assert np.allclose(v[cold], zv[cold]) and np.allclose(n[cold], zn[cold])
    assert np.allclose(v[~cold], adjust(zv[~cold], lpv, 0.3)) and np.allclose(n[~cold], adjust(zn[~cold], lpn, 0.4))
    plain, _ = action_scores(zv[cold], zn[cold], None)
    assert np.array_equal(ids[cold], plain)                # no pair term on cold-start rows
    with_pmi, _ = action_scores(v[~cold], n[~cold], 0.5 * pmi)
    assert np.array_equal(ids[~cold], with_pmi)
    _, _, ids0, _ = calibrate_sta(zv, zn, cold, lpv, lpn, pmi, gamma=0.0)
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


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not (ROOT / "manifests" / "hybrid-v3" / "val_sta.jsonl").is_file(), reason="needs manifests")
def test_tuning_script_runs_out_of_fold_on_the_team_split(tmp_path, capsys):
    m_dir = ROOT / "manifests" / "hybrid-v3"
    val = read_manifest(m_dir / "val_sta.jsonl")
    y_v = np.array([r["verb"] for r in val])
    y_n = np.array([r["noun"] for r in val])
    cold = np.array([r["sta_cutoff"] < 0 for r in val])
    for seed in (1, 2):                                     # informative synthetic val outputs
        zv, zn = logits(len(val), seed=seed)
        zv[np.arange(len(val)), y_v] += 2.5
        zn[np.arange(len(val)), y_n] += 2.5
        run = tmp_path / f"run_seed{seed}"
        run.mkdir()
        np.savez(run / "val_outputs.npz", narration_id=np.array([r["narration_id"] for r in val]),
                 verb_logits=zv.astype(np.float32), noun_logits=zn.astype(np.float32), use_prior=cold)
    out = tmp_path / "calibration.json"
    script("tune_sta_calibration").main(["--sta-runs", str(tmp_path / "run_seed{seed}"), "--seeds", "1", "2",
                                         "--n-splits", "2", "--taus", "0", "0.3", "--gammas", "0", "0.5",
                                         "--out", str(out)])
    res = json.loads(out.read_text())
    assert res["events"] == len(val) and res["cold_start_events"] == int(cold.sum())
    assert set(res["rows"]) == {"Uncalibrated", "Logit adjustment (OOF)", "Logit adjustment + PMI (OOF)"}
    assert len(res["fold_choices"]["Logit adjustment + PMI (OOF)"]) == 4
    assert res["refit"]["logit_adjustment"]["tau_v"] in (0, 0.3)
    assert "--sta-pmi-gamma" in capsys.readouterr().out
