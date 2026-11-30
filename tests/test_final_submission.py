"""Member 1: final STA from Member 4's memory runs, averaged over seeds."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "predict_test_probes", Path(__file__).resolve().parents[1] / "scripts" / "predict_test_probes.py")
ptp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ptp)


def write_run(root, seed, ids, v, n, cold):
    d = root / f"run_seed{seed}"
    d.mkdir()
    np.savez_compressed(d / "test_outputs.npz", narration_id=np.asarray(ids),
                        verb_logits=v, noun_logits=n, use_prior=cold)


def test_load_sta_runs_averages_seeds(tmp_path):
    ids, cold = ["a", "b"], np.array([False, True])
    rng = np.random.default_rng(0)
    vs = [rng.normal(size=(2, 97)).astype(np.float32) for _ in range(3)]
    ns = [rng.normal(size=(2, 300)).astype(np.float32) for _ in range(3)]
    for s, v, n in zip((42, 1, 2), vs, ns):
        write_run(tmp_path, s, ids, v, n, cold)
    v, n, c = ptp.load_sta_runs(str(tmp_path / "run_seed{seed}"), [42, 1, 2], ids)
    assert np.allclose(v, np.mean(vs, 0), atol=1e-6) and np.allclose(n, np.mean(ns, 0), atol=1e-6)
    assert v.dtype == np.float32 and c.tolist() == [False, True]


def test_load_sta_runs_rejects_wrong_order(tmp_path):
    write_run(tmp_path, 42, ["b", "a"], np.zeros((2, 97), np.float32), np.zeros((2, 300), np.float32),
              np.zeros(2, bool))
    with pytest.raises(ValueError, match="order"):
        ptp.load_sta_runs(str(tmp_path / "run_seed{seed}"), [42], ["a", "b"])
