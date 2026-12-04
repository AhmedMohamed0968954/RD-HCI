"""Member 2's probe trainer: the final-model mode trained on train + validation events."""
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pytest
import torch

M_DIR = ROOT / "manifests" / "hybrid-v3"
pytestmark = pytest.mark.skipif(not (M_DIR / "val_ar.jsonl").is_file(), reason="needs manifests")


def toy(tmp_path, n_train=24, n_val=12):
    m_dir = tmp_path / "manifests"
    m_dir.mkdir()
    rows = {}
    for split, n in (("train", n_train), ("val", n_val)):
        lines = (M_DIR / f"{split}_ar.jsonl").read_text().splitlines()[:n]
        (m_dir / f"{split}_ar.jsonl").write_text("\n".join(lines) + "\n")
        rows[split] = [json.loads(line)["narration_id"] for line in lines]
    (m_dir / "priors.json").write_text((M_DIR / "priors.json").read_text())
    feat = tmp_path / "features"
    feat.mkdir()
    ids = rows["train"] + rows["val"]
    (feat / "events_index.csv").write_text("narration_id,row,sta_clip_end_s,sta_use_prior\n" +
                                           "".join(f"{i},{r},0.0,False\n" for r, i in enumerate(ids)))
    np.save(feat / "ar_tokens.npy", np.random.default_rng(0).normal(size=(len(ids), 24, 1024)).astype(np.float16))
    return m_dir, feat


def run(argv, monkeypatch):
    spec = importlib.util.spec_from_file_location("train_probe", ROOT / "scripts" / "train_probe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", ["train_probe.py", *argv])
    module.main()


def test_train_on_val_trains_on_both_splits_for_a_fixed_number_of_epochs(tmp_path, monkeypatch, capsys):
    m_dir, feat = toy(tmp_path)
    common = ["--manifest-dir", str(m_dir), "--feature-dir", str(feat), "--task", "AR", "--mode", "full_attn",
              "--epochs", "4", "--batch-size", "8"]
    run(common + ["--out-dir", str(tmp_path / "with_val")], monkeypatch)
    assert (tmp_path / "with_val" / "val_outputs.npz").is_file()
    capsys.readouterr()
    run(common + ["--out-dir", str(tmp_path / "final"), "--train-on-val", "--stop-after", "2"], monkeypatch)
    out = capsys.readouterr().out
    assert "Train: 36/36" in out and "Epoch 02" in out and "Epoch 03" not in out
    ckpt = torch.load(tmp_path / "final" / "best.pt", weights_only=False)
    assert ckpt["epoch"] == 2 and ckpt["trained_on"] == "train + validation" and ckpt["mode"] == "full_attn"
    assert not (tmp_path / "final" / "val_outputs.npz").exists()


def test_train_on_val_needs_a_fixed_epoch(tmp_path, monkeypatch):
    m_dir, feat = toy(tmp_path)
    with pytest.raises(SystemExit):
        run(["--manifest-dir", str(m_dir), "--feature-dir", str(feat), "--out-dir", str(tmp_path / "x"),
             "--train-on-val"], monkeypatch)
