"""AR-only dense spatiotemporal V-JEPA 2.1 extraction (152 tokens: 8 temporal + 4x6x6 full-clip spatial).

Extracts all 67,217 train/val AR events + 9,668 hidden-test AR events into a standalone feature directory
without touching existing STA or memory-bank arrays.
"""
from __future__ import annotations
import argparse
import gc
import json
import json.encoder
json.encoder.c_make_encoder = None
from pathlib import Path
import sys
import av
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epic_starter.data.events import Event, load_events, observation
from epic_starter.data.manifests import read_manifest
from scripts.extract_vjepa21_tokens import VJEPA21Extractor, preprocess_clip


@torch.no_grad()
def pool_encoder_152_tokens(enc_tokens: torch.Tensor, t_slices: int = 8, grid_size: int = 24) -> torch.Tensor:
    """Pool [B, 8*24*24, 1024] -> [B, 152, 1024] float16 (8 temporal + 4 quarters x 6x6 spatial)."""
    B, N, D = enc_tokens.shape
    assert N == t_slices * grid_size * grid_size, f"Unexpected token count {N}"
    x = enc_tokens.view(B, t_slices, grid_size, grid_size, D).float()
    e_temp = x.mean(dim=(2, 3))  # [B, 8, D]
    x_q = x.view(B, 4, t_slices // 4, grid_size, grid_size, D).mean(dim=2)  # [B, 4, 24, 24, D]
    x_q = x_q.reshape(B * 4, grid_size, grid_size, D).permute(0, 3, 1, 2)  # [4B, D, 24, 24]
    e_spat = F.adaptive_avg_pool2d(x_q, (6, 6)).flatten(2).transpose(1, 2).reshape(B, 144, D)  # [B, 144, D]
    return torch.cat([e_temp, e_spat], dim=1).to(torch.float16)


@torch.no_grad()
def encode_ar_batch(extractor: VJEPA21Extractor, clips: torch.Tensor) -> torch.Tensor:
    x = clips.to(extractor.device, non_blocking=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(extractor.device.type == "cuda")):
        enc_full = extractor.model.encoder(x)
        embed_dim = extractor.model.encoder.embed_dim
        enc_tokens = enc_full[:, :, -embed_dim:] if enc_full.size(-1) > embed_dim else enc_full
        tok_152 = pool_encoder_152_tokens(enc_tokens, extractor.t_slices, extractor.grid_size)
    return tok_152.cpu()


def extract_video_ar(
    video_path: Path,
    ev_list: list[tuple[Event, bool]],
    extractor: VJEPA21Extractor,
    img_size: int = 384,
    batch_size: int = 64,
    num_frames: int = 16,
):
    n_ev = len(ev_list)
    windows = [observation(ev, "AR") for ev, _ in ev_list]
    win_starts = np.array([w.start for w in windows], dtype=np.float64)
    win_ends = np.array([w.end for w in windows], dtype=np.float64)
    win_empty = np.array([w.empty or w.end < w.start or w.start < 0 for w in windows], dtype=bool)

    steps = (np.arange(num_frames, dtype=np.float64) + 0.5) / num_frames
    targets = win_starts[:, None] + (win_ends - win_starts)[:, None] * steps[None, :]
    best_dist = np.full((n_ev, num_frames), np.inf, dtype=np.float64)
    best_pts = np.full((n_ev, num_frames), -1.0, dtype=np.float64)
    best_rgb: dict[int, list[np.ndarray | None]] = {}

    ar_arr = np.zeros((n_ev, 152, 1024), dtype=np.float16)
    ar_clip_end_s = np.full(n_ev, -1.0, dtype=np.float64)
    batch_clips, batch_idxs = [], []

    def flush():
        nonlocal batch_clips, batch_idxs
        if not batch_clips:
            return
        tok = encode_ar_batch(extractor, torch.stack(batch_clips))
        ar_arr[batch_idxs] = tok.numpy()
        batch_clips, batch_idxs = [], []

    def finalize(wi: int):
        frames = best_rgb.pop(wi, None)
        if frames is None:
            return
        valid = [f for f in frames if f is not None]
        if not valid:
            return
        filled = []
        last = valid[0]
        for f in frames:
            if f is not None:
                last = f
            filled.append(last)
        clip = preprocess_clip(np.stack(filled, axis=0), target_size=img_size, crop_mode="bottom_center")
        ar_clip_end_s[wi] = float(best_pts[wi].max())
        batch_clips.append(clip)
        batch_idxs.append(wi)
        if len(batch_clips) >= batch_size:
            flush()

    order = np.argsort(win_starts, kind="stable")
    ptr = 0
    active: list[int] = []

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 4
        origin = float((stream.start_time or 0) * stream.time_base)

        for frame in container.decode(video=0):
            if frame.pts is None or frame.time_base is None or frame.is_corrupt:
                continue
            when = float(frame.pts * stream.time_base) - origin
            if when < 0.0:
                continue

            while ptr < n_ev and win_starts[order[ptr]] <= when + 1e-6:
                wi = int(order[ptr])
                ptr += 1
                if not win_empty[wi]:
                    best_rgb[wi] = [None] * num_frames
                    active.append(wi)

            if not active:
                continue

            rgb_cache = None
            still_active = []
            for wi in active:
                if when >= win_ends[wi]:
                    finalize(wi)
                    continue
                dists = np.abs(targets[wi] - when)
                better = dists < best_dist[wi]
                if better.any():
                    if rgb_cache is None:
                        rgb_cache = frame.to_ndarray(format="rgb24")
                    for fi in np.flatnonzero(better):
                        best_dist[wi, fi] = dists[fi]
                        best_pts[wi, fi] = when
                        best_rgb[wi][fi] = rgb_cache
                still_active.append(wi)
            active = still_active

    for wi in active:
        finalize(wi)
    flush()

    empty_idx = np.flatnonzero(ar_clip_end_s < 0.0)
    if empty_idx.size > 0:
        bad_ids = [ev_list[int(i)][0].narration_id for i in empty_idx[:5]]
        raise RuntimeError(
            f"Empty AR window(s) in {video_path.name}: {empty_idx.size}/{n_ev} clips had no frames (e.g. {bad_ids})"
        )

    return {
        "narration_id": np.array([ev.narration_id for ev, _ in ev_list]),
        "is_test": np.array([is_t for _, is_t in ev_list], dtype=bool),
        "ar_tokens": ar_arr,
        "ar_clip_end_s": ar_clip_end_s,
    }


def cmd_extract(args):
    out_dir = Path(args.out_dir)
    shard_dir = out_dir / "shards_ar_dense"
    shard_dir.mkdir(parents=True, exist_ok=True)

    train_events = load_events(Path(args.train_csv))
    m_dir = Path(args.manifest_dir)
    test_path = m_dir / "test_ar.jsonl"
    if not test_path.is_file():
        test_path = m_dir / "test_sta.jsonl"
    test_rows = read_manifest(test_path)
    test_events = [
        Event(
            narration_id=r["narration_id"],
            participant_id=r["participant_id"],
            video_id=r["video_id"],
            start=float(r["start"]),
            stop=float(r["stop"]),
            sta_cutoff=float(r["sta_cutoff"]),
            verb=r.get("verb"),
            noun=r.get("noun"),
        )
        for r in test_rows
    ]

    by_video: dict[str, list[tuple[Event, bool]]] = {}
    for ev in train_events:
        by_video.setdefault(ev.video_id, []).append((ev, False))
    for ev in test_events:
        by_video.setdefault(ev.video_id, []).append((ev, True))

    all_vids = sorted(by_video.keys())
    my_vids = [v for i, v in enumerate(all_vids) if i % args.world_size == args.rank]
    print(f"[rank {args.rank}/{args.world_size}] Assigned {len(my_vids)}/{len(all_vids)} videos", flush=True)

    extractor = VJEPA21Extractor(
        vjepa_repo=Path(args.vjepa_repo),
        ckpt_path=Path(args.ckpt),
        config_rel="configs/eval_2_1/vitl-384/ek100.yaml",
        img_size=args.img_size,
        device=args.device,
    )
    video_root = Path(args.video_root)

    for idx, vid in enumerate(my_vids, 1):
        shard_path = shard_dir / f"{vid}.npz"
        if shard_path.is_file():
            continue
        p_id = vid.split("_")[0]
        candidates = [
            video_root / p_id / "videos" / f"{vid}.MP4",
            video_root / p_id / f"{vid}.MP4",
            video_root / p_id / f"{vid}.mp4",
            video_root / f"{vid}.MP4",
        ]
        vpath = next((c for c in candidates if c.is_file()), candidates[0])
        if not vpath.is_file():
            raise FileNotFoundError(f"Missing video for {vid}: {vpath}")

        res = extract_video_ar(
            vpath, by_video[vid], extractor,
            img_size=args.img_size, batch_size=args.batch_size,
        )
        tmp_path = shard_path.with_name(f"{vid}.tmp.npz")
        np.savez(tmp_path, **res)
        tmp_path.replace(shard_path)
        if idx % 10 == 0 or idx == len(my_vids):
            print(f"[rank {args.rank}] {idx}/{len(my_vids)} done ({vid}, {len(by_video[vid])} clips)", flush=True)
        gc.collect()


def cmd_consolidate(args):
    out_dir = Path(args.out_dir)
    ref_dir = Path(args.ref_feature_dir)
    shard_dir = out_dir / "shards_ar_dense"

    ref_ev = pd.read_csv(ref_dir / "events_index.csv")
    ref_test = pd.read_csv(ref_dir / "test_events_index.csv")
    tr_map = dict(zip(ref_ev["narration_id"], ref_ev["row"]))
    te_map = dict(zip(ref_test["narration_id"], ref_test["row"]))

    n_tr, n_te = len(ref_ev), len(ref_test)
    ar_tr = np.lib.format.open_memmap(out_dir / "ar_tokens.npy", mode="w+", dtype=np.float16, shape=(n_tr, 152, 1024))
    ar_te = np.lib.format.open_memmap(out_dir / "ar_test_tokens.npy", mode="w+", dtype=np.float16, shape=(n_te, 152, 1024))
    seen_tr = np.zeros(n_tr, dtype=bool)
    seen_te = np.zeros(n_te, dtype=bool)
    tr_ends = np.full(n_tr, -1.0, dtype=np.float64)

    shards = sorted(p for p in shard_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    print(f"Consolidating {len(shards)} shards into {out_dir}...", flush=True)

    for sp in shards:
        with np.load(sp, allow_pickle=False) as d:
            nids = [str(x) for x in d["narration_id"]]
            is_test = d["is_test"].astype(bool)
            toks = d["ar_tokens"]
            ends = d["ar_clip_end_s"]
        for i, (nid, it) in enumerate(zip(nids, is_test)):
            if it:
                r = te_map[nid]
                ar_te[r] = toks[i]
                seen_te[r] = True
            else:
                r = tr_map[nid]
                ar_tr[r] = toks[i]
                tr_ends[r] = ends[i]
                seen_tr[r] = True

    ar_tr.flush()
    ar_te.flush()
    assert seen_tr.all(), f"Missing {(~seen_tr).sum()} train/val AR rows"
    assert seen_te.all(), f"Missing {(~seen_te).sum()} test AR rows"

    ev_out = ref_ev.copy()
    ev_out["ar_clip_end_s"] = tr_ends
    ev_out.to_csv(out_dir / "events_index.csv", index=False)
    ref_test.to_csv(out_dir / "test_events_index.csv", index=False)

    meta = {
        "backbone": "vjepa2_1_vitl_384.pt",
        "layout": "152 tokens = 8 temporal tubelet spatial-means + 4 temporal quarters x 6x6 full-clip spatial grid",
        "train_val_events": int(n_tr),
        "test_events": int(n_te),
        "shape_train_val": [int(n_tr), 152, 1024],
        "shape_test": [int(n_te), 152, 1024],
        "dtype": "float16",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"CONSOLIDATION COMPLETE: train/val={n_tr}, test={n_te} -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ex = sub.add_parser("extract")
    p_ex.add_argument("--train-csv", required=True)
    p_ex.add_argument("--manifest-dir", required=True)
    p_ex.add_argument("--video-root", required=True)
    p_ex.add_argument("--vjepa-repo", required=True)
    p_ex.add_argument("--ckpt", required=True)
    p_ex.add_argument("--out-dir", required=True)
    p_ex.add_argument("--img-size", type=int, default=384)
    p_ex.add_argument("--batch-size", type=int, default=64)
    p_ex.add_argument("--rank", type=int, default=0)
    p_ex.add_argument("--world-size", type=int, default=1)
    p_ex.add_argument("--device", default="cuda")

    p_co = sub.add_parser("consolidate")
    p_co.add_argument("--ref-feature-dir", required=True)
    p_co.add_argument("--out-dir", required=True)

    args = ap.parse_args()
    if args.cmd == "extract":
        cmd_extract(args)
    else:
        cmd_consolidate(args)


if __name__ == "__main__":
    main()
