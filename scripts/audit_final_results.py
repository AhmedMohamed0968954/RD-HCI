"""Reproduce Member 2's hybrid-v3 AR/STA tables and 5-split 2-fold OOF STA calibration table.

Uses Member 1's evaluate_breakdown over all 9,466 validation events, sample SD (ddof=1),
and keeps cold-start rows (sta_cutoff < 0) unadjusted to match scripts/predict_test_probes.py.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from epic_starter.calibration import NUM_NOUNS, NUM_VERBS, adjust, class_log_prior
from epic_starter.data.manifests import read_manifest
from epic_starter.epic_metrics import action_top5, evaluate_breakdown, probabilities


def mt5r_fast(y: np.ndarray, top5: np.ndarray) -> float:
    hit = (top5 == y[:, None]).any(axis=1).astype(np.float64)
    c = np.bincount(y)
    h = np.bincount(y, weights=hit)
    m = c > 0
    return float(100.0 * np.mean(h[m] / c[m]))


def load_val(npz_path: Path, by_id: dict[str, dict]):
    d = np.load(npz_path, allow_pickle=False)
    zv = (d["verb_logits"] if "verb_logits" in d else d["verb_output"]).astype(np.float64)
    zn = (d["noun_logits"] if "noun_logits" in d else d["noun_output"]).astype(np.float64)
    nids = [str(x) for x in d["narration_id"]]
    yv = np.array([int(by_id[i]["verb"]) for i in nids], dtype=np.int64)
    yn = np.array([int(by_id[i]["noun"]) for i in nids], dtype=np.int64)
    uns = np.array([by_id[i]["subset"] == "val_unseen" for i in nids], dtype=bool)
    cold = (
        d["use_prior"].astype(bool)
        if "use_prior" in d
        else np.array([by_id[i].get("sta_cutoff", 0.0) < 0 for i in nids], dtype=bool)
    )
    return nids, zv, zn, yv, yn, uns, cold


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-dir", default="manifests/hybrid-v3")
    ap.add_argument("--team-dir", default=os.environ.get("EPIC_TEAM"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--fixed-tau-v", type=float, default=0.30)
    ap.add_argument("--fixed-tau-n", type=float, default=0.40)
    args = ap.parse_args()
    if not args.team_dir:
        ap.error("Specify --team-dir or set EPIC_TEAM")

    m_dir = Path(args.manifest_dir)
    team = Path(args.team_dir)
    m2 = team / "results/member2_probe_hybrid"
    m34 = team / "results/sta_memory_hybrid-v3"

    train_sta = read_manifest(m_dir / "train_sta.jsonl")
    val_sta = read_manifest(m_dir / "val_sta.jsonl")
    val_ar = read_manifest(m_dir / "val_ar.jsonl")
    sta_by_id = {r["narration_id"]: r for r in val_sta}
    ar_by_id = {r["narration_id"]: r for r in val_ar}
    tail = json.loads((m_dir / "tail_classes.json").read_text(encoding="utf-8"))
    tv_set, tn_set = tail["verbs"], tail["nouns"]

    log_pi_v = class_log_prior([r["verb"] for r in train_sta], NUM_VERBS)
    log_pi_n = class_log_prior([r["noun"] for r in train_sta], NUM_NOUNS)

    print("=== 1. M2 AR TABLE (M1 evaluate_breakdown, ddof=1) ===", flush=True)
    print("| Mode | Params | All Top-1 | Seen | Unseen | Verb | Noun | Tail |", flush=True)
    print("|---|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for mode in ["mean_pool", "split_mean_mlp", "full_attn", "factorized"]:
        agg = {k: [] for k in ["all", "seen", "unseen", "verb", "noun", "tail"]}
        params = 0
        zv_e = zn_e = None
        for s in args.seeds:
            run_dir = m2 / f"AR_{mode}_seed{s}"
            params = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["parameters"]
            nids, zv, zn, yv, yn, uns, _ = load_val(run_dir / "val_outputs.npz", ar_by_id)
            r = evaluate_breakdown(zv, zn, yv, yn, task="AR", unseen_mask=uns, tail_verbs=tv_set, tail_nouns=tn_set)
            agg["all"].append(r["overall"]["action_top1"])
            agg["seen"].append(r["seen"]["action_top1"])
            agg["unseen"].append(r["unseen"]["action_top1"])
            agg["verb"].append(r["overall"]["verb_top1"])
            agg["noun"].append(r["overall"]["noun_top1"])
            agg["tail"].append(r["tail"]["action_top1"])
            zv_e = zv if zv_e is None else zv_e + zv
            zn_e = zn if zn_e is None else zn_e + zn
        f = lambda k: f"{np.mean(agg[k]):.2f} ± {np.std(agg[k], ddof=1):.2f}"
        print(f"| {mode} | {params/1e6:.2f}M | {f('all')} | {f('seen')} | {f('unseen')} | {f('verb')} | {f('noun')} | {f('tail')} |", flush=True)
        if mode == "factorized":
            r_ens = evaluate_breakdown(zv_e / len(args.seeds), zn_e / len(args.seeds), yv, yn, task="AR", unseen_mask=uns, tail_verbs=tv_set, tail_nouns=tn_set)
            print(
                f"| factorized (3-seed ens) | 3x{params/1e6:.2f}M | {r_ens['overall']['action_top1']:.2f} | "
                f"{r_ens['seen']['action_top1']:.2f} | {r_ens['unseen']['action_top1']:.2f} | "
                f"{r_ens['overall']['verb_top1']:.2f} | {r_ens['overall']['noun_top1']:.2f} | {r_ens['tail']['action_top1']:.2f} |",
                flush=True,
            )

    print("\n=== 2. M2 STA TABLE (M1 evaluate_breakdown, ddof=1) ===", flush=True)
    print("| Mode | Params | All MT5R | Seen | Unseen | Verb | Noun | Tail |", flush=True)
    print("|---|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for mode in ["mean_pool", "split_mean_mlp", "full_attn", "pred_17_only", "factorized_pred", "factorized_pred_1664", "factorized"]:
        agg = {k: [] for k in ["all", "seen", "unseen", "verb", "noun", "tail"]}
        params = 0
        for s in args.seeds:
            run_dir = m2 / f"STA_{mode}_seed{s}"
            params = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["parameters"]
            _, zv, zn, yv, yn, uns, _ = load_val(run_dir / "val_outputs.npz", sta_by_id)
            r = evaluate_breakdown(zv, zn, yv, yn, task="STA", unseen_mask=uns, tail_verbs=tv_set, tail_nouns=tn_set)
            agg["all"].append(r["overall"]["action_mt5r"])
            agg["seen"].append(r["seen"]["action_mt5r"])
            agg["unseen"].append(r["unseen"]["action_mt5r"])
            agg["verb"].append(r["overall"]["verb_mt5r"])
            agg["noun"].append(r["overall"]["noun_mt5r"])
            agg["tail"].append(r["tail"]["action_mt5r"])
        f = lambda k: f"{np.mean(agg[k]):.2f} ± {np.std(agg[k], ddof=1):.2f}"
        print(f"| {mode} | {params/1e6:.2f}M | {f('all')} | {f('seen')} | {f('unseen')} | {f('verb')} | {f('noun')} | {f('tail')} |", flush=True)

    print("\n=== 3. 3-SEED ENSEMBLE 5-SPLIT 2-FOLD OOF (ALL 9,466 VAL, COLD ROWS UNADJUSTED) ===", flush=True)
    print(
        f"| Model (3-seed Ensemble) | Raw All | Fixed ({args.fixed_tau_v:.2f}/{args.fixed_tau_n:.2f}) | "
        f"OOF All ({args.n_splits}-split) | OOF Seen | OOF Unseen | OOF Tail | Median (tv, tn) |",
        flush=True,
    )
    print("|---|---:|---:|---:|---:|---:|---:|---|", flush=True)

    taus = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    ens_models = [
        ("M2 STA_factorized", str(m2 / "STA_factorized_seed{seed}/val_outputs.npz")),
        ("M3 H+P frozenmem", str(m34 / "decoupled_S16_seed{seed}_psteps_warm_frozenmem/val_outputs.npz")),
        ("M4 H+P+F probe gfix", str(m34 / "decoupled_S16_seed{seed}_psteps_3way_HPF_probe_warm_frozenmem_gfix/val_outputs.npz")),
        ("M4 H+P+F p1664 gfix", str(m34 / "decoupled_S16_seed{seed}_psteps_3way_HPF_p1664_warm_frozenmem_gfix/val_outputs.npz")),
    ]

    for name, pat in ens_models:
        zv_e = zn_e = cold = nids = yv = yn = uns = None
        for s in args.seeds:
            n_i, zv, zn, y_v, y_n, u_m, c_m = load_val(Path(pat.format(seed=s)), sta_by_id)
            if nids is None:
                nids, yv, yn, uns, cold = n_i, y_v, y_n, u_m, c_m
                zv_e, zn_e = zv.copy(), zn.copy()
            else:
                assert n_i == nids, f"Event order mismatch on {name} seed {s}"
                zv_e += zv
                zn_e += zn
        zv_e /= len(args.seeds)
        zn_e /= len(args.seeds)
        ya = yv * NUM_NOUNS + yn

        r_raw = evaluate_breakdown(zv_e, zn_e, yv, yn, task="STA", unseen_mask=uns, tail_verbs=tv_set, tail_nouns=tn_set)

        zf_v, zf_n = zv_e.copy(), zn_e.copy()
        zf_v[~cold] = adjust(zv_e[~cold], log_pi_v, args.fixed_tau_v)
        zf_n[~cold] = adjust(zn_e[~cold], log_pi_n, args.fixed_tau_n)
        r_fix = evaluate_breakdown(zf_v, zf_n, yv, yn, task="STA", unseen_mask=uns, tail_verbs=tv_set, tail_nouns=tn_set)

        all_s, seen_s, uns_s, tail_s, chosen = [], [], [], [], []
        for sp_seed in range(args.n_splits):
            rng = np.random.default_rng(sp_seed)
            vs = sorted({sta_by_id[i]["video_id"] for i, u in zip(nids, uns) if not u})
            vu = sorted({sta_by_id[i]["video_id"] for i, u in zip(nids, uns) if u})
            rng.shuffle(vs)
            rng.shuffle(vu)
            ha = set(vs[: len(vs) // 2]) | set(vu[: len(vu) // 2])
            ma = np.array([sta_by_id[i]["video_id"] in ha for i in nids], dtype=bool)

            zvc, znc = zv_e.copy(), zn_e.copy()
            for ft, fe in [(ma, ~ma), (~ma, ma)]:
                pvs, pns = [], []
                for t in taus:
                    vt, nt = zv_e[ft].copy(), zn_e[ft].copy()
                    vt[~cold[ft]] = adjust(vt[~cold[ft]], log_pi_v, t)
                    nt[~cold[ft]] = adjust(nt[~cold[ft]], log_pi_n, t)
                    pvs.append(probabilities(vt, NUM_VERBS, "logits"))
                    pns.append(probabilities(nt, NUM_NOUNS, "logits"))
                best = (-1.0, 0, 0)
                for i, pv in enumerate(pvs):
                    for j, pn in enumerate(pns):
                        sc = mt5r_fast(ya[ft], action_top5(pv, pn, k=10))
                        if sc > best[0]:
                            best = (sc, i, j)
                tv, tn = taus[best[1]], taus[best[2]]
                fe_nc = fe & (~cold)
                zvc[fe_nc] = adjust(zv_e[fe_nc], log_pi_v, tv)
                znc[fe_nc] = adjust(zn_e[fe_nc], log_pi_n, tn)
                chosen.append((tv, tn))

            r_oof = evaluate_breakdown(zvc, znc, yv, yn, task="STA", unseen_mask=uns, tail_verbs=tv_set, tail_nouns=tn_set)
            all_s.append(r_oof["overall"]["action_mt5r"])
            seen_s.append(r_oof["seen"]["action_mt5r"])
            uns_s.append(r_oof["unseen"]["action_mt5r"])
            tail_s.append(r_oof["tail"]["action_mt5r"])

        tv_m = float(np.median([x[0] for x in chosen]))
        tn_m = float(np.median([x[1] for x in chosen]))
        print(
            f"| {name} | {r_raw['overall']['action_mt5r']:.2f} | {r_fix['overall']['action_mt5r']:.2f} | "
            f"{np.mean(all_s):.2f} ± {np.std(all_s, ddof=1):.2f} | {np.mean(seen_s):.2f} | "
            f"{np.mean(uns_s):.2f} | {np.mean(tail_s):.2f} | ({tv_m:.2f}, {tn_m:.2f}) |",
            flush=True,
        )


if __name__ == "__main__":
    main()
