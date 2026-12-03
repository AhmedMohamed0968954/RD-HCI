from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import torch

torch.set_num_threads(1)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from epic_starter.calibration import NUM_VERBS, NUM_NOUNS, adjust, class_log_prior
from epic_starter.data.manifests import read_manifest
from epic_starter.epic_metrics import action_top5, evaluate_breakdown, probabilities

m_dir = Path("manifests/hybrid-v3")
team = Path("/lustre1/scratch/394/vsc39484/epic-kitchens/team")
m2_root = team / "results/member2_probe_hybrid"
m34_root = team / "results/sta_memory_hybrid-v3"
sub_dir = team / "results/final_submission"

train_sta = read_manifest(m_dir / "train_sta.jsonl")
val_sta = read_manifest(m_dir / "val_sta.jsonl")
val_ar = read_manifest(m_dir / "val_ar.jsonl")
val_by_id = {r["narration_id"]: r for r in val_sta}
tail = json.loads((m_dir / "tail_classes.json").read_text())
tail_v, tail_n = set(tail["verbs"]), set(tail["nouns"])

log_pi_v = class_log_prior([r["verb"] for r in train_sta], NUM_VERBS)
log_pi_n = class_log_prior([r["noun"] for r in train_sta], NUM_NOUNS)

counts = np.zeros((NUM_VERBS, NUM_NOUNS), dtype=np.float64)
for r in train_sta:
    counts[int(r["verb"]), int(r["noun"])] += 1.0
sm = counts + 0.05
p_vn = sm / sm.sum()
pmi = np.log(p_vn / (p_vn.sum(axis=1, keepdims=True) * p_vn.sum(axis=0, keepdims=True)))


def mt5r_fast(y: np.ndarray, top5: np.ndarray) -> float:
    hit = (top5 == y[:, None]).any(axis=1).astype(np.float64)
    c = np.bincount(y)
    h = np.bincount(y, weights=hit)
    m = c > 0
    return float(100.0 * np.mean(h[m] / c[m]))


def load_val(npz_path: Path):
    d = np.load(npz_path, allow_pickle=False)
    zv = d["verb_logits"] if "verb_logits" in d else d["verb_output"]
    zn = d["noun_logits"] if "noun_logits" in d else d["noun_output"]
    nids = [str(x) for x in d["narration_id"]]
    yv = np.array([int(val_by_id[i]["verb"]) for i in nids], dtype=np.int64)
    yn = np.array([int(val_by_id[i]["noun"]) for i in nids], dtype=np.int64)
    unseen = np.array([val_by_id[i]["subset"] == "val_unseen" for i in nids], dtype=bool)
    return nids, zv.astype(np.float64), zn.astype(np.float64), yv, yn, unseen


def stratified_half_a(nids, unseen, seed=0):
    rng = np.random.default_rng(seed)
    vids_s = sorted({val_by_id[i]["video_id"] for i, u in zip(nids, unseen) if not u})
    vids_u = sorted({val_by_id[i]["video_id"] for i, u in zip(nids, unseen) if u})
    rng.shuffle(vids_s)
    rng.shuffle(vids_u)
    half_a = set(vids_s[: len(vids_s) // 2]) | set(vids_u[: len(vids_u) // 2])
    return np.array([val_by_id[i]["video_id"] in half_a for i in nids], dtype=bool)


def top5_with_pmi(vp, np_, gamma: float, k: int = 20):
    n = len(vp)
    lv = np.log(np.maximum(vp, 1e-12))
    ln = np.log(np.maximum(np_, 1e-12))
    cv = np.argpartition(-lv, k, axis=1)[:, :k]
    cn = np.argpartition(-ln, k, axis=1)[:, :k]
    rows = np.arange(n)[:, None]
    sc = (lv[rows, cv][:, :, None] + ln[rows, cn][:, None, :] + gamma * pmi[cv[:, :, None], cn[:, None, :]]).reshape(n, -1)
    ids = (cv[:, :, None] * NUM_NOUNS + cn[:, None, :]).reshape(n, -1)
    idx = np.argpartition(-sc, 5, axis=1)[:, :5]
    t_sc = np.take_along_axis(sc, idx, axis=1)
    t_id = np.take_along_axis(ids, idx, axis=1)
    order = np.lexsort((t_id, -t_sc), axis=1)
    return np.take_along_axis(t_id, order, axis=1)


# 1. AUDIT final_submission/submission_sta.pt
print("=== 1. AUDIT final_submission/submission_sta.pt ===", flush=True)
sub_sta = torch.load(sub_dir / "submission_sta.pt", map_location="cpu", weights_only=False)
sub_ids = [r["narration_id"] for r in sub_sta]
sub_v = np.stack([r["verb_output"].numpy() for r in sub_sta])
sub_n = np.stack([r["noun_output"].numpy() for r in sub_sta])

m4_best_pat = str(m34_root / "decoupled_S16_seed{seed}_psteps_3way_HPF_probe_warm_frozenmem_gfix")
raw_v = raw_n = cold = None
for s in [42, 1, 2]:
    z = np.load(Path(m4_best_pat.format(seed=s)) / "test_outputs.npz", allow_pickle=False)
    z_ids = [str(x) for x in z["narration_id"]]
    assert z_ids == sub_ids, f"ID order mismatch on seed {s}"
    v = z["verb_logits"] if "verb_logits" in z else z["verb_output"]
    n = z["noun_logits"] if "noun_logits" in z else z["noun_output"]
    raw_v = v.astype(np.float64) if raw_v is None else raw_v + v
    raw_n = n.astype(np.float64) if raw_n is None else raw_n + n
    cold = z["use_prior"].astype(bool) if "use_prior" in z else np.zeros(len(v), dtype=bool)
raw_v /= 3.0
raw_n /= 3.0

diff_v = np.abs(sub_v[~cold] - raw_v[~cold]).max()
diff_n = np.abs(sub_n[~cold] - raw_n[~cold]).max()
print(f"Max abs diff vs RAW 3-seed avg (non-cold-start): verb={diff_v:.6f}, noun={diff_n:.6f}", flush=True)
if diff_v < 1e-4 and diff_n < 1e-4:
    print("-> CONFIRMED: final_submission/submission_sta.pt is RAW (tau_v=0.0, tau_n=0.0)!", flush=True)
else:
    dv = (sub_v[~cold] - raw_v[~cold]).mean(axis=0)
    dn = (sub_n[~cold] - raw_n[~cold]).mean(axis=0)
    tv_est = float(np.polyfit(-log_pi_v, dv, 1)[0])
    tn_est = float(np.polyfit(-log_pi_n, dn, 1)[0])
    print(f"-> CALIBRATED! Implied tau_v ≈ {tv_est:.3f}, tau_n ≈ {tn_est:.3f}", flush=True)

# 2. UNIFIED FULL-VAL TABLE
print("\n=== 2. UNIFIED FULL-VAL STA TABLE (9,466 events, M1 evaluate_breakdown, 3-seed mean ± sd) ===", flush=True)
models_sta = [
    ("M2 mean_pool",              str(m2_root / "STA_mean_pool_seed{seed}/val_outputs.npz")),
    ("M2 split_mean_mlp",         str(m2_root / "STA_split_mean_mlp_seed{seed}/val_outputs.npz")),
    ("M2 full_attn",              str(m2_root / "STA_full_attn_seed{seed}/val_outputs.npz")),
    ("M2 pred_17_only",           str(m2_root / "STA_pred_17_only_seed{seed}/val_outputs.npz")),
    ("M2 factorized_pred (1024)", str(m2_root / "STA_factorized_pred_seed{seed}/val_outputs.npz")),
    ("M2 factorized_pred_1664",   str(m2_root / "STA_factorized_pred_1664_seed{seed}/val_outputs.npz")),
    ("M2 factorized (obs)",       str(m2_root / "STA_factorized_seed{seed}/val_outputs.npz")),
    ("M3 Present-only (_3way_P)", str(m34_root / "decoupled_S16_seed{seed}_psteps_3way_P/val_outputs.npz")),
    ("M3 H+P frozenmem",          str(m34_root / "decoupled_S16_seed{seed}_psteps_warm_frozenmem/val_outputs.npz")),
    ("M4 H+P + 3 fixes",          str(m34_root / "decoupled_S16_seed{seed}_psteps_3way_warm_frozenmem_gfix/val_outputs.npz")),
    ("M4 H+P+F probe (no fix)",   str(m34_root / "decoupled_S16_seed{seed}_psteps_3way_HPF_probe_warm_frozenmem/val_outputs.npz")),
    ("M4 H+P+F probe (3 fixes)",  str(m34_root / "decoupled_S16_seed{seed}_psteps_3way_HPF_probe_warm_frozenmem_gfix/val_outputs.npz")),
    ("M4 H+P+F p17 (3 fixes)",    str(m34_root / "decoupled_S16_seed{seed}_psteps_3way_HPF_p17_warm_frozenmem_gfix/val_outputs.npz")),
    ("M4 H+P+F p1664 (3 fixes)",  str(m34_root / "decoupled_S16_seed{seed}_psteps_3way_HPF_p1664_warm_frozenmem_gfix/val_outputs.npz")),
]
print("| Model | All MT5R | Seen | Unseen | Verb | Noun | Tail |", flush=True)
print("|---|---:|---:|---:|---:|---:|---:|", flush=True)
for label, pat in models_sta:
    agg = {k: [] for k in ["all", "seen", "unseen", "verb", "noun", "tail"]}
    missing = False
    for s in [42, 1, 2]:
        fp = Path(pat.format(seed=s))
        if not fp.is_file():
            print(f"| {label} | MISSING: {fp} |", flush=True)
            missing = True
            break
        _, zv, zn, yv, yn, uns = load_val(fp)
        r = evaluate_breakdown(zv, zn, yv, yn, task="STA", unseen_mask=uns, tail_verbs=tail_v, tail_nouns=tail_n)
        agg["all"].append(r["overall"]["action_mt5r"])
        agg["seen"].append(r["seen"]["action_mt5r"])
        agg["unseen"].append(r["unseen"]["action_mt5r"])
        agg["verb"].append(r["overall"]["verb_mt5r"])
        agg["noun"].append(r["overall"]["noun_mt5r"])
        agg["tail"].append(r["tail"]["action_mt5r"])
    if not missing:
        f = lambda k: f"{np.mean(agg[k]):.2f} ± {np.std(agg[k]):.2f}"
        print(f"| {label} | {f('all')} | {f('seen')} | {f('unseen')} | {f('verb')} | {f('noun')} | {f('tail')} |", flush=True)

# 3. 2-FOLD OOF CALIBRATION ON FULL VAL (9,466 events, leak-free)
def eval_oof_full(zv, zn, yv, yn, uns, nids):
    ya = yv * NUM_NOUNS + yn
    tail_m = np.isin(yv, list(tail_v)) | np.isin(yn, list(tail_n))
    half_a = stratified_half_a(nids, uns, seed=0)
    taus = [0.0, 0.15, 0.25, 0.35, 0.5, 0.75]
    gammas = [0.25, 0.5, 0.75]

    zv_cal = np.zeros_like(zv)
    zn_cal = np.zeros_like(zn)
    top5_pmi = np.zeros((len(ya), 5), dtype=np.int64)
    chosen = []

    for fold_tune, fold_eval in [(half_a, ~half_a), (~half_a, half_a)]:
        pv_list = [probabilities(adjust(zv[fold_tune], log_pi_v, t), NUM_VERBS, "logits") for t in taus]
        pn_list = [probabilities(adjust(zn[fold_tune], log_pi_n, t), NUM_NOUNS, "logits") for t in taus]
        ya_t = ya[fold_tune]
        best_s, best_ij = -1.0, (0, 0)
        for i, vp in enumerate(pv_list):
            for j, np_ in enumerate(pn_list):
                sc = mt5r_fast(ya_t, action_top5(vp, np_, k=10))
                if sc > best_s:
                    best_s, best_ij = sc, (i, j)
        tv, tn = taus[best_ij[0]], taus[best_ij[1]]
        zv_cal[fold_eval] = adjust(zv[fold_eval], log_pi_v, tv)
        zn_cal[fold_eval] = adjust(zn[fold_eval], log_pi_n, tn)

        vp_t, np_t = pv_list[best_ij[0]], pn_list[best_ij[1]]
        best_gs, best_g = -1.0, 0.0
        for g in gammas:
            sc = mt5r_fast(ya_t, top5_with_pmi(vp_t, np_t, g))
            if sc > best_gs:
                best_gs, best_g = sc, g

        vp_e = probabilities(zv_cal[fold_eval], NUM_VERBS, "logits")
        np_e = probabilities(zn_cal[fold_eval], NUM_NOUNS, "logits")
        top5_pmi[fold_eval] = top5_with_pmi(vp_e, np_e, best_g)
        chosen.append((tv, tn, best_g))

    r_raw = evaluate_breakdown(zv, zn, yv, yn, task="STA", unseen_mask=uns, tail_verbs=tail_v, tail_nouns=tail_n)
    r_adj = evaluate_breakdown(zv_cal, zn_cal, yv, yn, task="STA", unseen_mask=uns, tail_verbs=tail_v, tail_nouns=tail_n)
    pmi_res = {
        "all": mt5r_fast(ya, top5_pmi),
        "seen": mt5r_fast(ya[~uns], top5_pmi[~uns]),
        "unseen": mt5r_fast(ya[uns], top5_pmi[uns]),
        "tail": mt5r_fast(ya[tail_m], top5_pmi[tail_m]),
    }
    return r_raw, r_adj, pmi_res, chosen


print("\n=== 3. 2-FOLD OOF CALIBRATION ON FULL VAL (9,466 events, 3-seed ensembles) ===", flush=True)
print("| Model (3-seed Ensemble) | Stage | All MT5R | Seen | Unseen | Tail | OOF (tv, tn, g) |", flush=True)
print("|---|---|---:|---:|---:|---:|---|", flush=True)
for label, pat in [
    ("M2 STA_factorized (ens)",   str(m2_root / "STA_factorized_seed{seed}/val_outputs.npz")),
    ("M3 H+P frozenmem (ens)",    str(m34_root / "decoupled_S16_seed{seed}_psteps_warm_frozenmem/val_outputs.npz")),
    ("M4 H+P+F probe gfix (ens)", str(m34_root / "decoupled_S16_seed{seed}_psteps_3way_HPF_probe_warm_frozenmem_gfix/val_outputs.npz")),
    ("M4 H+P+F p1664 gfix (ens)", str(m34_root / "decoupled_S16_seed{seed}_psteps_3way_HPF_p1664_warm_frozenmem_gfix/val_outputs.npz")),
]:
    zv_e = zn_e = None
    for s in [42, 1, 2]:
        nids, zv, zn, yv, yn, uns = load_val(Path(pat.format(seed=s)))
        zv_e = zv if zv_e is None else zv_e + zv
        zn_e = zn if zn_e is None else zn_e + zn
    zv_e /= 3.0
    zn_e /= 3.0
    r_raw, r_adj, pmi_res, chosen = eval_oof_full(zv_e, zn_e, yv, yn, uns, nids)
    print(f"| {label} | Raw | {r_raw['overall']['action_mt5r']:.2f} | {r_raw['seen']['action_mt5r']:.2f} | {r_raw['unseen']['action_mt5r']:.2f} | {r_raw['tail']['action_mt5r']:.2f} | - |", flush=True)
    print(f"| {label} | OOF Logit Adj | {r_adj['overall']['action_mt5r']:.2f} | {r_adj['seen']['action_mt5r']:.2f} | {r_adj['unseen']['action_mt5r']:.2f} | {r_adj['tail']['action_mt5r']:.2f} | {chosen} |", flush=True)
    print(f"| {label} | OOF + Smoothed PMI | {pmi_res['all']:.2f} | {pmi_res['seen']:.2f} | {pmi_res['unseen']:.2f} | {pmi_res['tail']:.2f} | {chosen} |", flush=True)

# 4. AR 3-SEED ENSEMBLE FULL-VAL CHECK
print("\n=== 4. AR_factorized 3-SEED ENSEMBLE FULL VAL (M1 evaluate_breakdown) ===", flush=True)
val_ar_by_id = {r["narration_id"]: r for r in val_ar}
zv_e = zn_e = None
for s in [42, 1, 2]:
    d = np.load(m2_root / f"AR_factorized_seed{s}/val_outputs.npz", allow_pickle=False)
    nids = [str(x) for x in d["narration_id"]]
    zv = d["verb_logits"].astype(np.float64)
    zn = d["noun_logits"].astype(np.float64)
    zv_e = zv if zv_e is None else zv_e + zv
    zn_e = zn if zn_e is None else zn_e + zn
zv_e /= 3.0
zn_e /= 3.0
yv = np.array([int(val_ar_by_id[i]["verb"]) for i in nids])
yn = np.array([int(val_ar_by_id[i]["noun"]) for i in nids])
uns = np.array([val_ar_by_id[i]["subset"] == "val_unseen" for i in nids])
r_ar = evaluate_breakdown(zv_e, zn_e, yv, yn, task="AR", unseen_mask=uns, tail_verbs=tail_v, tail_nouns=tail_n)
print(
    f"AR_factorized 3-seed Ensemble: All Top1={r_ar['overall']['action_top1']:.2f}% | "
    f"Seen={r_ar['seen']['action_top1']:.2f}% | Unseen={r_ar['unseen']['action_top1']:.2f}% | "
    f"Tail={r_ar['tail']['action_top1']:.2f}% | Verb={r_ar['overall']['verb_top1']:.2f}% | "
    f"Noun={r_ar['overall']['noun_top1']:.2f}%",
    flush=True,
)
