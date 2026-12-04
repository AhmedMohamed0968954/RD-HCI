"""Tune and evaluate the submitted calibration on the full validation split, out of fold (AR and STA).

The calibration is ``epic_starter.calibration.calibrate_scores``, the same function the packager
(``scripts/predict_test_probes.py``) applies to the hidden test:

    verb / noun scores   z - tau * log pi                     (logit adjustment, tau_v and tau_n)
    action scores        w * log p_v + log p_n + gamma * PMI  (sent as ``action_output``)

with pi and PMI from the training split only and STA cold-start events (no video before the cutoff)
left at their training prior. It is applied to exactly what is submitted: for each model the average
of its seeds' ``val_outputs.npz`` logits and, with several models (``--runs A B``), the mean of the
models' log-softmax (``calibration.combine_models``).

Each task is tuned for its leaderboard metric: Action Top-1 for AR, Action class-mean Top-5 recall
(MT5R) for STA.

Protocol (no validation label is used to score the parameters it chose): validation videos are split
in two halves, stratified by seen / unseen participants; (tau_v, tau_n, gamma) is chosen on one half
and applied to the other, and vice versa. The metric is computed once over the concatenated
out-of-fold predictions of all validation events (scoring halves separately inflates MT5R), and the
procedure is repeated for several random halvings (mean ± sd). Rows with the same protocol:
uncalibrated; logit adjustment only (gamma = 0, w = 1); + PMI (tau_v, tau_n, gamma; w = 1); + verb
weight (then w and gamma with the taus kept); and that last row scored over all 29,100 actions instead
of each event's top-30 verbs x top-30 nouns (same fold choices; the grid is used for the search). The
parameters for the hidden test are then refit on all validation events; the out-of-fold score is their
estimate. Epochs
and configurations were already selected on this validation split, so all rows share that (small)
optimism; comparing models or ensembles by these rows adds a little more.

    T="$EPIC_TEAM/results"
    python scripts/tune_calibration.py --task STA \\
        --runs "$T/sta_memory_hybrid-v3/decoupled_S16_seed{seed}_psteps_3way_HPF_p1664_warm_frozenmem_gfix" \\
        --out "$EPIC_PROJECT/submissions/calibration_sta.json"
    python scripts/tune_calibration.py --task AR \\
        --runs "$T/member2_probe_hybrid/AR_factorized_seed{seed}" "$T/member2_probe_hybrid/AR_full_attn_seed{seed}" \\
        --out "$EPIC_PROJECT/submissions/calibration_ar.json"

CPU only, a few minutes per configuration; run it on a compute node.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shlex
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epic_starter.calibration import (NUM_NOUNS, NUM_VERBS, adjust, calibrate_scores, class_log_prior,
                                      combine_models, pair_pmi)
from epic_starter.data.manifests import read_manifest
from epic_starter.epic_metrics import rank5, scores_for

DEFAULT_TAUS = {"STA": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "AR": [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]}
DEFAULT_GAMMAS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
DEFAULT_VERB_WEIGHTS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
METRIC = {"AR": "top1", "STA": "mt5r"}
K = 30      # candidate verbs / nouns per event, as in calibration.action_scores


def load_seed_average(pattern: str, seeds: list[int]):
    """One model: the average of its seeds' validation logits, with event order and cold-start flags."""
    ids = cold = zv = zn = None
    for s in seeds:
        path = Path(pattern.format(seed=s)) / "val_outputs.npz"
        with np.load(path, allow_pickle=False) as d:
            nid = [str(x) for x in d["narration_id"]]
            v, n = d["verb_logits"].astype(np.float64), d["noun_logits"].astype(np.float64)
            c = d["use_prior"].astype(bool) if "use_prior" in d.files else np.zeros(len(nid), bool)
        if ids is None:
            ids, cold, zv, zn = nid, c, v, n
        else:
            if nid != ids:
                raise ValueError(f"{path}: event order differs from seed {seeds[0]}")
            if not np.array_equal(c, cold):
                raise ValueError(f"{path}: cold-start rows differ from seed {seeds[0]}")
            zv, zn = zv + v, zn + n
    return ids, cold, zv / len(seeds), zn / len(seeds)


def load_ensemble(patterns: list[str], seeds: list[int]):
    """Seed average per model, then calibration.combine_models across models (events aligned by ID)."""
    ids, cold, zv0, zn0 = load_seed_average(patterns[0], seeds)
    verbs, nouns = [zv0], [zn0]
    for pattern in patterns[1:]:
        other, c, v, n = load_seed_average(pattern, seeds)
        if set(other) != set(ids):
            raise ValueError(f"{pattern}: validation events differ from {patterns[0]}")
        order = {nid: i for i, nid in enumerate(other)}
        idx = np.array([order[nid] for nid in ids])
        if not np.array_equal(c[idx], cold):
            raise ValueError(f"{pattern}: cold-start rows differ from {patterns[0]}")
        verbs.append(v[idx])
        nouns.append(n[idx])
    return ids, cold, combine_models(verbs), combine_models(nouns)


def halves(video_ids: list[str], unseen: np.ndarray, seed: int) -> np.ndarray:
    """Random half of the validation videos, drawn separately among seen and unseen participants."""
    rng = np.random.default_rng(seed)
    first = set()
    for group in (False, True):
        vids = sorted({v for v, u in zip(video_ids, unseen) if u == group})
        rng.shuffle(vids)
        first |= set(vids[: len(vids) // 2])
    return np.array([v in first for v in video_ids])


class Grid:
    """Action top-5 of every (tau_v, tau_n, gamma) for the warm (non cold-start) events, with the
    log-softmax and candidate sets cached per tau. Mirrors calibration.action_scores; the chosen
    parameters are re-scored with calibrate_scores itself before they are reported."""

    def __init__(self, zv, zn, log_pi_v, log_pi_n, pmi, taus):
        self.taus, self.pmi = list(taus), pmi
        self.v = [self._prep(adjust(zv, log_pi_v, t)) for t in self.taus]
        self.n = [self._prep(adjust(zn, log_pi_n, t)) for t in self.taus]

    @staticmethod
    def _prep(z):
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        cand = np.argsort(-logp, axis=1, kind="stable")[:, :K]
        return cand, np.take_along_axis(logp, cand, axis=1)

    def top5(self, rows, i, j, gammas, verb_weight=1.0):
        cv, lv = self.v[i][0][rows], self.v[i][1][rows]
        cn, ln = self.n[j][0][rows], self.n[j][1][rows]
        m = len(cv)
        base = (verb_weight * lv[:, :, None] + ln[:, None, :]).reshape(m, -1)
        ids = (cv[:, :, None] * NUM_NOUNS + cn[:, None, :]).reshape(m, -1)
        pmi = self.pmi[cv[:, :, None], cn[:, None, :]].reshape(m, -1)
        out = []
        for g in gammas:
            score = base + g * pmi if g else base
            # best 10 by partition, then the exact (score desc, ID asc) order of those: identical to a
            # full sort unless more than five candidates tie with the fifth (checked on the refit)
            part = np.argpartition(-score, 10, axis=1)[:, :10]
            s10, i10 = np.take_along_axis(score, part, axis=1), np.take_along_axis(ids, part, axis=1)
            order = np.lexsort((i10, -s10), axis=1)[:, :5]
            out.append(np.take_along_axis(i10, order, axis=1))
        return out


def score(y, top5, metric):
    return scores_for(y, top5)[metric]


def breakdown(ya, yv, yn, top_a, top_v, top_n, unseen, tail_a, metric):
    return {"action": score(ya, top_a, metric), "seen": score(ya[~unseen], top_a[~unseen], metric),
            "unseen": score(ya[unseen], top_a[unseen], metric), "tail": score(ya[tail_a], top_a[tail_a], metric),
            "verb": score(yv, top_v, metric), "noun": score(yn, top_n, metric)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["AR", "STA"], required=True)
    ap.add_argument("--runs", nargs="+", required=True,
                    help="run folder(s) with {seed} holding val_outputs.npz; several = ensemble")
    ap.add_argument("--manifest-dir", default="manifests/hybrid-v3")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    ap.add_argument("--n-splits", type=int, default=5, help="random halvings of the validation videos")
    ap.add_argument("--taus", nargs="+", type=float, help="default: 0..0.6 (STA), 0..0.3 (AR)")
    ap.add_argument("--gammas", nargs="+", type=float, default=DEFAULT_GAMMAS)
    ap.add_argument("--verb-weights", nargs="+", type=float, default=DEFAULT_VERB_WEIGHTS)
    ap.add_argument("--pmi-alpha", type=float, default=0.05)
    ap.add_argument("--out", help="write the table and the refit parameters here (JSON)")
    a = ap.parse_args(argv)
    if 0.0 not in a.gammas:
        ap.error("--gammas must include 0 (the logit-adjustment-only row)")
    if 1.0 not in a.verb_weights:
        ap.error("--verb-weights must include 1")
    taus = a.taus or DEFAULT_TAUS[a.task]
    metric = METRIC[a.task]
    label = "Action Top-1" if a.task == "AR" else "Action MT5R"
    t0 = time.time()

    m_dir = Path(a.manifest_dir)
    task = a.task.lower()
    train = read_manifest(m_dir / f"train_{task}.jsonl")
    val = {r["narration_id"]: r for r in read_manifest(m_dir / f"val_{task}.jsonl")}
    tail = json.loads((m_dir / "tail_classes.json").read_text(encoding="utf-8"))
    log_pi_v = class_log_prior([r["verb"] for r in train], NUM_VERBS)
    log_pi_n = class_log_prior([r["noun"] for r in train], NUM_NOUNS)
    pmi = pair_pmi([r["verb"] for r in train], [r["noun"] for r in train], alpha=a.pmi_alpha)

    ids, cold, zv, zn = load_ensemble(a.runs, a.seeds)
    if set(ids) != set(val):
        raise ValueError("val_outputs.npz does not cover exactly the manifest's validation events")
    rows = [val[i] for i in ids]
    yv = np.array([r["verb"] for r in rows], dtype=np.int64)
    yn = np.array([r["noun"] for r in rows], dtype=np.int64)
    ya = yv * NUM_NOUNS + yn
    train_participants = {r["participant_id"] for r in train}
    unseen = np.array([r["participant_id"] not in train_participants for r in rows])
    tail_a = np.isin(yv, tail["verbs"]) | np.isin(yn, tail["nouns"])
    videos = [r["video_id"] for r in rows]
    warm = ~cold
    n = len(ids)
    print(f"{a.task}: " + " + ".join(a.runs) +
          f"\n{n} validation events ({unseen.sum()} unseen participants, {cold.sum()} cold start), seeds {a.seeds}, "
          f"tuned for {label}", flush=True)

    def calibrated(tv, tn, g, w=1.0, k=30):
        v, nn, act, _ = calibrate_scores(zv, zn, log_pi_v, log_pi_n, pmi, tv, tn, g, cold=cold, top=5,
                                         verb_weight=w, k=k)
        return act, rank5(v), rank5(nn)

    top_cold, raw_v, raw_n = calibrated(0.0, 0.0, 0.0)          # cold rows never change
    grid = Grid(zv[warm], zn[warm], log_pi_v, log_pi_n, pmi, taus)
    warm_index = np.cumsum(warm) - 1                              # event -> row of the warm grid

    def tune(fit, gammas, weights=(1.0,)):
        """(score, (tau_v, tau_n, gamma, w)) with the best action metric on the events ``fit``: taus and
        gamma at w = 1, then (with more than one w) w and gamma with those taus kept."""
        rw = np.zeros(warm.sum(), dtype=bool)
        rw[warm_index[fit & warm]] = True
        rc = fit & cold
        y = np.concatenate([ya[warm][rw], ya[rc]])

        def search(pairs, ws, gs):
            best = (-1.0, None)
            for (i, j) in pairs:
                for w in ws:
                    for g, top in zip(gs, grid.top5(rw, i, j, gs, w)):
                        value = score(y, np.concatenate([top, top_cold[rc]]), metric)
                        if value > best[0] + 1e-12:
                            best = (value, (taus[i], taus[j], g, w))
            return best

        best = search([(i, j) for i in range(len(taus)) for j in range(len(taus))], [1.0], gammas)
        if len(weights) > 1:
            tv, tn = best[1][0], best[1][1]
            second = search([(taus.index(tv), taus.index(tn))], weights, gammas)
            if second[0] > best[0] + 1e-12:
                best = second
        return best

    def oof(gammas, weights=(1.0,), k_final=30, fixed=None):
        """Out-of-fold breakdown per halving and the parameters chosen in each fold; ``fixed`` re-scores
        given fold choices (with k_final candidates) instead of tuning."""
        per_split, chosen = [], []
        folds = iter(fixed) if fixed is not None else None
        for split in range(a.n_splits):
            first = halves(videos, unseen, split)
            top_a, top_v, top_n = top_cold.copy(), raw_v.copy(), raw_n.copy()
            for fit, apply in ((first, ~first), (~first, first)):
                params = next(folds) if folds is not None else tune(fit, gammas, weights)[1]
                chosen.append(params)
                act, v, nn = calibrated(*params, k=k_final)
                top_a[apply], top_v[apply], top_n[apply] = act[apply], v[apply], nn[apply]
            per_split.append(breakdown(ya, yv, yn, top_a, top_v, top_n, unseen, tail_a, metric))
        return per_split, chosen

    def summary(per_split):
        return {k: (float(np.mean([s[k] for s in per_split])),
                    float(np.std([s[k] for s in per_split], ddof=1)) if len(per_split) > 1 else 0.0)
                for k in per_split[0]}

    raw = breakdown(ya, yv, yn, top_cold, raw_v, raw_n, unseen, tail_a, metric)
    la_splits, la_chosen = oof([0.0])
    pmi_splits, pmi_chosen = oof(a.gammas)
    w_splits, w_chosen = oof(a.gammas, a.verb_weights)
    all_splits, _ = oof(a.gammas, k_final=None, fixed=w_chosen)
    all_rows = np.ones(n, dtype=bool)
    fits = {"logit_adjustment": tune(all_rows, [0.0]), "logit_adjustment_pmi": tune(all_rows, a.gammas),
            "logit_adjustment_pmi_verb_weight": tune(all_rows, a.gammas, a.verb_weights)}

    # The refit parameters, re-scored with the packaged function itself (guards the cached grid).
    for name, (value, params) in fits.items():
        check = score(ya, calibrated(*params)[0], metric)
        if abs(check - value) > 1e-6:
            raise RuntimeError(f"{name}: cached grid {value:.4f} != calibrate_scores {check:.4f}")
    # the hidden-test parameters come from the best out-of-fold row (the verb weight only if it helped there)
    use_weight = summary(w_splits)["action"][0] > summary(pmi_splits)["action"][0]
    final = fits["logit_adjustment_pmi_verb_weight" if use_weight else "logit_adjustment_pmi"]
    final_all = score(ya, calibrated(*final[1], k=None)[0], metric)

    rows_out = [("Uncalibrated", {k: (v, 0.0) for k, v in raw.items()}, None),
                ("Logit adjustment (OOF)", summary(la_splits), la_chosen),
                ("Logit adjustment + PMI (OOF)", summary(pmi_splits), pmi_chosen),
                ("+ verb weight (OOF)", summary(w_splits), w_chosen),
                ("+ verb weight, all 29,100 actions (OOF)", summary(all_splits), None)]
    unit = "Top-1 accuracy" if a.task == "AR" else "class-mean Top-5 recall (MT5R)"
    print(f"\n{a.task} {unit} (%), all {n} validation events, {a.n_splits} random halvings x 2 folds "
          f"(mean ± sd over halvings); verb / noun do not depend on gamma or w.\n")
    print("| Calibration | Action | Seen | Unseen | Tail | Verb | Noun |")
    print("|---|---|---|---|---|---|---|")
    for name, s_, _ in rows_out:
        cells = [f"{s_[k][0]:.2f} ± {s_[k][1]:.2f}" if s_[k][1] else f"{s_[k][0]:.2f}"
                 for k in ("action", "seen", "unseen", "tail", "verb", "noun")]
        print(f"| {name} | " + " | ".join(cells) + " |")
    for name, _, chosen in rows_out[1:4]:
        print(f"{name}: fold choices (tau_v, tau_n, gamma, w) = " +
              ", ".join("(" + ", ".join(f"{x:g}" for x in c) + ")" for c in chosen))
    print("\nRefit on all validation events (use these for the hidden test; their in-sample scores "
          "are optimistic, the OOF rows above are the estimate):")
    for name, (value, (tv, tn, g, w)) in fits.items():
        print(f"  {name:34s} tau_v={tv:g} tau_n={tn:g} gamma={g:g} w={w:g}   (in-sample {value:.2f})")
    use_all = use_weight and summary(all_splits)["action"][0] > summary(w_splits)["action"][0]
    print(f"  {'chosen, all 29,100 actions':34s} (in-sample {final_all:.2f})")
    print(f"Chosen for the hidden test: {'+ verb weight' if use_weight else 'logit adjustment + PMI'}"
          f"{' over all actions' if use_all else ''} (best out-of-fold row)")
    tv, tn, g, w = final[1]
    prefix = "--ar" if a.task == "AR" else "--sta"
    runs = " ".join(shlex.quote(r) for r in a.runs)
    print(f"\nPackaging flags (best out-of-fold row):\n  {prefix}-runs {runs} {prefix}-tau-v {tv:g} {prefix}-tau-n {tn:g} "
          f"{prefix}-pmi-gamma {g:g} {prefix}-verb-weight {w:g} --pmi-alpha {a.pmi_alpha:g}"
          + (f" {prefix}-all-actions" if use_all else ""))
    print(f"\n({time.time() - t0:.0f} s)")

    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "task": a.task, "metric": label, "runs": a.runs, "seeds": a.seeds, "manifest_dir": str(m_dir),
            "events": n, "cold_start_events": int(cold.sum()), "n_splits": a.n_splits, "taus": taus,
            "gammas": a.gammas, "pmi_alpha": a.pmi_alpha,
            "verb_weights": a.verb_weights,
            "rows": {name: s_ for name, s_, _ in rows_out},
            "fold_choices": {name: c for name, _, c in rows_out[1:4]},
            "refit": {name: {"tau_v": p[0], "tau_n": p[1], "gamma": p[2], "verb_weight": p[3], "in_sample": v}
                      for name, (v, p) in fits.items()},
            "final": {"tau_v": tv, "tau_n": tn, "gamma": g, "verb_weight": w, "all_actions": bool(use_all),
                      "row": "+ verb weight (OOF)" if use_weight else "Logit adjustment + PMI (OOF)",
                      "in_sample_all_actions": final_all},
        }, indent=2), encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
