"""Tune and evaluate the submitted STA calibration on the full validation split, out of fold.

The calibration is ``epic_starter.calibration.calibrate_sta``, the same function the packager
(``scripts/predict_test_probes.py``) applies to the hidden test:

    verb / noun scores   z - tau * log pi                 (logit adjustment, tau_v and tau_n)
    action scores        log p_v + log p_n + gamma * PMI  (pair term, sent as ``action_output``)

with pi and PMI from the training split only and cold-start events (no video before the cutoff)
left at their training prior. It is applied to the 3-seed average of a run's ``val_outputs.npz``,
i.e. to exactly what is submitted.

Protocol (no validation label is used to score the parameters it chose): validation videos are
split in two halves, stratified by seen / unseen participants; (tau_v, tau_n, gamma) is chosen on
one half and applied to the other, and vice versa. Action MT5R is computed once over the
concatenated out-of-fold predictions of all validation events (scoring halves separately inflates
MT5R), and the whole procedure is repeated for several random halvings (mean ± sd). Three rows are
reported with the same protocol: uncalibrated, logit adjustment only (gamma = 0), and logit
adjustment + PMI. The parameters for the hidden test are then refit on all validation events; the
out-of-fold score is their estimate. Epochs and configurations were already selected on this
validation split, so all rows share that (small) optimism.

    python scripts/tune_sta_calibration.py \\
        --sta-runs "$EPIC_TEAM/results/sta_memory_hybrid-v3/decoupled_S16_seed{seed}_psteps_3way_HPF_p1664_warm_frozenmem_gfix" \\
        --out "$EPIC_TEAM/results/final_submission_calibration/p1664_gfix.json"

CPU only, a few minutes per model; run it on a compute node.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epic_starter.calibration import (NUM_NOUNS, NUM_VERBS, adjust, calibrate_sta, class_log_prior,
                                      pair_pmi)
from epic_starter.data.manifests import read_manifest
from epic_starter.epic_metrics import rank5, scores_for

DEFAULT_TAUS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
DEFAULT_GAMMAS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
K = 30      # candidate verbs / nouns per event, as in calibration.action_scores


def load_val_ensemble(pattern: str, seeds: list[int]):
    """3-seed average of a run's validation logits, with its event order and cold-start flags."""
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
    parameters are re-scored with calibrate_sta itself before they are reported."""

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

    def top5(self, rows, i, j, gammas):
        cv, lv = self.v[i][0][rows], self.v[i][1][rows]
        cn, ln = self.n[j][0][rows], self.n[j][1][rows]
        m = len(cv)
        base = (lv[:, :, None] + ln[:, None, :]).reshape(m, -1)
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


def mt5r(y, top5):
    return scores_for(y, top5)["mt5r"]


def breakdown(ya, yv, yn, top_a, top_v, top_n, unseen, tail_a):
    return {"action_mt5r": mt5r(ya, top_a), "seen": mt5r(ya[~unseen], top_a[~unseen]),
            "unseen": mt5r(ya[unseen], top_a[unseen]), "tail": mt5r(ya[tail_a], top_a[tail_a]),
            "verb_mt5r": mt5r(yv, top_v), "noun_mt5r": mt5r(yn, top_n)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sta-runs", required=True, help="run folder with {seed} holding val_outputs.npz")
    ap.add_argument("--manifest-dir", default="manifests/hybrid-v3")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    ap.add_argument("--n-splits", type=int, default=5, help="random halvings of the validation videos")
    ap.add_argument("--taus", nargs="+", type=float, default=DEFAULT_TAUS)
    ap.add_argument("--gammas", nargs="+", type=float, default=DEFAULT_GAMMAS)
    ap.add_argument("--pmi-alpha", type=float, default=0.05)
    ap.add_argument("--out", help="write the table and the refit parameters here (JSON)")
    a = ap.parse_args(argv)
    if 0.0 not in a.gammas:
        ap.error("--gammas must include 0 (the logit-adjustment-only row)")
    t0 = time.time()

    m_dir = Path(a.manifest_dir)
    train = read_manifest(m_dir / "train_sta.jsonl")
    val = {r["narration_id"]: r for r in read_manifest(m_dir / "val_sta.jsonl")}
    tail = json.loads((m_dir / "tail_classes.json").read_text(encoding="utf-8"))
    log_pi_v = class_log_prior([r["verb"] for r in train], NUM_VERBS)
    log_pi_n = class_log_prior([r["noun"] for r in train], NUM_NOUNS)
    pmi = pair_pmi([r["verb"] for r in train], [r["noun"] for r in train], alpha=a.pmi_alpha)

    ids, cold, zv, zn = load_val_ensemble(a.sta_runs, a.seeds)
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
    print(f"{a.sta_runs}\n{n} validation events ({unseen.sum()} unseen participants, {cold.sum()} cold start), "
          f"seeds {a.seeds}", flush=True)

    def calibrated(tv, tn, g):
        v, nn, act, _ = calibrate_sta(zv, zn, cold, log_pi_v, log_pi_n, pmi, tv, tn, g, top=5)
        return act, rank5(v), rank5(nn)

    top_cold, raw_v, raw_n = calibrated(0.0, 0.0, 0.0)          # cold rows never change
    grid = Grid(zv[warm], zn[warm], log_pi_v, log_pi_n, pmi, a.taus)
    warm_index = np.cumsum(warm) - 1                              # event -> row of the warm grid

    def tune(fit, gammas):
        """(score, (tau_v, tau_n, gamma)) with the best Action MT5R on the events ``fit``."""
        rw = np.zeros(warm.sum(), dtype=bool)
        rw[warm_index[fit & warm]] = True
        rc = fit & cold
        y = np.concatenate([ya[warm][rw], ya[rc]])
        best = (-1.0, None)
        for i, tv in enumerate(a.taus):
            for j, tn in enumerate(a.taus):
                for g, top in zip(gammas, grid.top5(rw, i, j, gammas)):
                    score = mt5r(y, np.concatenate([top, top_cold[rc]]))
                    if score > best[0] + 1e-12:
                        best = (score, (tv, tn, g))
        return best

    def oof(gammas):
        """Out-of-fold breakdown per halving and the parameters chosen in each fold."""
        per_split, chosen = [], []
        for split in range(a.n_splits):
            first = halves(videos, unseen, split)
            top_a, top_v, top_n = top_cold.copy(), raw_v.copy(), raw_n.copy()
            for fit, apply in ((first, ~first), (~first, first)):
                _, params = tune(fit, gammas)
                chosen.append(params)
                act, v, nn = calibrated(*params)
                top_a[apply], top_v[apply], top_n[apply] = act[apply], v[apply], nn[apply]
            per_split.append(breakdown(ya, yv, yn, top_a, top_v, top_n, unseen, tail_a))
        return per_split, chosen

    def summary(per_split):
        keys = per_split[0].keys()
        return {k: (float(np.mean([s[k] for s in per_split])),
                    float(np.std([s[k] for s in per_split], ddof=1)) if len(per_split) > 1 else 0.0)
                for k in keys}

    raw = breakdown(ya, yv, yn, top_cold, raw_v, raw_n, unseen, tail_a)
    la_splits, la_chosen = oof([0.0])
    pmi_splits, pmi_chosen = oof(a.gammas)
    all_rows = np.ones(n, dtype=bool)
    la_fit, pmi_fit = tune(all_rows, [0.0]), tune(all_rows, a.gammas)

    # The refit parameters, re-scored with the packaged function itself (guards the cached grid).
    for name, (score, params) in (("logit adjustment", la_fit), ("logit adjustment + PMI", pmi_fit)):
        act, _, _ = calibrated(*params)
        check = mt5r(ya, act)
        if abs(check - score) > 1e-6:
            raise RuntimeError(f"{name}: cached grid {score:.4f} != calibrate_sta {check:.4f}")

    rows_out = [("Uncalibrated", {k: (v, 0.0) for k, v in raw.items()}, None),
                ("Logit adjustment (OOF)", summary(la_splits), la_chosen),
                ("Logit adjustment + PMI (OOF)", summary(pmi_splits), pmi_chosen)]
    print(f"\nAction MT5R (%), all {n} validation events, {a.n_splits} random halvings x 2 folds "
          f"(mean ± sd over halvings); verb / noun MT5R do not depend on gamma.\n")
    print("| Calibration | Action | Seen | Unseen | Tail | Verb | Noun |")
    print("|---|---|---|---|---|---|---|")
    for name, s, _ in rows_out:
        cells = [f"{s[k][0]:.2f} ± {s[k][1]:.2f}" if s[k][1] else f"{s[k][0]:.2f}"
                 for k in ("action_mt5r", "seen", "unseen", "tail", "verb_mt5r", "noun_mt5r")]
        print(f"| {name} | " + " | ".join(cells) + " |")
    for name, _, chosen in rows_out[1:]:
        print(f"{name}: fold choices (tau_v, tau_n, gamma) = " + ", ".join(f"({x:g}, {y:g}, {z:g})" for x, y, z in chosen))
    print("\nRefit on all validation events (use these for the hidden test; their in-sample scores "
          "are optimistic, the OOF rows above are the estimate):")
    print(f"  logit adjustment:        tau_v={la_fit[1][0]:g} tau_n={la_fit[1][1]:g}             (in-sample {la_fit[0]:.2f})")
    print(f"  logit adjustment + PMI:  tau_v={pmi_fit[1][0]:g} tau_n={pmi_fit[1][1]:g} gamma={pmi_fit[1][2]:g}   (in-sample {pmi_fit[0]:.2f})")
    print(f"\nPackage with:\n  python scripts/predict_test_probes.py ... --sta-runs '{a.sta_runs}' "
          f"--mem-tau-v {pmi_fit[1][0]:g} --mem-tau-n {pmi_fit[1][1]:g} --sta-pmi-gamma {pmi_fit[1][2]:g} "
          f"--pmi-alpha {a.pmi_alpha:g}")
    print(f"\n({time.time() - t0:.0f} s)")

    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "sta_runs": a.sta_runs, "seeds": a.seeds, "manifest_dir": str(m_dir), "events": n,
            "cold_start_events": int(cold.sum()), "n_splits": a.n_splits, "taus": a.taus,
            "gammas": a.gammas, "pmi_alpha": a.pmi_alpha,
            "rows": {name: s for name, s, _ in rows_out},
            "fold_choices": {name: c for name, _, c in rows_out[1:]},
            "refit": {"logit_adjustment": {"tau_v": la_fit[1][0], "tau_n": la_fit[1][1], "in_sample": la_fit[0]},
                      "logit_adjustment_pmi": {"tau_v": pmi_fit[1][0], "tau_n": pmi_fit[1][1],
                                               "gamma": pmi_fit[1][2], "in_sample": pmi_fit[0]}},
        }, indent=2), encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
