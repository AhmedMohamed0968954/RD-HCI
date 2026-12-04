"""Member 1: post-hoc logit adjustment and the cold-start prior (blueprint 6.2, 6.3).

    z_cal = z / T - tau * log(pi)

pi is the training-split class frequency (Laplace-smoothed). A positive tau
pushes frequent classes down and lifts rare ones. AR (Action Top-1) usually
wants tau near 0; STA (class-mean Top-5 recall) usually wants a larger tau, so
the two tasks are tuned separately on the validation split.

Only training labels feed pi and the cold-start prior. Validation labels are
used solely to pick tau; report that tuning honestly (see ``split_halves``).
"""
from __future__ import annotations
import math
import numpy as np

NUM_VERBS, NUM_NOUNS = 97, 300


def class_log_prior(labels, num_classes, delta=1e-4):
    """log pi from training labels with additive smoothing delta (per class share)."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    if counts.shape[0] != num_classes:
        raise ValueError("Label outside class range")
    probs = counts / counts.sum()
    probs = (probs + delta) / (1.0 + delta * num_classes)
    return np.log(probs)


def adjust(logits, log_prior, tau=0.0, temperature=1.0):
    z = np.asarray(logits, dtype=np.float64)
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("Temperature must be positive")
    return z / temperature - tau * np.asarray(log_prior, dtype=np.float64)[None, :]


def grid_search(verb_logits, noun_logits, verb_labels, noun_labels, log_pi_v, log_pi_n,
                task, taus_v, taus_n, temperature=1.0, mask=None):
    """Return the (tau_v, tau_n) maximising the task's primary metric, plus the full table.

    task="AR" maximises Action Top-1; task="STA" maximises Action class-mean Top-5 recall.
    ``mask`` optionally restricts tuning to some events (e.g. events with history).
    """
    from .epic_metrics import action_top5, labels as check_labels, probabilities
    if task not in {"AR", "STA"}:
        raise ValueError("task must be AR or STA")
    zv, zn = np.asarray(verb_logits, np.float64), np.asarray(noun_logits, np.float64)
    if mask is not None:
        zv, zn = zv[mask], zn[mask]
        verb_labels, noun_labels = np.asarray(verb_labels)[mask], np.asarray(noun_labels)[mask]
    n = len(zv)
    yv, yn = check_labels(verb_labels, n, NUM_VERBS), check_labels(noun_labels, n, NUM_NOUNS)
    ya = yv * NUM_NOUNS + yn
    table = np.zeros((len(taus_v), len(taus_n)))
    if task == "AR":
        # Action Top-1 only needs each marginal's argmax: evaluate the two axes separately.
        top_v = [np.argmax(adjust(zv, log_pi_v, t, temperature), axis=1) for t in taus_v]
        top_n = [np.argmax(adjust(zn, log_pi_n, t, temperature), axis=1) for t in taus_n]
        for i, tv in enumerate(top_v):
            ok_v = tv == yv
            for j, tn in enumerate(top_n):
                table[i, j] = 100 * np.mean(ok_v & (tn == yn))
    else:
        pv = [probabilities(adjust(zv, log_pi_v, t, temperature), NUM_VERBS, "logits") for t in taus_v]
        pn = [probabilities(adjust(zn, log_pi_n, t, temperature), NUM_NOUNS, "logits") for t in taus_n]
        classes = np.unique(ya)
        for i, a in enumerate(pv):
            for j, b in enumerate(pn):
                hit = (action_top5(a, b) == ya[:, None]).any(axis=1)
                table[i, j] = 100 * np.mean([hit[ya == c].mean() for c in classes])
    i, j = np.unravel_index(np.argmax(table), table.shape)
    return {"task": task, "metric": "action_top1" if task == "AR" else "action_mt5r",
            "tau_v": float(taus_v[i]), "tau_n": float(taus_n[j]), "best": float(table[i, j]),
            "baseline_tau0": _value_at_zero(table, taus_v, taus_n),
            "taus_v": [float(t) for t in taus_v], "taus_n": [float(t) for t in taus_n],
            "table": table.round(4).tolist(), "temperature": temperature, "events": n}


def _value_at_zero(table, taus_v, taus_n):
    zi = [k for k, t in enumerate(taus_v) if abs(t) < 1e-12]
    zj = [k for k, t in enumerate(taus_n) if abs(t) < 1e-12]
    return float(table[zi[0], zj[0]]) if zi and zj else None


def split_halves(video_ids, seed=0):
    """Split validation events into two halves by video, so tau can be tuned on
    one half and reported on the other (avoids an optimistic tuned score)."""
    vids = sorted(set(video_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(vids)
    first = set(vids[: len(vids) // 2])
    return np.array([v in first for v in video_ids])


def cold_start_prior(train_events, window_s=5.0, alpha=0.1):
    """Distribution of video-initial actions (start < window_s) in TRAINING events.

    Used for STA events whose cutoff is negative (no frames to look at). alpha is
    additive smoothing so unseen opening classes keep a small probability.
    """
    verb = np.full(NUM_VERBS, alpha, dtype=np.float64)
    noun = np.full(NUM_NOUNS, alpha, dtype=np.float64)
    used = 0
    for e in train_events:
        if e.verb is None or e.noun is None:
            raise ValueError("Cold-start prior needs labeled training events")
        if e.start < window_s:
            verb[e.verb] += 1
            noun[e.noun] += 1
            used += 1
    if used == 0:
        raise ValueError("No training actions start inside the cold-start window")
    return {"verb_output": (verb / verb.sum()).tolist(), "noun_output": (noun / noun.sum()).tolist(),
            "window_seconds": window_s, "alpha": alpha, "events_used": used,
            "source": "internal training split only"}


def cold_start_logits(prior, log_pi_v, log_pi_n, tau_v=0.0, tau_n=0.0):
    """Scores for a no-history STA event: log pi_init - tau * log pi (same tau as STA)."""
    v = np.log(np.asarray(prior["verb_output"])) - tau_v * np.asarray(log_pi_v)
    n = np.log(np.asarray(prior["noun_output"])) - tau_n * np.asarray(log_pi_n)
    return v.astype(np.float32), n.astype(np.float32)


# --- Pairwise action calibration (submitted through the optional ``action_output`` field) ---------
# Codabench scores actions from p_v * p_n unless each event also carries exactly 100
# ``'<verb>,<noun>': score`` entries in ``action_output``; then those scores rank the actions (both
# tasks: AR Action Top-1, STA Action MT5R). This lets a verb-noun pair term reach the leaderboard:
#     s(v, n) = log p_v(z_v - tau_v log pi_v) + log p_n(z_n - tau_n log pi_n) + gamma * PMI(v, n)
# with PMI estimated from TRAINING co-occurrences only. gamma = 0 gives the plain product ranking.
# A verb weight w (w * log p_v + log p_n) changes how verb and noun confidence trade off in the pairs.

NUM_ACTION_SCORES = 100


def pair_pmi(train_verbs, train_nouns, alpha=0.05):
    """Smoothed pointwise mutual information log P(v,n) / (P(v) P(n)) from training pairs, [97, 300].

    alpha is added to every (verb, noun) count, so pairs never seen in training get a finite,
    negative PMI instead of -inf (same estimator as Member 2's calibration study)."""
    v = np.asarray(train_verbs, dtype=np.int64)
    n = np.asarray(train_nouns, dtype=np.int64)
    if v.shape != n.shape or v.ndim != 1 or len(v) == 0:
        raise ValueError("Expected two aligned, non-empty label lists")
    if v.min() < 0 or v.max() >= NUM_VERBS or n.min() < 0 or n.max() >= NUM_NOUNS:
        raise ValueError("Label outside class range")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    counts = np.zeros((NUM_VERBS, NUM_NOUNS), dtype=np.float64)
    np.add.at(counts, (v, n), 1.0)
    p_vn = (counts + alpha) / (counts.sum() + alpha * counts.size)
    return np.log(p_vn / (p_vn.sum(axis=1, keepdims=True) * p_vn.sum(axis=0, keepdims=True)))


def _log_softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def action_scores(verb_logits, noun_logits, pair_bonus=None, top=NUM_ACTION_SCORES, k=30, verb_weight=1.0,
                  chunk=1024):
    """Best ``top`` (verb, noun) pairs per event under w * log p_v + log p_n + pair_bonus[v, n].

    k: candidates per event are its top-k verbs x top-k nouns (k * k >= top); ``k=None`` scores all
    97 x 300 actions (exact, in chunks of events). Without a pair bonus and with w = 1 the grid is
    exact for the top ``k`` pairs; with a bonus a pair outside the grid is never chosen. Returns joint
    IDs (verb * 300 + noun) and scores, both [N, top], sorted by score (ties: lower ID first)."""
    lv, ln = _log_softmax(verb_logits), _log_softmax(noun_logits)
    if lv.shape[1] != NUM_VERBS or ln.shape[1] != NUM_NOUNS or len(lv) != len(ln):
        raise ValueError("Expected aligned [N, 97] verb and [N, 300] noun scores")
    if k is not None and (k * k < top or k > NUM_VERBS):
        raise ValueError("Need top <= k * k and k <= 97 (or k=None for all actions)")
    bonus = None if pair_bonus is None else np.asarray(pair_bonus, dtype=np.float64)
    n = len(lv)
    out_ids = np.zeros((n, top), dtype=np.int64)
    out_scores = np.zeros((n, top), dtype=np.float64)
    for lo in range(0, n, chunk):
        sl = slice(lo, min(n, lo + chunk))
        if k is None:
            score = verb_weight * lv[sl][:, :, None] + ln[sl][:, None, :]
            if bonus is not None:
                score = score + bonus[None]
            score = score.reshape(len(score), -1)
            # best top + 20 by partition, then the exact (score desc, ID asc) order among those: the same
            # as sorting all 29,100 unless more than 20 actions tie with the last one kept
            part = np.argpartition(-score, top + 20, axis=1)[:, :top + 20]
            score = np.take_along_axis(score, part, axis=1)
            ids = part
        else:
            cv = np.argsort(-lv[sl], axis=1, kind="stable")[:, :k]
            cn = np.argsort(-ln[sl], axis=1, kind="stable")[:, :k]
            rows = np.arange(len(cv))[:, None]
            score = verb_weight * lv[sl][rows, cv][:, :, None] + ln[sl][rows, cn][:, None, :]
            if bonus is not None:
                score = score + bonus[cv[:, :, None], cn[:, None, :]]
            score = score.reshape(len(cv), -1)
            ids = (cv[:, :, None] * NUM_NOUNS + cn[:, None, :]).reshape(len(cv), -1)
        order = np.lexsort((ids, -score), axis=1)[:, :top]
        out_ids[sl] = np.take_along_axis(ids, order, axis=1)
        out_scores[sl] = np.take_along_axis(score, order, axis=1)
    return out_ids, out_scores


def combine_models(model_logits):
    """Ensemble of several models' scores for one field: the mean of their log-softmax, so models whose
    logits have different scales weigh equally. One model is returned unchanged (as float64)."""
    model_logits = [np.asarray(z, dtype=np.float64) for z in model_logits]
    if not model_logits or any(z.shape != model_logits[0].shape for z in model_logits):
        raise ValueError("Expected one or more [N, C] score arrays of the same shape")
    if len(model_logits) == 1:
        return model_logits[0]
    return np.mean([_log_softmax(z) for z in model_logits], axis=0)


def calibrate_scores(verb_logits, noun_logits, log_pi_v, log_pi_n, pmi=None, tau_v=0.0, tau_n=0.0,
                     gamma=0.0, cold=None, top=NUM_ACTION_SCORES, verb_weight=1.0, k=30):
    """The calibration that is both tuned on validation and submitted, in one place (AR and STA).

    Logit adjustment on the verb / noun scores and the PMI pair term on the action scores, for
    every event except the STA cold-start ones (no video before the cutoff: their training prior is
    kept as it is, ranked by the plain product). verb_weight and k as in action_scores (k=None: all
    actions). Returns adjusted verb / noun scores and the action IDs / scores (``top`` per event)."""
    zv = np.array(verb_logits, dtype=np.float64)
    zn = np.array(noun_logits, dtype=np.float64)
    cold = np.zeros(len(zv), dtype=bool) if cold is None else np.asarray(cold, dtype=bool)
    if cold.shape != (len(zv),):
        raise ValueError("cold must have one entry per event")
    warm = ~cold
    zv[warm] = adjust(zv[warm], log_pi_v, tau_v)
    zn[warm] = adjust(zn[warm], log_pi_n, tau_n)
    ids = np.zeros((len(zv), top), dtype=np.int64)
    scores = np.zeros((len(zv), top), dtype=np.float64)
    bonus = None if (pmi is None or gamma == 0) else gamma * np.asarray(pmi, dtype=np.float64)
    for rows, b, w in ((warm, bonus, verb_weight), (cold, None, 1.0)):
        if rows.any():
            ids[rows], scores[rows] = action_scores(zv[rows], zn[rows], b, top=top, k=k, verb_weight=w)
    return zv, zn, ids, scores


def action_output_dicts(ids, scores):
    """Codabench ``action_output`` entries: one {'<verb>,<noun>': score} dict per event."""
    return [{f"{a // NUM_NOUNS},{a % NUM_NOUNS}": float(s) for a, s in zip(row_ids, row_scores)}
            for row_ids, row_scores in zip(np.asarray(ids), np.asarray(scores))]
