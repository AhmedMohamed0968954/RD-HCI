"""Collect STA memory runs into report material (Member 3, paper section on temporal memory).

    python scripts/report_sta_memory.py --runs-dir "$EPIC_TEAM/results/sta_memory" --out-dir report_sta

Writes to --out-dir:
  results.csv / results.md   one row per run: mode, S, seed, best epoch, Overall / Unseen / Tail scores
                             (Unseen / Tail from Member 1's official breakdown when available), plus a
                             'probe alone' row: runs initialised from Member 2's probe are scored
                             before training, when the memory correction is still exactly zero
  horizon.png                validation Action MT5R vs history length S, single vs decoupled (mean ± std over seeds)
  <run>_attention.png        where the memory looks: mean attention per second before the cutoff
  <run>_gates.png            how much each stream relies on history vs the present (gate values)
"""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import numpy as np


def load_runs(root: Path):
    runs = []
    for metrics in sorted(root.glob("*/metrics.json")):
        run = metrics.parent
        cfg_path = run / "config.json"
        if not cfg_path.is_file():
            continue
        m, cfg = json.loads(metrics.read_text()), json.loads(cfg_path.read_text())
        if "best_val" not in m:                       # still training or crashed before the end
            continue
        a = cfg["args"]
        present = a.get("present_encoder", "mean")
        row = {"run": run.name, "mode": a["mode"], "steps": a["steps"], "seed": a["seed"],
               "fusion": fusion_label(a), "memory": memory_label(a),
               "present": "none (memory only)" if present == "none" else
                          "probe (frozen, cached)" if present == "cached" else
                          present + (" (frozen)" if a.get("freeze_present") else
                                     " (trainable)" if present == "probe" else ""),
               "anchor": not a.get("no_anchor", False), "best_epoch": m["best_epoch"]}
        row.update(scores(m["best_val"], m.get("best_val_breakdown")))
        init = m.get("init") or {}
        if init.get("probe_alone"):               # score before training = Member 2's probe alone
            row["init"] = scores(init["val"], init.get("breakdown"))
        runs.append((row, run))
    return runs


def fusion_label(a):
    """'aga', or the three-way gate with the branches that can carry weight, e.g. 'three_way H+P+F
    (future: mean)'. Without a future encoder the future branch is always empty, so it is not listed."""
    fusion = a.get("fusion", "aga")
    if fusion != "three_way":
        return fusion
    encoder = a.get("future_encoder", "none")
    kept = [b for b in a.get("branches", "history,present,future").split(",")
            if b.strip() and (b.strip() != "future" or encoder != "none")]
    tokens = a.get("future_tokens") or "sta_pred_tokens.npy"
    probe_mode = a.get("future_probe_mode") or "factorized_pred"
    if encoder == "probe":              # the predictor file follows Member 2's probe mode
        future = "probe" if probe_mode == "factorized_pred" else f"probe {probe_mode}"
    else:
        future = encoder if tokens == "sta_pred_tokens.npy" else f"{encoder}, {tokens}"
    return f"three_way {'+'.join(b.strip()[0].upper() for b in kept)}" + (
        f" (future: {future})" if encoder != "none" else "") + gate_fix_label(a)


def gate_fix_label(a):
    """Member 4's gate-collapse fixes as a label suffix, e.g. ' {gate: dropout 0.3, entropy 0.1,
    uncertainty}'; '' when none is used (older runs keep their labels)."""
    parts = []
    if a.get("gate_dropout"):
        parts.append(f"dropout {a['gate_dropout']:g}")
    if a.get("gate_entropy"):
        parts.append(f"entropy {a['gate_entropy']:g}")
    if a.get("gate_uncertainty"):
        parts.append("uncertainty")
    return f" {{gate: {', '.join(parts)}}}" if parts else ""


def memory_label(a):
    """How the memory started: 'scratch', or 'pre-trained' / 'pre-trained (frozen)' when it was
    initialised from a memory pre-training run (--memory-init); prefixed with 'probe steps, ' when
    its steps are Member 2's probe outputs (--step-features) instead of token means."""
    label = "scratch" if not a.get("memory_init") else \
        "pre-trained (frozen)" if a.get("freeze_memory") else "pre-trained"
    if not a.get("step_features"):
        return label
    keys = " (feature keys)" if a.get("step_keys", "predictions") == "features" else ""
    return f"probe steps{keys}, {label}"


def scores(res, breakdown):
    """Flatten one evaluation (all / unseen / tail subsets + Member 1's breakdown) into row keys."""
    row = {}
    for subset, r in (res or {}).items():
        prefix = {"all": "", "unseen": "unseen_", "tail": "tail_",
                  "unseen_participants": "unseen_", "tail_actions": "tail_"}.get(subset, subset + "_")
        for key in ("action_mt5r", "verb_mt5r", "noun_mt5r", "action_top1"):
            row[prefix + key] = r.get(key)
    bd = breakdown or {}
    row["official_unseen_action_mt5r"] = (bd.get("unseen") or {}).get("action_mt5r")
    row["official_tail_action_mt5r"] = (bd.get("tail") or {}).get("action_mt5r")
    return row


def baselines(rows):
    """'Probe alone' rows, one per present-clip setting (exact STA clip / bank fallback) and seed, from
    the pre-training evaluation of runs initialised from Member 2's probe. With seed-matched probes
    (hybrid-v3: probe seed s for memory seed s) each seed has its own probe, so every seed is kept."""
    found = {}
    for r in rows:
        key = (r["anchor"], r["seed"])
        if "init" in r and key not in found:
            found[key] = {"run": r["run"] + "@init", "mode": "none", "present": "probe alone",
                          "fusion": "–", "steps": 0, "seed": r["seed"], "anchor": r["anchor"],
                          "best_epoch": None, **r["init"]}
    return [found[k] for k in sorted(found, key=lambda k: (str(k[0]), str(k[1])), reverse=True)]


def prefer_official(row, key):
    """Member 1's official breakdown when the run has it, else this script's own subset."""
    value = row.get("official_" + key)
    return value if value is not None else row.get(key)


def fmt(x):
    return "–" if x is None else f"{x:.2f}"


def write_tables(rows, out: Path):
    cols = ["run", "mode", "memory", "present", "fusion", "steps", "seed", "anchor", "best_epoch", "action_mt5r", "verb_mt5r", "noun_mt5r",
            "unseen_action_mt5r", "tail_action_mt5r", "official_unseen_action_mt5r",
            "official_tail_action_mt5r", "action_top1"]
    base = baselines(rows)
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(base + rows)
    lines = ["| Memory | Present | Fusion | S | Seed | Action MT5R | Verb MT5R | Noun MT5R | Unseen action | Tail action |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in base:
        lines.append(f"| none{'' if r['anchor'] else ' (no anchor)'} | probe alone (before training) | – | – | – | "
                     f"{fmt(r.get('action_mt5r'))} | {fmt(r.get('verb_mt5r'))} | {fmt(r.get('noun_mt5r'))} | "
                     f"{fmt(prefer_official(r, 'unseen_action_mt5r'))} | {fmt(prefer_official(r, 'tail_action_mt5r'))} |")
    for r in sorted(rows, key=lambda r: (r["mode"], r["memory"], r["present"], r["fusion"], r["steps"], r["seed"])):
        memory = "" if r["memory"] == "scratch" else f", {r['memory']}"
        lines.append(f"| {r['mode']}{memory}{'' if r['anchor'] else ' (no anchor)'} | {r['present']} | {r['fusion']} | "
                     f"{r['steps']} | {r['seed']} | "
                     f"{fmt(r.get('action_mt5r'))} | {fmt(r.get('verb_mt5r'))} | {fmt(r.get('noun_mt5r'))} | "
                     f"{fmt(prefer_official(r, 'unseen_action_mt5r'))} | {fmt(prefer_official(r, 'tail_action_mt5r'))} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")


def plot_horizon(rows, out: Path, plt):
    groups = defaultdict(lambda: defaultdict(list))
    base = [r for r in rows if r["anchor"] and r["fusion"] == "aga" and r["memory"] == "scratch"
            and r.get("action_mt5r") is not None]
    presents = [r["present"] for r in base]
    # one present setting per plot: the frozen probe (main ablation) when present, else the most common
    chosen = "probe (frozen)" if "probe (frozen)" in presents else max(set(presents), key=presents.count, default=None)
    for r in base:
        if r["present"] == chosen:
            groups[r["mode"]][r["steps"]].append(r["action_mt5r"])
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for mode, marker in (("single", "o"), ("decoupled", "s")):
        if mode not in groups:
            continue
        s = sorted(groups[mode])
        mean = [np.mean(groups[mode][k]) for k in s]
        std = [np.std(groups[mode][k]) for k in s]
        ax.errorbar(s, mean, yerr=std, marker=marker, capsize=3, label=f"{mode} AGA")
    probe = [b for b in baselines(rows) if b["anchor"] and b.get("action_mt5r") is not None]
    if probe and chosen.startswith("probe"):
        ax.axhline(probe[0]["action_mt5r"], color="grey", ls=":", label="probe alone (no memory)")
    ax.set_xlabel("History length S (seconds before the cutoff)")
    ax.set_ylabel("Validation action MT5R (%)")
    ax.set_xticks(sorted({k for g in groups.values() for k in g}))
    ax.grid(alpha=.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "horizon.png", dpi=200)
    plt.close(fig)


def plot_run(run: Path, out: Path, plt):
    path = run / "val_outputs.npz"
    if not path.is_file():
        return
    z = np.load(path, allow_pickle=False)
    cfg = json.loads((run / "config.json").read_text())["args"]
    keys = [k for k in ("attn", "attn_verb", "attn_noun") if k in z.files]
    if keys:
        valid = z["step_valid"][:, :-1].astype(float)            # keys = all steps before the last
        L = valid.shape[1]
        x = -np.arange(L, 0, -1) * cfg["stride"]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for k in keys:
            w = z[k]
            mean = (w * valid).sum(0) / np.maximum(valid.sum(0), 1)
            ax.plot(x, mean, marker=".", label={"attn": "shared memory", "attn_verb": "verb memory",
                                                "attn_noun": "noun memory"}[k])
        ax.axhline(1 / L, color="grey", lw=.8, ls="--", label="uniform")
        ax.set_xlabel("Memory step (seconds before the STA cutoff)")
        ax.set_ylabel("Mean attention weight")
        ax.grid(alpha=.3)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"{run.name}_attention.png", dpi=200)
        plt.close(fig)
    gates = [k for k in ("gate", "gate_verb", "gate_noun") if k in z.files]
    if gates:
        keep = ~z["use_prior"].astype(bool)
        fig, ax = plt.subplots(figsize=(5, 3.2))
        bins = np.linspace(0, 1, 31)
        for k in gates:
            ax.hist(z[k][keep], bins=bins, alpha=.55, density=True,
                    label=f"{k.replace('_', ' ')} (mean {z[k][keep].mean():.2f})")
        ax.set_xlabel("Gate value (1 = relies on history, 0 = on the present clip)")
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"{run.name}_gates.png", dpi=200)
        plt.close(fig)
    three = [k for k in ("verb_gates", "noun_gates") if k in z.files]
    if three:                                                  # Member 4's gate: [N,3] weights
        keep = ~z["use_prior"].astype(bool)
        fig, ax = plt.subplots(figsize=(5, 3.2))
        x = np.arange(3)
        for j, k in enumerate(three):
            ax.bar(x + (j - .5) * .38, z[k][keep].mean(0), width=.38, label=k.split("_")[0])
        ax.set_xticks(x, ["history", "present", "future"])
        ax.set_ylabel("Mean gate weight")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"{run.name}_three_way_gates.png", dpi=200)
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(Path(a.runs_dir))
    if not runs:
        raise SystemExit(f"No finished runs (metrics.json with best_val) under {a.runs_dir}")
    rows = [r for r, _ in runs]
    write_tables(rows, out)
    print((out / "results.md").read_text())
    try:
        import matplotlib
    except ImportError:
        print("matplotlib is not installed in this environment: tables written, figures skipped. "
              "Run this script again in an environment with matplotlib for the figures.")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_horizon(rows, out, plt)
    for _, run in runs:
        plot_run(run, out, plt)
    print("figures in", out)


if __name__ == "__main__":
    main()
