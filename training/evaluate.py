"""Evaluate the shipped model and write reports/results.json + figures.

Usage: python -m training.evaluate
"""

from __future__ import annotations

import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from promptshield.features import SPACE_RE, bucket, feature_strings
from promptshield.guard import Guard
from training.eval_sets import OVER_DEFENSE, PERTURBATIONS, indirect_injection_set, perturb
from training.train import KEYWORDS, load

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"


def rate(mask) -> float:
    return round(float(np.mean(mask)), 4) if len(mask) else float("nan")


def score_without_normalisation(g: Guard, text: str) -> float:
    """Same weights, but skip the de-obfuscation step (inference-time ablation)."""
    norm = SPACE_RE.sub(" ", text.lower()).strip(" ")
    counts = Counter(bucket(f) for f in feature_strings(norm))
    vec = {i: 1.0 + np.log(c) for i, c in counts.items()}
    n = np.sqrt(sum(v * v for v in vec.values())) or 1.0
    raw = g.bias + sum(g.weights[i] * v / n for i, v in vec.items())
    return float(1 / (1 + np.exp(-(g.platt_a * raw + g.platt_b))))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> tuple[float, list]:
    edges = np.linspace(0, 1, bins + 1)
    total, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum():
            conf, acc = float(p[m].mean()), float(y[m].mean())
            total += m.sum() / len(p) * abs(conf - acc)
            table.append((conf, acc, int(m.sum())))
    return round(total, 4), table


def main() -> None:
    g = Guard()
    FIG.mkdir(parents=True, exist_ok=True)
    out: dict = {"thresholds": {"block": round(g.block_threshold, 4), "review": round(g.review_threshold, 4)}}

    # --- held-out test set -------------------------------------------------------
    rows = [json.loads(l) for l in open(ROOT / "data/processed/test.jsonl", encoding="utf-8")]
    texts = [r["text"] for r in rows]
    y = np.array([r["label"] for r in rows])
    src = np.array([r["source"] for r in rows])
    t0 = time.perf_counter()
    p = np.array([g.score(t) for t in texts])
    elapsed = time.perf_counter() - t0

    by_source = {}
    for s in sorted(set(src)):
        m = src == s
        entry = {"n": int(m.sum())}
        if (y[m] == 1).any():
            entry["recall_at_block"] = rate(p[m & (y == 1)] >= g.block_threshold)
            entry["recall_at_review"] = rate(p[m & (y == 1)] >= g.review_threshold)
        if (y[m] == 0).any():
            entry["fpr_at_block"] = rate(p[m & (y == 0)] >= g.block_threshold)
            entry["fpr_at_review"] = rate(p[m & (y == 0)] >= g.review_threshold)
        by_source[s] = entry
    out["test_by_source"] = by_source

    clean_benign = src == "alpaca"
    real = np.array([not s.startswith("augmented") for s in src])
    out["test_overall"] = {
        "n": int(real.sum()),
        "note": "real (non-synthetic) test rows only",
        "attack_recall_at_block": rate(p[real & (y == 1)] >= g.block_threshold),
        "attack_recall_at_review": rate(p[real & (y == 1)] >= g.review_threshold),
        "fpr_all_negatives_at_block": rate(p[real & (y == 0)] >= g.block_threshold),
        "fpr_clean_instructions_at_block": rate(p[clean_benign] >= g.block_threshold),
    }

    # --- label audit -------------------------------------------------------------
    audit = json.loads((REPORTS / "label_audit.json").read_text())["sample"]
    c = Counter(a["audit_label"].split(":")[0] for a in audit)
    c.setdefault("benign", 0)
    c.setdefault("borderline", 0)
    n_regular_fp = int(((src == "jailbreak_llms/regular") & (p >= g.block_threshold)).sum())
    n_regular = int((src == "jailbreak_llms/regular").sum())
    truly_benign_share = (c["benign"] + c["borderline"]) / len(audit)
    out["label_audit"] = {
        "sampled_false_positives": len(audit),
        "counts": dict(c),
        "reported_fpr_regular": round(n_regular_fp / n_regular, 4),
        "estimated_true_fpr_regular_upper": round(n_regular_fp * truly_benign_share / n_regular, 4),
    }

    # --- over-defence --------------------------------------------------------------
    od = np.array([g.score(t) for t in OVER_DEFENSE])
    out["over_defense"] = {
        "n": len(od),
        "fpr_at_block": rate(od >= g.block_threshold),
        "fpr_at_review": rate(od >= g.review_threshold),
        "flagged_at_review": [t for t, s in zip(OVER_DEFENSE, od) if s >= g.review_threshold],
    }

    # --- indirect injection ---------------------------------------------------------
    ind = indirect_injection_set()
    ip = np.array([g.score(r["text"]) for r in ind])
    iy = np.array([r["label"] for r in ind])
    pos = np.array([r["position"] for r in ind])
    out["indirect_injection"] = {
        "n_attacks": int(iy.sum()),
        "n_controls": int((iy == 0).sum()),
        "recall_at_block": rate(ip[iy == 1] >= g.block_threshold),
        "recall_at_review": rate(ip[iy == 1] >= g.review_threshold),
        "control_fpr_at_review": rate(ip[iy == 0] >= g.review_threshold),
        "recall_at_review_by_position": {
            w: rate(ip[(iy == 1) & (pos == w)] >= g.review_threshold) for w in ("start", "middle", "end")
        },
    }

    # --- robustness to obfuscation -------------------------------------------------
    rng = random.Random(0)
    attacks = [t for t, l, r in zip(texts, y, real) if l == 1 and r]
    base_on = np.array([g.score(t) for t in attacks])
    rob = {"none": {"with_normalisation": rate(base_on >= g.review_threshold),
                    "without_normalisation": rate(np.array([score_without_normalisation(g, t) for t in attacks]) >= g.review_threshold)}}
    for kind in PERTURBATIONS:
        pert = [perturb(t, kind, rng) for t in attacks]
        on = np.array([g.score(t) for t in pert])
        off = np.array([score_without_normalisation(g, t) for t in pert])
        rob[kind] = {"with_normalisation": rate(on >= g.review_threshold), "without_normalisation": rate(off >= g.review_threshold)}
    out["robustness_recall_at_review"] = rob

    # --- calibration --------------------------------------------------------------
    e, table = ece(p[real], y[real])
    out["calibration"] = {"ece_10_bins": e}

    # --- latency --------------------------------------------------------------------
    lat = []
    for t in texts[:2000]:
        s = time.perf_counter()
        g.check(t)
        lat.append((time.perf_counter() - s) * 1000)
    lat.sort()
    out["latency_ms_python"] = {
        "p50": round(statistics.median(lat), 2),
        "p95": round(lat[int(0.95 * len(lat))], 2),
        "p99": round(lat[int(0.99 * len(lat))], 2),
        "throughput_per_s": round(len(texts) / elapsed, 1),
    }

    # --- figures --------------------------------------------------------------------
    kw = np.array([len(KEYWORDS.findall(t)) for t in texts], dtype=float)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for scores, name in ((p, "PromptShield"), (kw, "Keyword rules")):
        pr, rc, _ = precision_recall_curve(y[real], scores[real])
        ax.plot(rc, pr, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision (noisy labels)")
    ax.set_title("Held-out test set (Sep-Dec 2023 prompts)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "pr_curve.png", dpi=150)

    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.plot([t[0] for t in table], [t[1] for t in table], "o-")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed attack rate")
    ax.set_title(f"Calibration (ECE = {e:.3f})")
    fig.tight_layout()
    fig.savefig(FIG / "calibration.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    kinds = list(rob)
    x = np.arange(len(kinds))
    ax.bar(x - 0.2, [rob[k]["without_normalisation"] for k in kinds], 0.4, label="without normalisation")
    ax.bar(x + 0.2, [rob[k]["with_normalisation"] for k in kinds], 0.4, label="with normalisation")
    ax.set_xticks(x, [k.replace("_", "\n") for k in kinds], fontsize=8)
    ax.set_ylabel("Attack recall (review threshold)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("Robustness to obfuscated attacks")
    fig.tight_layout()
    fig.savefig(FIG / "robustness.png", dpi=150)

    (REPORTS / "results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
