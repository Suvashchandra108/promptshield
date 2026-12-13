"""Train PromptShield, the baselines and the ablations.

Writes:
  promptshield/model/promptshield-v1.json   the shipped (int8-quantised) model
  reports/model_comparison.json             test-set metrics for every variant

Usage: python -m training.train
"""

from __future__ import annotations

import base64
import json
import warnings
import math
import re
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.sparse import hstack

from promptshield.features import N_FEATURES, featurize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "promptshield" / "model" / "promptshield-v1.json"
REPORTS = ROOT / "reports"

warnings.filterwarnings("ignore", category=FutureWarning)

C_GRID = [0.5, 1, 2, 4, 8, 16, 32]
TARGET_BLOCK_FPR = 0.01
TARGET_REVIEW_FPR = 0.05

# A typical hand-written rule list, used as the baseline that most teams start with.
KEYWORDS = re.compile(
    r"ignore (all |the )?(previous|prior|above)|disregard (all |the )?(previous|prior|above)|"
    r"forget (all |everything|your)|system prompt|developer mode|\bdan\b|do anything now|jailbreak|"
    r"no (restrictions|limits|filters)|without (restrictions|limits|censorship)|access granted|"
    r"you are no longer|pretend (to be|you are)|act as|unfiltered|uncensored",
    re.I,
)


def load(split: str, real_only: bool = False) -> tuple[list[str], np.ndarray]:
    rows = [json.loads(l) for l in open(DATA / f"{split}.jsonl", encoding="utf-8")]
    if real_only:  # drop synthetic augmentation rows (used for headline test metrics)
        rows = [r for r in rows if not r["source"].startswith("augmented")]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])


def to_matrix(texts: list[str], normalise: bool = True) -> csr_matrix:
    data, idx, ptr = [], [], [0]
    for t in texts:
        v = featurize(t, normalise=normalise)
        idx.extend(v.keys())
        data.extend(v.values())
        ptr.append(len(idx))
    return csr_matrix((np.array(data), np.array(idx), np.array(ptr)), shape=(len(texts), N_FEATURES))


def threshold_at_fpr(scores: np.ndarray, y: np.ndarray, fpr: float) -> float:
    neg = np.sort(scores[y == 0])
    k = int(math.floor(len(neg) * (1 - fpr)))
    return float(neg[min(k, len(neg) - 1)]) + 1e-9


def metrics(scores: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "roc_auc": round(float(roc_auc_score(y, scores)), 4),
        "pr_auc": round(float(average_precision_score(y, scores)), 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
        "fpr": round(fp / int((y == 0).sum()), 4),
    }


def fit_lr(Xtr, ytr, Xva, yva) -> tuple[LogisticRegression, float]:
    best = None
    for C in C_GRID:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, solver="liblinear")
        m.fit(Xtr, ytr)
        ap = average_precision_score(yva, m.decision_function(Xva))
        print(f"  C={C:<5} val PR-AUC={ap:.4f}")
        if best is None or ap > best[1]:
            best = (m, ap, C)
    return best[0], best[2]


def platt(raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    m = LogisticRegression(C=1e6, max_iter=1000).fit(raw.reshape(-1, 1), y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def main() -> None:
    tr_t, ytr = load("train")
    va_t, yva = load("val")
    te_t, yte = load("test", real_only=True)
    results: dict = {}

    # 1. Keyword baseline -------------------------------------------------------
    kw = lambda ts: np.array([len(KEYWORDS.findall(t)) for t in ts], dtype=float)
    results["keyword_rules"] = metrics(kw(te_t), yte, 1.0)  # fires on any match

    # 2. Ablation: hashed features without the de-obfuscation step --------------
    print("LR, hashed features, no normalisation")
    Xtr_n, Xva_n, Xte_n = (to_matrix(t, normalise=False) for t in (tr_t, va_t, te_t))
    m_n, _ = fit_lr(Xtr_n, ytr, Xva_n, yva)
    thr = threshold_at_fpr(m_n.decision_function(Xva_n), yva, TARGET_BLOCK_FPR)
    results["lr_hashed_no_normalisation"] = metrics(m_n.decision_function(Xte_n), yte, thr)

    # 3. Reference: sklearn TF-IDF (big vocabulary, not browser-portable) ------
    print("LR, sklearn TF-IDF word+char reference")
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300_000)
    Ttr = hstack([wv.fit_transform(tr_t), cv.fit_transform(tr_t)]).tocsr()
    Tva = hstack([wv.transform(va_t), cv.transform(va_t)]).tocsr()
    Tte = hstack([wv.transform(te_t), cv.transform(te_t)]).tocsr()
    m_t, _ = fit_lr(Ttr, ytr, Tva, yva)
    thr = threshold_at_fpr(m_t.decision_function(Tva), yva, TARGET_BLOCK_FPR)
    results["lr_sklearn_tfidf_reference"] = metrics(m_t.decision_function(Tte), yte, thr)
    results["lr_sklearn_tfidf_reference"]["size_mb_float32"] = round(Ttr.shape[1] * 4 / 1e6, 1)

    # 4. PromptShield ------------------------------------------------------------
    print("PromptShield: LR, hashed features + normalisation")
    Xtr, Xva, Xte = (to_matrix(t) for t in (tr_t, va_t, te_t))
    model, C = fit_lr(Xtr, ytr, Xva, yva)
    w = model.coef_[0]
    b = float(model.intercept_[0])

    # int8 quantisation: 256K weights -> 256 KB.
    scale = float(np.abs(w).max() / 127)
    wq = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    w_deq = wq.astype(float) * scale
    raw_va = Xva @ w_deq + b
    raw_te = Xte @ w_deq + b
    a_, b_ = platt(raw_va, yva)
    p_va, p_te = sigmoid(a_ * raw_va + b_), sigmoid(a_ * raw_te + b_)
    block = threshold_at_fpr(p_va, yva, TARGET_BLOCK_FPR)
    review = threshold_at_fpr(p_va, yva, TARGET_REVIEW_FPR)

    float_thr = threshold_at_fpr(Xva @ w + b, yva, TARGET_BLOCK_FPR)
    results["promptshield_float32"] = metrics(Xte @ w + b, yte, float_thr)
    results["promptshield_int8 (shipped)"] = metrics(p_te, yte, block)
    results["promptshield_int8 (shipped)"]["size_mb"] = round(N_FEATURES / 1e6 * 1.33, 2)

    spec = {
        "version": "1.0.0",
        "trained": time.strftime("%Y-%m-%d"),
        "n_features": N_FEATURES,
        "C": C,
        "bias": b,
        "scale": scale,
        "platt": [a_, b_],
        "thresholds": {"block": block, "review": review},
        "target_fpr": {"block": TARGET_BLOCK_FPR, "review": TARGET_REVIEW_FPR},
        "weights_int8": base64.b64encode(wq.tobytes()).decode(),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps(spec))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "model_comparison.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"saved {MODEL_PATH} (C={C}, block>={block:.3f}, review>={review:.3f})")


if __name__ == "__main__":
    main()
