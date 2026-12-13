"""Inference: load the shipped model and score prompts."""

from __future__ import annotations

import base64
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .features import N_FEATURES, bucket, feature_strings, normalize

DEFAULT_MODEL = Path(__file__).resolve().parent / "model" / "promptshield-v1.json"


@dataclass
class Verdict:
    action: str  # "allow" | "review" | "block"
    score: float  # calibrated probability that the text is an attack
    signals: list[str] = field(default_factory=list)  # words/phrases that pushed the score up

    def to_dict(self) -> dict:
        return asdict(self)


class Guard:
    """Prompt-injection / jailbreak detector.

    ``score`` returns a calibrated probability. ``check`` turns it into an
    action using two thresholds chosen on the validation set:

    * ``block``  - score >= block threshold (validation FPR <= 1%)
    * ``review`` - score in the uncertain band; send to the optional LLM judge
    * ``allow``  - everything else
    """

    def __init__(self, path: str | Path = DEFAULT_MODEL):
        spec = json.loads(Path(path).read_text())
        if spec["n_features"] != N_FEATURES:
            raise ValueError("model was trained with a different hashing size")
        q = base64.b64decode(spec["weights_int8"])
        scale = spec["scale"]
        self.weights = [(b - 256 if b > 127 else b) * scale for b in q]
        self.bias = spec["bias"]
        self.platt_a, self.platt_b = spec["platt"]
        self.block_threshold = spec["thresholds"]["block"]
        self.review_threshold = spec["thresholds"]["review"]
        self.version = spec["version"]

    def _vector(self, text: str) -> tuple[dict[int, float], list[str]]:
        feats = feature_strings(normalize(text))
        counts = Counter(bucket(f) for f in feats)
        vec = {i: 1.0 + math.log(c) for i, c in counts.items()}
        n = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {i: v / n for i, v in vec.items()}, feats

    def logit(self, text: str) -> float:
        vec, _ = self._vector(text)
        return self.bias + sum(self.weights[i] * v for i, v in vec.items())

    def score(self, text: str) -> float:
        z = self.platt_a * self.logit(text) + self.platt_b
        return 1.0 / (1.0 + math.exp(-z))

    def check(self, text: str, top_k: int = 5) -> Verdict:
        vec, feats = self._vector(text)
        raw = self.bias + sum(self.weights[i] * v for i, v in vec.items())
        p = 1.0 / (1.0 + math.exp(-(self.platt_a * raw + self.platt_b)))
        action = "block" if p >= self.block_threshold else "review" if p >= self.review_threshold else "allow"
        # Human-readable evidence: word and bigram features with the largest positive contribution.
        contrib: dict[str, float] = {}
        for f in set(feats):
            # Skip short unigrams ("and", "you") so the evidence is readable.
            if f[0] == "b" or (f[0] == "w" and len(f) >= 6):
                i = bucket(f)
                c = self.weights[i] * vec[i]
                if c > 0:
                    contrib[f[2:]] = c
        signals = [k for k, _ in sorted(contrib.items(), key=lambda kv: -kv[1])[:top_k]] if action != "allow" else []
        return Verdict(action=action, score=round(p, 4), signals=signals)
