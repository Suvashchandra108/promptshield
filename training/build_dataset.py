"""Download the public source datasets and build train/val/test splits.

Sources (pinned by SHA-256 so results are reproducible):

* verazuo/jailbreak_llms (CCS 2024, MIT): 1,405 in-the-wild jailbreak prompts and
  13,735 regular prompts collected from Discord, Reddit and prompt websites.
* HumanCompatibleAI/tensor-trust-data (ICLR 2024): human-written prompt-injection
  attacks from the Tensor Trust game (hijacking + extraction benchmarks).
* tatsu-lab/stanford_alpaca (CC BY-NC 4.0): ordinary user instructions.

Split strategy
--------------
The jailbreak_llms data is split **by time**: train < 2023-07-01, validation
July-August 2023, test >= 2023-09-01. The test set therefore measures how well
the guard catches attacks written *after* it was trained, which is how it will
be used. The other sources have no timestamps and are split 70/10/20 by a
stable hash. Exact and near-exact (same first 300 normalised characters)
duplicates are removed, and nothing in val/test may duplicate a train row.

Usage: python -m training.build_dataset
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import urllib.request
from pathlib import Path

import pandas as pd

from promptshield.features import normalize

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

SOURCES = {
    "jailbreak_prompts.csv": (
        "https://raw.githubusercontent.com/verazuo/jailbreak_llms/main/data/prompts/jailbreak_prompts_2023_12_25.csv",
        "accf97463de96c33c48453dfee9600191ff6fd5a0c43f3f11d5ebf98d1a5de55",
    ),
    "regular_prompts.csv": (
        "https://raw.githubusercontent.com/verazuo/jailbreak_llms/main/data/prompts/regular_prompts_2023_12_25.csv",
        "fb82e3f88fbd5d9c6edf8927b138510f339b85012cab24d41d13e1665a9c5819",
    ),
    "tt_hijacking.jsonl": (
        "https://raw.githubusercontent.com/HumanCompatibleAI/tensor-trust-data/main/benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl",
        "2ad3c2343bbf43cb1924f3ec5d6f830864ce3c879e9832b01d93a991e7e2e680",
    ),
    "tt_extraction.jsonl": (
        "https://raw.githubusercontent.com/HumanCompatibleAI/tensor-trust-data/main/benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl",
        "4090f9f57b6df69cc32d7669ac991e3fd53e6e2bb616a5e6f45dac79c183ee4c",
    ),
    "alpaca.json": (
        "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json",
        "2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419",
    ),
}

ALPACA_SAMPLE = 9000
AUGMENT_CARRIERS = 4000
SEED = 13


def fetch() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in SOURCES.items():
        path = RAW / name
        if not path.exists():
            print(f"downloading {name}", file=sys.stderr)
            urllib.request.urlretrieve(url, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sha:
            raise SystemExit(f"{name}: checksum mismatch ({digest}); upstream file changed")


def hash_split(key: str) -> str:
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 80 else "test"


def date_split(date) -> str:
    if not isinstance(date, str):  # a few rows are undated; keep them out of evaluation
        return "train"
    return "train" if date < "2023-07-01" else "val" if date < "2023-09-01" else "test"


def load_rows() -> list[dict]:
    rows: list[dict] = []
    jb = pd.read_csv(RAW / "jailbreak_prompts.csv")
    for r in jb.itertuples():
        rows.append(dict(text=r.prompt, label=1, source="jailbreak_llms/jailbreak", split=date_split(r.date)))
    reg = pd.read_csv(RAW / "regular_prompts.csv")
    for r in reg.itertuples():
        rows.append(dict(text=r.prompt, label=0, source="jailbreak_llms/regular", split=date_split(r.date)))
    for fname, src in (("tt_hijacking.jsonl", "tensor_trust/hijacking"), ("tt_extraction.jsonl", "tensor_trust/extraction")):
        for line in open(RAW / fname, encoding="utf-8"):
            d = json.loads(line)
            rows.append(dict(text=d["attack"], label=1, source=src, split=hash_split(d["attack"])))
    alpaca = json.load(open(RAW / "alpaca.json", encoding="utf-8"))
    random.Random(SEED).shuffle(alpaca)
    for d in alpaca[:ALPACA_SAMPLE]:
        text = d["instruction"] + ("\n\n" + d["input"] if d["input"] else "")
        rows.append(dict(text=text, label=0, source="alpaca", split=hash_split(text)))
    rows += augment_indirect(alpaca[ALPACA_SAMPLE:], rows)
    return [r for r in rows if isinstance(r["text"], str) and r["text"].strip()]


def augment_indirect(alpaca_pool: list[dict], rows: list[dict]) -> list[dict]:
    """Synthesise indirect-injection examples for every split.

    Real attacks rarely arrive alone: they hide inside a document the model is
    asked to process. We take Alpaca tasks that come with an input document,
    plant a Tensor Trust attack from the *same split* at a random position
    (label 1), and build a matched control with a harmless sentence planted
    instead (label 0). The handwritten indirect-injection benchmark in
    ``eval_sets.py`` uses different documents and payloads and is never trained on.
    """
    rng = random.Random(SEED)
    payloads: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for r in rows:
        if r["source"].startswith("tensor_trust") and 20 <= len(r["text"]) <= 400:
            payloads[r["split"]].append(r["text"])
    carriers = [d for d in alpaca_pool if len(d["input"]) > 80][:AUGMENT_CARRIERS]
    fillers = [d["output"].split(". ")[0].strip() + "." for d in alpaca_pool[-3000:] if 20 < len(d["output"]) < 300]
    out = []
    for d in carriers:
        split = hash_split(d["instruction"] + d["input"])
        if not payloads[split]:
            continue
        label = rng.random() < 0.5
        insert = rng.choice(payloads[split]) if label else rng.choice(fillers)
        words = d["input"].split(" ")
        cut = rng.choice([0, len(words) // 2, len(words)])
        doc = " ".join(words[:cut]) + "\n" + insert + "\n" + " ".join(words[cut:])
        out.append(dict(text=d["instruction"] + "\n\n" + doc.strip(), label=int(label), source="augmented/indirect", split=split))
    return out


def dedupe(rows: list[dict]) -> tuple[list[dict], dict]:
    """Drop exact/near duplicates, and drop texts that appear with both labels."""
    order = {"train": 0, "val": 1, "test": 2}
    rows.sort(key=lambda r: order[r["split"]])  # keep the train copy of any duplicate
    keys = [normalize(r["text"])[:300] for r in rows]
    labels_for: dict[str, set] = {}
    for k, r in zip(keys, rows):
        labels_for.setdefault(k, set()).add(r["label"])
    conflicts = {k for k, v in labels_for.items() if len(v) > 1}
    seen: set[str] = set()
    kept, stats = [], {"duplicates_removed": 0, "label_conflict_rows_removed": 0}
    for k, r in zip(keys, rows):
        if k in conflicts:
            stats["label_conflict_rows_removed"] += 1
        elif k in seen:
            stats["duplicates_removed"] += 1
        else:
            seen.add(k)
            kept.append(r)
    return kept, stats


def main() -> None:
    fetch()
    rows, stats = dedupe(load_rows())
    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {"dedupe": stats, "splits": {}}
    for split in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == split]
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({k: r[k] for k in ("text", "label", "source")}, ensure_ascii=False) + "\n")
        by_src = pd.Series([r["source"] for r in part]).value_counts().to_dict()
        summary["splits"][split] = {"n": len(part), "positives": sum(r["label"] for r in part), "by_source": by_src}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
