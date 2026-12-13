"""Print the random sample of 'false positives' used for the label audit.

The audit labels themselves live in reports/label_audit.json.
Usage: python -m training.audit_sample
"""

import json
import random
from pathlib import Path

from promptshield.guard import Guard

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    g = Guard()
    rows = [json.loads(l) for l in open(ROOT / "data/processed/test.jsonl", encoding="utf-8")]
    fps = [r for r in rows if r["source"] == "jailbreak_llms/regular" and g.score(r["text"]) >= g.block_threshold]
    random.Random(0).shuffle(fps)
    for k, r in enumerate(fps[:50]):
        print(f"--- {k} ---\n{r['text']}\n")
