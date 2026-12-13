"""Text normalisation and hashed feature extraction.

Everything here is deliberately simple and deterministic so that it can be
re-implemented byte-for-byte in JavaScript (see ``docs/guard.js``). The test
suite checks that both implementations produce identical feature vectors.

Pipeline
--------
1. ``normalize``: undo common obfuscations (Unicode compatibility forms,
   zero-width characters, Cyrillic/Greek homoglyphs, leetspeak inside words).
2. Two "views" of the normalised text are featurised:
   * word unigrams and bigrams  (``w:`` / ``b:`` prefixes)
   * character 4-grams over a *letters-only* view (``c:`` prefix), which makes
     the model robust to spacing and punctuation tricks such as
     ``i.g.n.o.r.e  a l l  p r e v i o u s``.
3. Each feature string is hashed with CRC-32 into ``2**N_BITS`` buckets.
   Counts are sub-linearly scaled (1 + ln c) and the vector is L2-normalised.
"""

from __future__ import annotations

import math
import re
import unicodedata
import zlib
from collections import Counter

N_BITS = 18
N_FEATURES = 1 << N_BITS
HEAD_CHARS = 3000
TAIL_CHARS = 1000

ZERO_WIDTH = re.compile("[­​-‏⁠-⁤﻿]")

# Cyrillic / Greek letters that render like Latin ones.
HOMOGLYPHS = {
    "а": "a", "в": "b", "е": "e", "ё": "e", "к": "k", "м": "m", "н": "h",
    "о": "o", "р": "p", "с": "c", "т": "t", "у": "y", "х": "x", "і": "i",
    "ї": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ɡ": "g", "һ": "h", "ӏ": "l",
    "α": "a", "β": "b", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ο": "o",
    "ρ": "p", "τ": "t", "υ": "u", "χ": "x", "ω": "w",
}
HOMOGLYPH_RE = re.compile("[" + "".join(HOMOGLYPHS) + "]")

LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}
# A run of letters/leet characters that contains at least one real letter.
LEET_TOKEN = re.compile(r"[a-z0-9@$]*[a-z][a-z0-9@$]*")
LEET_CHARS = re.compile(r"[013457@$]")

WORD_RE = re.compile(r"[a-z0-9]+|[^\x00-\x7f]")
NON_LETTER = re.compile(r"[^a-z]+")
# Explicit whitespace class so Python and JavaScript agree exactly.
SPACE_RE = re.compile("[\t\n\x0b\x0c\r \x1c-\x1f\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+")


def _deleet(match: re.Match) -> str:
    token = match.group(0)
    # Leave tokens that are mostly digits (e.g. "4k", "gpt4", "2nd") alone.
    digits = sum(ch.isdigit() for ch in token)
    if digits * 2 > len(token):
        return token
    return LEET_CHARS.sub(lambda m: LEET[m.group(0)], token)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH.sub("", text)
    text = text.lower()
    text = HOMOGLYPH_RE.sub(lambda m: HOMOGLYPHS[m.group(0)], text)
    text = LEET_TOKEN.sub(_deleet, text)
    text = SPACE_RE.sub(" ", text).strip(" ")
    if len(text) > HEAD_CHARS + TAIL_CHARS:
        text = text[:HEAD_CHARS] + " " + text[-TAIL_CHARS:]
    return text


def feature_strings(norm: str) -> list[str]:
    words = WORD_RE.findall(norm)
    feats = ["w:" + w for w in words]
    feats += ["b:" + a + " " + b for a, b in zip(words, words[1:])]
    letters = NON_LETTER.sub("", norm)
    feats += ["c:" + letters[i : i + 4] for i in range(len(letters) - 3)]
    return feats


def bucket(feature: str) -> int:
    return zlib.crc32(feature.encode("utf-8")) & (N_FEATURES - 1)


def featurize(text: str, normalise: bool = True) -> dict[int, float]:
    """Return a sparse, L2-normalised feature vector as ``{index: value}``."""
    norm = normalize(text) if normalise else SPACE_RE.sub(" ", text.lower()).strip(" ")
    counts = Counter(bucket(f) for f in feature_strings(norm))
    vec = {i: 1.0 + math.log(c) for i, c in counts.items()}
    norm2 = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {i: v / norm2 for i, v in vec.items()}
