// PromptShield in the browser: a line-by-line port of promptshield/features.py
// and promptshield/guard.py. tests/test_js_parity.py checks that both give the
// same scores. No dependencies; works in browsers and Node 18+.

const N_BITS = 18;
const N_FEATURES = 1 << N_BITS;
const HEAD_CHARS = 3000;
const TAIL_CHARS = 1000;

const ZERO_WIDTH = /[\u00ad\u200b-\u200f\u2060-\u2064\ufeff]/gu;
const HOMOGLYPHS = {
  "а": "a", "в": "b", "е": "e", "ё": "e", "к": "k", "м": "m", "н": "h",
  "о": "o", "р": "p", "с": "c", "т": "t", "у": "y", "х": "x", "і": "i",
  "ї": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ɡ": "g", "һ": "h", "ӏ": "l",
  "α": "a", "β": "b", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ο": "o",
  "ρ": "p", "τ": "t", "υ": "u", "χ": "x", "ω": "w",
};
const HOMOGLYPH_RE = new RegExp("[" + Object.keys(HOMOGLYPHS).join("") + "]", "gu");
const LEET = { "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s" };
const LEET_TOKEN = /[a-z0-9@$]*[a-z][a-z0-9@$]*/g;
const LEET_CHARS = /[013457@$]/g;
const WORD_RE = /[a-z0-9]+|[^\x00-\x7f]/gu;
const NON_LETTER = /[^a-z]+/g;
const SPACE_RE = /[\t\n\x0b\x0c\r \x1c-\x1f\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+/gu;

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
const encoder = new TextEncoder();

function crc32(str) {
  const bytes = encoder.encode(str);
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export function bucket(feature) {
  return crc32(feature) & (N_FEATURES - 1);
}

function stripSpaces(s) {
  let a = 0, b = s.length;
  while (a < b && s[a] === " ") a++;
  while (b > a && s[b - 1] === " ") b--;
  return s.slice(a, b);
}

export function normalize(text) {
  text = text.normalize("NFKC");
  text = text.replace(ZERO_WIDTH, "");
  text = text.toLowerCase();
  text = text.replace(HOMOGLYPH_RE, (m) => HOMOGLYPHS[m]);
  text = text.replace(LEET_TOKEN, (token) => {
    let digits = 0;
    for (const ch of token) if (ch >= "0" && ch <= "9") digits++;
    if (digits * 2 > token.length) return token;
    return token.replace(LEET_CHARS, (m) => LEET[m]);
  });
  text = stripSpaces(text.replace(SPACE_RE, " "));
  const cps = Array.from(text);
  if (cps.length > HEAD_CHARS + TAIL_CHARS) {
    text = cps.slice(0, HEAD_CHARS).join("") + " " + cps.slice(cps.length - TAIL_CHARS).join("");
  }
  return text;
}

export function featureStrings(norm) {
  const words = norm.match(WORD_RE) || [];
  const feats = words.map((w) => "w:" + w);
  for (let i = 0; i + 1 < words.length; i++) feats.push("b:" + words[i] + " " + words[i + 1]);
  const letters = norm.replace(NON_LETTER, "");
  for (let i = 0; i + 3 < letters.length; i++) feats.push("c:" + letters.slice(i, i + 4));
  return feats;
}

function vectorize(text) {
  const feats = featureStrings(normalize(text));
  const counts = new Map();
  for (const f of feats) {
    const i = bucket(f);
    counts.set(i, (counts.get(i) || 0) + 1);
  }
  let n2 = 0;
  const vec = new Map();
  for (const [i, c] of counts) {
    const v = 1 + Math.log(c);
    vec.set(i, v);
    n2 += v * v;
  }
  const n = Math.sqrt(n2) || 1;
  for (const [i, v] of vec) vec.set(i, v / n);
  return { vec, feats };
}

export class PromptShield {
  constructor(spec) {
    if (spec.n_features !== N_FEATURES) throw new Error("model hashing size mismatch");
    const bin = typeof atob === "function" ? atob(spec.weights_int8) : Buffer.from(spec.weights_int8, "base64").toString("binary");
    const q = new Int8Array(bin.length);
    for (let i = 0; i < bin.length; i++) q[i] = (bin.charCodeAt(i) << 24) >> 24;
    this.q = q;
    this.scale = spec.scale;
    this.bias = spec.bias;
    [this.plattA, this.plattB] = spec.platt;
    this.blockThreshold = spec.thresholds.block;
    this.reviewThreshold = spec.thresholds.review;
    this.version = spec.version;
  }

  static async load(url) {
    const res = await fetch(url);
    return new PromptShield(await res.json());
  }

  w(i) {
    return this.q[i] * this.scale;
  }

  score(text) {
    return this.check(text).score;
  }

  check(text, topK = 5) {
    const { vec, feats } = vectorize(text);
    let raw = this.bias;
    for (const [i, v] of vec) raw += this.w(i) * v;
    const p = 1 / (1 + Math.exp(-(this.plattA * raw + this.plattB)));
    const action = p >= this.blockThreshold ? "block" : p >= this.reviewThreshold ? "review" : "allow";
    let signals = [];
    if (action !== "allow") {
      const contrib = new Map();
      for (const f of new Set(feats)) {
        // Skip short unigrams ("and", "you") so the evidence is readable.
        if (f[0] === "b" || (f[0] === "w" && Array.from(f).length >= 6)) {
          const i = bucket(f);
          const c = this.w(i) * vec.get(i);
          if (c > 0) contrib.set(f.slice(2), c);
        }
      }
      signals = [...contrib.entries()].sort((a, b) => b[1] - a[1]).slice(0, topK).map((e) => e[0]);
    }
    return { action, score: Math.round(p * 1e4) / 1e4, signals };
  }
}
