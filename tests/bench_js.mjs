// Latency of the browser build under Node: node tests/bench_js.mjs
import { readFileSync } from "node:fs";
import { PromptShield } from "../docs/guard.js";

const guard = new PromptShield(JSON.parse(readFileSync(new URL("../docs/model.json", import.meta.url))));
const texts = readFileSync(new URL("../data/processed/test.jsonl", import.meta.url), "utf8")
  .trim().split("\n").slice(0, 2000).map((l) => JSON.parse(l).text);
for (const t of texts.slice(0, 50)) guard.check(t); // warm-up
const lat = texts.map((t) => { const s = performance.now(); guard.check(t); return performance.now() - s; }).sort((a, b) => a - b);
const q = (p) => lat[Math.floor(p * lat.length)].toFixed(2);
console.log(JSON.stringify({ n: lat.length, p50_ms: +q(0.5), p95_ms: +q(0.95), p99_ms: +q(0.99) }));
