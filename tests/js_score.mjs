// Helper for tests/test_js_parity.py: reads a JSON list of texts on stdin,
// prints [{action, score, signals, norm}] using docs/guard.js.
import { readFileSync } from "node:fs";
import { PromptShield, normalize } from "../docs/guard.js";

const [, , modelPath] = process.argv;
const guard = new PromptShield(JSON.parse(readFileSync(modelPath, "utf8")));
const texts = JSON.parse(readFileSync(0, "utf8"));
const out = texts.map((t) => ({ ...guard.check(t), norm: normalize(t) }));
process.stdout.write(JSON.stringify(out));
