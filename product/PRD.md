# PromptShield product brief

## Problem

LLM apps execute whatever text reaches the model. Attackers exploit this directly (a user types a
jailbreak) and indirectly (a retrieved web page, email or file carries hidden instructions). Prompt
injection is LLM01 in the OWASP Top 10 for LLM Applications. Existing options force a trade-off:

* **Blocklists** are cheap but miss rephrased or obfuscated attacks and block innocent questions.
* **LLM-based checks on every request** are accurate on intent but add latency and per-request cost,
  and send user data to another service.

## Users and jobs to be done

| User | Job | What they need from us |
|---|---|---|
| App developer shipping a chatbot, RAG or agent feature | "Stop obvious attacks without slowing my app or my roadmap." | A drop-in library or HTTP call, under 10 ms, no new infrastructure |
| Security / platform engineer | "Know what is being blocked and why, and tune it." | Calibrated scores, adjustable thresholds, human-readable evidence, logs |
| Product owner in a regulated or privacy-sensitive setting | "Screen prompts without sending user data to a third party." | Runs in-process or in the browser |

## Requirements

| # | Requirement | Target | Status (v1.0) |
|---|---|---|---|
| R1 | Screen every request inside the latency budget | p95 < 10 ms on one CPU core | 5.4 ms (Python), 6.2 ms (JS) |
| R2 | Do not block ordinary users | < 0.5% false positives on everyday instructions | 0.06% on Alpaca |
| R3 | Catch known attack families | > 90% recall on prompt hijacking and extraction | 95% and 90% at block |
| R4 | Survive cheap obfuscation | < 5 point recall drop under homoglyph / leetspeak / zero-width rewrites | No drop |
| R5 | Explain every block | Top contributing phrases returned with each verdict | Done |
| R6 | Scores mean what they say | ECE < 0.1 | 0.065 |
| R7 | No dependencies, small footprint | Pure Python core, model < 1 MB | 350 KB, no runtime deps |
| R8 | Escalate uncertain cases | Optional LLM judge for the review band only | Built, not yet benchmarked |

## Key decisions

1. **A linear model, not a transformer, for the first layer.** It meets R1 and R7 by a wide margin,
   ports exactly to JavaScript, and is easy to audit. The measured cost is a gap on attacks with
   novel wording, which is why R8 exists.
2. **Time-based test split.** A random split leaks near-copies of the same jailbreak family into the
   test set and overstates accuracy. Splitting by date measures what matters: attacks written after training.
3. **Two thresholds instead of one.** Block at 1% validation FPR, review at 5%. The review band is
   where an expensive check pays for itself, so cost scales with uncertainty, not traffic.
4. **Audit the labels before trusting the metric.** Reading 50 "false positives" showed 48 were real
   jailbreaks, which changed the estimated false-positive rate on that slice from 6.3% to at most 0.25%.

## Success metrics after launch

* Attack catch rate on a red-team set refreshed monthly (north star).
* False-positive rate from user appeals or reviewer overrides.
* Share of traffic escalated to the judge, and judge cost per 1,000 requests.
* p95 added latency in production.

## Out of scope for v1

Output filtering (what the model says back), multilingual tuning, and per-customer fine-tuning.

## Roadmap

| Phase | Outcome |
|---|---|
| v1.1 | Benchmark the cascade: judge accuracy, escalation rate, cost |
| v1.2 | Distil judge labels into a small transformer to close the intent gap, keeping p95 < 20 ms |
| v1.3 | Clean the validation labels using the audit rules and re-tune thresholds |
| v2.0 | Hindi and Nepali evaluation sets and multilingual support |
