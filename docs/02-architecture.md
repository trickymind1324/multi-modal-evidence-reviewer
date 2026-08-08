# Artifact 2 — Two-Stage Architecture

Documented from the shipped implementation. Language: Python (`code/main.py`). Models: local Ollama, env-configurable (`qwen2.5vl:7b` vision + `qwen3:8b` reasoning by default), temperature 0, responses cached to disk.

## 1. Why two stages

A single VLM call asked to both look at images and adjudicate the claim tends to conflate *"I see damage"* with *"claim supported"* — it misses the cases where the images show damage on the **wrong part**, the **wrong object**, or an **intact** version of the claimed part. Splitting the work fixes this:

- **Stage 1 — perception (vision).** Emits an objective `Observation`: detected object, visible parts, damage present/types/location, image-quality issues, text overlays, whether the image looks non-original, and which image IDs actually show evidence. It is explicitly forbidden from deciding the claim.
- **Stage 2 — reasoning (text).** Receives the claim conversation, the matched evidence requirement, user-history risk context, and the Observation JSON — and decides the ten output fields by comparing *claimed* vs *observed* in text space, where contradiction checks are cheap and reliable.

A `TWO_STAGE=0` env toggle falls back to the legacy single-call mode for A/B comparison.

## 2. Pipeline

```
┌────────────────────────────────────────────────────────────┐
│ 0. Deterministic context build (no model)                  │
│ split image_paths ▸ downscale (1024px) + base64 encode     │
│ ▸ user_history lookup ▸ keyword-matched evidence rule      │
└────────────────────────┬───────────────────────────────────┘
                         ▼
┌────────────────────────────────────────────────────────────┐
│ 1. Perception — VLM, one call per claim, disk-cached       │
│ Observation JSON (no verdict) → pydantic validation        │
└────────────────────────┬───────────────────────────────────┘
                         ▼
┌────────────────────────────────────────────────────────────┐
│ 2. Reasoning — text LLM                                    │
│ conversation + requirement + history + Observation         │
│ → 10 fields → pydantic validation (enums coerced)          │
└────────────────────────┬───────────────────────────────────┘
                         ▼
┌────────────────────────────────────────────────────────────┐
│ 3. Deterministic merge (final authority)                   │
│ M1–M7: vocab clamps, consistency, history flags,           │
│ integrity escalation, image-id filtering                   │
└────────────────────────┬───────────────────────────────────┘
                         ▼
                 output.csv (contract-validated)
```

## 3. Reliability mechanics

- **Schema at the boundary.** Every model response is parsed into a pydantic model; lenient validators absorb the JSON shapes small local models actually produce (string booleans, comma-joined lists, lists where strings belong) and enum coercion snaps out-of-vocabulary values to safe defaults instead of failing the row.
- **Retries and degradation.** Malformed/non-JSON responses retry with linear backoff (≤2). An unreachable Ollama flips the whole batch to a deterministic keyword-heuristic fallback (`code/fallback.py`); a per-row exception degrades only that row. The batch never aborts and the CSV is always complete and contract-valid.
- **Caching.** Responses are cached at `code/cache/` keyed by `hash(model + prompt + image bytes)` — re-runs and sample/test image overlap never repeat a call, and iterating on the stage-2 prompt reuses all stage-1 observations for free.
- **Two-pass batching.** All perception calls run before any reasoning call, so only one model is resident at a time — this is what lets the 32 B pair run on a single 16 GB GPU without thrash.

## 4. Operational profile

Local inference means no TPM/RPM limits and $0 marginal cost; the bound is GPU throughput, so calls are sequential (concurrency 1). Image downscaling to a 1024 px max edge caps visual tokens and latency. `kaggle/bootstrap.py` reproduces the entire run (install Ollama, pull models, evaluate, predict, validate) in one cell on a free Kaggle T4; the cloud-equivalent cost of the full 44-row test set at hosted-VLM prices is estimated in `code/evaluation/evaluation_report.md` (~$0.26).
