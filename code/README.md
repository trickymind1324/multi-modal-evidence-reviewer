# Multi-Modal Evidence Review

Verifies damage claims (`car` / `laptop` / `package`) by inspecting submitted
images against a claim conversation, the minimum evidence requirements, and user
history. For each claim it produces a structured decision: whether the evidence
standard is met, the visible issue type and object part, whether the claim is
`supported` / `contradicted` / `not_enough_information`, supporting image ids,
risk flags, validity, and severity.

## Approach

A deterministic **two-stage processing pipeline** — perception is separated from
judgment, which is the key to catching claims the images *contradict* (a single
VLM call tends to conflate "I see damage" with "claim supported").

**Stage 1 — Perception (vision).** A VLM (`qwen2.5vl:7b` by default) reports only
*objective observations* of the images — detected object, visible parts, whether
damage is present and of what type, image-quality issues, text overlays, and
whether the image looks non-original. It makes **no decision** about the claim.

**Stage 2 — Reasoning (text).** A reasoning LLM (`qwen3:8b` by default) receives
the claim conversation, the matched evidence requirement, user-history risk, and
the Stage-1 observation JSON, and decides the ten output fields. Comparing
*claimed* vs *observed* here (text reasoning) reliably surfaces `claim_mismatch`,
wrong-object, intact-part, and manipulation cases.

Around the two stages:

1. **Context build** — split `image_paths`, downscale + encode images, look up
   `user_history`, select the matching `evidence_requirements` rule.
2. **Validate / coerce** — both stages return JSON parsed into `pydantic` models
   whose `Literal` enums are the single source of truth for allowed values;
   out-of-range values are snapped to the nearest safe value.
3. **Deterministic merge** — non-visual rules on top of Stage 2: inject
   `user_history_risk` / `manual_review_required` from history, enforce
   consistency (`evidence_standard_met=false ⇒ not_enough_information`,
   `severity=unknown`; `issue_type=none` + evidence met ⇒ `contradicted`), filter
   `supporting_image_ids` to submitted images, escalate integrity issues.

The batch runner executes in **two passes** (all Stage 1, then all Stage 2) so
only one model is resident at a time — this lets large models run on a single
GPU, and caches Stage-1 observations so iterating the Stage-2 prompt is free.

Set `TWO_STAGE=0` to fall back to a single combined VLM call. A **deterministic
heuristic fallback** runs automatically if Ollama is unreachable, so a valid
`output.csv` is always produced.

### Why local Ollama
Images are the primary source of truth and there are only ~85 test images, so
local models give full reproducibility at **$0 API cost** with no rate limits.
Models and endpoint are env-configurable; on a 16 GB GPU you can scale up to
`qwen2.5vl:32b` + `qwen3:32b` by setting two env vars (see below).

## Layout

```
code/
  main.py            # entry point -> writes dataset/output.csv
  pipeline.py        # context build, evidence match, validation, merge
  ollama_client.py   # Ollama vision call + on-disk cache + retry/backoff
  prompts.py         # system + per-claim prompt (allowed-value vocab + rules)
  schema.py          # allowed-value enums + pydantic output contract
  fallback.py        # deterministic heuristic predictor (no model)
  config.py          # paths + env config
  requirements.txt
  evaluation/
    main.py          # run on sample_claims.csv, score, emit report
    metrics.py       # per-field accuracy, claim_status macro-F1, set P/R/F1
    evaluation_report.md  # generated operational + accuracy report
```

## Prerequisites

```bash
pip install -r requirements.txt
# Install Ollama (https://ollama.com), then pull the vision model:
ollama pull qwen2.5vl:7b
```

## Run

```bash
cd code

# Produce predictions for the test set -> dataset/output.csv
python main.py

# Evaluate on the labeled sample set (writes evaluation/ artifacts)
python evaluation/main.py

# Smoke test / no-model fallback
python main.py --no-model --limit 5
```

## Configuration (environment variables)

| Var | Default | Purpose |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint |
| `OLLAMA_VLM_MODEL` | `qwen2.5vl:7b` | Stage-1 vision model |
| `OLLAMA_REASON_MODEL` | `qwen3:8b` | Stage-2 reasoning model |
| `TWO_STAGE` | `1` | `0` = single combined VLM call |
| `OLLAMA_MODEL` | `qwen2.5vl:7b` | Model for single-stage / fallback default |
| `OLLAMA_TEMPERATURE` | `0` | Sampling temperature (determinism) |
| `MAX_IMAGE_EDGE` | `1024` | Longest image edge after downscaling |
| `VLM_MAX_RETRIES` | `2` | Retries on malformed JSON |
| `OLLAMA_TIMEOUT` | `180` | Per-request timeout (s) |

Scale up on a 16 GB GPU:

```bash
OLLAMA_VLM_MODEL=qwen2.5vl:32b OLLAMA_REASON_MODEL=qwen3:32b python main.py
```

No API keys are required for the local setup. If you adapt the client to a
hosted provider, read the key from an env var only (never hardcode).

## Reproducibility & caching

Responses are cached in `code/cache/` keyed by `hash(model + prompt + image
bytes)`. Re-runs and any sample/test image overlap are served from cache, so the
system does not repeat model calls. Delete `code/cache/` to force fresh
inference. With `temperature=0` the pipeline is deterministic given the cache.
