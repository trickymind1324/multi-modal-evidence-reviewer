# Multi-Modal Evidence Reviewer

An AI-powered damage-claim verification system. For each claim — a chat conversation, one or more submitted photos, the user's claim history, and a minimum-evidence requirement — it decides whether the images **support** the claim, **contradict** it, or provide **not enough information**, along with risk flags, issue type, affected part, severity, and the image IDs that back the decision.

Originally built solo under a 24-hour hackathon constraint, running entirely on local open-weight models at $0 API cost.

## Why it's interesting

- **Perception is separated from judgment.** A single VLM call tends to conflate "I see damage" with "claim supported." Stage 1 (a vision model) emits only an objective `Observation` — detected object, visible parts, damage types, quality issues, text overlays, non-original look — and makes **no decision**. Stage 2 (a text reasoning model) compares *claimed* vs *observed* and decides the ten output fields. This split is what reliably surfaces `claim_mismatch`, wrong-object, intact-part, and manipulation cases.
- **Schema enforcement at the model boundary.** Both stages return JSON validated into pydantic models whose enums are the single source of truth for every allowed value; out-of-range values are snapped to the nearest safe value (`unknown`/`none`), malformed responses retry with backoff (≤2), and an unreachable model degrades to a deterministic heuristic fallback — a complete, contract-valid `output.csv` is always produced.
- **A deterministic merge layer has the final say.** Consistency rules run in code after the model: evidence standard not met ⇒ `not_enough_information` + `severity=unknown`; part clearly visible and undamaged ⇒ `contradicted` + `damage_not_visible`; contradicted claims and integrity flags (`possible_manipulation`, `non_original_image`, `wrong_object`, `claim_mismatch`) force `manual_review_required`; history-driven risk flags are injected from `user_history.csv`, never asked of the model; `supporting_image_ids` are filtered to the actually-submitted set.
- **Local-first and budget-aware.** Runs on Ollama (`qwen2.5vl:7b` + `qwen3:8b` by default) with no API keys and no rate limits; images are downscaled to a 1024 px max edge to cap visual tokens. Two env vars scale it to the 32 B variants, and `kaggle/` contains a one-cell bootstrap that reproduces the full run on a free Kaggle T4 GPU.
- **GPU-friendly batch design.** The batch runner executes in two passes — all perception, then all reasoning — so only one model is resident at a time, and stage-1 observations are cached on disk (keyed by `hash(model + prompt + image bytes)`), making stage-2 prompt iteration free.

## Quick start

```bash
python3 -m pip install -r code/requirements.txt
# Install Ollama (https://ollama.com), then:
ollama pull qwen2.5vl:7b && ollama pull qwen3:8b

cd code
python main.py                              # full pipeline → ../dataset/output.csv
python evaluation/main.py                   # score on the labeled sample set → evaluation/ artifacts
python main.py --no-model --limit 5         # keyless smoke test via the deterministic fallback
python validate_output.py ../dataset/output.csv   # contract check (columns, vocab, row count)
```

No API keys are needed. Models, endpoint, temperature, retries, and image size are all env-configurable — see `code/README.md` for the full table. To scale up on a 16 GB GPU:

```bash
OLLAMA_VLM_MODEL=qwen2.5vl:32b OLLAMA_REASON_MODEL=qwen3:32b python main.py
```

## How it works

```
context build (per claim, no model)
  split image paths ▸ downscale + encode ▸ user-history lookup
  ▸ keyword-matched evidence requirement
        │
        ▼
stage 1 — perception (VLM, cached)          stage 2 — reasoning (text LLM)
objective Observation: object, parts,  ──►  claimed vs observed → 10 fields
damage, quality, overlays, originality      (conversation + requirement +
— NO verdict                                history + Observation JSON)
        │                                          │
        └── schema-validated ◄─────────────────────┘
            (pydantic enums, coercion, ≤2 retries, fallback)
                          │
                          ▼
        deterministic merge layer (final authority)
        vocab clamps ▸ consistency rules ▸ history risk flags
        ▸ integrity escalation ▸ image-id filtering
                          │
                          ▼
                     output.csv (44 rows)
```

## Repository layout

```text
code/               pipeline (main.py), prompts, schema, fallback, evaluation harness
docs/               design artifacts: output contract + merge rules, architecture
kaggle/             one-cell bootstrap to reproduce the full run on a free Kaggle GPU
dataset/            input CSVs (claims, sample claims, user history, evidence
                    requirements) + images
output.csv          final predictions (44 rows, contract-validated)
```

## Evaluation

`code/evaluation/main.py` scores the system on the labeled sample set — per-field exact accuracy, `claim_status` macro-F1 with a confusion matrix, and set precision/recall/F1 for the multi-label fields (`risk_flags`, `supporting_image_ids`) — and generates `evaluation_report.md` with an operational analysis (calls, tokens, cost vs a hosted-API baseline, latency, caching and retry behavior).

**A note on honesty:** the committed `code/evaluation/` artifacts were generated via the keyless fallback path (zero model calls), so their accuracy numbers reflect the heuristic floor, not the model pipeline — rerun `evaluation/main.py` with Ollama up for model-mode numbers. Likewise, the pipeline is deterministic given the on-disk cache (temperature 0), but bit-identical reproduction across machines and Ollama versions is not guaranteed, and this README does not claim it is.
