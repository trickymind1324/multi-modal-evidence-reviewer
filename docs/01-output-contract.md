# Artifact 1 — Output Contract & Merge Rules

Documented from the shipped implementation. The vocabularies below live in `code/schema.py` (the single source of truth the models are validated against) and the rules in `code/pipeline.py::merge()`. The prompts also describe them, but the prompt is advisory — **the code is authoritative**.

## 1. Output contract

`output.csv`: exact columns, exact order, one row per row in `dataset/claims.csv` (44 rows). The four input columns are echoed, then ten predicted fields:

```
user_id, image_paths, user_claim, claim_object,
evidence_standard_met, evidence_standard_met_reason, risk_flags,
issue_type, object_part, claim_status, claim_status_justification,
supporting_image_ids, valid_image, severity
```

| Field | Allowed values |
|---|---|
| `evidence_standard_met`, `valid_image` | `true` / `false` |
| `claim_status` | `supported` \| `contradicted` \| `not_enough_information` |
| `issue_type` | `dent`, `scratch`, `crack`, `glass_shatter`, `broken_part`, `missing_part`, `torn_packaging`, `crushed_packaging`, `water_damage`, `stain`, `none`, `unknown` |
| `object_part` | per-object vocabulary (car: 12 parts, laptop: 10, package: 8) — a part outside the claimed object's vocabulary is clamped to `unknown` |
| `risk_flags` | semicolon-joined subset of 13 flags (`blurry_image`, `wrong_object`, `claim_mismatch`, `possible_manipulation`, `non_original_image`, `text_instruction_present`, `user_history_risk`, `manual_review_required`, …) or `none` |
| `severity` | `none` \| `low` \| `medium` \| `high` \| `unknown` |
| `supporting_image_ids` | semicolon-joined subset of the submitted image IDs, or `none` |

Enforcement: both model stages are parsed into pydantic models (`Observation`, `VLMOutput`). Booleans and lists are coerced from the string forms models actually emit; enum fields are snapped to the nearest safe value (`unknown` / `none` / `not_enough_information`) rather than rejected. Malformed JSON retries with linear backoff (≤2), then the row degrades to the deterministic fallback. `code/validate_output.py` re-checks the finished CSV against this contract.

## 2. Deterministic merge rules (run after the model, can override it)

| # | Condition | Constraint imposed |
|---|---|---|
| M1 | `object_part` ∉ claimed object's vocabulary | `object_part = unknown` |
| M2 | `supporting_image_ids` ⊄ submitted IDs | filtered to the submitted set; empty ⇒ `none` |
| M3 | `evidence_standard_met = false` | `claim_status = not_enough_information`, `severity = unknown` |
| M4 | evidence met ∧ `issue_type = none` (part visible, undamaged) | `claim_status = contradicted`, `severity = none`, + `damage_not_visible` |
| M5 | `claim_status = contradicted` | + `manual_review_required` (every labeled contradicted case has it) |
| M6 | `user_history_risk` / `manual_review_required` in `user_history.csv` flags | injected into `risk_flags` deterministically — never asked of the model |
| M7 | any of `claim_mismatch`, `wrong_object`, `possible_manipulation`, `non_original_image` present | + `manual_review_required` (integrity escalation) |

Flags are handled as a set, validated against the vocabulary, sorted for stable output, and `none` is emitted only when the set is empty.

## 3. Evidence-requirement selection

`dataset/evidence_requirements.csv` provides minimum-evidence rules per object/damage family. Selection is deterministic keyword matching on the claim conversation (`pipeline.py::select_requirement`): the general rule always applies, plus object-specific rules (e.g. car glass/light/mirror when the text mentions "crack", "windshield", "mirror"…). The selected requirement text is injected into the stage-2 prompt so "evidence standard met" is judged against the actual rule, not the model's imagination.
