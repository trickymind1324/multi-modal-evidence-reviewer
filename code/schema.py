"""Allowed-value vocabulary and the pydantic output contract.

This module is the single source of truth for every enum the evaluator checks.
The VLM is asked to emit JSON; we validate it against ``VLMOutput`` and coerce
anything out-of-range to the nearest safe value (usually ``unknown`` / ``none``).
"""
from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field, field_validator

# --- Allowed vocabularies (verbatim from problem_statement.md) -------------
CLAIM_STATUS = ("supported", "contradicted", "not_enough_information")

ISSUE_TYPE = (
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown",
)

CAR_PARTS = (
    "front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror",
    "headlight", "taillight", "fender", "quarter_panel", "body", "unknown",
)
LAPTOP_PARTS = (
    "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base",
    "body", "unknown",
)
PACKAGE_PARTS = (
    "box", "package_corner", "package_side", "seal", "label", "contents", "item",
    "unknown",
)
OBJECT_PARTS = {"car": CAR_PARTS, "laptop": LAPTOP_PARTS, "package": PACKAGE_PARTS}
ALL_PARTS = set(CAR_PARTS) | set(LAPTOP_PARTS) | set(PACKAGE_PARTS)

RISK_FLAGS = (
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required",
)

SEVERITY = ("none", "low", "medium", "high", "unknown")

# Final CSV column order (input columns + predicted columns).
OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
    "issue_type", "object_part", "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity",
]


def coerce_enum(value: str, allowed, default: str) -> str:
    """Snap a value into an allowed set, tolerating case / whitespace."""
    if value is None:
        return default
    v = str(value).strip().lower().replace(" ", "_")
    if v in allowed:
        return v
    return default


class Observation(BaseModel):
    """Stage-1 objective visual report (NO verdict). Fed to the reasoning model.

    Deliberately lenient: it captures what is *seen*, not what to decide.
    """

    detected_object: str = "unknown"          # car / laptop / package / other / unclear
    detected_parts: List[str] = Field(default_factory=list)   # parts visible in the images
    damage_present: bool = False              # is any damage visible at all
    damage_types: List[str] = Field(default_factory=list)     # e.g. ["dent","scratch"]
    damage_location: str = ""                 # where the damage is, in plain words
    image_quality_issues: List[str] = Field(default_factory=list)  # blurry/cropped/glare/angle
    text_overlay_present: bool = False        # text drawn on the image
    looks_non_original: bool = False          # edited / stock / screenshot
    images_with_evidence: List[str] = Field(default_factory=list)  # image ids showing the object/damage
    notes: str = ""                           # short free-text description

    @field_validator("damage_present", "text_overlay_present", "looks_non_original",
                     mode="before")
    @classmethod
    def _obs_bool(cls, v):
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(v)
        if isinstance(v, str):
            return v.strip().lower() in {"true", "1", "yes", "y"}
        return False

    @field_validator("detected_parts", "damage_types", "image_quality_issues",
                     "images_with_evidence", mode="before")
    @classmethod
    def _obs_list(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            return [p.strip() for p in v.replace(",", ";").split(";") if p.strip()]
        if isinstance(v, list):
            return [str(p).strip() for p in v if str(p).strip()]
        return [str(v).strip()]

    # The model sometimes returns these as a list; accept anything and stringify.
    @field_validator("detected_object", "damage_location", "notes", mode="before")
    @classmethod
    def _obs_str(cls, v):
        if v is None:
            return ""
        if isinstance(v, (list, tuple)):
            return ", ".join(str(p).strip() for p in v if str(p).strip())
        return str(v).strip()


class VLMOutput(BaseModel):
    """The 10 model-predicted fields. Lenient on input, strict on vocabulary."""

    evidence_standard_met: bool = False
    evidence_standard_met_reason: str = ""
    risk_flags: List[str] = Field(default_factory=lambda: ["none"])
    issue_type: str = "unknown"
    object_part: str = "unknown"
    claim_status: str = "not_enough_information"
    claim_status_justification: str = ""
    supporting_image_ids: List[str] = Field(default_factory=lambda: ["none"])
    valid_image: bool = False
    severity: str = "unknown"

    # Accept "true"/"false"/1/0 strings the model may emit.
    @field_validator("evidence_standard_met", "valid_image", mode="before")
    @classmethod
    def _coerce_bool(cls, v):
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(v)
        if isinstance(v, str):
            return v.strip().lower() in {"true", "1", "yes", "y"}
        return False

    # Accept either a list or a "a;b" / "a,b" string for the list fields.
    @field_validator("risk_flags", "supporting_image_ids", mode="before")
    @classmethod
    def _coerce_list(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            return [p.strip() for p in v.replace(",", ";").split(";") if p.strip()]
        if isinstance(v, list):
            return [str(p).strip() for p in v if str(p).strip()]
        return [str(v).strip()]

    @field_validator("issue_type", mode="before")
    @classmethod
    def _coerce_issue(cls, v):
        return coerce_enum(v, ISSUE_TYPE, "unknown")

    @field_validator("severity", mode="before")
    @classmethod
    def _coerce_sev(cls, v):
        return coerce_enum(v, SEVERITY, "unknown")

    @field_validator("claim_status", mode="before")
    @classmethod
    def _coerce_status(cls, v):
        return coerce_enum(v, CLAIM_STATUS, "not_enough_information")
