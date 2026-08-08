"""Deterministic heuristic predictor.

Used when Ollama / the model is unreachable so the pipeline always emits a valid
output.csv. It reads only the conversation text, object type, presence of images,
and history -- it does NOT look at pixels, so it stays conservative (defaults to
not_enough_information) and leans on the deterministic merge layer for risk flags.
"""
from __future__ import annotations

from typing import List

from schema import OBJECT_PARTS

# conversation keyword -> issue_type
_ISSUE_KEYWORDS = [
    ("glass_shatter", ["shatter", "shattered"]),
    ("crack", ["crack", "cracked", "spider"]),
    ("dent", ["dent", "dented", "ding"]),
    ("scratch", ["scratch", "scrape", "scuff", "mark"]),
    ("missing_part", ["missing", "fell off", "gone", "lost"]),
    ("broken_part", ["broke", "broken", "snapped", "shattered light"]),
    ("torn_packaging", ["torn", "ripped", "tear"]),
    ("crushed_packaging", ["crushed", "smashed", "dented box"]),
    ("water_damage", ["water", "wet", "soaked", "moisture"]),
    ("stain", ["stain", "spill", "discolor"]),
]

# conversation keyword -> object_part (checked per object so we stay in-vocab)
_PART_KEYWORDS = {
    "front_bumper": ["front bumper"], "rear_bumper": ["rear bumper", "back bumper"],
    "windshield": ["windshield", "front glass"], "side_mirror": ["mirror"],
    "headlight": ["headlight"], "taillight": ["taillight", "tail light"],
    "door": ["door"], "hood": ["hood", "bonnet"], "fender": ["fender"],
    "quarter_panel": ["quarter panel"],
    "screen": ["screen", "display"], "keyboard": ["keyboard", "keys"],
    "trackpad": ["trackpad", "touchpad"], "hinge": ["hinge"], "lid": ["lid"],
    "corner": ["corner"], "port": ["port", "usb", "hdmi"],
    "seal": ["seal", "flap"], "label": ["label", "barcode"],
    "package_corner": ["package corner", "box corner"],
    "package_side": ["side of the box", "package side", "side"],
    "contents": ["contents", "inside", "item inside"], "item": ["item", "product"],
    "box": ["box", "package", "parcel"],
}


def _match_issue(text: str) -> str:
    for issue, kws in _ISSUE_KEYWORDS:
        if any(k in text for k in kws):
            return issue
    return "unknown"


def _match_part(text: str, claim_object: str) -> str:
    allowed = set(OBJECT_PARTS.get(claim_object, ()))
    for part, kws in _PART_KEYWORDS.items():
        if part in allowed and any(k in text for k in kws):
            return part
    return "unknown"


def predict(*, claim_object: str, user_claim: str, image_ids: List[str]) -> dict:
    text = user_claim.lower()
    has_image = bool(image_ids)
    issue = _match_issue(text)
    part = _match_part(text, claim_object)

    risks: List[str] = []
    if not has_image:
        risks.append("damage_not_visible")

    return {
        "evidence_standard_met": has_image,
        "evidence_standard_met_reason": (
            "Heuristic fallback: image(s) present and claim references a "
            f"{claim_object} {part}." if has_image
            else "Heuristic fallback: no usable image provided."
        ),
        "risk_flags": risks or ["none"],
        "issue_type": issue,
        "object_part": part,
        # Conservative: without pixel inspection we cannot confirm the claim.
        "claim_status": "not_enough_information",
        "claim_status_justification": (
            "Heuristic fallback without image inspection; routed for review."
        ),
        "supporting_image_ids": ["none"],
        "valid_image": has_image,
        "severity": "unknown",
    }
