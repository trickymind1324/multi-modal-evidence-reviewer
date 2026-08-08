"""Validate an output.csv against the problem's column + allowed-value contract.

Usage:
    python validate_output.py ../dataset/output.csv

Checks:
  - exact column set and order (schema.OUTPUT_COLUMNS)
  - claim_status / issue_type / severity in their allowed vocabularies
  - object_part valid for the row's claim_object
  - risk_flags tokens valid; 'none' not mixed with real flags
  - supporting_image_ids are ids drawn from the row's image_paths (or 'none')
  - evidence_standard_met / valid_image are 'true' / 'false'
Exits non-zero if any row violates the contract.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from schema import (
    CLAIM_STATUS, ISSUE_TYPE, OBJECT_PARTS, OUTPUT_COLUMNS, RISK_FLAGS, SEVERITY,
)


def image_ids(image_paths: str) -> set:
    return {Path(p.strip()).stem for p in image_paths.split(";") if p.strip()}


def validate(path: Path) -> int:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = list(reader)

    errors = []
    if cols != OUTPUT_COLUMNS:
        errors.append(f"header mismatch:\n  got:      {cols}\n  expected: {OUTPUT_COLUMNS}")

    for i, r in enumerate(rows, 1):
        obj = (r.get("claim_object") or "").strip().lower()
        parts = set(OBJECT_PARTS.get(obj, ()))

        def bad(field, allowed):
            v = (r.get(field) or "").strip()
            if v not in allowed:
                errors.append(f"row {i}: {field}='{v}' not in {sorted(allowed)}")

        bad("claim_status", CLAIM_STATUS)
        bad("issue_type", ISSUE_TYPE)
        bad("severity", SEVERITY)
        bad("evidence_standard_met", {"true", "false"})
        bad("valid_image", {"true", "false"})
        if parts:
            bad("object_part", parts)

        flags = [t.strip() for t in (r.get("risk_flags") or "").split(";") if t.strip()]
        for t in flags:
            if t not in RISK_FLAGS:
                errors.append(f"row {i}: risk_flag '{t}' not allowed")
        if "none" in flags and len(flags) > 1:
            errors.append(f"row {i}: risk_flags mixes 'none' with real flags: {flags}")

        sup = [t.strip() for t in (r.get("supporting_image_ids") or "").split(";") if t.strip()]
        allowed_ids = image_ids(r.get("image_paths", "")) | {"none"}
        for t in sup:
            if t not in allowed_ids:
                errors.append(f"row {i}: supporting_image_id '{t}' not among {sorted(allowed_ids)}")

    if errors:
        print(f"INVALID: {len(errors)} problem(s) in {path}")
        for e in errors[:50]:
            print("  -", e)
        return 1
    print(f"VALID: {len(rows)} rows in {path} conform to the contract.")
    return 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../dataset/output.csv")
    sys.exit(validate(target))
