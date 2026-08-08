"""Entry point: run the evidence-review pipeline over a claims CSV.

Usage:
    python main.py                         # claims.csv -> dataset/output.csv
    python main.py --input ../dataset/sample_claims.csv --output preds.csv
    python main.py --no-model              # force the deterministic fallback

Reads OLLAMA_HOST / OLLAMA_MODEL from the environment (see config.py). If the
model is unreachable, it automatically falls back to the deterministic predictor
so a valid output.csv is always produced.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import config
import ollama_client
import pipeline
from schema import OUTPUT_COLUMNS


def write_row(writer, claim, out):
    writer.writerow({
        "user_id": claim["user_id"],
        "image_paths": claim["image_paths"],
        "user_claim": claim["user_claim"],
        "claim_object": claim["claim_object"],
        "evidence_standard_met": str(out.evidence_standard_met).lower(),
        "evidence_standard_met_reason": out.evidence_standard_met_reason,
        "risk_flags": ";".join(out.risk_flags),
        "issue_type": out.issue_type,
        "object_part": out.object_part,
        "claim_status": out.claim_status,
        "claim_status_justification": out.claim_status_justification,
        "supporting_image_ids": ";".join(out.supporting_image_ids),
        "valid_image": str(out.valid_image).lower(),
        "severity": out.severity,
    })


def run(input_path: Path, output_path: Path, *, force_no_model: bool,
        limit: int | None = None) -> dict:
    history = pipeline.load_user_history()
    reqs = pipeline.load_requirements()
    claims = pipeline.load_claims(input_path)
    if limit:
        claims = claims[:limit]

    use_model = not force_no_model and ollama_client.is_available()
    n = len(claims)
    if force_no_model:
        print("[mode] forced deterministic fallback (--no-model)")
    elif use_model and config.TWO_STAGE:
        print(f"[mode] two-stage via Ollama @ {config.OLLAMA_HOST}: "
              f"VLM={config.OLLAMA_VLM_MODEL} -> reason={config.OLLAMA_REASON_MODEL}")
    elif use_model:
        print(f"[mode] single VLM via Ollama: {config.OLLAMA_MODEL} @ {config.OLLAMA_HOST}")
    else:
        print("[mode] Ollama unreachable -> deterministic fallback")

    t0 = time.time()

    def on_observe(i, claim, obs, status):
        seen = obs.detected_object if obs else "-"
        print(f"  observe [{i+1}/{n}] {claim['user_id']:8} -> {seen} ({status})")

    def on_decide(i, claim, out, source):
        print(f"  decide  [{i+1}/{n}] {claim['user_id']:8} {claim['claim_object']:8} "
              f"-> {out.claim_status:22} ({source})")

    results = pipeline.run_batch(claims, history, reqs, use_model=use_model,
                                 on_observe=on_observe, on_decide=on_decide)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for claim, (out, _src) in zip(claims, results):
            write_row(writer, claim, out)

    stats = {
        "rows": len(results),
        "model": sum(1 for _, s in results if s == "model"),
        "fallback": sum(1 for _, s in results if s == "fallback"),
        "seconds": round(time.time() - t0, 1),
    }
    print(f"\nWrote {stats['rows']} rows to {output_path} in {stats['seconds']}s "
          f"(model={stats['model']}, fallback={stats['fallback']})")
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description="Multi-modal evidence review pipeline")
    ap.add_argument("--input", type=Path, default=config.TEST_CLAIMS)
    ap.add_argument("--output", type=Path, default=config.DEFAULT_OUTPUT)
    ap.add_argument("--no-model", action="store_true",
                    help="force the deterministic fallback (no Ollama call)")
    ap.add_argument("--limit", type=int, default=None,
                    help="process only the first N rows (smoke testing)")
    args = ap.parse_args(argv)
    run(args.input, args.output, force_no_model=args.no_model, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
