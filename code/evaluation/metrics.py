"""Scoring functions comparing predictions against the labeled sample set."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

# Fields scored as exact-match (single value).
EXACT_FIELDS = [
    "evidence_standard_met", "valid_image", "issue_type", "object_part",
    "claim_status", "severity",
]
# Fields scored as multi-label sets (semicolon separated).
SET_FIELDS = ["risk_flags", "supporting_image_ids"]


def _norm(v: str) -> str:
    return (v or "").strip().lower()


def _set(v: str) -> set:
    return {p.strip().lower() for p in (v or "").split(";") if p.strip()}


def score(preds: List[dict], golds: List[dict]) -> dict:
    assert len(preds) == len(golds), "row count mismatch"
    n = len(golds)
    exact = {f: 0 for f in EXACT_FIELDS}
    # claim_status confusion matrix
    labels = ["supported", "contradicted", "not_enough_information"]
    confusion = {a: {b: 0 for b in labels} for a in labels}
    # multi-label micro counts
    set_tp = defaultdict(int); set_fp = defaultdict(int); set_fn = defaultdict(int)

    for p, g in zip(preds, golds):
        for f in EXACT_FIELDS:
            if _norm(p.get(f)) == _norm(g.get(f)):
                exact[f] += 1
        gt, pr = _norm(g["claim_status"]), _norm(p["claim_status"])
        if gt in labels and pr in labels:
            confusion[gt][pr] += 1
        for f in SET_FIELDS:
            ps, gs = _set(p.get(f, "")), _set(g.get(f, ""))
            set_tp[f] += len(ps & gs)
            set_fp[f] += len(ps - gs)
            set_fn[f] += len(gs - ps)

    def prf(tp, fp, fn):
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return round(prec, 3), round(rec, 3), round(f1, 3)

    # macro-F1 for claim_status from the confusion matrix
    f1s = []
    for lab in labels:
        tp = confusion[lab][lab]
        fp = sum(confusion[o][lab] for o in labels if o != lab)
        fn = sum(confusion[lab][o] for o in labels if o != lab)
        f1s.append(prf(tp, fp, fn)[2])
    macro_f1 = round(sum(f1s) / len(f1s), 3)

    return {
        "n": n,
        "exact_accuracy": {f: round(c / n, 3) for f, c in exact.items()},
        "claim_status_confusion": confusion,
        "claim_status_macro_f1": macro_f1,
        "set_metrics": {
            f: dict(zip(("precision", "recall", "f1"),
                        prf(set_tp[f], set_fp[f], set_fn[f])))
            for f in SET_FIELDS
        },
    }


def format_report(metrics: Dict) -> str:
    lines = [f"Rows evaluated: {metrics['n']}", "", "Exact-match accuracy:"]
    for f, a in metrics["exact_accuracy"].items():
        lines.append(f"  {f:28} {a:.3f}")
    lines.append("")
    lines.append(f"claim_status macro-F1: {metrics['claim_status_macro_f1']:.3f}")
    lines.append("claim_status confusion (rows=gold, cols=pred):")
    labels = ["supported", "contradicted", "not_enough_information"]
    lines.append("  " + " " * 24 + "".join(f"{l[:12]:>14}" for l in labels))
    for g in labels:
        row = "".join(f"{metrics['claim_status_confusion'][g][p]:>14}" for p in labels)
        lines.append(f"  {g:24}{row}")
    lines.append("")
    lines.append("Multi-label set metrics (precision / recall / f1):")
    for f, m in metrics["set_metrics"].items():
        lines.append(f"  {f:24} {m['precision']:.3f} / {m['recall']:.3f} / {m['f1']:.3f}")
    return "\n".join(lines)
