"""Core orchestration: data loading, evidence matching, VLM call, validation,
and the deterministic merge layer that produces a final output row per claim.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import config
import fallback
import ollama_client
import prompts
from schema import (
    OBJECT_PARTS, Observation, RISK_FLAGS, VLMOutput,
)

# Risk flags that always warrant a human look.
_ESCALATION_FLAGS = {
    "claim_mismatch", "wrong_object", "possible_manipulation", "non_original_image",
}


# --- reference data -------------------------------------------------------
def load_user_history() -> Dict[str, dict]:
    with open(config.USER_HISTORY, newline="") as f:
        return {r["user_id"]: r for r in csv.DictReader(f)}


def load_requirements() -> List[dict]:
    with open(config.EVIDENCE_REQUIREMENTS, newline="") as f:
        return list(csv.DictReader(f))


def load_claims(path: Path) -> List[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# --- evidence requirement selection (deterministic, keyword based) --------
def select_requirement(claim_object: str, user_claim: str, reqs: List[dict]) -> str:
    text = user_claim.lower()
    by_id = {r["requirement_id"]: r["minimum_image_evidence"] for r in reqs}
    chosen: List[str] = [by_id.get("REQ_GENERAL_OBJECT_PART", "")]

    def add(rid: str):
        if rid in by_id and by_id[rid] not in chosen:
            chosen.append(by_id[rid])

    if claim_object == "car":
        if any(k in text for k in ["dent", "scratch", "scrape", "mark", "panel"]):
            add("REQ_CAR_BODY_PANEL")
        if any(k in text for k in ["crack", "glass", "windshield", "light", "mirror", "broke", "broken", "missing"]):
            add("REQ_CAR_GLASS_LIGHT_MIRROR")
        if any(k in text for k in ["side", "identity", "different car", "vin", "orientation"]):
            add("REQ_CAR_IDENTITY_OR_SIDE")
    elif claim_object == "laptop":
        if any(k in text for k in ["screen", "display", "keyboard", "key", "trackpad", "touchpad"]):
            add("REQ_LAPTOP_SCREEN_KEYBOARD_TRACKPAD")
        if any(k in text for k in ["hinge", "lid", "corner", "body", "port", "base"]):
            add("REQ_LAPTOP_BODY_HINGE_PORT")
    elif claim_object == "package":
        if any(k in text for k in ["water", "stain", "label", "wet", "barcode"]):
            add("REQ_PACKAGE_LABEL_OR_STAIN")
        if any(k in text for k in ["content", "inside", "item", "missing", "opened"]):
            add("REQ_PACKAGE_CONTENTS")
        if any(k in text for k in ["crush", "torn", "tear", "rip", "seal", "flap", "box", "corner", "side"]):
            add("REQ_PACKAGE_EXTERIOR")

    return " ".join(p for p in chosen if p)


# --- helpers --------------------------------------------------------------
def image_id(path: str) -> str:
    return Path(path.strip()).stem


def parse_image_paths(raw: str) -> List[str]:
    return [p.strip() for p in raw.split(";") if p.strip()]


# --- deterministic merge layer --------------------------------------------
def merge(out: VLMOutput, *, claim_object: str, image_ids: List[str],
          history_flags: str) -> VLMOutput:
    parts_allowed = set(OBJECT_PARTS.get(claim_object, ("unknown",)))

    # object_part must belong to this object's vocabulary
    if out.object_part not in parts_allowed:
        out.object_part = "unknown"

    # supporting image ids must be a subset of the actually-submitted ids
    valid_ids = [i for i in out.supporting_image_ids if i in image_ids]
    out.supporting_image_ids = valid_ids or ["none"]

    # risk flags: validate vocabulary, drop placeholder, work as a set
    flags = {f for f in out.risk_flags if f in RISK_FLAGS and f != "none"}

    # consistency: insufficient evidence => cannot decide, no severity
    if not out.evidence_standard_met:
        out.claim_status = "not_enough_information"
        out.severity = "unknown"
    # part clearly visible and undamaged => the damage claim is refuted
    elif out.issue_type == "none":
        out.claim_status = "contradicted"
        out.severity = "none"
        flags.add("damage_not_visible")

    # a refuted claim always warrants a manual look (matches every labeled case)
    if out.claim_status == "contradicted":
        flags.add("manual_review_required")

    # history-driven flags (non-visual; injected deterministically)
    hf = (history_flags or "").lower()
    if "user_history_risk" in hf:
        flags.add("user_history_risk")
        flags.add("manual_review_required")
    if "manual_review_required" in hf:
        flags.add("manual_review_required")

    # escalate to manual review when visual integrity is in question
    if flags & _ESCALATION_FLAGS:
        flags.add("manual_review_required")

    out.risk_flags = sorted(flags) if flags else ["none"]
    return out


# --- per-claim context helper ---------------------------------------------
def claim_context(claim: dict, history: Dict[str, dict], reqs: List[dict]) -> dict:
    claim_object = claim["claim_object"].strip().lower()
    user_claim = claim["user_claim"]
    paths = parse_image_paths(claim["image_paths"])
    ids = [image_id(p) for p in paths]
    hist = history.get(claim["user_id"], {})
    return {
        "claim_object": claim_object,
        "user_claim": user_claim,
        "paths": paths,
        "ids": ids,
        "history_summary": hist.get("history_summary", ""),
        "history_flags": hist.get("history_flags", "none"),
        "requirement": select_requirement(claim_object, user_claim, reqs),
    }


# --- stage 1: perception (vision -> objective observation) ----------------
def observe(claim: dict, ctx: dict) -> Observation:
    """Run the VLM to get an objective visual observation (no verdict)."""
    images_b64 = [b for b in (ollama_client.encode_image(config.resolve_image(p))
                              for p in ctx["paths"]) if b]
    prompt = prompts.build_observe_prompt(image_ids=ctx["ids"])
    raw, _ = ollama_client.chat_json(
        prompts.OBSERVE_SYSTEM, prompt, images_b64, model=config.OLLAMA_VLM_MODEL)
    return Observation.model_validate(raw)


# --- stage 2: reasoning (observation -> decision) -------------------------
def reason(claim: dict, ctx: dict, observation: Observation) -> VLMOutput:
    """Run the text reasoning model to decide the claim from the observation."""
    prompt = prompts.build_reason_prompt(
        claim_object=ctx["claim_object"],
        user_claim=ctx["user_claim"],
        evidence_requirement=ctx["requirement"],
        history_summary=ctx["history_summary"],
        history_flags=ctx["history_flags"],
        image_ids=ctx["ids"],
        observation_json=observation.model_dump_json(),
    )
    raw, _ = ollama_client.chat_json(
        prompts.REASON_SYSTEM, prompt, [], model=config.OLLAMA_REASON_MODEL)
    out = VLMOutput.model_validate(raw)
    return merge(out, claim_object=ctx["claim_object"], image_ids=ctx["ids"],
                 history_flags=ctx["history_flags"])


def fallback_decision(ctx: dict) -> VLMOutput:
    raw = fallback.predict(claim_object=ctx["claim_object"],
                           user_claim=ctx["user_claim"], image_ids=ctx["ids"])
    out = VLMOutput.model_validate(raw)
    return merge(out, claim_object=ctx["claim_object"], image_ids=ctx["ids"],
                 history_flags=ctx["history_flags"])


# --- single-claim processing (dispatch) -----------------------------------
def process_claim(claim: dict, history: Dict[str, dict], reqs: List[dict],
                  *, use_model: bool) -> Tuple[VLMOutput, str]:
    """Process one claim end-to-end. Returns (merged_output, source).

    Two-stage when enabled: observe (VLM) -> reason (LLM). Per-claim convenience;
    the batch runners do two passes so each model stays hot.
    """
    ctx = claim_context(claim, history, reqs)
    if not use_model:
        return fallback_decision(ctx), "fallback"
    if config.TWO_STAGE:
        obs = observe(claim, ctx)
        return reason(claim, ctx, obs), "model"
    # legacy single VLM call
    images_b64 = [b for b in (ollama_client.encode_image(config.resolve_image(p))
                              for p in ctx["paths"]) if b]
    user_prompt = prompts.build_user_prompt(
        claim_object=ctx["claim_object"], user_claim=ctx["user_claim"],
        evidence_requirement=ctx["requirement"],
        history_summary=ctx["history_summary"], history_flags=ctx["history_flags"],
        image_ids=ctx["ids"])
    raw, _ = ollama_client.chat_json(prompts.SYSTEM_PROMPT, user_prompt, images_b64)
    out = VLMOutput.model_validate(raw)
    return merge(out, claim_object=ctx["claim_object"], image_ids=ctx["ids"],
                 history_flags=ctx["history_flags"]), "model"


# --- batch runner (two passes keep each model hot) ------------------------
def run_batch(claims, history, reqs, *, use_model,
              on_observe=None, on_decide=None) -> List[Tuple[VLMOutput, str]]:
    """Process all claims. In two-stage mode: pass 1 = observe (VLM), pass 2 =
    reason (LLM); doing all of one stage before the other avoids reloading the
    model per claim on GPUs where the two models cannot co-reside.

    Callbacks (i, claim, payload, status) report progress for printing.
    """
    contexts = [claim_context(c, history, reqs) for c in claims]
    observations: List[Optional[Observation]] = [None] * len(claims)

    # pass 1: perception
    if use_model and config.TWO_STAGE:
        for i, (claim, ctx) in enumerate(zip(claims, contexts)):
            try:
                observations[i] = observe(claim, ctx)
                status = "ok"
            except ollama_client.OllamaUnavailable:
                use_model = False
                if on_observe:
                    on_observe(i, claim, None, "unavailable")
                break
            except Exception as e:  # noqa: BLE001 - degrade this row to fallback
                status = f"error: {e}"
            if on_observe:
                on_observe(i, claim, observations[i], status)

    # pass 2: decision
    results: List[Tuple[VLMOutput, str]] = []
    for i, (claim, ctx) in enumerate(zip(claims, contexts)):
        try:
            if not use_model:
                out, source = fallback_decision(ctx), "fallback"
            elif config.TWO_STAGE:
                if observations[i] is None:
                    out, source = fallback_decision(ctx), "fallback"
                else:
                    out, source = reason(claim, ctx, observations[i]), "model"
            else:
                out, source = process_claim(claim, history, reqs, use_model=True)
        except ollama_client.OllamaUnavailable:
            use_model = False
            out, source = fallback_decision(ctx), "fallback"
        except Exception:  # noqa: BLE001 - never abort the batch
            out, source = fallback_decision(ctx), "fallback"
        results.append((out, source))
        if on_decide:
            on_decide(i, claim, out, source)
    return results
