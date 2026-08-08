"""Central configuration and path resolution.

All paths resolve relative to the repository root so the system runs the same
regardless of the current working directory. Secrets / endpoints come from env
vars only; nothing is hardcoded to a user home dir.
"""
from __future__ import annotations

import os
from pathlib import Path

# code/ -> repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"

SAMPLE_CLAIMS = DATASET_DIR / "sample_claims.csv"
TEST_CLAIMS = DATASET_DIR / "claims.csv"
USER_HISTORY = DATASET_DIR / "user_history.csv"
EVIDENCE_REQUIREMENTS = DATASET_DIR / "evidence_requirements.csv"
DEFAULT_OUTPUT = DATASET_DIR / "output.csv"

CACHE_DIR = Path(__file__).resolve().parent / "cache"

# --- Model / runtime config (env-overridable) -----------------------------
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
# Single-stage model (back-compat). Two-stage uses the VLM + REASON models below.
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5vl:7b")

# --- Two-stage pipeline (perception -> reasoning) -------------------------
# Stage 1: vision model that emits objective observations (no verdict).
OLLAMA_VLM_MODEL = os.environ.get("OLLAMA_VLM_MODEL", OLLAMA_MODEL)
# Stage 2: text reasoning model that decides the claim from observations.
OLLAMA_REASON_MODEL = os.environ.get("OLLAMA_REASON_MODEL", "qwen3:8b")
# Toggle: "1" (default) = two-stage; "0" = legacy single VLM call.
TWO_STAGE = os.environ.get("TWO_STAGE", "1") != "0"
# Low temperature for deterministic, reproducible output.
TEMPERATURE = float(os.environ.get("OLLAMA_TEMPERATURE", "0"))
# Max retries when the model returns malformed / schema-invalid JSON.
MAX_RETRIES = int(os.environ.get("VLM_MAX_RETRIES", "2"))
# Per-request timeout (seconds).
REQUEST_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "180"))
# Longest image edge after downscaling (controls token + latency cost).
MAX_IMAGE_EDGE = int(os.environ.get("MAX_IMAGE_EDGE", "1024"))


def resolve_image(rel_path: str) -> Path:
    """Resolve an image path from the CSV (e.g. 'images/test/case_001/img_1.jpg')."""
    return (DATASET_DIR / rel_path.strip()).resolve()
