"""Kaggle bootstrap: run the evidence-review pipeline on a Kaggle GPU box.

Paste into a single Kaggle notebook cell and run:

    !python /kaggle/input/<your-dataset-slug>/kaggle/bootstrap.py

Requirements in the Kaggle notebook:
  - Accelerator: GPU (T4 x2 or P100)
  - Internet: ON (needed to install Ollama and pull the model)
  - Add your uploaded repo as an input dataset.

What it does:
  1. Locates the uploaded repo (the folder containing code/main.py) under /kaggle/input.
  2. Copies it to /kaggle/working/solution (writable).
  3. pip-installs requirements, installs Ollama, starts `ollama serve` on the GPU.
  4. Pulls the vision model and runs the evaluation + the full test prediction.
  5. Leaves output.csv and evaluation artifacts in /kaggle/working for download.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Stage 1 (vision) and stage 2 (reasoning) models. Override via env to scale up,
# e.g. OLLAMA_VLM_MODEL=qwen2.5vl:32b OLLAMA_REASON_MODEL=qwen3:32b
VLM_MODEL = os.environ.get("OLLAMA_VLM_MODEL", "qwen2.5vl:7b")
REASON_MODEL = os.environ.get("OLLAMA_REASON_MODEL", "qwen3:8b")
WORK = Path("/kaggle/working/solution")
OUT = Path("/kaggle/working")


def sh(cmd, **kw):
    print(f"$ {cmd}")
    return subprocess.run(cmd, shell=True, check=True, **kw)


def find_repo() -> Path:
    for base in [Path("/kaggle/input"), Path("/kaggle/working")]:
        if not base.exists():
            continue
        for main_py in base.rglob("code/main.py"):
            return main_py.parent.parent
    raise SystemExit("Could not find the uploaded repo (code/main.py) "
                     "under /kaggle/input. Add your repo dataset to the notebook.")


def wait_for_ollama(timeout=120):
    for _ in range(timeout):
        try:
            urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2)
            return True
        except Exception:
            time.sleep(1)
    return False


def main():
    repo = find_repo()
    print(f"[bootstrap] found repo at {repo}")
    if WORK.exists():
        shutil.rmtree(WORK)
    shutil.copytree(repo, WORK)
    print(f"[bootstrap] copied repo -> {WORK}")

    sh(f"pip install -q -r {WORK}/code/requirements.txt")

    # The Ollama installer extracts a zstd archive; Kaggle's base image lacks it.
    try:
        sh("apt-get update -qq && apt-get install -y -qq zstd")
    except subprocess.CalledProcessError:
        print("[bootstrap] apt zstd install failed; continuing (may already exist)")

    # Install + start Ollama (uses the Kaggle GPU automatically via CUDA).
    sh("curl -fsSL https://ollama.com/install.sh | sh")
    env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434")
    print("[bootstrap] starting ollama serve ...")
    subprocess.Popen(["ollama", "serve"], env=env,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not wait_for_ollama():
        raise SystemExit("ollama serve did not become ready")
    print("[bootstrap] ollama is up")

    sh(f"ollama pull {VLM_MODEL}")
    sh(f"ollama pull {REASON_MODEL}")

    # Run evaluation (sample) then full test predictions, reusing repo code as-is.
    run_env = dict(os.environ, OLLAMA_HOST="http://127.0.0.1:11434",
                   OLLAMA_VLM_MODEL=VLM_MODEL, OLLAMA_REASON_MODEL=REASON_MODEL,
                   OLLAMA_MODEL=VLM_MODEL)
    code = WORK / "code"
    sh(f"cd {code} && python evaluation/main.py", env=run_env)
    sh(f"cd {code} && python main.py --output {WORK / 'output.csv'}", env=run_env)

    # Validate the produced output.csv against the column/value contract (non-fatal).
    try:
        sh(f"cd {code} && python validate_output.py {WORK / 'output.csv'}", env=run_env)
    except subprocess.CalledProcessError:
        print("[bootstrap] WARNING: output.csv failed contract validation (see above)")

    # Surface deliverables in /kaggle/working for easy download.
    for src in [WORK / "code" / "evaluation" / "evaluation_report.md",
                WORK / "code" / "evaluation" / "metrics.json",
                WORK / "code" / "evaluation" / "sample_predictions.csv"]:
        if src.exists():
            shutil.copy(src, OUT / src.name)

    # Build a submission-ready code.zip (includes the final evaluation_report.md).
    shutil.make_archive(str(OUT / "code"), "zip", root_dir=str(WORK),
                        base_dir="code")
    print(f"\n[bootstrap] DONE. Deliverables in {OUT}:")
    for p in sorted(OUT.glob("*")):
        if p.is_file():
            print("  -", p.name)


if __name__ == "__main__":
    sys.exit(main())
