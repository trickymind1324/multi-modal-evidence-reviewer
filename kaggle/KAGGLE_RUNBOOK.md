# Running the solution on Kaggle GPU

The local pipeline talks to Ollama over HTTP, so on Kaggle we just run Ollama on
a free GPU and execute the **same code unchanged**. A T4/P100 runs `qwen2.5vl:7b`
several times faster than an 8 GB laptop (no CPU offload).

## 1. Package the repo for upload

From the repo root on your machine:

```bash
cd /path/to/multi-modal-evidence-reviewer
zip -r evidence_reviewer.zip code dataset kaggle \
    -x '*/__pycache__/*' -x 'code/cache/*'
```

This produces `evidence_reviewer.zip` (~55–60 MB, includes the images).

## 2. Create a Kaggle Dataset

1. Go to <https://www.kaggle.com/datasets> → **New Dataset**.
2. Upload `evidence_reviewer.zip` (Kaggle auto-unzips it).
3. Name it e.g. `evidence-reviewer`. Create.

## 3. Create a Notebook

1. **New Notebook** → add your `evidence-reviewer` dataset (right panel → *Add Input*).
2. In notebook **Settings**:
   - **Accelerator → GPU T4 x2** (or P100)
   - **Internet → ON**  ← required for Ollama install + model pull
3. In the first cell, find the bootstrap path (it sits under the dataset folder)
   and run it. The dataset is mounted at `/kaggle/input/<slug>/...`:

```python
import glob
bootstrap = glob.glob('/kaggle/input/**/kaggle/bootstrap.py', recursive=True)[0]
print('running', bootstrap)
!python {bootstrap}
```

Optional — pick a different model (must be an Ollama vision model):

```python
import os
os.environ['OLLAMA_MODEL'] = 'qwen2.5vl:7b'   # or e.g. 'llama3.2-vision:11b'
```

## 4. Collect deliverables

When the cell finishes, `/kaggle/working/` contains:

- `output.csv` — predictions for all 44 test rows (final predictions)
- `evaluation_report.md` — operational analysis + accuracy on the sample set
- `metrics.json`, `sample_predictions.csv`

Download them from the notebook's **Output** tab (or the right-side *Data* panel),
then drop `output.csv` into the repo root / submit it.

## Notes

- First run installs Ollama and pulls ~6 GB; subsequent runs in the same session
  are cached. The on-disk response cache lives in `code/cache/` inside the
  working copy.
- If `ollama pull` is blocked, confirm **Internet is ON** in notebook settings.
- The pipeline auto-falls back to the deterministic predictor if the model is
  unreachable, so it never hard-fails.
