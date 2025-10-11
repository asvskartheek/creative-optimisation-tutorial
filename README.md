[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-orange?logo=buy-me-a-coffee)](https://buymeacoffee.com/mike_pavlukhin)

## Creative Generation (DSPy + GEPA)

Small-model creative writing via prompt distillation. This project accompanies the article in [`tutorial`](https://open.substack.com/pub/meandnotes/p/i-taught-a-small-llm-to-write-fiction) and shows how to transfer a teacher model's storytelling style into a lighter, locally-run student model using DSPy's GEPA optimizer — no fine-tuning of weights, just better prompts and few-shot examples.

### What this project does
- **Teacher → Student distillation (prompt-only):** Generate high‑quality “teacher” stories, then evolve the student’s prompt with GEPA.
- **Structured judging:** A strict LLM judge scores genre fit, character count, constraints, and liking.
- **Semantic similarity:** Sentence-embedding similarity ties student outputs to the teacher’s intent.
- **Composite objective:** Optimizes a balanced metric blending judge scores and similarity.

### Repository layout
- `config.py` — central configuration (models, temps, paths, seeds)
- `dataset.csv` — prompts/specs input (semicolon `;` separated)
- `generate_dataset.py` — generates teacher stories → `dataset_with_stories.csv`
- `train_gepa_stories.py` — runs GEPA to optimize the student prompt → `artifacts/gepa_stories.json`
- `metrics_stories.py` — composite metric and embedding similarity
- `judges_stories.py` — structured LLM judge
- `validate_stories.py` — evaluates baseline vs optimized and produces plots and samples in `artifacts/`

### Requirements
- Python 3.10+
- Packages:
  ```bash
  pip install -r requirements.txt
  ```
- A local OpenAI-compatible server for the student model (e.g., `LM Studio`) serving `gemma-3-1b` on `http://127.0.0.1:1234/v1`, or adjust `config.py` to your setup.

### Environment
- Set your teacher/judge API key (Gemini in the default config):
  ```bash
  export GEMINI_API_KEY=YOUR_KEY
  ```
- Defaults for the student are configured for LM Studio:
  - `STUDENT_MODEL = "lm_studio/gemma-3-1b"`
  - `STUDENT_API_BASE = "http://127.0.0.1:1234/v1"`
  - `STUDENT_API_KEY = "lm-studio"`
  Change these in `config.py` if you use a different runtime/provider.

### Dataset format
CSV uses semicolons `;` and includes:
```csv
title;genre;characters_number;words_range;constraints
Midnight Ledger;Fiction - Detective;2;800-1500;"First-person detective voice, one major twist, no gore, include a single physical clue"
```

### Quickstart
1) Generate teacher stories (creates `dataset_with_stories.csv`):
```bash
python generate_dataset.py
```

2) Optimize the student prompt with GEPA (saves model + metadata to `artifacts/`):
```bash
python train_gepa_stories.py
```

3) Validate baseline vs optimized and produce artifacts (plots + sample stories):
```bash
python validate_stories.py
```

### Outputs
- Optimized program: `artifacts/gepa_stories.json`
- Run metadata: `artifacts/metadata.json`
- Visualizations: `artifacts/score_distributions.png`, `artifacts/improvements_bar.png`, `artifacts/correlation_heatmaps.png`, etc.
- Sample comparisons: `artifacts/sample_stories/`

You can preview improvements after validation:

![Improvements](artifacts/improvements_bar.png)

### Notes
- Embedding similarity uses `sentence-transformers` (`all-MiniLM-L6-v2`). If the package is missing, similarity falls back to 0.0.
- The composite objective equally weights: genre fit, characters adherence, constraints adherence, word‑range pass, normalized liking, and teacher similarity.

### Learn more
- See the full write-up in my [`tutorial`](https://open.substack.com/pub/meandnotes/p/i-taught-a-small-llm-to-write-fiction).


