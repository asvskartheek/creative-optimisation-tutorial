"""Configuration module for story generation system.

This module centralizes all configuration constants, model settings,
and shared utilities to maintain consistency across the application.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

# Directory paths
PROJECT_DIR: Final[Path] = Path(__file__).parent
ARTIFACTS_DIR: Final[Path] = PROJECT_DIR / "artifacts"
DATA_DIR: Final[Path] = PROJECT_DIR

# File paths
DATASET_PATH: Final[Path] = DATA_DIR / "dataset.csv"
DATASET_WITH_STORIES_PATH: Final[Path] = DATA_DIR / "dataset_with_stories.csv"
GEPA_MODEL_PATH: Final[Path] = ARTIFACTS_DIR / "gepa_stories.json"
METADATA_PATH: Final[Path] = ARTIFACTS_DIR / "metadata.json"
PLOT_OUTPUT_PATH: Final[Path] = ARTIFACTS_DIR / "score_distributions.png"

# API Configuration
API_KEY: Final[str | None] = os.getenv("GEMINI_API_KEY")

# Model Configuration
TEACHER_MODEL: Final[str] = "gemini/gemini-2.5-pro"
# STUDENT_MODEL: Final[str] = "gemini/gemini-2.5-flash-lite-preview-09-2025"
STUDENT_MODEL: Final[str] = "lm_studio/gemma-3-1b"
STUDENT_API_BASE: Final[str] = "http://127.0.0.1:1234/v1"
STUDENT_API_KEY: Final[str] = "lm-studio"

# OPEN ROUTER API KEY
# STUDENT_API_KEY: Final[str] = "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"
# STUDENT_API_BASE: Final[str] = "https://openrouter.ai/api/v1"
# STUDENT_MODEL: Final[str] = "openrouter/mistralai/mistral-small-3.2-24b-instruct:free"

JUDGE_MODEL: Final[str] = "gemini/gemini-2.5-flash-preview-09-2025"

# Temperature settings
TEACHER_TEMPERATURE: Final[float] = 0.75
STUDENT_TEMPERATURE: Final[float] = 0.75
JUDGE_TEMPERATURE: Final[float] = 0.2

# Token limits
MAX_TOKENS_GENERATION: Final[int] = 8000
MAX_TOKENS_JUDGE: Final[int] = 8000

# Training configuration
TRAIN_RATIO: Final[float] = 0.4
RANDOM_SEED: Final[int] = 42

# Metric weights and thresholds
CHARACTER_PENALTY_WEIGHT: Final[float] = 0.2

# Embedding model
EMBEDDING_MODEL: Final[str] = "all-MiniLM-L6-v2"

# CSV configuration
CSV_SEPARATOR: Final[str] = ";"


def ensure_artifacts_dir() -> Path:
    """Ensure artifacts directory exists and return its path."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    return ARTIFACTS_DIR


def validate_api_key() -> str:
    """Validate that API key is set and return it.

    Raises:
        SystemExit: If API key is not configured.
    """
    if not API_KEY:
        raise SystemExit(
            "GEMINI_API_KEY environment variable not set. "
            "Please set it before running the application."
        )
    return API_KEY
