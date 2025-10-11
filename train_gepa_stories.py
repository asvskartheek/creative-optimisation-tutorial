"""GEPA optimization training script for story generation.

This script trains a story generation model using the GEPA (Generative
Evolutionary Prompt Adaptation) optimizer. It:
1. Loads a dataset with teacher-generated stories
2. Splits into train/validation sets
3. Optimizes prompts using composite metrics
4. Saves the optimized model and metadata
"""

from __future__ import annotations

import json
import logging
import random

import dspy
import pandas as pd

from config import (
    CSV_SEPARATOR,
    DATASET_WITH_STORIES_PATH,
    GEPA_MODEL_PATH,
    JUDGE_MODEL,
    JUDGE_TEMPERATURE,
    MAX_TOKENS_GENERATION,
    METADATA_PATH,
    RANDOM_SEED,
    STUDENT_MODEL,
    STUDENT_API_BASE,
    STUDENT_API_KEY,
    STUDENT_TEMPERATURE,
    TEACHER_MODEL,
    TEACHER_TEMPERATURE,
    TRAIN_RATIO,
    ensure_artifacts_dir,
    validate_api_key,
)
from metrics_stories import composite_metric

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_dataset(csv_path: str) -> list[dspy.Example]:
    """Load dataset from CSV and convert to DSPy examples.

    Args:
        csv_path: Path to CSV file with story specifications and teacher stories

    Returns:
        List of DSPy examples with proper input/output marking
    """
    df = pd.read_csv(csv_path, sep=CSV_SEPARATOR)

    examples: list[dspy.Example] = []
    for _, row in df.iterrows():

        example = dspy.Example(
            {
                "title": str(row["title"]),
                "genre": str(row["genre"]),
                "characters_number": int(row["characters_number"]),
                "words_range": str(row["words_range"]),
                "constraints": str(row["constraints"]),
                "teacher_story": str(row.get("story", "")),
            }
        ).with_inputs(
            "title",
            "genre",
            "characters_number",
            "words_range",
            "constraints",
        )
        examples.append(example)

    logger.info(f"Loaded {len(examples)} examples from {csv_path}")
    return examples


def split_train_val(
    examples: list[dspy.Example], train_ratio: float, seed: int
) -> tuple[list[dspy.Example], list[dspy.Example]]:
    """Split examples into train and validation sets.

    Args:
        examples: List of examples to split
        train_ratio: Fraction of examples for training (e.g., 0.3)
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_examples, val_examples)
    """
    rng = random.Random(seed)
    shuffled = list(examples)
    rng.shuffle(shuffled)

    n_train = max(1, int(len(shuffled) * train_ratio))
    train_set = shuffled[:n_train]
    val_set = shuffled[n_train:]

    logger.info(f"Split: {len(train_set)} train, {len(val_set)} validation")
    return train_set, val_set


class StoryProgram(dspy.Module):
    """Story generation module using DSPy Predict.

    This module wraps the story generation signature and handles
    input normalization for consistent generation.
    """

    def __init__(self) -> None:
        super().__init__()
        signature = dspy.Signature(
            "title, genre, characters_number, words_range, constraints -> story"
        )
        self.predict = dspy.Predict(signature, provide_traceback=True)

    def forward(
        self,
        *,
        title: str,
        genre: str,
        characters_number: int,
        words_range: str,
        constraints: str,
    ) -> dspy.Prediction:
        """Generate a story from specifications.

        Args:
            title: Story title
            genre: Story genre string
            characters_number: Number of speaking characters
            words_range: Target word count range
            constraints: Additional constraints

        Returns:
            Prediction with generated story
        """
        return self.predict(
            title=title,
            genre=genre,
            characters_number=str(int(characters_number)),
            words_range=words_range,
            constraints=constraints,
        )


def main() -> None:
    """Main training function for GEPA optimization."""
    # Set random seed for reproducibility
    random.seed(RANDOM_SEED)
    logger.info(f"Set random seed: {RANDOM_SEED}")

    # Validate API key
    api_key = validate_api_key()

    # Configure language models
    teacher_lm = dspy.LM(
        model=TEACHER_MODEL,
        temperature=TEACHER_TEMPERATURE,
        max_tokens=MAX_TOKENS_GENERATION,
        api_key=api_key,
    )
    student_lm = dspy.LM(
        model=STUDENT_MODEL,
        temperature=STUDENT_TEMPERATURE,
        max_tokens=MAX_TOKENS_GENERATION,
        api_key=STUDENT_API_KEY,
        api_base=STUDENT_API_BASE,
    )

    logger.info(f"Teacher model: {TEACHER_MODEL}")
    logger.info(f"Student model: {STUDENT_MODEL}")
    logger.info(f"Judge model: {JUDGE_MODEL}")

    # Configure DSPy with student model for generation
    dspy.configure(lm=student_lm)

    # Load and split dataset
    examples = load_dataset(str(DATASET_WITH_STORIES_PATH))
    trainset, valset = split_train_val(
        examples, train_ratio=TRAIN_RATIO, seed=RANDOM_SEED
    )

    # Initialize story generation program
    program = StoryProgram()

    # Configure GEPA optimizer
    logger.info("Initializing GEPA optimizer...")
    gepa = dspy.GEPA(
        metric=composite_metric,
        auto="light",
        num_threads=1,
        track_stats=True,
        track_best_outputs=True,
        reflection_lm=teacher_lm,
    )

    # Run optimization
    logger.info("Starting GEPA optimization...")
    optimized_program = gepa.compile(student=program, trainset=trainset, valset=valset)

    # Save optimized model
    ensure_artifacts_dir()
    optimized_program.save(GEPA_MODEL_PATH)
    logger.info(f"Saved optimized program to: {GEPA_MODEL_PATH}")

    # Save metadata
    metadata = {
        "dspy_version": getattr(dspy, "__version__", "unknown"),
        "teacher_model": TEACHER_MODEL,
        "student_model": STUDENT_MODEL,
        "judge_model": JUDGE_MODEL,
        "temperatures": {
            "teacher": TEACHER_TEMPERATURE,
            "student": STUDENT_TEMPERATURE,
            "judge": JUDGE_TEMPERATURE,
        },
        "train_examples": len(trainset),
        "val_examples": len(valset),
        "train_ratio": TRAIN_RATIO,
        "seed": RANDOM_SEED,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info(f"Saved metadata to: {METADATA_PATH}")

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
