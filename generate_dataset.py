"""Tutorial script for teacher story generation.

This script demonstrates basic story generation using DSPy with the teacher model.
It reads story specifications from a dataset, generates stories using iterative
refinement, and saves the results.
"""

from __future__ import annotations

import logging

import dspy
import pandas as pd

from config import (
    CSV_SEPARATOR,
    DATASET_PATH,
    DATASET_WITH_STORIES_PATH,
    MAX_TOKENS_GENERATION,
    TEACHER_MODEL,
    TEACHER_TEMPERATURE,
    validate_api_key,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def validate_story_length(
    args: dict[str, str], pred: dspy.Prediction
) -> float | dspy.Prediction:
    """Validate that generated story meets word count requirements.

    Args:
        args: Dictionary with 'words_range' key
        pred: Prediction with generated story

    Returns:
        1.0 if valid, otherwise Prediction with feedback
    """
    story = getattr(pred, "story", "")
    word_count = len(story.split())

    # Parse word range
    try:
        min_words, max_words = map(int, args["words_range"].split("-"))
    except (ValueError, KeyError):
        logger.warning(f"Invalid words_range: {args.get('words_range')}")
        return 0.0

    # Check if within range
    if min_words <= word_count <= max_words:
        return 1.0

    return dspy.Prediction(
        score=0.0,
        feedback=(
            f"Story length is {word_count} words, "
            f"but should be between {min_words} and {max_words} words"
        ),
    )


def main() -> None:
    """Main tutorial function for teacher story generation."""
    # Validate API key
    api_key = validate_api_key()

    # Configure teacher model
    teacher_lm = dspy.LM(
        model=TEACHER_MODEL,
        temperature=TEACHER_TEMPERATURE,
        max_tokens=MAX_TOKENS_GENERATION,
        api_key=api_key,
    )
    dspy.configure(lm=teacher_lm)
    logger.info(f"Configured teacher LM: {TEACHER_MODEL}")

    # Define story generation signature
    story_signature = dspy.Signature(
        "title, genre, characters_number, words_range, constraints -> story"
    )

    # Create iterative refinement generator
    story_generator = dspy.Refine(
        module=dspy.Predict(story_signature),
        N=3,  # Maximum 3 refinement iterations
        reward_fn=validate_story_length,
        threshold=1.0,
    )
    logger.info("Initialized story generator with refinement")

    # Load dataset
    dataset = pd.read_csv(DATASET_PATH, sep=CSV_SEPARATOR)
    logger.info(f"Loaded {len(dataset)} queries from dataset")

    # Generate stories for each query
    stories: list[str] = []
    for idx, row in dataset.iterrows():
        logger.info(f"Generating story {idx + 1}/{len(dataset)}")

        query_dict = row.to_dict()
        generation = story_generator(**query_dict)
        stories.append(generation.story)

        # Log word count
        word_count = len(generation.story.split())
        logger.info(f"  Generated {word_count} words")

    # Save results
    dataset["story"] = stories
    dataset.to_csv(DATASET_WITH_STORIES_PATH, sep=CSV_SEPARATOR, index=False)
    logger.info(f"Saved generated stories to: {DATASET_WITH_STORIES_PATH}")

    # Display usage statistics
    if teacher_lm.history:
        last_call = teacher_lm.history[-1]
        logger.info(f"\nLast generation details:\n{last_call}")


if __name__ == "__main__":
    main()
