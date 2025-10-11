"""Metrics and evaluation functions for story generation.

This module provides metric functions used for evaluating and optimizing
story generation models. It includes:
- Word range validation
- Character adherence scoring
- Composite GEPA objective combining multiple metrics
- Embedding-based similarity computation
"""

from __future__ import annotations

import logging
from typing import Any

import dspy

from config import (
    CHARACTER_PENALTY_WEIGHT,
    EMBEDDING_MODEL,
    JUDGE_MODEL,
    JUDGE_TEMPERATURE,
    MAX_TOKENS_JUDGE,
    validate_api_key,
)
from judges_stories import (
    StoryLLMJudge,
)

logger = logging.getLogger(__name__)

class EmbedderSingleton:
    """Singleton class for managing sentence transformer model."""
    
    _instance = None
    _embedder = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def get_embedder(self):
        """Get the sentence transformer model, loading it if necessary.
        
        Returns:
            SentenceTransformer model or None if unavailable
        """
        if self._embedder is not None:
            return self._embedder
            
        try:
            from sentence_transformers import SentenceTransformer
            
            self._embedder = SentenceTransformer(EMBEDDING_MODEL)
            logger.info(f"Loaded embedding model: {EMBEDDING_MODEL}")
        except ImportError:
            logger.warning(
                "sentence-transformers not available; embedding similarity disabled"
            )
            self._embedder = None
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            self._embedder = None
            
        return self._embedder


# Global singleton instance
_embedder_singleton = EmbedderSingleton()


def parse_range(words_range: str) -> tuple[int, int]:
    min_words, max_words = words_range.split("-")
    return int(min_words), int(max_words)


def metric_word_range(
    example: dspy.Example, pred: dspy.Prediction, trace: Any | None = None, **_
) -> float:
    """Binary pass/fail metric for word count adherence.

    Args:
        example: Example with words_range field
        pred: Prediction with story field
        trace: Optional trace information (unused)

    Returns:
        1.0 if within range, 0.0 otherwise
    """
    story = (getattr(pred, "story", "") or "").strip()
    min_words, max_words = parse_range(str(getattr(example, "words_range", "0-0")))
    word_count = len(story.split())

    return 1.0 if min_words <= word_count <= max_words else 0.0


def _char_adherence(expected: int, got: int) -> float:
    """Calculate character count adherence score.

    Args:
        expected: Expected number of characters
        got: Actual number of characters

    Returns:
        Score in [0, 1] with penalty of 0.2 per character difference
    """
    diff = abs(int(expected) - int(got))
    return max(0.0, 1.0 - CHARACTER_PENALTY_WEIGHT * diff)


def _embedding_similarity(teacher: str, student: str) -> float:
    """Compute semantic similarity using sentence embeddings.

    Args:
        teacher: Teacher-generated story
        student: Student-generated story

    Returns:
        Similarity score in [0, 1], or 0.0 if embedder unavailable
    """
    embedder = _embedder_singleton.get_embedder()
    if embedder is None:
        return 0.0
        
    teacher_emb = embedder.encode(teacher)
    student_emb = embedder.encode(student)
    similarity = embedder.similarity(teacher_emb, student_emb)
    return float(similarity)


def composite_metric(
    example: dspy.Example,
    pred: dspy.Prediction,
    trace: Any | None = None,
    pred_name: str | None = None,
    pred_trace: Any | None = None,
) -> dspy.Prediction:
    """Composite GEPA objective with 6 equally-weighted components.

    This metric combines multiple evaluation dimensions to provide a holistic
    quality score for generated stories. Each component is normalized to [0,1].

    Components:
        1. genre_fit: How well the story matches the expected genre (LLM judge)
        2. characters_adherence: Accuracy of character count (penalty-based)
        3. constraints_adherence: Satisfaction of custom constraints (LLM judge)
        4. word_range_pass: Binary pass/fail for word count range
        5. liking_norm: Normalized quality rating from LLM judge
        6. teacher_similarity: Embedding-based semantic similarity to teacher story

    Args:
        example: Training example with specifications and teacher story
        pred: Model prediction containing generated story
        trace: Optional trace information (unused)
        pred_name: Optional prediction name (unused)
        pred_trace: Optional prediction trace (unused)

    Returns:
        Prediction with composite score and detailed feedback
    """
    # Extract and validate example fields

    feedback = ""

    title = str(getattr(example, "title", ""))
    genre = str(getattr(example, "genre", ""))
    characters_number = int(getattr(example, "characters_number", 0) or 0)
    words_range = str(getattr(example, "words_range", ""))
    constraints = str(getattr(example, "constraints", ""))
    teacher_story = str(getattr(example, "teacher_story", ""))

    story = (getattr(pred, "story", "") or "").strip()

    # Configure judge LM with lower temperature for consistency
    api_key = validate_api_key()
    judge_lm = dspy.LM(
        model=JUDGE_MODEL,
        temperature=JUDGE_TEMPERATURE,
        api_key=api_key,
        max_tokens=MAX_TOKENS_JUDGE,
    )

    # Run judges in dedicated context
    with dspy.context(lm=judge_lm):
        # Single-story evaluation
        story_judge = StoryLLMJudge()
        story_judgment = story_judge(
            title=title,
            story=story,
            genre_expected=genre,
            characters_number_expected=characters_number,
            constraints=constraints,
        )

    # Calculate individual metric components
    min_words, max_words = parse_range(words_range)
    word_count = len(story.split())
    word_range_pass = 1.0 if min_words <= word_count <= max_words else 0.0

    if word_range_pass == 0.0:
        if word_count < min_words:
            feedback += f"The story is too short. You wrote {word_count} words, but it should be at least {min_words} words.\n"
        elif word_count > max_words:
            feedback += f"The story is too long. You wrote {word_count} words, but it should be at most {max_words} words.\n"

    char_score = _char_adherence(characters_number, story_judgment.primary_speakers)
    if char_score != 1.0:
        feedback += f"The story has {story_judgment.primary_speakers} characters, but it should have {characters_number} characters.\n"

    if not story_judgment.genre_fit:
        feedback += (
            f"The story does not match the expected genre. Expected genre is {genre}.\n"
        )

    liking_norm = story_judgment.liking / 5.0
    if liking_norm > 4.0:
        feedback += "This is the best story our audience has ever read.\n"
    elif liking_norm > 3.0:
        feedback += "Audience likes the story.\n"
    elif liking_norm > 2.0:
        feedback += "Audience is neutral with the story.\n"
    elif liking_norm > 1.0:
        feedback += "Audience is dissatisfied with the story.\n"
    else:
        feedback += "This is the worst story our audience has ever read.\n"

    # Compute teacher similarity using embedding similarity
    text_similarity = _embedding_similarity(teacher_story, story)

    if text_similarity <= 0.7:
        feedback += f"The story is very different from the expected story.\n{teacher_story}\n"

    # Combine all components with equal weights
    components = [
        1.0 if story_judgment.genre_fit else 0.0,
        char_score,
        story_judgment.constraints_score,
        word_range_pass,
        liking_norm,
    ]
    score = 0.5 * (sum(components) / len(components) + text_similarity)

    if story_judgment.feedback:
        feedback += story_judgment.feedback

    return dspy.Prediction(score=score, feedback=feedback)
