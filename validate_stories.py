"""Validation script for GEPA-optimized story generation.

This script evaluates baseline and optimized story generation models
on a held-out validation set, comparing their performance using both
composite and individual metrics. It generates:
1. Detailed per-metric performance comparison table
2. Individual metric distribution plots
3. Statistical significance analysis
4. Sample story comparisons saved as text files
5. Comprehensive evaluation report
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import NamedTuple

import dspy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    stats = None

from config import (
    CSV_SEPARATOR,
    DATASET_WITH_STORIES_PATH,
    GEPA_MODEL_PATH,
    MAX_TOKENS_GENERATION,
    PLOT_OUTPUT_PATH,
    STUDENT_MODEL,
    STUDENT_API_BASE,
    STUDENT_API_KEY,
    STUDENT_TEMPERATURE,
    TRAIN_RATIO,
    ensure_artifacts_dir,
    validate_api_key,
)
from metrics_stories import (
    composite_metric, 
    _char_adherence,
    _embedding_similarity,
    parse_range,
)
from judges_stories import StoryLLMJudge

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class MetricScores:
    """Individual metric component scores for detailed analysis."""
    
    genre_fit: float
    characters_adherence: float
    constraints_adherence: float
    word_range_pass: float
    liking_raw: float
    liking_norm: float
    teacher_similarity: float
    composite: float


class ValidationResults(NamedTuple):
    """Results from model validation."""
    
    mean_scores: MetricScores
    individual_scores: list[MetricScores]
    raw_predictions: list[dspy.Prediction]


class StoryProgram(dspy.Module):
    """Story generation module (same as training)."""

    def __init__(self) -> None:
        super().__init__()
        signature = dspy.Signature(
            "title, genre, characters_number, words_range, constraints -> story"
        )
        self.predict = dspy.Predict(signature)

    def forward(
        self,
        *,
        title: str,
        genre: str,
        characters_number: int,
        words_range: str,
        constraints: str,
    ) -> dspy.Prediction:
        """Generate story from specifications."""
        return self.predict(
            title=title,
            genre=genre,
            characters_number=str(int(characters_number)),
            words_range=words_range,
            constraints=constraints,
        )


def load_dataset(csv_path: str) -> list[dspy.Example]:
    """Load validation dataset from CSV.

    Args:
        csv_path: Path to CSV with story specifications

    Returns:
        List of DSPy examples
    """
    df = pd.read_csv(csv_path, sep=CSV_SEPARATOR)
    df = df.fillna("")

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


def evaluate_individual_metrics(
    example: dspy.Example, pred: dspy.Prediction
) -> MetricScores:
    """Extract individual metric scores from a story prediction.
    
    This function replicates the logic from composite_metric to extract
    individual component scores for detailed analysis.
    
    Args:
        example: Training example with specifications and teacher story
        pred: Model prediction containing generated story
        
    Returns:
        MetricScores with individual component values
    """
    from config import (
        JUDGE_MODEL,
        JUDGE_TEMPERATURE, 
        MAX_TOKENS_JUDGE,
    )
    
    # Extract fields
    title = str(getattr(example, "title", ""))
    genre = str(getattr(example, "genre", ""))
    characters_number = int(getattr(example, "characters_number", 0) or 0)
    words_range = str(getattr(example, "words_range", ""))
    constraints = str(getattr(example, "constraints", ""))
    teacher_story = str(getattr(example, "teacher_story", ""))
    story = (getattr(pred, "story", "") or "").strip()
    
    # Configure judge LM
    api_key = validate_api_key()
    judge_lm = dspy.LM(
        model=JUDGE_MODEL,
        temperature=JUDGE_TEMPERATURE,
        api_key=api_key,
        max_tokens=MAX_TOKENS_JUDGE,
    )
    
    # Run judges in dedicated context
    with dspy.context(lm=judge_lm):
        story_judge = StoryLLMJudge()
        story_judgment = story_judge(
            title=title,
            story=story,
            genre_expected=genre,
            characters_number_expected=characters_number,
            constraints=constraints,
        )
    
    # Calculate individual components
    min_words, max_words = parse_range(words_range)
    word_count = len(story.split())
    word_range_pass = 1.0 if min_words <= word_count <= max_words else 0.0
    
    genre_fit = 1.0 if story_judgment.genre_fit else 0.0
    char_score = _char_adherence(characters_number, story_judgment.primary_speakers)
    constraints_score = story_judgment.constraints_score
    # Liking scores: raw (1-5) and normalized
    liking_raw = float(story_judgment.liking)
    liking_norm = liking_raw / 5.0
    text_similarity = _embedding_similarity(teacher_story, story)
    
    # Calculate composite score (same as in composite_metric)
    components = [genre_fit, char_score, constraints_score, word_range_pass, liking_norm]
    composite = 0.5 * (sum(components) / len(components) + text_similarity)
    
    return MetricScores(
        genre_fit=genre_fit,
        characters_adherence=char_score,
        constraints_adherence=constraints_score,
        word_range_pass=word_range_pass,
        liking_raw=liking_raw,
        liking_norm=liking_norm,
        teacher_similarity=text_similarity,
        composite=composite,
    )


def evaluate_module_detailed(
    module: dspy.Module, devset: list[dspy.Example]
) -> ValidationResults:
    """Evaluate a story generation module with detailed metric breakdown.

    Args:
        module: Story generation module to evaluate
        devset: Validation examples

    Returns:
        ValidationResults with detailed metric scores
    """
    individual_scores: list[MetricScores] = []
    raw_predictions: list[dspy.Prediction] = []

    logger.info(f"Evaluating module on {len(devset)} examples with detailed metrics...")
    for idx, example in enumerate(devset):
        pred = module(
            title=getattr(example, "title"),
            genre=getattr(example, "genre"),
            characters_number=getattr(example, "characters_number"),
            words_range=getattr(example, "words_range"),
            constraints=getattr(example, "constraints"),
        )
        
        scores = evaluate_individual_metrics(example, pred)
        individual_scores.append(scores)
        raw_predictions.append(pred)

        if (idx + 1) % 5 == 0:
            logger.info(f"Evaluated {idx + 1}/{len(devset)} examples")

    # Calculate mean scores
    mean_scores = MetricScores(
        genre_fit=float(np.mean([float(s.genre_fit) for s in individual_scores]) if individual_scores else 0.0),
        characters_adherence=float(np.mean([float(s.characters_adherence) for s in individual_scores]) if individual_scores else 0.0),
        constraints_adherence=float(np.mean([float(s.constraints_adherence) for s in individual_scores]) if individual_scores else 0.0),
        word_range_pass=float(np.mean([float(s.word_range_pass) for s in individual_scores]) if individual_scores else 0.0),
        liking_raw=float(np.mean([float(s.liking_raw) for s in individual_scores]) if individual_scores else 0.0),
        liking_norm=float(np.mean([float(s.liking_norm) for s in individual_scores]) if individual_scores else 0.0),
        teacher_similarity=float(np.mean([float(s.teacher_similarity) for s in individual_scores]) if individual_scores else 0.0),
        composite=float(np.mean([float(s.composite) for s in individual_scores]) if individual_scores else 0.0),
    )

    logger.info(f"Mean composite score: {mean_scores.composite:.3f}")
    return ValidationResults(mean_scores, individual_scores, raw_predictions)


def evaluate_module(
    module: dspy.Module, devset: list[dspy.Example]
) -> tuple[float, list[float]]:
    """Evaluate a story generation module on a dataset.

    Args:
        module: Story generation module to evaluate
        devset: Validation examples

    Returns:
        Tuple of (mean_score, individual_scores)
    """
    scores: list[float] = []

    logger.info(f"Evaluating module on {len(devset)} examples...")
    for idx, example in enumerate(devset):
        pred = module(
            title=getattr(example, "title"),
            genre=getattr(example, "genre"),
            characters_number=getattr(example, "characters_number"),
            words_range=getattr(example, "words_range"),
            constraints=getattr(example, "constraints"),
        )
        score_pred = composite_metric(example, pred)
        score = float(getattr(score_pred, "score", 0.0))
        scores.append(score)

        if (idx + 1) % 5 == 0:
            logger.info(f"Evaluated {idx + 1}/{len(devset)} examples")

    mean_score = sum(scores) / len(scores) if scores else 0.0
    logger.info(f"Mean score: {mean_score:.3f}")
    return mean_score, scores


def plot_distributions(base_scores: list[float], opt_scores: list[float]) -> None:
    """Plot score distributions for baseline and optimized models.

    Args:
        base_scores: Scores from baseline model
        opt_scores: Scores from optimized model
    """
    plt.figure(figsize=(10, 5))
    plt.hist(base_scores, bins=20, alpha=0.6, label="Baseline", color="blue")
    plt.hist(opt_scores, bins=20, alpha=0.6, label="Optimized", color="green")
    plt.xlabel("Composite Score")
    plt.ylabel("Frequency")
    plt.title("Score Distributions: Baseline vs Optimized")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    ensure_artifacts_dir()
    plt.savefig(PLOT_OUTPUT_PATH, dpi=150)
    logger.info(f"Saved plot to: {PLOT_OUTPUT_PATH}")


def plot_detailed_metrics(
    baseline_results: ValidationResults, 
    optimized_results: ValidationResults
) -> None:
    """Plot detailed metric comparison across all components.
    
    Args:
        baseline_results: Results from baseline model
        optimized_results: Results from optimized model
    """
    metric_names = [
        "Genre Fit", "Characters", "Constraints", 
        "Word Range", "Liking (1-5)", "Similarity", "Composite"
    ]
    
    baseline_means = [
        baseline_results.mean_scores.genre_fit,
        baseline_results.mean_scores.characters_adherence,
        baseline_results.mean_scores.constraints_adherence,
        baseline_results.mean_scores.word_range_pass,
        baseline_results.mean_scores.liking_raw,
        baseline_results.mean_scores.teacher_similarity,
        baseline_results.mean_scores.composite,
    ]
    
    optimized_means = [
        optimized_results.mean_scores.genre_fit,
        optimized_results.mean_scores.characters_adherence,
        optimized_results.mean_scores.constraints_adherence,
        optimized_results.mean_scores.word_range_pass,
        optimized_results.mean_scores.liking_raw,
        optimized_results.mean_scores.teacher_similarity,
        optimized_results.mean_scores.composite,
    ]
    
    # Create subplots for individual metrics
    fig, axes = plt.subplots(2, 4, figsize=(16, 10))
    axes = axes.flatten()
    
    for i, (name, base_mean, opt_mean) in enumerate(zip(metric_names, baseline_means, optimized_means)):
        ax = axes[i]
        
        # Get individual scores for this metric
        if i == 0:  # Genre Fit
            base_scores = [s.genre_fit for s in baseline_results.individual_scores]
            opt_scores = [s.genre_fit for s in optimized_results.individual_scores]
        elif i == 1:  # Characters
            base_scores = [s.characters_adherence for s in baseline_results.individual_scores]
            opt_scores = [s.characters_adherence for s in optimized_results.individual_scores]
        elif i == 2:  # Constraints
            base_scores = [s.constraints_adherence for s in baseline_results.individual_scores]
            opt_scores = [s.constraints_adherence for s in optimized_results.individual_scores]
        elif i == 3:  # Word Range
            base_scores = [s.word_range_pass for s in baseline_results.individual_scores]
            opt_scores = [s.word_range_pass for s in optimized_results.individual_scores]
        elif i == 4:  # Liking (1-5)
            base_scores = [s.liking_raw for s in baseline_results.individual_scores]
            opt_scores = [s.liking_raw for s in optimized_results.individual_scores]
        elif i == 5:  # Similarity
            base_scores = [s.teacher_similarity for s in baseline_results.individual_scores]
            opt_scores = [s.teacher_similarity for s in optimized_results.individual_scores]
        else:  # Composite
            base_scores = [s.composite for s in baseline_results.individual_scores]
            opt_scores = [s.composite for s in optimized_results.individual_scores]
        
        # Plot histograms (special bins for liking 1-5)
        if i == 4:
            _bins: list[float] | int = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
        else:
            _bins = 15
        ax.hist(base_scores, bins=_bins, alpha=0.6, label="Baseline", color="blue")
        ax.hist(opt_scores, bins=_bins, alpha=0.6, label="Optimized", color="green")
        ax.set_title(f"{name}\nΔ = {opt_mean - base_mean:+.3f}")
        ax.set_xlabel("Score")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide the last subplot (we have 7 metrics, 8 subplots)
    axes[7].set_visible(False)
    
    plt.tight_layout()
    ensure_artifacts_dir()
    detailed_plot_path = str(PLOT_OUTPUT_PATH).replace('.png', '_detailed.png')
    plt.savefig(detailed_plot_path, dpi=150)
    logger.info(f"Saved detailed metrics plot to: {detailed_plot_path}")


def calculate_statistical_significance(
    baseline_results: ValidationResults,
    optimized_results: ValidationResults,
) -> dict[str, tuple[float, float]]:
    """Calculate statistical significance of improvements using t-tests.
    
    Args:
        baseline_results: Results from baseline model
        optimized_results: Results from optimized model
        
    Returns:
        Dictionary mapping metric names to (t_statistic, p_value) tuples
        If scipy is not available, returns p_value=1.0 for all metrics
    """
    if not SCIPY_AVAILABLE:
        logger.warning("scipy not available; statistical significance testing disabled")
        return {
            metric: (0.0, 1.0) for metric in [
                "genre_fit", "characters_adherence", "constraints_adherence",
                "word_range_pass", "liking_norm", "teacher_similarity", "composite"
            ]
        }
    
    metrics = {
        "genre_fit": (
            [s.genre_fit for s in baseline_results.individual_scores],
            [s.genre_fit for s in optimized_results.individual_scores]
        ),
        "characters_adherence": (
            [s.characters_adherence for s in baseline_results.individual_scores],
            [s.characters_adherence for s in optimized_results.individual_scores]
        ),
        "constraints_adherence": (
            [s.constraints_adherence for s in baseline_results.individual_scores],
            [s.constraints_adherence for s in optimized_results.individual_scores]
        ),
        "word_range_pass": (
            [s.word_range_pass for s in baseline_results.individual_scores],
            [s.word_range_pass for s in optimized_results.individual_scores]
        ),
        "liking_raw": (
            [s.liking_raw for s in baseline_results.individual_scores],
            [s.liking_raw for s in optimized_results.individual_scores]
        ),
        "teacher_similarity": (
            [s.teacher_similarity for s in baseline_results.individual_scores],
            [s.teacher_similarity for s in optimized_results.individual_scores]
        ),
        "composite": (
            [s.composite for s in baseline_results.individual_scores],
            [s.composite for s in optimized_results.individual_scores]
        ),
    }
    
    significance_results = {}
    for metric_name, (baseline_scores, optimized_scores) in metrics.items():
        try:
            t_stat, p_value = stats.ttest_rel(optimized_scores, baseline_scores)
            significance_results[metric_name] = (t_stat, p_value)
        except Exception as e:
            logger.warning(f"Failed to calculate t-test for {metric_name}: {e}")
            significance_results[metric_name] = (0.0, 1.0)
    
    return significance_results


def display_detailed_comparison(
    baseline_results: ValidationResults,
    optimized_results: ValidationResults,
    significance_results: dict[str, tuple[float, float]],
) -> None:
    """Display detailed comparison table with per-metric improvements.
    
    Args:
        baseline_results: Results from baseline model
        optimized_results: Results from optimized model
        significance_results: Statistical significance test results
    """
    console = Console()
    
    # Main comparison table
    table = Table(title="Detailed Metric Comparison: Baseline vs Optimized")
    table.add_column("Metric", style="cyan")
    table.add_column("Baseline", justify="right", style="blue")
    table.add_column("Optimized", justify="right", style="green")
    table.add_column("Δ (pp)", justify="right", style="yellow")
    table.add_column("P-value", justify="right", style="magenta")
    table.add_column("Significance", justify="center", style="red")
    
    metrics_data = [
        ("Genre Fit", baseline_results.mean_scores.genre_fit, optimized_results.mean_scores.genre_fit, "genre_fit"),
        ("Characters", baseline_results.mean_scores.characters_adherence, optimized_results.mean_scores.characters_adherence, "characters_adherence"),
        ("Constraints", baseline_results.mean_scores.constraints_adherence, optimized_results.mean_scores.constraints_adherence, "constraints_adherence"),
        ("Word Range", baseline_results.mean_scores.word_range_pass, optimized_results.mean_scores.word_range_pass, "word_range_pass"),
        ("Liking (1-5)", baseline_results.mean_scores.liking_raw, optimized_results.mean_scores.liking_raw, "liking_raw"),
        ("Similarity", baseline_results.mean_scores.teacher_similarity, optimized_results.mean_scores.teacher_similarity, "teacher_similarity"),
        ("Composite", baseline_results.mean_scores.composite, optimized_results.mean_scores.composite, "composite"),
    ]
    
    for name, baseline_val, optimized_val, key in metrics_data:
        improvement = (optimized_val - baseline_val) * 100.0
        # Some keys may differ (liking_raw was not tested earlier); handle gracefully
        _, p_value = significance_results.get(key, (0.0, 1.0))
        
        # Determine significance level
        if p_value < 0.001:
            sig_marker = "***"
        elif p_value < 0.01:
            sig_marker = "**"
        elif p_value < 0.05:
            sig_marker = "*"
        else:
            sig_marker = "n.s."
        
        table.add_row(
            name,
            f"{baseline_val:.3f}",
            f"{optimized_val:.3f}",
            f"{improvement:+.1f} pp",
            f"{p_value:.4f}",
            sig_marker
        )
    
    console.print("\n")
    console.print(table)
    console.print("\n")
    if SCIPY_AVAILABLE:
        console.print("[dim]Significance levels: *** p<0.001, ** p<0.01, * p<0.05, n.s. not significant[/dim]")
    else:
        console.print("[dim yellow]Note: scipy not available - statistical significance testing disabled[/dim]")
    console.print("\n")


def save_sample_stories(
    baseline_results: ValidationResults,
    optimized_results: ValidationResults,
    devset: list[dspy.Example],
    num_samples: int = 5,
) -> None:
    """Save sample generated stories from both models for comparison.
    
    Args:
        baseline_results: Results from baseline model
        optimized_results: Results from optimized model
        devset: Validation examples (for context)
        num_samples: Number of stories to save per model
    """
    ensure_artifacts_dir()
    
    # Create stories directory
    stories_dir = ensure_artifacts_dir() / "sample_stories"
    stories_dir.mkdir(exist_ok=True)
    
    logger.info(f"Saving {num_samples} sample stories for each model...")
    
    for i in range(min(num_samples, len(devset))):
        example = devset[i]
        baseline_pred = baseline_results.raw_predictions[i]
        optimized_pred = optimized_results.raw_predictions[i]
        
        # Get example details
        title = getattr(example, "title", "")
        genre = getattr(example, "genre", "")
        characters = getattr(example, "characters_number", 0)
        words_range = getattr(example, "words_range", "")
        constraints = getattr(example, "constraints", "")
        teacher_story = getattr(example, "teacher_story", "")
        
        # Get generated stories
        baseline_story = getattr(baseline_pred, "story", "")
        optimized_story = getattr(optimized_pred, "story", "")
        
        # Get metric scores for this example
        baseline_scores = baseline_results.individual_scores[i]
        optimized_scores = optimized_results.individual_scores[i]
        
        # Create comprehensive comparison file
        comparison_content = f"""STORY COMPARISON #{i+1}
{'='*50}

PROMPT DETAILS:
Title: {title}
Genre: {genre}
Characters: {characters}
Word Range: {words_range}
Constraints: {constraints}

TEACHER STORY (Reference):
{'-'*30}
{teacher_story}

BASELINE MODEL STORY:
{'-'*30}
{baseline_story}

OPTIMIZED MODEL STORY:
{'-'*30}
{optimized_story}

METRIC COMPARISON:
{'-'*30}
                    Baseline  Optimized  Δ (pp)
Genre Fit:         {baseline_scores.genre_fit:.3f}     {optimized_scores.genre_fit:.3f}      {(optimized_scores.genre_fit - baseline_scores.genre_fit) * 100:+.1f} pp
Characters:        {baseline_scores.characters_adherence:.3f}     {optimized_scores.characters_adherence:.3f}      {(optimized_scores.characters_adherence - baseline_scores.characters_adherence) * 100:+.1f} pp
Constraints:       {baseline_scores.constraints_adherence:.3f}     {optimized_scores.constraints_adherence:.3f}      {(optimized_scores.constraints_adherence - baseline_scores.constraints_adherence) * 100:+.1f} pp
Word Range:        {baseline_scores.word_range_pass:.3f}     {optimized_scores.word_range_pass:.3f}      {(optimized_scores.word_range_pass - baseline_scores.word_range_pass) * 100:+.1f} pp
Liking (1-5):      {baseline_scores.liking_raw:.3f}     {optimized_scores.liking_raw:.3f}      {(optimized_scores.liking_raw - baseline_scores.liking_raw) * 100:+.1f} pp
Similarity:        {baseline_scores.teacher_similarity:.3f}     {optimized_scores.teacher_similarity:.3f}      {(optimized_scores.teacher_similarity - baseline_scores.teacher_similarity) * 100:+.1f} pp
Composite:         {baseline_scores.composite:.3f}     {optimized_scores.composite:.3f}      {(optimized_scores.composite - baseline_scores.composite) * 100:+.1f} pp
"""
        
        # Save comparison file
        comparison_file = stories_dir / f"story_comparison_{i+1:02d}.txt"
        with open(comparison_file, 'w', encoding='utf-8') as f:
            f.write(comparison_content)
        
        # Save individual story files
        baseline_file = stories_dir / f"baseline_story_{i+1:02d}.txt"
        optimized_file = stories_dir / f"optimized_story_{i+1:02d}.txt"
        
        with open(baseline_file, 'w', encoding='utf-8') as f:
            f.write(f"Title: {title}\nGenre: {genre}\n\n{baseline_story}")
            
        with open(optimized_file, 'w', encoding='utf-8') as f:
            f.write(f"Title: {title}\nGenre: {genre}\n\n{optimized_story}")
    
    logger.info("Saved %d story comparisons to: %s", num_samples, str(stories_dir))
    console = Console()
    console.print(f"\n[green]📚 Sample stories saved to:[/green] [cyan]{stories_dir}[/cyan]")
    console.print(f"[dim]Files: story_comparison_XX.txt, baseline_story_XX.txt, optimized_story_XX.txt[/dim]\n")


def _build_metrics_dataframe(results: ValidationResults, label: str) -> pd.DataFrame:
    """Build a DataFrame of per-example metrics for exploration plots."""
    rows = []
    for s in results.individual_scores:
        rows.append(
            {
                "genre_fit": s.genre_fit,
                "characters": s.characters_adherence,
                "constraints": s.constraints_adherence,
                "word_range": s.word_range_pass,
                "liking_raw": s.liking_raw,
                "liking_norm": s.liking_norm,
                "similarity": s.teacher_similarity,
                "composite": s.composite,
                "model": label,
            }
        )
    return pd.DataFrame(rows)


def plot_improvements_bar(
    baseline_results: ValidationResults, optimized_results: ValidationResults
) -> None:
    """Plot mean improvements per metric as a bar chart."""
    metrics = [
        ("Genre Fit", baseline_results.mean_scores.genre_fit, optimized_results.mean_scores.genre_fit),
        ("Characters", baseline_results.mean_scores.characters_adherence, optimized_results.mean_scores.characters_adherence),
        ("Constraints", baseline_results.mean_scores.constraints_adherence, optimized_results.mean_scores.constraints_adherence),
        ("Word Range", baseline_results.mean_scores.word_range_pass, optimized_results.mean_scores.word_range_pass),
        ("Liking (1-5)", baseline_results.mean_scores.liking_raw, optimized_results.mean_scores.liking_raw),
        ("Similarity", baseline_results.mean_scores.teacher_similarity, optimized_results.mean_scores.teacher_similarity),
        ("Composite", baseline_results.mean_scores.composite, optimized_results.mean_scores.composite),
    ]
    names = [m[0] for m in metrics]
    deltas = [m[2] - m[1] for m in metrics]
    colors = ["green" if d >= 0 else "red" for d in deltas]

    plt.figure(figsize=(12, 5))
    bars = plt.bar(names, deltas, color=colors, alpha=0.8)
    plt.title("Mean Improvements per Metric (Optimized - Baseline)")
    plt.ylabel("Absolute Improvement")
    plt.xticks(rotation=20)
    plt.grid(axis="y", alpha=0.3)
    for bar, d in zip(bars, deltas):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{d:+.3f}",
                 ha="center", va="bottom")
    ensure_artifacts_dir()
    out_path = str(PLOT_OUTPUT_PATH).replace("score_distributions.png", "improvements_bar.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    logger.info(f"Saved improvements bar chart to: {out_path}")


def plot_correlation_heatmaps(baseline_df: pd.DataFrame, optimized_df: pd.DataFrame) -> None:
    """Plot correlation heatmaps for baseline and optimized metrics."""
    metric_cols = [
        "genre_fit", "characters", "constraints", "word_range",
        "liking_raw", "similarity", "composite",
    ]
    base_corr = baseline_df[metric_cols].corr(numeric_only=True)
    opt_corr = optimized_df[metric_cols].corr(numeric_only=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(base_corr, vmin=-1, vmax=1, cmap="coolwarm")
    axes[0].set_title("Baseline Correlations")
    axes[0].set_xticks(range(len(metric_cols)))
    axes[0].set_xticklabels(metric_cols, rotation=45, ha="right")
    axes[0].set_yticks(range(len(metric_cols)))
    axes[0].set_yticklabels(metric_cols)
    im1 = axes[1].imshow(opt_corr, vmin=-1, vmax=1, cmap="coolwarm")
    axes[1].set_title("Optimized Correlations")
    axes[1].set_xticks(range(len(metric_cols)))
    axes[1].set_xticklabels(metric_cols, rotation=45, ha="right")
    axes[1].set_yticks(range(len(metric_cols)))
    axes[1].set_yticklabels(metric_cols)
    fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.8)
    plt.tight_layout()
    ensure_artifacts_dir()
    out_path = str(PLOT_OUTPUT_PATH).replace("score_distributions.png", "correlation_heatmaps.png")
    plt.savefig(out_path, dpi=150)
    logger.info(f"Saved correlation heatmaps to: {out_path}")


def plot_liking_distribution(
    baseline_results: ValidationResults, optimized_results: ValidationResults
) -> None:
    """Plot distribution of raw liking scores (1-5)."""
    base = [int(round(float(s.liking_raw))) for s in baseline_results.individual_scores]
    opt = [int(round(float(s.liking_raw))) for s in optimized_results.individual_scores]
    bins = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    plt.figure(figsize=(10, 5))
    plt.hist(base, bins=bins, alpha=0.6, label="Baseline", color="blue")
    plt.hist(opt, bins=bins, alpha=0.6, label="Optimized", color="green")
    plt.xticks([1, 2, 3, 4, 5])
    plt.xlabel("Liking Score (1-5)")
    plt.ylabel("Frequency")
    plt.title("Distribution of Liking Scores")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    ensure_artifacts_dir()
    out_path = str(PLOT_OUTPUT_PATH).replace("score_distributions.png", "liking_distribution.png")
    plt.savefig(out_path, dpi=150)
    logger.info(f"Saved liking distribution to: {out_path}")


def plot_word_range_pass_rate(
    baseline_results: ValidationResults, optimized_results: ValidationResults
) -> None:
    """Plot pass rate for word range adherence."""
    base_pass = baseline_results.mean_scores.word_range_pass
    opt_pass = optimized_results.mean_scores.word_range_pass
    plt.figure(figsize=(6, 5))
    bars = plt.bar(["Baseline", "Optimized"], [base_pass, opt_pass], color=["blue", "green"], alpha=0.8)
    for bar, v in zip(bars, [base_pass, opt_pass]):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:.2f}", ha="center", va="bottom")
    plt.ylim(0, 1)
    plt.ylabel("Pass Rate")
    plt.title("Word Range Pass Rate")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    ensure_artifacts_dir()
    out_path = str(PLOT_OUTPUT_PATH).replace("score_distributions.png", "word_range_pass_rate.png")
    plt.savefig(out_path, dpi=150)
    logger.info(f"Saved word range pass rate chart to: {out_path}")


def plot_scatter_similarity_vs_composite(
    baseline_results: ValidationResults, optimized_results: ValidationResults
) -> None:
    """Scatter of teacher similarity vs composite score for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    base_x = [s.teacher_similarity for s in baseline_results.individual_scores]
    base_y = [s.composite for s in baseline_results.individual_scores]
    opt_x = [s.teacher_similarity for s in optimized_results.individual_scores]
    opt_y = [s.composite for s in optimized_results.individual_scores]
    axes[0].scatter(base_x, base_y, alpha=0.6, color="blue")
    axes[0].set_title("Baseline: Similarity vs Composite")
    axes[0].set_xlabel("Teacher Similarity")
    axes[0].set_ylabel("Composite Score")
    axes[0].grid(True, alpha=0.3)
    axes[1].scatter(opt_x, opt_y, alpha=0.6, color="green")
    axes[1].set_title("Optimized: Similarity vs Composite")
    axes[1].set_xlabel("Teacher Similarity")
    axes[1].set_ylabel("Composite Score")
    axes[1].grid(True, alpha=0.3)
    # Annotate correlation coefficients
    import numpy as _np
    if len(base_x) > 1 and len(opt_x) > 1:
        br: float = float(_np.corrcoef(base_x, base_y)[0, 1])
        orr: float = float(_np.corrcoef(opt_x, opt_y)[0, 1])
        axes[0].text(0.02, 0.95, f"r={br:.2f}", transform=axes[0].transAxes)
        axes[1].text(0.02, 0.95, f"r={orr:.2f}", transform=axes[1].transAxes)
    plt.tight_layout()
    ensure_artifacts_dir()
    out_path = str(PLOT_OUTPUT_PATH).replace("score_distributions.png", "similarity_vs_composite.png")
    plt.savefig(out_path, dpi=150)
    logger.info(f"Saved similarity vs composite scatter to: {out_path}")


def main() -> None:
    """Main validation function with detailed metric analysis."""
    # Validate API key
    api_key = validate_api_key()

    # Configure student LM
    student_lm = dspy.LM(
        model=STUDENT_MODEL,
        temperature=STUDENT_TEMPERATURE,
        max_tokens=MAX_TOKENS_GENERATION,
        api_key=STUDENT_API_KEY,
        api_base=STUDENT_API_BASE,
    )
    dspy.configure(lm=student_lm)
    logger.info(f"Configured LM: {STUDENT_MODEL}")

    # Load dataset and split (same split as training)
    all_examples = load_dataset(str(DATASET_WITH_STORIES_PATH))
    n_train = max(1, int(len(all_examples) * TRAIN_RATIO))
    devset = all_examples[n_train:]
    logger.info(f"Using {len(devset)} validation examples")

    # Evaluate baseline model with detailed metrics
    logger.info("\n=== Evaluating Baseline Model ===")
    baseline = StoryProgram()
    baseline_results = evaluate_module_detailed(baseline, devset)

    # Evaluate optimized model with detailed metrics
    logger.info("\n=== Evaluating Optimized Model ===")
    optimized = StoryProgram()
    optimized.load(str(GEPA_MODEL_PATH))
    logger.info(f"Loaded optimized model from: {GEPA_MODEL_PATH}")
    optimized_results = evaluate_module_detailed(optimized, devset)

    # Calculate statistical significance
    logger.info("\n=== Calculating Statistical Significance ===")
    significance_results = calculate_statistical_significance(
        baseline_results, optimized_results
    )

    # Display detailed comparison table
    display_detailed_comparison(
        baseline_results, optimized_results, significance_results
    )

    # Create visualizations
    logger.info("\n=== Generating Visualizations ===")
    
    # Original composite score distribution
    base_composite_scores = [s.composite for s in baseline_results.individual_scores]
    opt_composite_scores = [s.composite for s in optimized_results.individual_scores]
    plot_distributions(base_composite_scores, opt_composite_scores)
    
    # Detailed metric distributions
    plot_detailed_metrics(baseline_results, optimized_results)

    # Exploration visuals
    plot_improvements_bar(baseline_results, optimized_results)
    plot_liking_distribution(baseline_results, optimized_results)
    plot_word_range_pass_rate(baseline_results, optimized_results)
    plot_scatter_similarity_vs_composite(baseline_results, optimized_results)
    # Correlation heatmaps
    base_df = _build_metrics_dataframe(baseline_results, label="baseline")
    opt_df = _build_metrics_dataframe(optimized_results, label="optimized")
    plot_correlation_heatmaps(base_df, opt_df)

    # Save sample stories for comparison
    logger.info("\n=== Saving Sample Stories ===")
    save_sample_stories(baseline_results, optimized_results, devset, num_samples=15)

    # Print summary insights
    console = Console()
    console.print("\n[bold green]🎯 Key Insights:[/bold green]")
    
    # Find best and worst performing metrics (use absolute percentage points)
    improvements: dict[str, float] = {}
    metric_tuples: list[tuple[str, float, float, str]] = [
        ("Genre Fit", baseline_results.mean_scores.genre_fit, optimized_results.mean_scores.genre_fit, "genre_fit"),
        ("Characters", baseline_results.mean_scores.characters_adherence, optimized_results.mean_scores.characters_adherence, "characters_adherence"),
        ("Constraints", baseline_results.mean_scores.constraints_adherence, optimized_results.mean_scores.constraints_adherence, "constraints_adherence"),
        ("Word Range", baseline_results.mean_scores.word_range_pass, optimized_results.mean_scores.word_range_pass, "word_range_pass"),
        ("Liking (1-5)", baseline_results.mean_scores.liking_raw, optimized_results.mean_scores.liking_raw, "liking_raw"),
        ("Similarity", baseline_results.mean_scores.teacher_similarity, optimized_results.mean_scores.teacher_similarity, "teacher_similarity"),
    ]
    for name, baseline_val, optimized_val, key in metric_tuples:
        improvement = (optimized_val - baseline_val) * 100.0
        improvements[name] = improvement
    
    best_metric = max(improvements, key=lambda k: improvements[k])
    worst_metric = min(improvements, key=lambda k: improvements[k])
    
    console.print(f"• [green]Best improvement:[/green] {best_metric} ({improvements[best_metric]:+.1f}%)")
    console.print(f"• [red]Least improvement:[/red] {worst_metric} ({improvements[worst_metric]:+.1f}%)")
    
    # Count significant improvements
    significant_count = sum(1 for _, p_val in significance_results.values() if p_val < 0.05)
    console.print(f"• [blue]Statistically significant improvements:[/blue] {significant_count}/7 metrics")
    
    overall_improvement = (optimized_results.mean_scores.composite - baseline_results.mean_scores.composite) * 100.0
    console.print(f"• [yellow]Overall composite improvement:[/yellow] {overall_improvement:+.1f} pp")
    
    logger.info("\nDetailed validation complete!")


if __name__ == "__main__":
    main()
