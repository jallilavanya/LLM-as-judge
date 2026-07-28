"""Judge validation against human gold labels."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    precision_recall_fscore_support,
)

from src.config import Settings, get_settings
from src.schemas import (
    CaseEvaluationResult,
    GoldLabel,
    GoldLabelSuite,
    ValidationMetrics,
)


class JudgeValidator:
    """Validate judge reliability against human annotations."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def validate(
        self,
        results: list[CaseEvaluationResult],
        gold_labels: GoldLabelSuite,
        *,
        repeated_results: list[list[CaseEvaluationResult]] | None = None,
    ) -> ValidationMetrics:
        label_map: dict[str, GoldLabel] = {gl.case_id: gl for gl in gold_labels.labels}
        matched_results = [r for r in results if r.case_id in label_map]

        if not matched_results:
            return ValidationMetrics()

        y_true_pass = [label_map[r.case_id].pass_label for r in matched_results]
        threshold = self.settings.pass_threshold
        y_pred_pass = [
            r.judge_output.overall_score >= threshold for r in matched_results
        ]

        accuracy = float(accuracy_score(y_true_pass, y_pred_pass))
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true_pass, y_pred_pass, average="binary", zero_division=0
        )

        human_scores = [label_map[r.case_id].overall_score for r in matched_results]
        judge_scores = [r.judge_output.overall_score for r in matched_results]

        kappa = float(cohen_kappa_score(y_true_pass, y_pred_pass))

        spearman_corr, _ = spearmanr(human_scores, judge_scores)
        pearson_corr, _ = pearsonr(human_scores, judge_scores)

        spearman_val = float(spearman_corr) if not np.isnan(spearman_corr) else 0.0
        pearson_val = float(pearson_corr) if not np.isnan(pearson_corr) else 0.0

        test_retest = self._test_retest_consistency(repeated_results)
        variance = float(np.var(judge_scores)) if judge_scores else 0.0

        return ValidationMetrics(
            accuracy=accuracy,
            precision=float(precision),
            recall=float(recall),
            f1=float(f1),
            cohens_kappa=kappa,
            spearman_correlation=spearman_val,
            pearson_correlation=pearson_val,
            test_retest_consistency=test_retest,
            variance=variance,
        )

    def _test_retest_consistency(
        self,
        repeated_results: list[list[CaseEvaluationResult]] | None,
    ) -> float:
        if not repeated_results or len(repeated_results) < 2:
            return 1.0

        score_sets: dict[str, list[float]] = {}
        for run in repeated_results:
            for result in run:
                score_sets.setdefault(result.case_id, []).append(
                    result.judge_output.overall_score
                )

        correlations = []
        for scores in score_sets.values():
            if len(scores) >= 2:
                corr, _ = pearsonr(scores[:2], scores[:2])
                if not np.isnan(corr):
                    correlations.append(corr)

        return float(np.mean(correlations)) if correlations else 1.0

    def validate_winner_predictions(
        self,
        results: list[CaseEvaluationResult],
        gold_labels: GoldLabelSuite,
    ) -> dict[str, float]:
        label_map = {gl.case_id: gl for gl in gold_labels.labels}
        y_true: list[str] = []
        y_pred: list[str] = []

        for result in results:
            label = label_map.get(result.case_id)
            if label and label.winner and result.judge_output.winner:
                y_true.append(label.winner.value)
                y_pred.append(result.judge_output.winner.value)

        if not y_true:
            return {"winner_accuracy": 0.0}

        return {"winner_accuracy": float(accuracy_score(y_true, y_pred))}
