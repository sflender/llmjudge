"""Tests for KappaEvaluator and NumpyEncoder (kappa_evaluation.py)."""

import json
import pytest
import numpy as np
import pandas as pd

from kappa_evaluation import KappaEvaluator, NumpyEncoder


# ---------------------------------------------------------------------------
# NumpyEncoder
# ---------------------------------------------------------------------------

class TestNumpyEncoder:
    def test_encodes_numpy_int(self):
        data = {"v": np.int64(7)}
        result = json.loads(json.dumps(data, cls=NumpyEncoder))
        assert result["v"] == 7
        assert isinstance(result["v"], int)

    def test_encodes_numpy_float(self):
        data = {"v": np.float32(3.14)}
        result = json.loads(json.dumps(data, cls=NumpyEncoder))
        assert result["v"] == pytest.approx(3.14, abs=1e-5)

    def test_encodes_numpy_array(self):
        data = {"v": np.array([1, 2, 3])}
        result = json.loads(json.dumps(data, cls=NumpyEncoder))
        assert result["v"] == [1, 2, 3]

    def test_raises_for_unknown_type(self):
        class Weird:
            pass
        with pytest.raises(TypeError):
            json.dumps({"v": Weird()}, cls=NumpyEncoder)


# ---------------------------------------------------------------------------
# KappaEvaluator.interpret_kappa
# ---------------------------------------------------------------------------

class TestInterpretKappa:
    @pytest.fixture(autouse=True)
    def evaluator(self):
        self.ev = KappaEvaluator()

    @pytest.mark.parametrize("score,fragment", [
        (-0.1,  "Poor"),
        (-1.0,  "Poor"),
        (0.0,   "Slight"),
        (0.10,  "Slight"),
        (0.19,  "Slight"),
        (0.20,  "Fair"),
        (0.39,  "Fair"),
        (0.40,  "Moderate"),
        (0.59,  "Moderate"),
        (0.60,  "Substantial"),
        (0.79,  "Substantial"),
        (0.80,  "Almost perfect"),
        (1.00,  "Almost perfect"),
    ])
    def test_interpretation_boundaries(self, score, fragment):
        result = self.ev.interpret_kappa(score)
        assert fragment.lower() in result.lower(), f"Expected '{fragment}' for kappa={score}, got '{result}'"


# ---------------------------------------------------------------------------
# KappaEvaluator.calculate_kappa
# ---------------------------------------------------------------------------

class TestCalculateKappa:
    @pytest.fixture(autouse=True)
    def evaluator(self):
        self.ev = KappaEvaluator()

    def test_perfect_agreement_unweighted(self):
        y = [0, 1, 2, 3, 0, 1, 2, 3]
        assert self.ev.calculate_kappa(y, y) == pytest.approx(1.0)

    def test_perfect_agreement_linear(self):
        y = [0, 1, 2, 3, 0, 1, 2, 3]
        assert self.ev.calculate_kappa(y, y, weights="linear") == pytest.approx(1.0)

    def test_perfect_agreement_quadratic(self):
        y = [0, 1, 2, 3, 0, 1, 2, 3]
        assert self.ev.calculate_kappa(y, y, weights="quadratic") == pytest.approx(1.0)

    def test_unweighted_less_than_quadratic_on_distant_errors(self):
        # When errors are mostly distant (0 vs 3), quadratic should penalise
        # those more, but perfect→both equal 1. Use imperfect data.
        truth = [0, 0, 3, 3]
        preds = [3, 3, 0, 0]
        k_unweighted = self.ev.calculate_kappa(truth, preds)
        k_quadratic  = self.ev.calculate_kappa(truth, preds, weights="quadratic")
        # Both penalise, but quadratic kappa can be more negative for bad distant errors
        assert k_quadratic <= k_unweighted


# ---------------------------------------------------------------------------
# KappaEvaluator._analyze_disagreements
# ---------------------------------------------------------------------------

class TestAnalyzeDisagreements:
    @pytest.fixture(autouse=True)
    def evaluator(self):
        self.ev = KappaEvaluator()

    def _identity_cm(self):
        import numpy as np
        return np.eye(4, dtype=int) * 10

    def test_perfect_agreement(self):
        result = self.ev._analyze_disagreements(self._identity_cm())
        assert result == {"perfect_agreement": True}

    def test_all_over_estimation(self):
        import numpy as np
        # Ground truth always 0, predictions always 3
        cm = np.zeros((4, 4), dtype=int)
        cm[0, 3] = 20   # 20 cases: truth=0, predicted=3
        result = self.ev._analyze_disagreements(cm)
        assert result["over_estimation_count"] == 20
        assert result["under_estimation_count"] == 0
        assert result["over_estimation_rate"] == pytest.approx(1.0)

    def test_all_under_estimation(self):
        import numpy as np
        cm = np.zeros((4, 4), dtype=int)
        cm[3, 0] = 15   # truth=3, predicted=0
        result = self.ev._analyze_disagreements(cm)
        assert result["under_estimation_count"] == 15
        assert result["over_estimation_count"] == 0

    def test_adjacent_vs_distant(self):
        import numpy as np
        cm = np.zeros((4, 4), dtype=int)
        cm[0, 1] = 10  # adjacent (off by 1)
        cm[0, 3] = 5   # distant (off by 3)
        result = self.ev._analyze_disagreements(cm)
        assert result["adjacent_disagreements"] == 10
        assert result["distant_disagreements"] == 5
        assert result["adjacent_disagreement_rate"] == pytest.approx(10 / 15)

    def test_disagreement_rate(self):
        import numpy as np
        cm = np.eye(4, dtype=int) * 8
        cm[0, 1] = 2   # 2 disagreements out of 34 total
        result = self.ev._analyze_disagreements(cm)
        assert result["total_disagreements"] == 2
        assert result["disagreement_rate"] == pytest.approx(2 / 34)


# ---------------------------------------------------------------------------
# KappaEvaluator.load_results
# ---------------------------------------------------------------------------

class TestLoadResults:
    @pytest.fixture(autouse=True)
    def evaluator(self):
        self.ev = KappaEvaluator()

    def test_loads_valid_csv(self, tmp_path):
        csv_path = tmp_path / "results.csv"
        df = pd.DataFrame({"relevance": [0, 1, 2], "llm_relevance": [0, 1, 3]})
        df.to_csv(csv_path, index=False)
        loaded = self.ev.load_results(str(csv_path))
        assert len(loaded) == 3
        assert list(loaded.columns) >= ["relevance", "llm_relevance"]

    def test_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            self.ev.load_results(str(tmp_path / "nonexistent.csv"))

    def test_raises_on_missing_relevance_column(self, tmp_path):
        csv_path = tmp_path / "bad.csv"
        pd.DataFrame({"llm_relevance": [0, 1]}).to_csv(csv_path, index=False)
        with pytest.raises(ValueError, match="relevance"):
            self.ev.load_results(str(csv_path))

    def test_raises_on_missing_llm_relevance_column(self, tmp_path):
        csv_path = tmp_path / "bad.csv"
        pd.DataFrame({"relevance": [0, 1]}).to_csv(csv_path, index=False)
        with pytest.raises(ValueError, match="llm_relevance"):
            self.ev.load_results(str(csv_path))


# ---------------------------------------------------------------------------
# KappaEvaluator.detailed_evaluation
# ---------------------------------------------------------------------------

class TestDetailedEvaluation:
    @pytest.fixture(autouse=True)
    def evaluator(self):
        self.ev = KappaEvaluator()

    def test_returns_expected_keys(self, mixed_agreement_df):
        result = self.ev.detailed_evaluation(mixed_agreement_df)
        for key in (
            "total_samples", "accuracy", "kappa_unweighted",
            "kappa_linear_weighted", "kappa_quadratic_weighted",
            "confusion_matrix", "per_class_metrics",
            "disagreement_analysis", "ground_truth_distribution",
            "prediction_distribution",
        ):
            assert key in result, f"Missing key: {key}"

    def test_perfect_agreement_metrics(self, perfect_agreement_df):
        result = self.ev.detailed_evaluation(perfect_agreement_df)
        assert result["accuracy"] == pytest.approx(1.0)
        assert result["kappa_unweighted"] == pytest.approx(1.0)
        assert result["kappa_quadratic_weighted"] == pytest.approx(1.0)

    def test_drops_nan_rows(self, df_with_missing):
        result = self.ev.detailed_evaluation(df_with_missing)
        assert result["total_samples"] == 4  # 2 NaN rows dropped

    def test_all_missing_returns_error(self, all_missing_df):
        result = self.ev.detailed_evaluation(all_missing_df)
        assert "error" in result

    def test_distributions_sum_to_one(self, mixed_agreement_df):
        result = self.ev.detailed_evaluation(mixed_agreement_df)
        assert sum(result["ground_truth_distribution"]) == pytest.approx(1.0)
        assert sum(result["prediction_distribution"]) == pytest.approx(1.0)

    def test_confusion_matrix_shape(self, mixed_agreement_df):
        result = self.ev.detailed_evaluation(mixed_agreement_df)
        cm = result["confusion_matrix"]
        assert len(cm) == 4
        assert all(len(row) == 4 for row in cm)

    def test_per_class_metrics_has_all_labels(self, mixed_agreement_df):
        result = self.ev.detailed_evaluation(mixed_agreement_df)
        expected_names = {"Irrelevant", "Somewhat Relevant", "Relevant", "Highly Relevant"}
        assert set(result["per_class_metrics"].keys()) == expected_names

    def test_quadratic_kappa_gte_unweighted_on_near_perfect(self, perfect_agreement_df):
        # Both are 1.0 for perfect agreement
        result = self.ev.detailed_evaluation(perfect_agreement_df)
        assert result["kappa_quadratic_weighted"] >= result["kappa_unweighted"] - 0.01


# ---------------------------------------------------------------------------
# KappaEvaluator.generate_report
# ---------------------------------------------------------------------------

class TestGenerateReport:
    @pytest.fixture(autouse=True)
    def evaluator(self):
        self.ev = KappaEvaluator()

    def test_report_contains_key_sections(self, mixed_agreement_df):
        report = self.ev.generate_report(mixed_agreement_df)
        assert "AGREEMENT METRICS" in report
        assert "DISAGREEMENT ANALYSIS" in report
        assert "PER-CLASS PERFORMANCE" in report
        assert "DISTRIBUTION COMPARISON" in report

    def test_report_saved_to_file(self, tmp_path, mixed_agreement_df):
        output = str(tmp_path / "report.txt")
        self.ev.generate_report(mixed_agreement_df, output_file=output)
        with open(output) as f:
            content = f.read()
        assert "Cohen's Kappa" in content

    def test_error_df_returns_error_string(self, all_missing_df):
        result = self.ev.generate_report(all_missing_df)
        assert result.startswith("Error:")
