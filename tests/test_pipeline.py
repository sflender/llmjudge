"""Tests for LLMJudgePipeline and NumpyEncoder (pipeline.py)."""

import json
import os
import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch, mock_open

from pipeline import LLMJudgePipeline, NumpyEncoder


# ---------------------------------------------------------------------------
# NumpyEncoder (same encoder duplicated in pipeline.py)
# ---------------------------------------------------------------------------

class TestNumpyEncoderPipeline:
    def test_encodes_numpy_int(self):
        result = json.loads(json.dumps({"v": np.int64(5)}, cls=NumpyEncoder))
        assert result["v"] == 5

    def test_encodes_numpy_float(self):
        result = json.loads(json.dumps({"v": np.float64(2.5)}, cls=NumpyEncoder))
        assert result["v"] == pytest.approx(2.5)

    def test_encodes_numpy_array(self):
        result = json.loads(json.dumps({"v": np.array([10, 20])}, cls=NumpyEncoder))
        assert result["v"] == [10, 20]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_pipeline(tmp_path, config_overrides=None):
    """
    Build an LLMJudgePipeline with the OpenAI client mocked out and
    results/data dirs pointed at tmp_path.
    """
    config = {
        "model": "gpt-4o-mini",
        "sample_size": 20,
        "batch_size": 5,
        "dataset_file": str(tmp_path / "dataset.csv"),
        "use_existing_judgments": False,
    }
    if config_overrides:
        config.update(config_overrides)

    with patch("llm_judge.OpenAI"):
        pipeline = LLMJudgePipeline(config=config)

    # Redirect output dirs to tmp_path so tests don't pollute the workspace
    pipeline.results_dir = str(tmp_path / "results")
    pipeline.data_dir    = str(tmp_path / "data")
    pipeline.results_prefix = str(tmp_path / "results" / pipeline.run_id)
    os.makedirs(pipeline.results_dir, exist_ok=True)
    os.makedirs(pipeline.data_dir,    exist_ok=True)
    return pipeline


def sample_dataset():
    """Minimal 12-row dataset balanced across all four relevance levels."""
    return pd.DataFrame({
        "query_id":  [f"q{i // 3}" for i in range(12)],
        "query":     [f"query {i}" for i in range(12)],
        "doc_id":    [f"d{i}" for i in range(12)],
        "document":  [f"document text {i}" for i in range(12)],
        "relevance": [0, 1, 2, 3] * 3,
    })


# ---------------------------------------------------------------------------
# _default_config
# ---------------------------------------------------------------------------

class TestDefaultConfig:
    def test_contains_required_keys(self, tmp_path):
        pipeline = make_pipeline(tmp_path)
        cfg = pipeline._default_config()
        for key in ("model", "sample_size", "batch_size", "dataset_file", "use_existing_judgments"):
            assert key in cfg


# ---------------------------------------------------------------------------
# prepare_sample
# ---------------------------------------------------------------------------

class TestPrepareSample:
    def test_respects_sample_size(self, tmp_path):
        pipeline = make_pipeline(tmp_path, {"sample_size": 8})
        df = sample_dataset()  # 12 rows
        result = pipeline.prepare_sample(df)
        assert len(result) <= 8

    def test_returns_full_df_when_smaller_than_sample_size(self, tmp_path):
        pipeline = make_pipeline(tmp_path, {"sample_size": 100})
        df = sample_dataset()  # 12 rows
        result = pipeline.prepare_sample(df)
        assert len(result) == len(df)

    def test_preserves_all_relevance_levels(self, tmp_path):
        pipeline = make_pipeline(tmp_path, {"sample_size": 8})
        df = sample_dataset()
        result = pipeline.prepare_sample(df)
        # Stratified sampling should keep most levels represented
        assert result["relevance"].nunique() >= 3

    def test_handles_missing_relevance_column(self, tmp_path):
        """Falls back to simple random sampling when stratification fails."""
        pipeline = make_pipeline(tmp_path, {"sample_size": 4})
        df = sample_dataset().drop(columns=["relevance"])
        # Should not raise, just return some rows
        result = pipeline.prepare_sample(df)
        assert len(result) <= 4


# ---------------------------------------------------------------------------
# load_dataset
# ---------------------------------------------------------------------------

class TestLoadDataset:
    def test_loads_existing_csv(self, tmp_path):
        pipeline = make_pipeline(tmp_path)
        df = sample_dataset()
        df.to_csv(pipeline.config["dataset_file"], index=False)
        result = pipeline.load_dataset()
        assert len(result) == len(df)

    def test_calls_build_dataset_when_file_missing(self, tmp_path):
        pipeline = make_pipeline(tmp_path)
        df = sample_dataset()

        def fake_build(per_query, output_file):
            df.to_csv(output_file, index=False)

        # load_dataset does a lazy `from download_dataset import build_dataset`
        # inside the function body, so we inject a fake module via sys.modules.
        import sys
        fake_module = MagicMock()
        fake_module.build_dataset = fake_build
        with patch.dict(sys.modules, {"download_dataset": fake_module}):
            result = pipeline.load_dataset()

        assert result is not None
        assert len(result) == len(df)


# ---------------------------------------------------------------------------
# run_llm_judging
# ---------------------------------------------------------------------------

class TestRunLlmJudging:
    def test_produces_llm_relevance_column(self, tmp_path):
        pipeline = make_pipeline(tmp_path)
        df = sample_dataset().head(6)
        with patch.object(pipeline.llm_judge, "judge_dataset", return_value=df.assign(llm_relevance=[0, 1, 2, 3, 1, 2])) as mock_judge:
            result = pipeline.run_llm_judging(df)
        assert "llm_relevance" in result.columns
        mock_judge.assert_called_once()

    def test_reuses_existing_judgments_when_configured(self, tmp_path):
        pipeline = make_pipeline(tmp_path, {"use_existing_judgments": True})
        df = sample_dataset().head(4).assign(llm_relevance=[0, 1, 2, 3])
        judgments_file = f"{pipeline.results_prefix}_judgments.csv"
        df.to_csv(judgments_file, index=False)

        with patch.object(pipeline.llm_judge, "judge_dataset") as mock_judge:
            result = pipeline.run_llm_judging(df)
        # No missing judgments → judge_dataset should NOT be called
        mock_judge.assert_not_called()
        assert len(result) == 4


# ---------------------------------------------------------------------------
# run_evaluation
# ---------------------------------------------------------------------------

class TestRunEvaluation:
    def test_returns_metrics_dict(self, tmp_path):
        pipeline = make_pipeline(tmp_path)
        df = sample_dataset().assign(llm_relevance=[0, 1, 2, 3] * 3)
        with patch.object(pipeline.evaluator, "plot_confusion_matrix"):
            metrics = pipeline.run_evaluation(df)
        assert metrics is not None
        assert "kappa_unweighted" in metrics
        assert "accuracy" in metrics

    def test_returns_none_on_all_missing(self, tmp_path):
        pipeline = make_pipeline(tmp_path)
        df = sample_dataset().assign(llm_relevance=None)
        with patch.object(pipeline.evaluator, "plot_confusion_matrix"):
            metrics = pipeline.run_evaluation(df)
        assert metrics is None


# ---------------------------------------------------------------------------
# generate_summary
# ---------------------------------------------------------------------------

class TestGenerateSummary:
    def test_summary_contains_expected_keys(self, tmp_path):
        pipeline = make_pipeline(tmp_path)
        df = sample_dataset().assign(llm_relevance=[0, 1, 2, 3] * 3)
        fake_metrics = {
            "kappa_unweighted": 0.7,
            "kappa_quadratic_weighted": 0.8,
            "accuracy": 0.75,
        }
        summary = pipeline.generate_summary(df, fake_metrics)
        for key in ("run_id", "timestamp", "config", "dataset_info", "key_metrics", "output_files"):
            assert key in summary

    def test_summary_saved_as_json(self, tmp_path):
        pipeline = make_pipeline(tmp_path)
        df = sample_dataset().assign(llm_relevance=[0, 1, 2, 3] * 3)
        fake_metrics = {
            "kappa_unweighted": 0.6,
            "kappa_quadratic_weighted": 0.7,
            "accuracy": 0.65,
        }
        pipeline.generate_summary(df, fake_metrics)
        summary_file = f"{pipeline.results_prefix}_summary.json"
        assert os.path.exists(summary_file)
        with open(summary_file) as f:
            data = json.load(f)
        assert data["run_id"] == pipeline.run_id

    def test_handles_none_metrics(self, tmp_path):
        pipeline = make_pipeline(tmp_path)
        df = sample_dataset().assign(llm_relevance=[0, 1, 2, 3] * 3)
        summary = pipeline.generate_summary(df, metrics=None)
        assert summary["key_metrics"] == {}
