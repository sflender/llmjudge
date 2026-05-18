"""Tests for LLMJudge (llm_judge.py)."""

import pytest
from unittest.mock import MagicMock, patch, call
import pandas as pd
import numpy as np

from llm_judge import LLMJudge, REASONING_MODELS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_judge(model="gpt-3.5-turbo"):
    """Create an LLMJudge without a real OpenAI client."""
    with patch("llm_judge.OpenAI"):
        judge = LLMJudge(api_key="fake-key", model=model)
    return judge


# ---------------------------------------------------------------------------
# __init__ — model detection flags
# ---------------------------------------------------------------------------

class TestModelDetection:
    @pytest.mark.parametrize("model,expected_reasoning,expected_gpt5,expected_system", [
        ("gpt-3.5-turbo",  False, False, True),
        ("gpt-4o-mini",    False, False, True),
        ("o1",             True,  False, False),   # o1 → no system message
        ("o1-mini",        True,  False, False),
        ("o1-preview",     True,  False, False),
        ("o3",             True,  False, True),
        ("o3-mini",        True,  False, True),
        ("o4-mini",        True,  False, True),
        ("o4",             True,  False, True),
        ("gpt-5-turbo",    False, True,  True),
        ("gpt-5",          False, True,  True),
    ])
    def test_flags(self, model, expected_reasoning, expected_gpt5, expected_system):
        judge = make_judge(model)
        assert judge.is_reasoning_model == expected_reasoning, f"is_reasoning_model wrong for {model}"
        assert judge.is_gpt5_model == expected_gpt5, f"is_gpt5_model wrong for {model}"
        assert judge.supports_system_message == expected_system, f"supports_system_message wrong for {model}"

    def test_model_attribute_stored(self):
        judge = make_judge("gpt-4o-mini")
        assert judge.model == "gpt-4o-mini"


# ---------------------------------------------------------------------------
# _extract_score
# ---------------------------------------------------------------------------

class TestExtractScore:
    @pytest.fixture(autouse=True)
    def judge(self):
        self.judge = make_judge()

    # Exact digit responses
    @pytest.mark.parametrize("text,expected", [
        ("0", 0),
        ("1", 1),
        ("2", 2),
        ("3", 3),
        (" 2 ", 2),
        ("The score is 2.", 2),
        ("Score: 3", 3),
        ("Score: 0", 0),
        ("Score: 1", 1),
    ])
    def test_digit_extraction(self, text, expected):
        assert self.judge._extract_score(text) == expected

    # Keyword fallback paths
    @pytest.mark.parametrize("text,expected", [
        ("highly relevant passage", 3),
        ("HIGHLY RELEVANT", 3),
        ("this is relevant", 2),
        ("Relevant document", 2),
        ("somewhat relevant content", 1),
        ("minimal relevance here", 1),
        ("not relevant at all", 0),
        ("irrelevant passage", 0),
        ("IRRELEVANT", 0),
    ])
    def test_keyword_fallback(self, text, expected):
        assert self.judge._extract_score(text) == expected

    # Returns None when nothing can be parsed
    @pytest.mark.parametrize("text", [
        "foobar",
        "I cannot determine the score",
        "",
        "   ",
        "four",
    ])
    def test_unparseable_returns_none(self, text):
        assert self.judge._extract_score(text) is None

    def test_digit_takes_priority_over_keyword(self):
        # "2" should win even though "relevant" also appears
        assert self.judge._extract_score("2 – relevant passage") == 2


# ---------------------------------------------------------------------------
# _simulate_judgment
# ---------------------------------------------------------------------------

class TestSimulateJudgment:
    @pytest.fixture(autouse=True)
    def judge(self):
        self.judge = make_judge()

    def test_returns_int_in_range(self):
        score = self.judge._simulate_judgment("capital of France", "Paris is the capital of France.")
        assert isinstance(score, (int, np.integer))
        assert 0 <= score <= 3

    def test_empty_query_returns_zero(self):
        score = self.judge._simulate_judgment("", "some document text")
        assert score == 0

    def test_high_overlap_scores_higher(self):
        # All query words appear in document → high score
        query = "machine learning algorithms"
        document = "machine learning algorithms are powerful tools for data science"
        score = self.judge._simulate_judgment(query, document)
        assert score >= 2

    def test_no_overlap_scores_lower(self):
        # Query words don't appear in document → low score
        query = "quantum physics relativity"
        document = "baking bread requires yeast flour water"
        score = self.judge._simulate_judgment(query, document)
        assert score <= 1


# ---------------------------------------------------------------------------
# judge_single_pair — with mocked OpenAI client
# ---------------------------------------------------------------------------

class TestJudgeSinglePair:
    def _make_response(self, content):
        msg = MagicMock()
        msg.content = content
        choice = MagicMock()
        choice.message = msg
        resp = MagicMock()
        resp.choices = [choice]
        return resp

    def test_success_on_first_attempt(self):
        judge = make_judge("gpt-4o-mini")
        judge.client.chat.completions.create.return_value = self._make_response("2")
        assert judge.judge_single_pair("query", "doc") == 2

    def test_uses_system_message_for_non_o1(self):
        judge = make_judge("gpt-4o-mini")
        judge.client.chat.completions.create.return_value = self._make_response("1")
        judge.judge_single_pair("q", "d")
        call_kwargs = judge.client.chat.completions.create.call_args[1]
        messages = call_kwargs["messages"]
        assert messages[0]["role"] == "system"

    def test_no_system_message_for_o1(self):
        judge = make_judge("o1")
        judge.client.chat.completions.create.return_value = self._make_response("3")
        judge.judge_single_pair("q", "d")
        call_kwargs = judge.client.chat.completions.create.call_args[1]
        messages = call_kwargs["messages"]
        assert all(m["role"] != "system" for m in messages)

    def test_reasoning_model_uses_max_completion_tokens(self):
        judge = make_judge("o3-mini")
        judge.client.chat.completions.create.return_value = self._make_response("0")
        judge.judge_single_pair("q", "d")
        call_kwargs = judge.client.chat.completions.create.call_args[1]
        assert "max_completion_tokens" in call_kwargs
        assert "max_tokens" not in call_kwargs
        assert "temperature" not in call_kwargs

    def test_standard_model_uses_max_tokens_and_temperature(self):
        judge = make_judge("gpt-4o-mini")
        judge.client.chat.completions.create.return_value = self._make_response("1")
        judge.judge_single_pair("q", "d")
        call_kwargs = judge.client.chat.completions.create.call_args[1]
        assert "max_tokens" in call_kwargs
        assert "temperature" in call_kwargs

    def test_falls_back_to_simulation_on_no_client(self):
        judge = make_judge()
        judge.client = None
        score = judge.judge_single_pair("machine learning", "machine learning is a field of AI")
        assert 0 <= score <= 3

    def test_retries_on_rate_limit_then_succeeds(self):
        judge = make_judge("gpt-4o-mini")
        rate_limit_error = Exception("429 rate_limit exceeded")
        good_response = self._make_response("2")
        judge.client.chat.completions.create.side_effect = [
            rate_limit_error,
            good_response,
        ]
        with patch("llm_judge.time.sleep"):
            score = judge.judge_single_pair("q", "d", max_retries=3)
        assert score == 2

    def test_falls_back_to_simulation_after_all_retries_fail(self):
        judge = make_judge("gpt-4o-mini")
        judge.client.chat.completions.create.side_effect = Exception("server error")
        with patch("llm_judge.time.sleep"):
            with patch.object(judge, "_simulate_judgment", return_value=1) as mock_sim:
                score = judge.judge_single_pair("q", "d", max_retries=3)
        mock_sim.assert_called_once()
        assert score == 1

    def test_empty_response_triggers_retry(self):
        judge = make_judge("gpt-4o-mini")
        good_response = self._make_response("3")
        judge.client.chat.completions.create.side_effect = [
            self._make_response(""),
            good_response,
        ]
        score = judge.judge_single_pair("q", "d", max_retries=3)
        assert score == 3


# ---------------------------------------------------------------------------
# judge_dataset
# ---------------------------------------------------------------------------

class TestJudgeDataset:
    def _sample_df(self):
        return pd.DataFrame(
            {
                "query": ["q1", "q2", "q3"],
                "document": ["d1", "d2", "d3"],
                "relevance": [0, 1, 2],
            }
        )

    def test_adds_llm_relevance_column(self):
        judge = make_judge()
        with patch.object(judge, "judge_single_pair", side_effect=[0, 1, 2]):
            with patch("llm_judge.time.sleep"):
                result = judge.judge_dataset(self._sample_df())
        assert "llm_relevance" in result.columns
        assert list(result["llm_relevance"]) == [0, 1, 2]

    def test_skips_already_judged_rows(self):
        judge = make_judge()
        df = self._sample_df()
        df["llm_relevance"] = [0, None, None]
        with patch.object(judge, "judge_single_pair", side_effect=[2, 3]) as mock_judge:
            with patch("llm_judge.time.sleep"):
                result = judge.judge_dataset(df)
        assert mock_judge.call_count == 2  # Only 2 missing rows judged
        assert result.loc[0, "llm_relevance"] == 0  # Pre-filled row unchanged

    def test_saves_intermediate_results(self, tmp_path):
        judge = make_judge()
        df = self._sample_df()
        output_file = str(tmp_path / "results.csv")
        with patch.object(judge, "judge_single_pair", side_effect=[0, 1, 2]):
            with patch("llm_judge.time.sleep"):
                judge.judge_dataset(df, output_file=output_file, batch_size=2)
        saved = pd.read_csv(output_file)
        assert len(saved) == 3
        assert "llm_relevance" in saved.columns


# ---------------------------------------------------------------------------
# evaluate_performance
# ---------------------------------------------------------------------------

class TestEvaluatePerformance:
    def test_returns_expected_keys(self, perfect_agreement_df):
        judge = make_judge()
        metrics = judge.evaluate_performance(perfect_agreement_df)
        for key in ("accuracy", "cohen_kappa", "classification_report", "confusion_matrix", "total_predictions"):
            assert key in metrics

    def test_perfect_agreement_gives_kappa_one(self, perfect_agreement_df):
        judge = make_judge()
        metrics = judge.evaluate_performance(perfect_agreement_df)
        assert metrics["accuracy"] == pytest.approx(1.0)
        assert metrics["cohen_kappa"] == pytest.approx(1.0)

    def test_missing_column_raises(self):
        judge = make_judge()
        df = pd.DataFrame({"relevance": [0, 1, 2]})
        with pytest.raises(ValueError, match="llm_relevance"):
            judge.evaluate_performance(df)

    def test_all_missing_predictions_returns_error(self, all_missing_df):
        judge = make_judge()
        result = judge.evaluate_performance(all_missing_df)
        assert "error" in result

    def test_ignores_rows_with_nan_predictions(self, df_with_missing):
        judge = make_judge()
        metrics = judge.evaluate_performance(df_with_missing)
        assert metrics["total_predictions"] == 4  # 2 NaN rows dropped
