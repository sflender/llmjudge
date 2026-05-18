import pandas as pd
import numpy as np
import pytest


@pytest.fixture
def perfect_agreement_df():
    """DataFrame where LLM predictions exactly match ground truth."""
    data = {
        "query": ["q1", "q2", "q3", "q4"] * 5,
        "document": ["d1", "d2", "d3", "d4"] * 5,
        "relevance": [0, 1, 2, 3] * 5,
        "llm_relevance": [0, 1, 2, 3] * 5,
    }
    return pd.DataFrame(data)


@pytest.fixture
def mixed_agreement_df():
    """DataFrame with realistic imperfect LLM predictions."""
    np.random.seed(42)
    ground_truth = np.repeat([0, 1, 2, 3], 10)
    # Introduce ~30% noise
    noise_mask = np.random.rand(40) < 0.3
    predictions = ground_truth.copy()
    predictions[noise_mask] = np.random.randint(0, 4, size=noise_mask.sum())
    return pd.DataFrame(
        {
            "query": [f"q{i}" for i in range(40)],
            "document": [f"d{i}" for i in range(40)],
            "relevance": ground_truth.astype(float),
            "llm_relevance": predictions.astype(float),
        }
    )


@pytest.fixture
def df_with_missing():
    """DataFrame that has some NaN predictions."""
    data = {
        "relevance": [0, 1, 2, 3, 0, 1],
        "llm_relevance": [0, 1, None, 3, None, 1],
    }
    return pd.DataFrame(data)


@pytest.fixture
def all_missing_df():
    """DataFrame where every LLM prediction is NaN."""
    return pd.DataFrame(
        {"relevance": [0, 1, 2], "llm_relevance": [None, None, None]}
    )
