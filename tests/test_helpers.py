"""Quick local smoke tests for the provided helper, not a student autograder."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from mlops_helpers import build_pipeline


def test_all_three_models_with_missing_and_unseen_categories():
    train = pd.DataFrame({
        "filing_hour": [8.0, 12.0, np.nan, 16.0],
        "borough": ["Brooklyn", "Queens", np.nan, "Brooklyn"],
        "incident_zip": ["11201", "11101", "11201", np.nan],
    })
    test = pd.DataFrame({
        "filing_hour": [np.nan, 22.0],
        "borough": ["Staten Island", np.nan],
        "incident_zip": ["10301", "11201"],
    })
    y = [4.0, 10.0, 3.0, 7.0]
    for model in [DummyRegressor(strategy="median"), Ridge(), DecisionTreeRegressor(max_depth=12, random_state=42)]:
        pipeline = build_pipeline(["filing_hour"], ["borough", "incident_zip"], model)
        pipeline.fit(train, y)
        preds = pipeline.predict(test)
        assert preds.shape == (2,)
        assert np.isfinite(preds).all()


def test_reject_duplicate_feature_names():
    import pytest
    with pytest.raises(ValueError):
        build_pipeline(["borough"], ["borough"], Ridge())
