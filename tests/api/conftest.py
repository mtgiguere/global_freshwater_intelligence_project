"""Fixtures for the API tests.

The API reads the real Master Panel and trained models from disk when they exist.
They exist on a developer's machine after running the pipeline, but not in CI —
so without this fixture the same test would exercise different code locally and
in CI, and would be slow locally (scoring every country with the real models).

Every API test therefore starts on the synthetic fallback path. A test that needs
data or models patches ``_load_panel`` / ``_load_models`` itself; its own patch
takes precedence over this default.

Tests use stand-in (mock) models, which SHAP cannot explain, so explanations default
to all-zero contributions here. explain_prediction itself is tested against a real
model in tests/models/test_explain.py.
"""

from unittest.mock import patch

import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def _no_real_data_on_disk():
    with (
        patch("src.api.main._load_panel", return_value=None),
        patch("src.api.main._load_models", return_value=None),
        patch(
            "src.api.main.explain_prediction",
            side_effect=lambda model, row, background=None: pd.Series(0.0, index=row.columns),
        ),
    ):
        yield
