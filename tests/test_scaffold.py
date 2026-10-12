"""Scaffold verification tests for PumpGuard."""

import csv
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from app.api.main import app
from app.core.config import settings
from app.core.constants import (
    FEATURE_NAMES,
    REGULATORY_DISCLAIMER,
    SCORE_MAX,
    SCORE_MIN,
)


def test_settings_load():
    """Verify that configuration settings load with expected defaults."""
    assert settings.APP_NAME == "PumpGuard"
    assert settings.SCORE_MIN <= settings.SCORE_MAX if hasattr(settings, "SCORE_MIN") else True


def test_disclaimer_present():
    """Verify that mandatory regulatory disclaimer is present and non-empty."""
    assert len(REGULATORY_DISCLAIMER) > 0
    assert "not financial" in REGULATORY_DISCLAIMER.lower() or "investment advice" in REGULATORY_DISCLAIMER.lower()


def test_health_endpoint():
    """Verify that the FastAPI /health endpoint returns 200 and legal disclaimer."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "disclaimer" in data
    assert data["disclaimer"] == REGULATORY_DISCLAIMER


def test_constants_and_features():
    """Verify constants and feature list consistency."""
    assert SCORE_MIN == 0.0
    assert SCORE_MAX == 100.0
    assert len(FEATURE_NAMES) >= 8
    assert "log_volume_zscore_20d" in FEATURE_NAMES
    assert "price_acceleration_2d" in FEATURE_NAMES
    assert "circuit_upper_hit_flag" in FEATURE_NAMES


def test_universe_yaml_structure():
    """Verify that config/universe.yaml is valid YAML and lists placeholder symbols."""
    universe_path = Path("config/universe.yaml")
    assert universe_path.exists(), "config/universe.yaml must exist"
    with open(universe_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert "symbols" in data
    assert len(data["symbols"]) >= 20
    first_symbol = data["symbols"][0]
    assert "symbol" in first_symbol
    assert first_symbol["symbol"].endswith(".NS") or first_symbol["symbol"].endswith(".BO")
    assert "exchange" in first_symbol


def test_cases_template_csv_structure():
    """Verify that data/benchmark/cases_template.csv has valid columns and verified=false by default."""
    cases_path = Path("data/benchmark/cases_template.csv")
    assert cases_path.exists(), "cases_template.csv must exist"
    with open(cases_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {
            "case_id",
            "symbol",
            "window_start",
            "window_end",
            "order_reference",
            "order_url",
            "description",
            "label",
            "verified",
            "split",
            "source",
        }
        assert required_cols.issubset(set(reader.fieldnames or []))
        rows = list(reader)
        assert len(rows) > 0
        for row in rows:
            assert row["verified"].lower() == "false", f"Row {row['case_id']} must have verified=false"
            assert row["source"] == "sebi_official"


def test_synthetic_cases_csv_structure():
    """Verify that data/benchmark/synthetic_cases.csv is separate, source=synthetic, and verified=false."""
    synth_path = Path("data/benchmark/synthetic_cases.csv")
    assert synth_path.exists(), "synthetic_cases.csv must exist"
    with open(synth_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert len(rows) > 0
        for row in rows:
            assert row["verified"].lower() == "false", "Synthetic cases must never be verified=true"
            assert row["source"] == "synthetic"
            assert row["case_id"].startswith("SYNTH_")
