"""API endpoint tests covering health, stocks, scores, cases, auth, and rate limiting (Phase 6)."""

from datetime import date, datetime

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.dependencies import rate_limiter
from app.api.main import app
from app.core.config import settings
from app.core.constants import REGULATORY_DISCLAIMER
from app.db.models import Alert, AnomalyScore, Base, PriceHistory, SEBICase, Stock
from app.db.session import get_db


def _setup_test_client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    testing_session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    with testing_session() as db:
        db.add(Stock(symbol="VEDL.NS", name="Vedanta Limited", exchange="NSE", sector="Metals"))
        db.add(
            PriceHistory(
                symbol="VEDL.NS",
                date=date(2026, 10, 12),
                open_raw=400.0,
                high_raw=420.0,
                low_raw=395.0,
                close_raw=415.0,
                volume_raw=1000000.0,
                open_adj=400.0,
                high_adj=420.0,
                low_adj=395.0,
                close_adj=415.0,
                volume_adj=1000000.0,
            )
        )
        db.add(
            AnomalyScore(
                symbol="VEDL.NS",
                as_of_date=date(2026, 10, 12),
                score=98.10,
                feature_snapshot={"log_volume_zscore_20d": 3.4, "return_1d": 0.05},
                top_contributors={"log_volume_zscore_20d": 3.4, "return_1d": 2.1, "turnover_ratio_60d": 1.8},
                model_version="v1.0-isolation-forest",
            )
        )
        db.add(
            SEBICase(
                case_id="SEBI-DOL-2019",
                symbol="VEDL.NS",
                exchange="NSE",
                window_start=date(2026, 10, 1),
                window_end=date(2026, 10, 15),
                order_reference="ORD-TEST-01",
                order_url="https://www.sebi.gov.in",
                description="Sample case",
                label=1,
                verified=True,
            )
        )
        db.add(
            Alert(
                symbol="VEDL.NS",
                triggered_at=datetime(2026, 10, 12, 18, 30),
                score=98.10,
                explanation_text="Precomputed alert text",
                status="new",
            )
        )
        db.commit()

    def override_get_db():
        db = testing_session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    rate_limiter.reset()
    return TestClient(app)


def test_health_endpoint():
    client = _setup_test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["disclaimer"] == REGULATORY_DISCLAIMER


def test_stocks_and_score_and_history_endpoints():
    client = _setup_test_client()

    r_stocks = client.get("/stocks")
    assert r_stocks.status_code == 200
    assert r_stocks.json()["count"] == 1
    assert r_stocks.json()["stocks"][0]["symbol"] == "VEDL.NS"

    # Supports both short symbol VEDL and full VEDL.NS
    r_score = client.get("/stocks/VEDL/score")
    assert r_score.status_code == 200
    data = r_score.json()
    assert data["symbol"] == "VEDL.NS"
    assert data["score"] == 98.1
    assert len(data["top_factors"]) == 3
    assert REGULATORY_DISCLAIMER in data["explanation"]
    assert data["disclaimer"] == REGULATORY_DISCLAIMER

    r_hist = client.get("/stocks/VEDL.NS/history")
    assert r_hist.status_code == 200
    hist = r_hist.json()
    assert hist["count"] == 1
    assert hist["history"][0]["score"] == 98.1
    assert hist["history"][0]["flagged"] is True

    r_missing = client.get("/stocks/UNKNOWN_TICKER/score")
    assert r_missing.status_code == 404


def test_cases_and_alerts_endpoints():
    client = _setup_test_client()

    r_cases = client.get("/cases")
    assert r_cases.status_code == 200
    assert r_cases.json()["count"] == 1

    r_alerts = client.get("/alerts")
    assert r_alerts.status_code == 200
    assert r_alerts.json()["count"] == 1


def test_backtest_endpoint_requires_admin_key_and_rate_limits(monkeypatch):
    client = _setup_test_client()

    # Missing key -> 401
    r_unauth = client.post("/evaluate/backtest")
    assert r_unauth.status_code == 401

    # Wrong key -> 403
    r_forbidden = client.post("/evaluate/backtest", headers={"X-Admin-Key": "wrong_key"})
    assert r_forbidden.status_code == 403

    # Valid key -> 200 (mock run_evaluation so test is fast & deterministic)
    mock_result = {
        "status": "success",
        "config_hash": "01768157d4d2",
        "eligible_positive_count": 2,
        "excluded_case_count": 1,
        "calibration_report": {"calibrated_threshold": 97.3},
        "primary_model": {"metrics": {"case_level_recall": 0.5}},
        "sensitivity_no_embargo": {"metrics": {"case_level_recall": 0.0}},
        "baselines": {"rule_based_composite": {"case_level_recall": 0.5}},
        "viva_warning": "Sample warning",
    }
    monkeypatch.setattr("app.api.main.run_evaluation", lambda **_kwargs: mock_result)

    r_ok = client.post(
        "/evaluate/backtest",
        headers={"X-Admin-Key": settings.ADMIN_API_KEY},
        json={"dry_run": False, "embargo_days": 21, "target_alert_rate": 0.01},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["config_hash"] == "01768157d4d2"

    # Rate limit triggers 429 when max_requests exceeded
    rate_limiter.reset()
    original_limit = rate_limiter.max_requests
    rate_limiter.max_requests = 2
    try:
        assert client.post("/evaluate/backtest", headers={"X-Admin-Key": settings.ADMIN_API_KEY}).status_code == 200
        assert client.post("/evaluate/backtest", headers={"X-Admin-Key": settings.ADMIN_API_KEY}).status_code == 200
        assert client.post("/evaluate/backtest", headers={"X-Admin-Key": settings.ADMIN_API_KEY}).status_code == 429
    finally:
        rate_limiter.max_requests = original_limit
        rate_limiter.reset()
