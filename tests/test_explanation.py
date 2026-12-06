"""Unit and workflow tests for the LangGraph grounded explanation layer (Phase 5 / Experiment 9)."""

from datetime import date

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.constants import REGULATORY_DISCLAIMER
from app.db.models import AnomalyScore, Base, SEBICase, Stock
from app.explain.alerts import generate_alerts_for_threshold
from app.explain.graph import (
    build_template_explanation,
    check_grounding,
    generate_grounded_explanation,
)


def _sample_payload() -> dict:
    return {
        "symbol": "VEDL.NS",
        "as_of_date": "2026-10-12",
        "score": 98.22,
        "threshold": 97.30,
        "model_version": "v1.0-isolation-forest",
        "top_factors": [
            {"name": "log_volume_zscore_20d", "value": 4.12},
            {"name": "turnover_ratio_60d", "value": 3.45},
            {"name": "volatility_expansion_30d", "value": 2.18},
        ],
        "feature_snapshot": {
            "log_volume_zscore_20d": 4.12,
            "turnover_ratio_60d": 3.45,
            "volatility_expansion_30d": 2.18,
        },
        "sebi_cases": [],
    }


def test_grounding_accepts_supported_draft():
    """Valid draft containing only payload numbers and neutral terms passes grounding."""
    payload = _sample_payload()
    draft = (
        "On 2026-10-12, VEDL.NS recorded a risk score of 98.22, exceeding 97.30. "
        "Top deviations were 4.12, 3.45, and 2.18."
    )
    passed, errors = check_grounding(draft, payload)
    assert passed is True
    assert errors == []


def test_grounding_rejects_invented_number():
    """Any hallucinated number not present in the stored payload must be rejected."""
    payload = _sample_payload()
    draft = "On 2026-10-12, VEDL.NS scored 98.22 with an estimated 42.50% probability."
    passed, errors = check_grounding(draft, payload)
    assert passed is False
    assert any("42.50" in e for e in errors)


def test_grounding_rejects_invented_date():
    """Any date absent from the stored payload must be rejected."""
    payload = _sample_payload()
    draft = "On 2025-01-15, VEDL.NS scored 98.22."
    passed, errors = check_grounding(draft, payload)
    assert passed is False
    assert any("2025-01-15" in e for e in errors)


def test_grounding_rejects_banned_accusatory_words():
    """Accusatory language such as fraud, scam, or guaranteed must be rejected."""
    payload = _sample_payload()
    for banned in ("fraud", "scam", "guaranteed", "manipulation"):
        draft = f"On 2026-10-12, VEDL.NS scored 98.22 indicating {banned}."
        passed, errors = check_grounding(draft, payload)
        assert passed is False
        assert any("Banned term" in e for e in errors)


def test_langgraph_workflow_fallback_on_hallucinated_llm_draft():
    """When an LLM draft fails grounding, LangGraph routes to template_fallback and attaches disclaimer."""
    payload = _sample_payload()

    def bad_llm(_p: dict) -> str:
        return "On 2026-10-12, VEDL.NS scored 98.22 and is guaranteed fraud with 999.99% gain."

    res = generate_grounded_explanation(payload, llm_drafter=bad_llm)
    assert res["grounding_passed"] is False
    assert res["used_fallback"] is True
    assert REGULATORY_DISCLAIMER in res["explanation"]
    body = res["explanation"].replace(REGULATORY_DISCLAIMER, "")
    assert "999.99" not in body
    assert "fraud" not in body.lower()


def test_langgraph_workflow_passes_clean_llm_draft():
    """When an LLM draft passes grounding, no fallback is used and disclaimer is attached."""
    payload = _sample_payload()

    def good_llm(_p: dict) -> str:
        return (
            "On 2026-10-12, VEDL.NS recorded a statistical anomaly risk score of 98.22 "
            "(above 97.30), driven by log_volume_zscore_20d (4.12) and turnover_ratio_60d (3.45)."
        )

    res = generate_grounded_explanation(payload, llm_drafter=good_llm)
    assert res["grounding_passed"] is True
    assert res["used_fallback"] is False
    assert REGULATORY_DISCLAIMER in res["explanation"]


def test_template_fallback_includes_sebi_citation_and_disclaimer():
    """Template explainer includes SEBI order citation when present and passes grounding check."""
    payload = _sample_payload()
    payload["symbol"] = "DARSHANORNA.BO"
    payload["as_of_date"] = "2019-01-07"
    payload["sebi_cases"] = [
        {
            "case_id": "SEBI-DOL-2019",
            "order_reference": "QJA/GG/IVD/ID9/22235/2022-23",
            "window_start": "2019-01-07",
            "window_end": "2019-01-31",
        }
    ]
    text = build_template_explanation(payload)
    passed, errors = check_grounding(text, payload)
    assert passed is True, f"Template failed grounding: {errors}"
    assert "SEBI-DOL-2019" in text

    res = generate_grounded_explanation(payload)
    assert REGULATORY_DISCLAIMER in res["explanation"]


def test_generate_alerts_for_threshold_idempotent():
    """Alert generation persists grounded alerts above threshold without duplicates."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)

    with session_factory() as db:
        db.add(Stock(symbol="VEDL.NS", name="Vedanta Limited", exchange="NSE"))
        db.add(
            SEBICase(
                case_id="TEST-CASE",
                symbol="VEDL.NS",
                exchange="NSE",
                window_start=date(2026, 10, 1),
                window_end=date(2026, 10, 15),
                order_reference="ORD-1",
                order_url="https://example.com",
                description="Test case",
                label=1,
                verified=True,
            )
        )
        db.add(
            AnomalyScore(
                symbol="VEDL.NS",
                as_of_date=date(2026, 10, 12),
                score=98.5,
                feature_snapshot={"log_volume_zscore_20d": 3.5},
                top_contributors={"log_volume_zscore_20d": 3.5},
                model_version="v1.0-isolation-forest",
            )
        )
        db.add(
            AnomalyScore(
                symbol="VEDL.NS",
                as_of_date=date(2026, 10, 13),
                score=55.0,
                feature_snapshot={"log_volume_zscore_20d": 0.2},
                top_contributors={"log_volume_zscore_20d": 0.2},
                model_version="v1.0-isolation-forest",
            )
        )
        db.commit()

        created_first = generate_alerts_for_threshold(db, threshold=97.30)
        assert len(created_first) == 1
        assert REGULATORY_DISCLAIMER in created_first[0].explanation_text

        created_second = generate_alerts_for_threshold(db, threshold=97.30)
        assert len(created_second) == 0
