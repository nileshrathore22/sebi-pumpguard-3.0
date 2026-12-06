"""Alert generation service for scores exceeding the frozen threshold."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.logging import logger
from app.db.models import Alert, AnomalyScore
from app.explain.graph import fetch_sebi_citations, generate_grounded_explanation


def generate_alerts_for_threshold(
    db: Session,
    threshold: float = 97.30,
    symbols: list[str] | None = None,
) -> list[Alert]:
    """Scans precomputed anomaly_scores above threshold and persists grounded Alert rows idempotently."""
    stmt = select(AnomalyScore).where(AnomalyScore.score >= threshold)
    if symbols:
        stmt = stmt.where(AnomalyScore.symbol.in_(symbols))
    stmt = stmt.order_by(AnomalyScore.symbol.asc(), AnomalyScore.as_of_date.asc())

    score_rows = db.execute(stmt).scalars().all()
    if not score_rows:
        return []

    existing_keys = {
        (a.symbol, a.triggered_at.date(), round(float(a.score), 2))
        for a in db.execute(select(Alert)).scalars().all()
    }

    created_alerts: list[Alert] = []
    citations_cache: dict[str, list[dict]] = {}

    for row in score_rows:
        key = (row.symbol, row.as_of_date, round(float(row.score), 2))
        if key in existing_keys:
            continue

        if row.symbol not in citations_cache:
            citations_cache[row.symbol] = fetch_sebi_citations(db, row.symbol)

        top_factors = [
            {"name": str(k), "value": round(float(v), 2)}
            for k, v in (row.top_contributors or {}).items()
        ]
        payload = {
            "symbol": row.symbol,
            "as_of_date": str(row.as_of_date),
            "score": round(float(row.score), 2),
            "threshold": round(float(threshold), 2),
            "model_version": row.model_version,
            "top_factors": top_factors,
            "feature_snapshot": row.feature_snapshot or {},
            "sebi_cases": citations_cache[row.symbol],
        }
        res = generate_grounded_explanation(payload, db=db)
        alert = Alert(
            symbol=row.symbol,
            triggered_at=datetime.combine(row.as_of_date, datetime.min.time()),
            score=round(float(row.score), 2),
            explanation_text=res["explanation"],
            status="new",
        )
        db.add(alert)
        created_alerts.append(alert)
        existing_keys.add(key)

    if created_alerts:
        db.commit()
        logger.info(f"Generated {len(created_alerts)} grounded alerts at threshold {threshold:.2f}")

    return created_alerts
