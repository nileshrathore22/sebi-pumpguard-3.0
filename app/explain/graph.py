"""LangGraph grounded explanation workflow with deterministic verification and template fallback."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.constants import BANNED_EXPLANATION_TERMS, REGULATORY_DISCLAIMER
from app.core.logging import logger
from app.db.models import AnomalyScore, SEBICase

HUMAN_FEATURE_LABELS: dict[str, str] = {
    "log_volume_zscore_20d": "20-day log-volume z-score",
    "log_volume_zscore_60d": "60-day log-volume z-score",
    "return_1d": "1-day adjusted return",
    "return_3d": "3-day adjusted return",
    "return_5d": "5-day adjusted return",
    "volume_price_divergence": "volume-price divergence ratio",
    "volatility_expansion_30d": "30-day true-range volatility expansion",
    "price_acceleration_2d": "2-day price acceleration",
    "circuit_upper_hit_flag": "upper circuit-limit proximity indicator",
    "turnover_ratio_60d": "60-day median turnover ratio",
    "consecutive_up_days": "consecutive up-days count",
}


class ExplanationState(TypedDict, total=False):
    """Shared LangGraph state for grounded explanation generation."""

    symbol: str
    as_of_date: str
    payload: dict[str, Any]
    draft_text: str
    grounding_passed: bool
    grounding_errors: list[str]
    used_fallback: bool
    final_text: str


def _canonical_number_strings(val: float | int) -> set[str]:
    """Produces valid string representations of a stored numeric value."""
    fval = float(val)
    reps = {
        str(val),
        f"{fval:.2f}",
        f"{fval:.4f}".rstrip("0").rstrip("."),
        f"{round(fval, 2)}",
    }
    if abs(fval - round(fval)) < 1e-9:
        reps.add(str(int(round(fval))))
    return reps


def extract_allowed_tokens(payload: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Extracts all allowed numeric strings and ISO dates directly from the stored payload."""
    allowed_numbers: set[str] = set()
    allowed_dates: set[str] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, (int, float)):
            allowed_numbers.update(_canonical_number_strings(obj))
        elif isinstance(obj, str):
            for dt_match in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", obj):
                allowed_dates.add(dt_match)
                for part in dt_match.split("-"):
                    allowed_numbers.add(part)
                    allowed_numbers.add(str(int(part)))
            for num_match in re.findall(r"\b\d+(?:\.\d+)?\b", obj):
                allowed_numbers.add(num_match)
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)

    _walk(payload)
    # Allow the fixed 0-100 scale bounds if referenced as scale context (e.g. "0-100" or "out of 100")
    allowed_numbers.update({"0", "100"})
    return allowed_numbers, allowed_dates


def check_grounding(draft_text: str, payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """Deterministically verifies that draft_text contains no unsupported numbers/dates or banned terms.

    Returns (passed, error_reasons).
    """
    errors: list[str] = []
    if not draft_text or not draft_text.strip():
        return False, ["Empty explanation draft"]

    # Strip trailing disclaimer if already present before checking numbers/words
    body = draft_text.replace(REGULATORY_DISCLAIMER, "").strip()

    # 1. Check banned accusatory vocabulary
    lowered = body.lower()
    for banned in BANNED_EXPLANATION_TERMS:
        if re.search(rf"\b{re.escape(banned.lower())}\b", lowered):
            errors.append(f"Banned term detected: '{banned}'")

    # 2. Check ISO dates
    allowed_numbers, allowed_dates = extract_allowed_tokens(payload)
    found_dates = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", body))
    for dt_str in sorted(found_dates):
        if dt_str not in allowed_dates:
            errors.append(f"Unsupported date: '{dt_str}'")

    # 3. Check numeric literals
    # Remove known feature names with embedded numbers (e.g., 20d, 60d, 30d, 1d, 3d, 5d, 2d)
    sanitized = re.sub(r"\b(?:log_volume_zscore_20d|log_volume_zscore_60d|return_1d|return_3d|return_5d|volatility_expansion_30d|price_acceleration_2d|turnover_ratio_60d)\b", "", body)
    sanitized = re.sub(r"\b\d+-day\b", "", sanitized)
    found_numbers = re.findall(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?(?![A-Za-z0-9_])", sanitized)

    for num_str in found_numbers:
        if num_str not in allowed_numbers:
            # Check numeric float tolerance match against numeric values in allowed_numbers
            matched = False
            try:
                num_val = float(num_str)
                for a in allowed_numbers:
                    try:
                        if abs(float(a) - num_val) < 1e-4:
                            matched = True
                            break
                    except ValueError:
                        continue
            except ValueError:
                pass
            if not matched:
                errors.append(f"Unsupported number: '{num_str}'")

    return len(errors) == 0, errors


def build_template_explanation(payload: dict[str, Any]) -> str:
    """Generates a deterministic, strictly grounded plain-language explanation from stored payload."""
    symbol = payload.get("symbol", "UNKNOWN")
    as_of_date = payload.get("as_of_date", "N/A")
    score = float(payload.get("score", 0.0))
    threshold = payload.get("threshold")
    top_factors = payload.get("top_factors") or []

    if threshold is not None and score >= float(threshold):
        regime_phrase = f"exceeds the calibrated alert threshold of {float(threshold):.2f}"
    elif score >= 90.0:
        regime_phrase = "lies in the upper tail of the stock's trailing score distribution"
    elif score >= 75.0:
        regime_phrase = "indicates elevated statistical divergence relative to trailing baselines"
    else:
        regime_phrase = "remains within normal trailing price-volume variation"

    lines = [
        f"On {as_of_date}, {symbol} recorded a precomputed anomaly risk score of {score:.2f} (on a 0-100 scale), which {regime_phrase}."
    ]

    if top_factors:
        factor_parts = []
        for item in top_factors[:3]:
            name = item.get("name", "")
            val = float(item.get("value", 0.0))
            label = HUMAN_FEATURE_LABELS.get(name, name.replace("_", " "))
            factor_parts.append(f"{label} (deviation z-score {val:.2f})")
        lines.append("The top three contributing statistical factors are: " + "; ".join(factor_parts) + ".")

    sebi_cases = payload.get("sebi_cases") or []
    if sebi_cases:
        refs = [
            f"{c.get('case_id')} (order {c.get('order_reference')}, window {c.get('window_start')} to {c.get('window_end')})"
            for c in sebi_cases
            if c.get("order_reference")
        ]
        if refs:
            lines.append("Recorded SEBI benchmark reference(s) for this security: " + "; ".join(refs) + ".")

    return " ".join(lines)


def _call_configured_llm(payload: dict[str, Any]) -> str | None:
    """Calls an optional external LLM provider when configured; returns None on fallback or error."""
    provider = settings.LLM_PROVIDER
    api_key = settings.LLM_API_KEY
    if provider == "deterministic_fallback" or not api_key:
        return None

    prompt = (
        "Summarize this quantitative stock anomaly risk payload in 2-3 neutral sentences. "
        "ONLY use numbers and dates that appear verbatim in the JSON payload. "
        "NEVER use accusatory words (fraud, scam, manipulation, illegal, guaranteed). "
        f"Payload: {payload}"
    )

    try:
        if provider == "openai":
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": settings.LLM_MODEL_NAME,
                    "temperature": settings.LLM_TEMPERATURE,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"]).strip()
        if provider == "gemini":
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{settings.LLM_MODEL_NAME}:generateContent?key={api_key}"
            )
            resp = httpx.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=15.0,
            )
            resp.raise_for_status()
            return str(resp.json()["candidates"][0]["content"]["parts"][0]["text"]).strip()
    except Exception as exc:
        logger.warning(f"LLM explanation call failed, falling back to template: {exc}")
    return None


def fetch_sebi_citations(db: Session | None, symbol: str) -> list[dict[str, Any]]:
    """Queries sebi_cases via SQL for factual regulatory order citations."""
    if db is None:
        return []
    base = symbol.split(".")[0]
    candidates = {symbol, base, f"{base}.BO", f"{base}.NS"}
    rows = db.execute(select(SEBICase).where(SEBICase.symbol.in_(candidates))).scalars().all()
    return [
        {
            "case_id": r.case_id,
            "order_reference": r.order_reference,
            "window_start": str(r.window_start),
            "window_end": str(r.window_end),
            "evidence_status": r.evidence_status,
            "verified": r.verified,
        }
        for r in rows
    ]


def load_score_payload_from_db(
    db: Session,
    symbol: str,
    threshold: float | None = None,
) -> dict[str, Any] | None:
    """Loads the latest precomputed AnomalyScore row and SEBI citations from the database."""
    row = db.execute(
        select(AnomalyScore)
        .where(AnomalyScore.symbol == symbol)
        .order_by(AnomalyScore.as_of_date.desc())
        .limit(1)
    ).scalar_one_or_none()
    if row is None:
        return None

    top_factors = [
        {"name": str(k), "value": round(float(v), 2)}
        for k, v in (row.top_contributors or {}).items()
    ]
    return {
        "symbol": row.symbol,
        "as_of_date": str(row.as_of_date),
        "score": round(float(row.score), 2),
        "model_version": row.model_version,
        "threshold": round(float(threshold), 2) if threshold is not None else None,
        "top_factors": top_factors,
        "feature_snapshot": row.feature_snapshot or {},
        "sebi_cases": fetch_sebi_citations(db, row.symbol),
    }


def build_explanation_graph(
    db: Session | None = None,
    llm_drafter: Callable[[dict[str, Any]], str | None] | None = None,
) -> Any:
    """Builds and compiles the LangGraph explanation state workflow."""

    def load_score_node(state: ExplanationState) -> ExplanationState:
        payload = state.get("payload")
        if not payload and db is not None:
            payload = load_score_payload_from_db(db, state["symbol"])
        if not payload:
            payload = {
                "symbol": state.get("symbol", "UNKNOWN"),
                "as_of_date": state.get("as_of_date", "N/A"),
                "score": 0.0,
                "top_factors": [],
                "feature_snapshot": {},
                "sebi_cases": [],
            }
        return {
            "payload": payload,
            "symbol": payload.get("symbol", state.get("symbol", "UNKNOWN")),
            "as_of_date": str(payload.get("as_of_date", state.get("as_of_date", "N/A"))),
        }

    def draft_explanation_node(state: ExplanationState) -> ExplanationState:
        payload = state["payload"]
        draft: str | None = None
        if llm_drafter is not None:
            draft = llm_drafter(payload)
        else:
            draft = _call_configured_llm(payload)

        if not draft:
            draft = build_template_explanation(payload)
        return {"draft_text": draft}

    def grounding_check_node(state: ExplanationState) -> ExplanationState:
        passed, errors = check_grounding(state.get("draft_text", ""), state["payload"])
        if not passed:
            logger.warning(f"Grounding check failed for {state.get('symbol')}: {errors}")
        return {
            "grounding_passed": passed,
            "grounding_errors": errors,
            "used_fallback": False,
        }

    def template_fallback_node(state: ExplanationState) -> ExplanationState:
        fallback = build_template_explanation(state["payload"])
        return {
            "draft_text": fallback,
            "used_fallback": True,
        }

    def attach_disclaimer_node(state: ExplanationState) -> ExplanationState:
        body = state.get("draft_text", "").strip()
        if REGULATORY_DISCLAIMER not in body:
            final_text = f"{body}\n\n{REGULATORY_DISCLAIMER}"
        else:
            final_text = body
        return {"final_text": final_text}

    def route_after_grounding(state: ExplanationState) -> str:
        return "attach_disclaimer" if state.get("grounding_passed") else "template_fallback"

    graph = StateGraph(ExplanationState)
    graph.add_node("load_score", load_score_node)
    graph.add_node("draft_explanation", draft_explanation_node)
    graph.add_node("grounding_check", grounding_check_node)
    graph.add_node("template_fallback", template_fallback_node)
    graph.add_node("attach_disclaimer", attach_disclaimer_node)

    graph.add_edge(START, "load_score")
    graph.add_edge("load_score", "draft_explanation")
    graph.add_edge("draft_explanation", "grounding_check")
    graph.add_conditional_edges(
        "grounding_check",
        route_after_grounding,
        {
            "attach_disclaimer": "attach_disclaimer",
            "template_fallback": "template_fallback",
        },
    )
    graph.add_edge("template_fallback", "attach_disclaimer")
    graph.add_edge("attach_disclaimer", END)

    return graph.compile()


def generate_grounded_explanation(
    payload: dict[str, Any],
    db: Session | None = None,
    llm_drafter: Callable[[dict[str, Any]], str | None] | None = None,
) -> dict[str, Any]:
    """Runs the LangGraph grounded explanation workflow for a stored score payload."""
    compiled = build_explanation_graph(db=db, llm_drafter=llm_drafter)
    result = compiled.invoke({
        "symbol": str(payload.get("symbol", "UNKNOWN")),
        "as_of_date": str(payload.get("as_of_date", "N/A")),
        "payload": payload,
    })
    return {
        "symbol": result["symbol"],
        "as_of_date": result["as_of_date"],
        "explanation": result["final_text"],
        "grounding_passed": bool(result.get("grounding_passed", False)),
        "grounding_errors": list(result.get("grounding_errors", [])),
        "used_fallback": bool(result.get("used_fallback", False)),
    }
