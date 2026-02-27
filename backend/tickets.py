from __future__ import annotations

import json
import logging
from collections import Counter

import google.generativeai as genai
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from .config import get_settings
from .database import get_db
from .models import AILog, Ticket
from .schemas import TicketCreate, TicketOut, TicketStats


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/tickets", tags=["tickets"])


def _ensure_genai_configured():
    settings = get_settings()
    if not settings.gemini_api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured.")
    genai.configure(api_key=settings.gemini_api_key)
    return settings


def _log_ticket_event(
    db: Session,
    event_type: str,
    request_payload: str | None = None,
    response_snippet: str | None = None,
    error: str | None = None,
) -> None:
    log_entry = AILog(
        event_type=event_type,
        request_payload=request_payload,
        response_snippet=response_snippet,
        error=error,
    )
    db.add(log_entry)
    db.commit()


def _classify_ticket_with_gemini(title: str, description: str) -> dict:
    """
    Ask Gemini to classify a ticket and return structured data.
    Falls back to sensible defaults if anything goes wrong.
    """
    _ensure_genai_configured()
    settings = get_settings()
    model = genai.GenerativeModel(settings.gemini_model_name)

    prompt = (
        "You are an operations triage assistant. Given a support ticket, respond with a STRICT JSON "
        "object with the following keys only: category, priority, summary, suggested_response.\n"
        "- category must be one of: IT, HR, Finance, Infrastructure, General.\n"
        "- priority must be one of: Low, Medium, High, Critical.\n"
        "- summary is a concise one-sentence summary.\n"
        "- suggested_response is a short, professional reply template.\n\n"
        f"Title: {title}\nDescription: {description}\n\nJSON:"
    )

    try:
        response = model.generate_content(prompt)
        raw_text = response.text.strip() if getattr(response, "text", None) else ""
        # Attempt to locate JSON in the response
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start != -1 and end != -1 and end > start:
            json_str = raw_text[start : end + 1]
        else:
            json_str = raw_text

        data = json.loads(json_str)
        category = data.get("category", "General")
        priority = data.get("priority", "Medium")
        summary = data.get("summary") or title
        suggested_response = data.get("suggested_response") or (
            "We have received your ticket and are investigating the issue."
        )
        return {
            "category": category,
            "priority": priority,
            "summary": summary,
            "suggested_response": suggested_response,
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("Ticket classification with Gemini failed")
        # Fallback classification
        short_desc = (description or "")[:140]
        return {
            "category": "General",
            "priority": "Medium",
            "summary": title if title else short_desc,
            "suggested_response": (
                "We have received your ticket and are investigating the issue. "
                "This is an automated fallback classification."
            ),
            "error": str(exc),
        }


@router.post("", response_model=TicketOut)
def create_ticket(
    payload: TicketCreate,
    db: Session = Depends(get_db),
):
    """
    Create a support/operations ticket and classify it using Gemini.
    """
    classification = _classify_ticket_with_gemini(payload.title, payload.description)

    ticket = Ticket(
        title=payload.title,
        description=payload.description,
        category=classification.get("category", "General"),
        priority=classification.get("priority", "Medium"),
        summary=classification.get("summary", payload.title),
        suggested_response=classification.get(
            "suggested_response",
            "We have received your ticket and are investigating the issue.",
        ),
    )

    db.add(ticket)
    db.commit()
    db.refresh(ticket)

    error = classification.get("error")
    _log_ticket_event(
        db,
        event_type="ticket-created",
        request_payload=json.dumps(payload.dict(), ensure_ascii=False),
        response_snippet=classification.get("summary", "")[:200],
        error=error,
    )

    return ticket


@router.get("", response_model=list[TicketOut])
def list_tickets(
    status: str | None = None,
    db: Session = Depends(get_db),
):
    """
    List tickets, optionally filtered by status.
    """
    query = db.query(Ticket)
    if status:
        query = query.filter(Ticket.status == status)
    query = query.order_by(Ticket.created_at.desc())
    return query.all()


@router.get("/stats", response_model=TicketStats)
def ticket_stats(
    db: Session = Depends(get_db),
):
    """
    Compute simple statistics for dashboard visualisation.
    """
    total_open = db.query(func.count(Ticket.id)).filter(Ticket.status == "open").scalar() or 0

    priorities = db.query(Ticket.priority, func.count(Ticket.id)).group_by(Ticket.priority).all()
    categories = db.query(Ticket.category, func.count(Ticket.id)).group_by(Ticket.category).all()

    by_priority = {priority: count for priority, count in priorities}
    by_category = {category: count for category, count in categories}

    # Ensure keys exist so the dashboard is predictable
    for key in ["Low", "Medium", "High", "Critical"]:
        by_priority.setdefault(key, 0)

    _log_ticket_event(
        db,
        event_type="ticket-stats",
        response_snippet=f"open={total_open}, priorities={by_priority}, categories={by_category}",
    )

    return TicketStats(total_open=total_open, by_priority=by_priority, by_category=by_category)

