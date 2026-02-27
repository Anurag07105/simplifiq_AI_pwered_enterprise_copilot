from __future__ import annotations

from datetime import datetime, timedelta
import json
import logging

import google.generativeai as genai
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from .config import get_settings
from .database import get_db
from .models import AILog, Ticket
from .schemas import AgentCommandRequest, AgentCommandResponse


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/agent", tags=["agent"])


def _ensure_genai():
    settings = get_settings()
    if not settings.gemini_api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured.")
    genai.configure(api_key=settings.gemini_api_key)
    return settings


def _log_agent_event(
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


@router.post("/command", response_model=AgentCommandResponse)
def run_agent_command(
    payload: AgentCommandRequest,
    db: Session = Depends(get_db),
):
    """
    Simple agent-style endpoint that currently supports:
    - Generate weekly high-priority ticket summary
    and similar phrasings.
    """
    command_text = payload.command.lower()
    _ensure_genai()
    settings = get_settings()

    try:
        if "weekly" in command_text and "high-priority" in command_text or (
            "weekly" in command_text and "high priority" in command_text
        ):
            # Tool: fetch tickets
            one_week_ago = datetime.utcnow() - timedelta(days=7)
            tickets = (
                db.query(Ticket)
                .filter(
                    Ticket.created_at >= one_week_ago,
                    Ticket.priority.in_(["High", "Critical"]),
                )
                .order_by(Ticket.created_at.asc())
                .all()
            )

            ticket_summaries = [
                {
                    "id": t.id,
                    "title": t.title,
                    "category": t.category,
                    "priority": t.priority,
                    "status": t.status,
                    "created_at": t.created_at.isoformat(),
                    "summary": t.summary,
                }
                for t in tickets
            ]

            # Basic stats
            total = len(tickets)
            by_category: dict[str, int] = {}
            for t in tickets:
                by_category[t.category] = by_category.get(t.category, 0) + 1

            # Ask Gemini to generate a narrative summary
            model = genai.GenerativeModel(settings.gemini_model_name)
            prompt = (
                "You are an operations reporting assistant. Given the list of high-priority tickets "
                "for the past week, generate a concise, executive-friendly summary.\n"
                "Highlight:\n"
                "- total number of high/critical tickets\n"
                "- key categories and notable patterns\n"
                "- any obvious risks or bottlenecks.\n\n"
                f"Tickets JSON:\n{json.dumps(ticket_summaries, ensure_ascii=False)}"
            )

            response = model.generate_content(prompt)
            summary_text = response.text.strip() if getattr(response, "text", None) else ""
            if not summary_text:
                summary_text = (
                    f"There were {total} high/critical tickets in the last week. "
                    "Review the detailed list in the dashboard for more information."
                )

            data = {
                "total_high_critical": total,
                "by_category": by_category,
                "tickets": ticket_summaries,
            }

            _log_agent_event(
                db,
                event_type="agent-weekly-summary",
                request_payload=payload.command,
                response_snippet=summary_text[:500],
            )
            return AgentCommandResponse(summary=summary_text, data=data)

        # Fallback for unsupported intents
        _log_agent_event(
            db,
            event_type="agent-unsupported-command",
            request_payload=payload.command,
            response_snippet="unsupported",
        )
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported command. Try: 'Generate weekly high-priority ticket summary.' "
                "Additional intents can be implemented in the agent layer."
            ),
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Agent command failed")
        _log_agent_event(
            db,
            event_type="agent-error",
            request_payload=payload.command,
            error=str(exc),
        )
        raise HTTPException(status_code=500, detail=f"Agent command failed: {exc}") from exc

