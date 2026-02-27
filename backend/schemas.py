from datetime import datetime
from typing import Any, List, Optional

from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: int
    filename: str
    content_type: str
    created_at: datetime

    class Config:
        from_attributes = True


class TicketCreate(BaseModel):
    title: str = Field(..., min_length=3, max_length=255)
    description: str = Field(..., min_length=10)


class TicketOut(BaseModel):
    id: int
    title: str
    description: str
    category: str
    priority: str
    summary: str
    suggested_response: str
    status: str
    created_at: datetime

    class Config:
        from_attributes = True


class TicketStats(BaseModel):
    total_open: int
    by_priority: dict[str, int]
    by_category: dict[str, int]


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(default=5, ge=1, le=10)


class RAGSource(BaseModel):
    document_id: Optional[int]
    filename: Optional[str]
    score: float
    chunk: str


class RAGQueryResponse(BaseModel):
    answer: str
    sources: List[RAGSource]
    used_context: str
    insufficient: bool = False


class AgentCommandRequest(BaseModel):
    command: str = Field(..., min_length=3)


class AgentCommandResponse(BaseModel):
    summary: str
    data: dict[str, Any]

