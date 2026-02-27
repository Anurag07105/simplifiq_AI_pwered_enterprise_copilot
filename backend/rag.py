from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import google.generativeai as genai
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pypdf import PdfReader
from sqlalchemy.orm import Session

from pinecone.grpc import PineconeGRPC

from .config import get_settings
from .database import get_db
from .models import AILog, Document
from .schemas import RAGQueryRequest, RAGQueryResponse, RAGSource


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/rag", tags=["rag"])


def _get_genai_client():
    settings = get_settings()
    if not settings.gemini_api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured.")
    genai.configure(api_key=settings.gemini_api_key)
    return settings


def _get_pinecone_index():
    settings = get_settings()
    if not settings.pinecone_api_key or not settings.pinecone_index_host:
        raise HTTPException(
            status_code=500,
            detail="Pinecone configuration missing. Set PINECONE_API_KEY and PINECONE_INDEX_HOST.",
        )
    # Pinecone expects host without scheme (e.g. index-xxx.svc.region.pinecone.io)
    host = settings.pinecone_index_host
    if host.startswith("https://"):
        host = host[len("https://") :].strip()
    elif host.startswith("http://"):
        host = host[len("http://") :].strip()
    pc = PineconeGRPC(api_key=settings.pinecone_api_key)
    index = pc.Index(host=host)
    return index, settings


def _chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    chunks: List[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
        if start < 0:
            break
    return chunks


def _extract_text_from_upload(upload: UploadFile) -> str:
    if upload.content_type == "application/pdf" or upload.filename.lower().endswith(".pdf"):
        reader = PdfReader(upload.file)
        pages_text = []
        for page in reader.pages:
            pages_text.append(page.extract_text() or "")
        return "\n\n".join(pages_text)
    else:
        # Assume text-like file
        raw = upload.file.read()
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("latin-1", errors="ignore")


def _embed_texts(texts: List[str], task_type: str) -> List[List[float]]:
    settings = _get_genai_client()
    # task_type only supported for models/embedding-001; omit for text-embedding-004
    use_task_type = "embedding-001" in (settings.gemini_embedding_model or "")
    try:
        vectors: List[List[float]] = []
        for t in texts:
            kwargs: dict = {"model": settings.gemini_embedding_model, "content": t}
            if use_task_type:
                kwargs["task_type"] = task_type
            res = genai.embed_content(**kwargs)
            vectors.append(res["embedding"])
        return vectors
    except Exception as exc:  # noqa: BLE001
        logger.exception("Embedding call failed")
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {exc}") from exc


def _log_ai_event(
    db: Session,
    event_type: str,
    request_payload: Optional[str] = None,
    response_snippet: Optional[str] = None,
    similarity_info: Optional[str] = None,
    error: Optional[str] = None,
) -> None:
    log_entry = AILog(
        event_type=event_type,
        request_payload=request_payload,
        response_snippet=response_snippet,
        similarity_info=similarity_info,
        error=error,
    )
    db.add(log_entry)
    db.commit()


@router.post("/upload", response_model=RAGSource)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """
    Upload a document, chunk it, embed the chunks, and store in Pinecone.
    Returns basic info about the first stored chunk for confirmation.
    """
    try:
        text = _extract_text_from_upload(file)
        if not text.strip():
            raise HTTPException(status_code=400, detail="Uploaded document appears to be empty.")

        chunks = _chunk_text(text)
        if not chunks:
            raise HTTPException(status_code=400, detail="No content chunks extracted from document.")

        # Persist document metadata in DB
        document = Document(filename=file.filename, content_type=file.content_type or "text/plain")
        db.add(document)
        db.commit()
        db.refresh(document)

        vectors = _embed_texts(chunks, task_type="retrieval_document")
        index, settings = _get_pinecone_index()

        vectors_payload = []
        for i, (chunk, vec) in enumerate(zip(chunks, vectors, strict=False)):
            vectors_payload.append(
                {
                    "id": f"doc-{document.id}-chunk-{i}",
                    "values": vec,
                    "metadata": {
                        "document_id": document.id,
                        "filename": document.filename,
                        "chunk_index": i,
                        "text": chunk,
                    },
                }
            )

        # Upsert into Pinecone
        index.upsert(vectors=vectors_payload, namespace=settings.pinecone_namespace)

        # Log a short event for observability
        _log_ai_event(
            db=db,
            event_type="rag-upload",
            request_payload=f"filename={document.filename}, chunks={len(chunks)}",
            response_snippet=f"stored_vectors={len(vectors_payload)}",
        )

        first_chunk = chunks[0]
        return RAGSource(
            document_id=document.id,
            filename=document.filename,
            score=1.0,
            chunk=first_chunk[:500],
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Document upload failed")
        _log_ai_event(
            db=db,
            event_type="rag-upload",
            error=str(exc),
        )
        raise HTTPException(status_code=500, detail=f"Document upload failed: {exc}") from exc


def _build_context_and_sources(
    matches,
) -> Tuple[str, List[RAGSource], List[Tuple[str, float]]]:
    """
    Build a context string for RAG and RAGSource metadata from Pinecone matches.
    """
    context_parts: List[str] = []
    sources: List[RAGSource] = []
    similarity_info: List[Tuple[str, float]] = []

    for match in matches:
        metadata = match.metadata or {}
        text = metadata.get("text", "")
        document_id = metadata.get("document_id")
        filename = metadata.get("filename")
        score = float(match.score) if getattr(match, "score", None) is not None else 0.0

        context_parts.append(f"Source (doc={filename}, id={document_id}, score={score:.3f}):\n{text}")
        sources.append(
            RAGSource(
                document_id=document_id,
                filename=filename,
                score=score,
                chunk=text[:5000],
            )
        )
        similarity_info.append((str(document_id), score))

    context = "\n\n---\n\n".join(context_parts)
    return context, sources, similarity_info


@router.post("/query", response_model=RAGQueryResponse)
async def query_rag(
    payload: RAGQueryRequest,
    db: Session = Depends(get_db),
):
    """
    Answer a question using RAG over uploaded documents.
    Applies similarity thresholding and prompt guardrails to reduce hallucinations.
    """
    settings = get_settings()
    try:
        # Embed query
        query_vec = _embed_texts([payload.question], task_type="retrieval_query")[0]

        index, settings = _get_pinecone_index()
        search_response = index.query(
            vector=query_vec,
            top_k=payload.top_k,
            include_metadata=True,
            namespace=settings.pinecone_namespace,
        )

        matches = getattr(search_response, "matches", None) or []
        if not matches:
            _log_ai_event(
                db=db,
                event_type="rag-query",
                request_payload=payload.question,
                response_snippet="no matches",
            )
            return RAGQueryResponse(
                answer="Insufficient information. I could not find any relevant content in the knowledge base.",
                sources=[],
                used_context="",
                insufficient=True,
            )

        context, sources, similarity_info = _build_context_and_sources(matches)

        top_score = similarity_info[0][1] if similarity_info else 0.0
        if top_score < settings.similarity_threshold:
            _log_ai_event(
                db=db,
                event_type="rag-query",
                request_payload=payload.question,
                response_snippet="below-threshold",
                similarity_info=str(similarity_info),
            )
            return RAGQueryResponse(
                answer="Insufficient information. The retrieved content is not similar enough to answer confidently.",
                sources=sources,
                used_context=context,
                insufficient=True,
            )

        # Generate answer using Gemini with strict guardrails
        _get_genai_client()
        model = genai.GenerativeModel(settings.gemini_model_name)
        guardrail_prompt = (
            "You are an internal enterprise assistant.\n"
            "You MUST answer ONLY using the information in the provided context.\n"
            "If the answer is not in the context, reply exactly with: 'Insufficient information.'\n"
        )
        full_prompt = f"{guardrail_prompt}\n\nContext:\n{context}\n\nQuestion:\n{payload.question}"

        response = model.generate_content(full_prompt)
        answer_text = response.text.strip() if getattr(response, "text", None) else ""

        if not answer_text:
            answer_text = "Insufficient information."
            insufficient = True
        else:
            insufficient = answer_text.strip().lower().startswith("insufficient information")

        _log_ai_event(
            db=db,
            event_type="rag-query",
            request_payload=payload.question,
            response_snippet=answer_text[:500],
            similarity_info=str(similarity_info),
        )

        return RAGQueryResponse(
            answer=answer_text,
            sources=sources,
            used_context=context,
            insufficient=insufficient,
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("RAG query failed")
        _log_ai_event(
            db=db,
            event_type="rag-query",
            request_payload=payload.question,
            error=str(exc),
        )
        raise HTTPException(status_code=500, detail=f"RAG query failed: {exc}") from exc

