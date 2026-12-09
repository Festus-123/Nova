"""
FastAPI HTTP & WebSocket endpoints for Nebula QA Suite.
"""

import hmac
import logging
import os
import uuid
from typing import Mapping, Optional

from fastapi import APIRouter, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect

from .agents import extract_origin
from .config import QA_SETTINGS, QASettings
from .doc_ingestion import extract_text_from_bytes, fetch_text_from_url
from .orchestrator import QAOrchestrator
from .protocol import DocIngestResponse, DocUrlRequest

logger = logging.getLogger("nebula.qa_suite")

router = APIRouter(tags=["qa-suite"])

_orchestrator: Optional[QAOrchestrator] = None


def get_qa_orchestrator() -> QAOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        settings = QASettings.from_env()
        _orchestrator = QAOrchestrator(settings=settings)
    return _orchestrator


def _extract_presented_token(headers: Mapping[str, str], query_token: Optional[str] = None) -> str:
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    api_key = headers.get("x-api-key")
    if api_key:
        return api_key.strip()
    return (query_token or "").strip()


def _require_http_auth(request: Request) -> None:
    expected = os.environ.get("NEBULA_API_KEY", "")
    if not expected:
        raise HTTPException(status_code=503, detail="QA Suite auth is not configured (NEBULA_API_KEY missing).")
    presented = _extract_presented_token(request.headers)
    if not hmac.compare_digest(presented.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")


def _check_ws_auth(websocket: WebSocket) -> bool:
    expected = os.environ.get("NEBULA_API_KEY", "")
    if not expected:
        return False
    presented = _extract_presented_token(
        websocket.headers, websocket.query_params.get("token")
    )
    return hmac.compare_digest(presented.encode(), expected.encode())


@router.post("/qa/docs", response_model=DocIngestResponse)
async def ingest_qa_document(request: Request):
    """
    Ingest a local uploaded file (multipart `file`) or URL (`{"url": "..."}`)
    into Nebula's isolated `qa_documents` store.
    """
    _require_http_auth(request)
    orchestrator = get_qa_orchestrator()
    content_type = (request.headers.get("content-type") or "").lower()

    title = ""
    source = ""
    app_origin = "global"
    raw_text = ""

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if not isinstance(upload, UploadFile) and not hasattr(upload, "read"):
            raise HTTPException(status_code=422, detail="Multipart request must include a 'file' field.")
        data = await upload.read()  # type: ignore[union-attr]
        if len(data) > QA_SETTINGS.max_doc_bytes:
            raise HTTPException(status_code=413, detail="Uploaded document exceeds maximum allowed size.")
        title = getattr(upload, "filename", None) or "uploaded-doc"
        source = f"upload:{title}"
        app_origin = str(form.get("appOrigin") or "global")
        raw_text = extract_text_from_bytes(title, data)
    else:
        try:
            body = await request.json()
            req = DocUrlRequest.model_validate(body)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid JSON document request: {exc}") from exc
        if "docs.google.com/spreadsheets/" in req.url:
            raise HTTPException(
                status_code=422,
                detail="Google Spreadsheet URLs cannot be ingested with /doc. Use /sheet sync and /run instead.",
            )
        title = req.title or ""
        source = req.url
        app_origin = req.appOrigin or extract_origin(req.url)
        try:
            fetched_title, raw_text = await fetch_text_from_url(req.url)
            title = title or fetched_title
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not fetch document URL: {exc}") from exc

    if not raw_text.strip():
        raise HTTPException(status_code=422, detail="Document contained no readable text.")

    try:
        extracted = await orchestrator.agents.ingest_document(title=title, text=raw_text)
    except Exception as exc:
        logger.exception("Document ingestion LLM call failed")
        raise HTTPException(
            status_code=502,
            detail=f"Document ingestion LLM failed ({type(exc).__name__}): {exc}",
        ) from exc
    doc_id = f"doc-{uuid.uuid4().hex[:8]}"
    saved = orchestrator.db.save_document(
        doc_id=doc_id,
        title=title,
        source=source,
        app_origin=app_origin,
        summary=extracted.summary,
        rules=extracted.rules,
        edge_cases=extracted.edge_cases,
        exploratory_goals=extracted.exploratory_goals,
        raw_excerpt=raw_text,
    )
    return DocIngestResponse(
        docId=saved["docId"],
        title=saved["title"],
        summary=saved["summary"],
        rules=saved["rules"],
        edgeCases=saved["edgeCases"],
        exploratoryGoals=saved["exploratoryGoals"],
    )


@router.get("/qa/docs")
async def list_qa_documents(request: Request, limit: int = Query(20, ge=1, le=100)):
    _require_http_auth(request)
    orchestrator = get_qa_orchestrator()
    return {"documents": orchestrator.db.list_documents(limit=limit)}


@router.get("/qa/runs/{run_id}")
async def get_qa_run(request: Request, run_id: str):
    _require_http_auth(request)
    orchestrator = get_qa_orchestrator()
    run = orchestrator.db.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return run


@router.get("/qa/memory")
async def get_qa_app_memory(
    request: Request,
    app_origin: str = Query("global"),
    limit: int = Query(25, ge=1, le=100),
):
    _require_http_auth(request)
    orchestrator = get_qa_orchestrator()
    return {"appOrigin": app_origin, "memories": orchestrator.db.get_app_memories(app_origin, limit=limit)}


@router.websocket("/qa-worker")
async def qa_worker_websocket(websocket: WebSocket):
    if not _check_ws_auth(websocket):
        await websocket.close(code=1008, reason="Unauthorized or auth not configured")
        return

    worker_id = (websocket.query_params.get("workerId") or f"worker-{uuid.uuid4().hex[:6]}").strip()
    await websocket.accept()

    orchestrator = get_qa_orchestrator()

    async def send_json(payload: dict) -> None:
        await websocket.send_json(payload)

    session = orchestrator.register_session(worker_id, send_json)
    logger.info("QA worker connected: worker_id=%s", worker_id)

    try:
        while True:
            raw = await websocket.receive_json()
            if not isinstance(raw, dict):
                continue
            try:
                await orchestrator.handle_raw_message(session, raw)
            except Exception as msg_exc:
                logger.exception(
                    "Error handling QA WS message type=%s for worker_id=%s",
                    raw.get("type"),
                    worker_id,
                )
                await send_json(
                    {
                        "type": "LOG_STREAM",
                        "runId": session.active_run.run_id if session.active_run else None,
                        "level": "ERROR",
                        "message": f"Nebula error ({type(msg_exc).__name__}): {msg_exc}",
                    }
                )
    except WebSocketDisconnect:
        logger.info("QA worker disconnected: worker_id=%s", worker_id)
    except Exception as exc:
        logger.exception("QA worker WS error for worker_id=%s: %s", worker_id, exc)
    finally:
        orchestrator.unregister_session(worker_id)
