"""
Multimodal AI Analyzer — FastAPI REST Backend
==============================================
REST API surface:
  POST /api/v1/upload        → ingest image, classify document type, return session_id
  POST /api/v1/process       → trigger OCR + CV + LLM pipeline in background
  GET  /api/v1/infer/{id}    → real-time Server-Sent Events inference stream
  GET  /api/v1/result/{id}   → fetch final structured JSON output
  POST /api/v1/chat          → follow-up Q&A grounded on a session's result
  GET  /api/v1/tools         → list available tools in the workflow
  GET  /health               → service health + model dependency status

Pipeline flow (every model step runs on a local Ollama vision-language model):
  Image Upload
    → image_classifier  (zero-shot document type detection)
    → ocr_extractor     (full text transcription — skipped for photos)
    → visual_qa         (targeted structured field extraction + caption)
    → llm_reasoner      (validation, enrichment, insights)
    → json_formatter    (schema-validated JSON for downstream apps)
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
import asyncio
import json
import uuid
import time
from typing import AsyncGenerator, Literal, Optional

from agents.coordinator import CoordinatorAgent
from agents.vision_agent import VisionAgent
from agents.reasoning_agent import ReasoningAgent
from agents.report_agent import ReportAgent
from agents import llm
from agents.llm import LLMError
from state.redis_manager import RedisStateManager

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Multimodal AI Analyzer",
    description=(
        "Extracts structured data from images using OCR and computer vision. "
        "LLMs interpret extracted data and generate contextual insights. "
        "All output is validated JSON for downstream application integration."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

state_manager = RedisStateManager()


# ── Pydantic schemas (define the JSON contract for all endpoints) ─────────────

class UploadResponse(BaseModel):
    session_id: str
    filename: str
    file_size_bytes: int
    detected_type: str
    message: str

class ProcessRequest(BaseModel):
    session_id: str
    options: Optional[dict] = None

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    session_id: str
    messages: list[ChatMessage]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    """Service liveness + dependency status."""
    redis_ok = await state_manager.ping()
    ollama = await llm.status()
    return {
        "status": "healthy" if ollama["reachable"] and ollama["model_installed"] else "degraded",
        "version": "1.0.0",
        "llm": {
            "provider": "ollama (local, free)",
            "url": llm.base_url(),
            "model": llm.model_name(),
            **ollama,
        },
        "state_backend": "redis" if redis_ok else "in-memory fallback",
        "timestamp": time.time(),
    }


@app.get("/api/v1/tools", tags=["Tools"])
async def list_tools():
    """
    Enumerate every tool registered in the processing workflow.

    The coordinator agent dynamically selects which tools to invoke based on
    the image type — this endpoint exposes that registry for transparency.
    """
    model = f"{llm.model_name()} (Ollama, local)"
    return {
        "tools": [
            {
                "id": "image_classifier",
                "description": "Zero-shot image classification. Detects document type: receipt, invoice, product, document, or photo.",
                "model": model,
                "trigger": "Always — first step in every run",
                "output": "document_type, confidence, signals",
            },
            {
                "id": "ocr_extractor",
                "description": "Full transcription of all visible printed text, preserving line order.",
                "model": model,
                "trigger": "Text-bearing images (receipts, invoices, products, documents) — skipped for photos",
                "output": "raw_text (string)",
            },
            {
                "id": "visual_qa",
                "description": "Answers targeted field-extraction questions against the image in one schema-constrained call, plus a one-sentence caption.",
                "model": model,
                "trigger": "Always — structured field extraction",
                "output": "entities dict (field → value), caption",
            },
            {
                "id": "llm_reasoner",
                "description": "Rule-based validation plus LLM enrichment and insight generation. Normalises formats, infers missing fields, corrects misreads, writes a summary.",
                "model": model,
                "trigger": "After OCR + VQA — interprets and enriches raw extraction",
                "output": "enriched_entities, validations, enrichments, llm_insights",
            },
            {
                "id": "json_formatter",
                "description": "Merges all tool outputs into a validated, schema-consistent JSON object ready for downstream consumption.",
                "model": "Rule-based template engine (internal)",
                "trigger": "Final step — always runs",
                "output": "Full structured JSON result",
            },
        ]
    }


@app.post("/api/v1/upload", tags=["Processing"])
async def upload_image(file: UploadFile = File(...)):
    """
    **Step 1 — Ingest image and detect document type.**

    Validates the upload, runs zero-shot classification (local vision LLM) to
    detect document type, and creates a processing session.

    Returns a `session_id` — pass it to `POST /api/v1/process` to start extraction.

    Accepted: JPEG, PNG, WEBP, BMP (max 10 MB)
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, f"Expected an image file, received '{file.content_type}'.")

    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(413, "File exceeds 10 MB limit.")

    session_id = str(uuid.uuid4())

    try:
        image_b64 = llm.prepare_image(image_bytes)
        coordinator = CoordinatorAgent()
        classification = await coordinator.classify_image(image_b64, file.filename or "upload")
    except LLMError as exc:
        raise HTTPException(502, f"Classification failed: {exc}")
    detected_type = classification["type"]

    await state_manager.set_state(session_id, {
        "status": "uploaded",
        "filename": file.filename,
        "content_type": file.content_type,
        "file_size": len(image_bytes),
        "image_b64": image_b64,   # normalised, downsized PNG used by every model step
        "detected_type": detected_type,
        "classification_meta": classification,
        "pipeline_steps": [],
        "ocr_text": None,
        "vision_output": None,
        "reasoning_output": None,
        "structured_output": None,
        "error": None,
        "created_at": time.time(),
    })

    return {
        "session_id": session_id,
        "filename": file.filename,
        "file_size_bytes": len(image_bytes),
        "detected_type": detected_type,
        "classification_confidence": classification.get("confidence"),
        "message": f"Uploaded and classified as '{detected_type}'. POST /api/v1/process to begin extraction.",
    }


@app.post("/api/v1/process", tags=["Processing"])
async def process_image(req: ProcessRequest, background_tasks: BackgroundTasks):
    """
    **Step 2 — Launch tool-augmented extraction pipeline.**

    Triggers the full pipeline asynchronously:
    1. OCR — full text transcription (skipped for photos)
    2. VQA — structured field extraction via targeted questions
    3. LLM — validation, enrichment, contextual insights
    4. JSON formatter — schema-validated output

    Returns immediately. Stream live progress via `GET /api/v1/infer/{session_id}`.
    Fetch final JSON at `GET /api/v1/result/{session_id}`.
    """
    session = await state_manager.get_state(req.session_id)
    if not session:
        raise HTTPException(404, "Session not found. Upload an image first via POST /api/v1/upload.")
    if session["status"] in ("queued", "running"):
        raise HTTPException(409, "Pipeline already running for this session.")
    if session["status"] == "complete":
        raise HTTPException(409, "Pipeline already completed. Fetch result via GET /api/v1/result/{session_id}.")

    await state_manager.update_state(req.session_id, {"status": "queued", "pipeline_steps": [], "error": None})
    background_tasks.add_task(run_pipeline, req.session_id)

    return {
        "session_id": req.session_id,
        "status": "queued",
        "pipeline": session["classification_meta"]["tool_chain"],
        "stream_url": f"GET /api/v1/infer/{req.session_id}",
        "result_url": f"GET /api/v1/result/{req.session_id}",
    }


@app.get("/api/v1/infer/{session_id}", tags=["Inference"])
async def realtime_inference_stream(session_id: str):
    """
    **Real-time SSE inference stream.**

    Streams live tool-by-tool progress as the pipeline executes.
    Connect with the browser's native `EventSource` or any SSE client.

    Event types:
    - `step`     — a tool completed: `{tool, status, message, output_preview}`
    - `complete` — pipeline finished: `{result}` — full structured JSON
    - `error`    — pipeline failed: `{message}`
    """
    async def stream() -> AsyncGenerator[str, None]:
        last = 0
        deadline = time.time() + 900   # local inference is slow; the pipeline itself fails fast on errors

        while time.time() < deadline:
            session = await state_manager.get_state(session_id)
            if not session:
                yield f"data: {json.dumps({'type': 'error', 'message': 'Session not found'})}\n\n"
                return

            steps = session.get("pipeline_steps", [])
            for step in steps[last:]:
                yield f"data: {json.dumps({'type': 'step', 'step': step})}\n\n"
            last = len(steps)

            if session["status"] == "complete":
                yield f"data: {json.dumps({'type': 'complete', 'result': session['structured_output']})}\n\n"
                return
            if session["status"] == "error":
                yield f"data: {json.dumps({'type': 'error', 'message': session.get('error', 'Unknown')})}\n\n"
                return

            await asyncio.sleep(0.4)

        yield f"data: {json.dumps({'type': 'error', 'message': 'Inference timeout'})}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/v1/result/{session_id}", tags=["Inference"])
async def get_structured_result(session_id: str):
    """
    **Fetch final structured JSON output.**

    Returns the validated JSON document produced by the pipeline.
    Ready for downstream consumption by ERP, expense, or database systems.

    Schema:
    - `metadata`        — session info, model provenance, confidence score
    - `structured_data` — type-specific field extraction (amounts, dates, entities)
    - `ocr_text`        — raw text from TrOCR
    - `llm_insights`    — LLM-generated contextual summary and enrichments
    - `validations`     — data quality checks (math consistency, format checks)
    - `enrichments`     — inferred / corrected fields applied by the LLM
    """
    session = await state_manager.get_state(session_id)
    if not session:
        raise HTTPException(404, "Session not found.")
    if session["status"] != "complete":
        return JSONResponse(status_code=202, content={
            "status": session["status"],
            "message": "Processing not yet complete. Poll or use SSE stream.",
            "session_id": session_id,
        })
    return session["structured_output"]


@app.delete("/api/v1/session/{session_id}", tags=["System"])
async def delete_session(session_id: str):
    """Delete session state and free cache."""
    await state_manager.delete_session(session_id)
    return {"deleted": True, "session_id": session_id}


# ── Chat ──────────────────────────────────────────────────────────────────────

@app.post("/api/v1/chat", tags=["Inference"])
async def chat(req: ChatRequest):
    """
    **Follow-up Q&A grounded on a completed extraction result.**

    Send the conversation so far (oldest first). Leading assistant messages
    (e.g. a UI greeting) are dropped so the conversation starts with the user.
    """
    session = await state_manager.get_state(req.session_id)
    if not session:
        raise HTTPException(404, "Session not found or expired. Re-analyze the image.")
    result = session.get("structured_output")
    if not result:
        raise HTTPException(409, "Analysis is not complete yet.")

    messages = [m.model_dump() for m in req.messages]
    while messages and messages[0]["role"] != "user":
        messages.pop(0)
    if not messages or messages[-1]["role"] != "user":
        raise HTTPException(400, "The last message must be from the user.")

    context = json.dumps({
        "image_type":      result["metadata"].get("image_type"),
        "confidence":      result["metadata"].get("confidence"),
        "structured_data": result.get("structured_data"),
        "ocr_text":        (result.get("ocr_text") or "")[:3000],
        "summary":         result["llm_insights"].get("summary"),
        "insights":        result["llm_insights"].get("insights"),
        "validations":     result.get("validations"),
    }, indent=2)
    system = (
        "You are an expert document analyst assistant. The user has just analyzed an image. "
        f"Here is the full structured extraction result:\n\n{context}\n\n"
        "Answer questions about this document concisely and precisely. "
        "If asked about values not in the data, say so clearly."
    )

    try:
        reply = await llm.chat_call(system, messages[-20:])
    except LLMError as exc:
        raise HTTPException(502, str(exc))
    return {"reply": reply.strip() or "Sorry, I couldn't generate a response."}


# ── Pipeline Orchestrator ─────────────────────────────────────────────────────

async def run_pipeline(session_id: str):
    """
    Tool-augmented workflow: runs the tool chain chosen by the coordinator.
    Each tool result is persisted to state so the SSE stream can emit it immediately.
    Any model failure stops the pipeline with a visible error.
    """
    async def log_step(tool: str, status: str, message: str, preview: dict = None):
        session = await state_manager.get_state(session_id)
        if session is None:
            return
        session["pipeline_steps"].append({
            "tool": tool,
            "status": status,
            "message": message,
            "output_preview": preview or {},
            "timestamp": round(time.time(), 3),
        })
        await state_manager.set_state(session_id, session)

    model = llm.model_name()
    try:
        session = await state_manager.get_state(session_id)
        await state_manager.update_state(session_id, {"status": "running"})

        image_b64 = session["image_b64"]
        filename = session["filename"] or "upload"
        image_type = session["detected_type"]
        classification = session["classification_meta"]
        tool_chain = classification["tool_chain"]

        # Tool 1: Image Classifier — already ran at upload, log result
        await log_step("image_classifier", "done",
            f"Document type: '{image_type}' (confidence: {classification.get('confidence', 'medium')})",
            {"image_type": image_type, "reason": classification.get("reason", "")[:80]})

        vision = VisionAgent()

        # Tool 2: OCR Extractor (skipped for photos)
        ocr_text = ""
        if "ocr_extractor" in tool_chain:
            await log_step("ocr_extractor", "running", f"Transcribing visible text via {model}...")
            ocr_text = await vision.run_ocr(image_b64)
            await state_manager.update_state(session_id, {"ocr_text": ocr_text})
            await log_step("ocr_extractor", "done",
                f"OCR extracted {len(ocr_text.split())} words",
                {"word_count": len(ocr_text.split()), "preview": ocr_text[:100]})

        # Tool 3: Visual QA
        q_count = len(vision.get_questions(image_type))
        await log_step("visual_qa", "running",
            f"Answering {q_count} targeted field questions via {model}...")
        extraction = await vision.extract_fields(image_b64, image_type, ocr_text)
        entities = extraction.get("entities", {})
        found = sum(1 for v in entities.values() if v is not None)
        await state_manager.update_state(session_id, {"vision_output": extraction})
        await log_step("visual_qa", "done",
            f"Extracted {found}/{len(entities)} fields from image",
            {"caption": extraction.get("caption", "")[:80], "fields": list(entities.keys())})

        # Tool 4: LLM Reasoner
        await log_step("llm_reasoner", "running",
            f"{model} validating data, filling gaps, generating contextual insights...")
        current = await state_manager.get_state(session_id)
        reasoning = ReasoningAgent()
        reasoning_result = await reasoning.validate_and_enrich(extraction, image_type, current)
        await state_manager.update_state(session_id, {"reasoning_output": reasoning_result})
        await log_step("llm_reasoner", "done",
            f"Confidence: {reasoning_result.get('confidence_score', 'N/A')} | "
            f"{len(reasoning_result.get('validations', []))} checks | "
            f"{len(reasoning_result.get('enrichments', []))} enrichments",
            {
                "confidence": reasoning_result.get("confidence_score"),
                "validations": len(reasoning_result.get("validations", [])),
                "enrichments": len(reasoning_result.get("enrichments", [])),
            })

        # Tool 5: JSON Formatter
        await log_step("json_formatter", "running", "Structuring all outputs into validated JSON schema...")
        report = ReportAgent()
        structured_output = await report.generate_structured_output(
            image_type=image_type,
            vision_output=extraction,
            reasoning_output=reasoning_result,
            ocr_text=ocr_text,
            filename=filename,
            session_id=session_id,
        )
        await log_step("json_formatter", "done",
            f"JSON output ready — {len(structured_output.get('structured_data', {}))} structured fields",
            {"fields": list(structured_output.get("structured_data", {}).keys())})

        await state_manager.update_state(session_id, {
            "status": "complete",
            "structured_output": structured_output,
        })

    except Exception as exc:
        import traceback
        print(traceback.format_exc())
        message = str(exc) if isinstance(exc, LLMError) else f"{type(exc).__name__}: {exc}"
        await log_step("system", "error", f"Pipeline failed: {message}")
        await state_manager.update_state(session_id, {"status": "error", "error": message})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
