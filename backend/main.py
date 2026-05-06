"""
Multimodal AI Analyzer — FastAPI REST Backend
==============================================
REST API surface:
  POST /api/v1/upload        → ingest image, classify document type, return session_id
  POST /api/v1/process       → trigger OCR + CV + LLM pipeline in background
  GET  /api/v1/infer/{id}    → real-time Server-Sent Events inference stream
  GET  /api/v1/result/{id}   → fetch final structured JSON output
  GET  /api/v1/tools         → list available tools in the workflow
  GET  /health               → service health + model dependency status

Pipeline flow:
  Image Upload
    → image_classifier  (CLIP — zero-shot document type detection)
    → ocr_extractor     (TrOCR — raw text from image regions)
    → visual_qa         (BLIP-2 — targeted structured field extraction)
    → llm_reasoner      (Mistral-7B — validation, enrichment, insights)
    → json_formatter    (schema-validated JSON for downstream apps)
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
import asyncio
import json
import uuid
import base64
import time
from typing import AsyncGenerator, Optional

from agents.coordinator import CoordinatorAgent
from agents.vision_agent import VisionAgent
from agents.reasoning_agent import ReasoningAgent
from agents.report_agent import ReportAgent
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
    options: Optional[dict] = {}


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    """Service liveness + dependency status."""
    redis_ok = await state_manager.ping()
    return {
        "status": "healthy",
        "version": "1.0.0",
        "models": {
            "classifier":   "openai/clip-vit-base-patch32 (HuggingFace free)",
            "ocr":          "microsoft/trocr-base-printed (HuggingFace free)",
            "vision_qa":    "Salesforce/blip2-opt-2.7b (HuggingFace free)",
            "captioner":    "Salesforce/blip-image-captioning-large (HuggingFace free)",
            "llm":          "mistralai/Mistral-7B-Instruct-v0.3 (HuggingFace free)",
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
    return {
        "tools": [
            {
                "id": "image_classifier",
                "description": "Zero-shot image classification. Detects document type: receipt, invoice, product, document, or photo.",
                "model": "openai/clip-vit-base-patch32",
                "trigger": "Always — first step in every run",
                "output": "document_type, confidence, signals",
            },
            {
                "id": "ocr_extractor",
                "description": "Transformer OCR. Extracts raw printed text from image regions using TrOCR.",
                "model": "microsoft/trocr-base-printed",
                "trigger": "text-heavy documents (receipts, invoices, forms)",
                "output": "raw_text (string)",
            },
            {
                "id": "visual_qa",
                "description": "Visual Question Answering. Asks targeted field-extraction questions against the image. More precise than open-ended captioning for structured data extraction.",
                "model": "Salesforce/blip2-opt-2.7b",
                "trigger": "When structured field extraction is needed",
                "output": "entities dict (field → value)",
            },
            {
                "id": "image_captioner",
                "description": "Generates a natural-language image description to give the LLM holistic context.",
                "model": "Salesforce/blip-image-captioning-large",
                "trigger": "Always — runs alongside VQA",
                "output": "caption (string)",
            },
            {
                "id": "llm_reasoner",
                "description": "LLM-powered validation, enrichment, and insight generation. Normalises formats, infers missing fields, generates contextual summaries.",
                "model": "mistralai/Mistral-7B-Instruct-v0.3",
                "trigger": "After OCR + VQA — interprets and enriches raw extraction",
                "output": "normalized_entities, validations, enrichments, llm_insights",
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

    Validates the upload, runs zero-shot classification (CLIP) to detect
    document type, and creates a processing session.

    Returns a `session_id` — pass it to `POST /api/v1/process` to start extraction.

    Accepted: JPEG, PNG, WEBP, BMP (max 10 MB)
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, f"Expected an image file, received '{file.content_type}'.")

    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(413, "File exceeds 10 MB limit.")

    session_id = str(uuid.uuid4())

    coordinator = CoordinatorAgent()
    classification = await coordinator.classify_image(image_bytes, file.filename or "upload")
    detected_type = classification["type"]

    await state_manager.set_state(session_id, {
        "status": "uploaded",
        "filename": file.filename,
        "content_type": file.content_type,
        "file_size": len(image_bytes),
        "image_b64": base64.b64encode(image_bytes).decode(),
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
    1. OCR (TrOCR) — raw text extraction from image regions
    2. VQA (BLIP-2) — structured field extraction via targeted questions
    3. LLM (Mistral-7B) — validation, enrichment, contextual insights
    4. JSON formatter — schema-validated output

    Returns immediately. Stream live progress via `GET /api/v1/infer/{session_id}`.
    Fetch final JSON at `GET /api/v1/result/{session_id}`.
    """
    session = await state_manager.get_state(req.session_id)
    if not session:
        raise HTTPException(404, "Session not found. Upload an image first via POST /api/v1/upload.")
    if session["status"] == "running":
        raise HTTPException(409, "Pipeline already running for this session.")
    if session["status"] == "complete":
        raise HTTPException(409, "Pipeline already completed. Fetch result via GET /api/v1/result/{session_id}.")

    await state_manager.update_state(req.session_id, {"status": "queued", "pipeline_steps": []})
    background_tasks.add_task(run_pipeline, req.session_id)

    return {
        "session_id": req.session_id,
        "status": "queued",
        "pipeline": ["image_classifier", "ocr_extractor", "visual_qa", "llm_reasoner", "json_formatter"],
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
        deadline = time.time() + 180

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


# ── Pipeline Orchestrator ─────────────────────────────────────────────────────

async def run_pipeline(session_id: str):
    """
    Tool-augmented workflow: dynamically sequences tools based on image type.
    Each tool result is persisted to Redis so the SSE stream can emit it immediately.
    """
    async def log_step(tool: str, status: str, message: str, preview: dict = None):
        session = await state_manager.get_state(session_id)
        session["pipeline_steps"].append({
            "tool": tool,
            "status": status,
            "message": message,
            "output_preview": preview or {},
            "timestamp": round(time.time(), 3),
        })
        await state_manager.set_state(session_id, session)

    try:
        session = await state_manager.get_state(session_id)
        await state_manager.update_state(session_id, {"status": "running"})

        image_bytes = base64.b64decode(session["image_b64"])
        filename = session["filename"] or "upload"
        image_type = session["detected_type"]

        # Tool 1: Image Classifier — already ran at upload, log result
        await log_step("image_classifier", "done",
            f"Document type: '{image_type}' (confidence: {session['classification_meta'].get('confidence', 'medium')})",
            {"image_type": image_type})

        # Tool 2: OCR Extractor
        await log_step("ocr_extractor", "running", "Extracting raw text via TrOCR (microsoft/trocr-base-printed)...")
        vision = VisionAgent()
        ocr_text = await vision.run_ocr(image_bytes)
        await state_manager.update_state(session_id, {"ocr_text": ocr_text})
        await log_step("ocr_extractor", "done",
            f"OCR extracted {len(ocr_text.split())} words",
            {"word_count": len(ocr_text.split()), "preview": ocr_text[:100]})

        # Tool 3: Visual QA
        q_count = len(vision.get_questions(image_type))
        await log_step("visual_qa", "running",
            f"Running {q_count} targeted VQA queries via BLIP-2 (Salesforce/blip2-opt-2.7b)...")
        extraction = await vision.extract_fields(image_bytes, image_type)
        entities = extraction.get("entities", {})
        found = sum(1 for v in entities.values() if v and v not in ("not detected", "not found"))
        await state_manager.update_state(session_id, {"vision_output": extraction})
        await log_step("visual_qa", "done",
            f"Extracted {found}/{len(entities)} fields from image",
            {"caption": extraction.get("caption", "")[:80], "fields": list(entities.keys())})

        # Tool 4: LLM Reasoner
        await log_step("llm_reasoner", "running",
            "Mistral-7B validating data, filling gaps, generating contextual insights...")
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
        await state_manager.update_state(session_id, {"status": "error", "error": str(exc)})
        await log_step("system", "error", f"Pipeline failed: {exc}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
