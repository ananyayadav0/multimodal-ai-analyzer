# Multimodal AI Analyzer

A production-grade multimodal AI system built around five core capabilities:

---

## System Capabilities

**1 · OCR + Computer Vision Extraction**
Extracts structured data from images using two complementary techniques:
- **TrOCR** (`microsoft/trocr-base-printed`) — transformer-based OCR, trained specifically on printed documents; significantly more accurate than Tesseract on receipts, invoices, and forms
- **BLIP-2** (`Salesforce/blip2-opt-2.7b`) — Visual Question Answering; asks targeted field-extraction questions directly against the image (e.g. "What is the total on this receipt?" → `47.83`)
- **BLIP** (`Salesforce/blip-image-captioning-large`) — holistic image captioning for LLM context

Both OCR and VQA run **concurrently** (`asyncio.gather`) — 7 questions at 4s each = ~4s total, not 28s.

---

**2 · LLM Interpretation → Contextual Insights & Summaries**
`Mistral-7B-Instruct-v0.3` (free via HuggingFace) receives all raw extraction output and:
- **Normalises** ambiguous values (`"Jan 15 2024"` → `"2024-01-15"`, `"$1,234.56"` → `1234.56`)
- **Validates** mathematical consistency (subtotal + tax = total), date formats, required field presence
- **Enriches** missing fields by inference (`tax = total − subtotal`)
- **Generates** 2–3 contextual business insights per document
- **Summarises** the document in one executive sentence

Chain-of-thought prompting (`[INST]...[/INST]`) is used for reliable structured reasoning.

---

**3 · Tool-Augmented Workflow — Dynamic Tool Selection**
A `CoordinatorAgent` uses **CLIP** (`openai/clip-vit-base-patch32`) for zero-shot image classification, then selects the appropriate tool chain:

| Image Type | Tool Chain Selected |
|---|---|
| receipt, invoice, document | `image_classifier → ocr_extractor → visual_qa → llm_reasoner → json_formatter` |
| product, photo | `image_classifier → image_captioner → visual_qa → llm_reasoner → json_formatter` |

Each tool has a declared `trigger`, `model`, and `output` schema — inspectable via `GET /api/v1/tools`.

---

**4 · REST APIs — Upload, Processing, Real-time Inference**

```
POST /api/v1/upload         Ingest image, run CLIP classification → session_id
POST /api/v1/process        Launch tool pipeline in background → stream_url + result_url
GET  /api/v1/infer/{id}     Real-time SSE stream — tool-by-tool progress
GET  /api/v1/result/{id}    Fetch final validated JSON output
GET  /api/v1/tools          List all registered tools + models + triggers
GET  /health                Service status + model dependency check
DELETE /api/v1/session/{id} Clean up session state
```

Two-step design (upload → process) allows classification metadata to be returned instantly before the heavier pipeline runs. SSE (`EventSource`) streams live tool progress without polling.

---

**5 · Structured JSON Output for Downstream Consumption**

All output conforms to a versioned schema (`schema_version: "1.0"`):

```json
{
  "schema_version": "1.0",
  "metadata": {
    "session_id": "...",
    "image_type": "receipt",
    "analyzed_at": "2024-01-15T10:30:00Z",
    "confidence": "high",
    "model_provenance": { "ocr": "...", "visual_qa": "...", "llm_reasoning": "..." }
  },
  "structured_data": {
    "merchant_name": "Starbucks Coffee",
    "transaction_date": "2024-01-15",
    "subtotal": 8.50,
    "tax": 0.77,
    "total": 9.27,
    "payment_method": "credit card"
  },
  "ocr_text": "STARBUCKS...",
  "llm_insights": {
    "summary": "Starbucks receipt — $9.27 total on 2024-01-15.",
    "insights": ["..."],
    "enrichments": [{ "type": "inferred", "field": "tax_amount", "value": 0.77 }]
  },
  "validations": [
    { "rule": "total_consistency", "status": "pass", "message": "total (9.27) = subtotal (8.50) + tax (0.77) ✓" }
  ],
  "raw_entities": { ... }
}
```

---

## Free Models (No API Keys Required)

| Model | Provider | Role |
|---|---|---|
| `openai/clip-vit-base-patch32` | HuggingFace | Zero-shot image classification / tool routing |
| `microsoft/trocr-base-printed` | HuggingFace | Transformer OCR |
| `Salesforce/blip2-opt-2.7b` | HuggingFace | Visual Question Answering |
| `Salesforce/blip-image-captioning-large` | HuggingFace | Image captioning |
| `mistralai/Mistral-7B-Instruct-v0.3` | HuggingFace | LLM reasoning, enrichment, insights |

> HuggingFace free tier: ~1000 requests/day. Add `Authorization: Bearer hf_xxx` header for higher limits (still free with a HuggingFace account).

---

## Setup

### Backend (Python 3.10+)

```bash
cd backend
pip install -r requirements.txt

python main.py
# API:  http://localhost:8000
# Docs: http://localhost:8000/docs
```

### Frontend (Node 18+)

```bash
cd frontend
npm install
npm run dev
# http://localhost:5173
```

---

## File Structure

```
backend/
├── main.py                 REST API endpoints + SSE streaming + pipeline orchestration
├── requirements.txt        5 dependencies (fastapi, uvicorn, httpx, redis, Pillow)
├── agents/
│   ├── coordinator.py      CLIP zero-shot classification + dynamic tool chain selection
│   ├── vision_agent.py     TrOCR (OCR) + BLIP-2 (VQA) + BLIP (captioning)
│   ├── reasoning_agent.py  Mistral-7B: normalisation, validation, enrichment, insights
│   └── report_agent.py     Schema v1.0 JSON assembly + type-specific structured_data
└── state/
    └── redis_manager.py    Redis session state (in-memory fallback included)

frontend/
└── src/
    └── App.jsx             Drag-drop upload · REST step breadcrumb · SSE pipeline display
                            LLM Insights tab · Structured Data tab · OCR tab · JSON tab
```

---

## Extending

## Example Workflow

1. Upload image
2. System classifies image type
3. OCR extracts text
4. VQA extracts structured fields
5. LLM validates and enriches output
6. Final JSON returned

---

## Current Improvements In Progress

- Multi-signal image classification (OCR + CLIP + heuristics)
- Better retry and fallback mechanisms
- Queue-based scalable architecture
- Reduced dependency on hosted APIs
- Improved privacy and secure model hosting
- Partial-result recovery on pipeline failure

---

## Future Scope

- Self-hosted inference for sensitive data
- Batch processing
- Multi-document workflows
- Human-in-the-loop review system
- Vector search + RAG integration
- Fine-tuned domain-specific models

---

## Motivation

The project was designed to explore how OCR, vision-language models, and LLM reasoning can work together in a production-style AI system rather than as isolated demos.

It focuses not only on model usage, but also on:
- orchestration
- async pipelines
- system reliability
- structured outputs
- scalable backend design

---

## License

MIT License