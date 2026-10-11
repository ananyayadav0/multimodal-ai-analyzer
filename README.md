# Multimodal AI Analyzer

A production-grade multimodal AI system built around five core capabilities:

---

## System Capabilities

**1 · OCR + Computer Vision Extraction**
Extracts structured data from images using two complementary techniques, both run on a local vision-language model (**Qwen2.5-VL 7B** via [Ollama](https://ollama.com)):
- **OCR** — full transcription of every line of printed text (receipts, invoices, forms)
- **Visual field extraction** — targeted questions answered against the image (e.g. "What is the total on this receipt?" → `$47.83`) in one JSON-schema-constrained call, plus a one-sentence caption for context

The OCR text is passed into field extraction, so the model can cross-check what it reads. Unknown fields come back as `null`; the model is told not to guess.

---

**2 · LLM Interpretation → Contextual Insights & Summaries**
Deterministic rules run first, then the LLM reasons over the result:
- **Normalises** ambiguous values (`"Jan 15 2024"` → `"2024-01-15"`, `"$1,234.56"` → `1234.56`, `"12,50 €"` → `12.5`)
- **Validates** mathematical consistency (subtotal + tax = total), date formats, required field presence
- **Enriches** missing fields by inference (`tax = total − subtotal`) and corrects values that contradict the OCR text
- **Generates** 2–3 contextual business insights per document
- **Summarises** the document in one executive sentence

All LLM output is constrained to a JSON schema, so parsing is deterministic. Enrichments are applied to the final `structured_data`, and validations are re-run on the enriched values.

---

**3 · Tool-Augmented Workflow — Dynamic Tool Selection**
A `CoordinatorAgent` uses the vision model for zero-shot image classification (with a filename hint as a secondary signal), then selects the appropriate tool chain:

| Image Type | Tool Chain Selected |
|---|---|
| receipt, invoice, product, document | `image_classifier → ocr_extractor → visual_qa → llm_reasoner → json_formatter` |
| photo | `image_classifier → visual_qa → llm_reasoner → json_formatter` (OCR skipped) |

Each tool has a declared `trigger`, `model`, and `output` schema — inspectable via `GET /api/v1/tools`.

---

**4 · REST APIs — Upload, Processing, Real-time Inference**

```
POST /api/v1/upload         Ingest image, run zero-shot classification → session_id
POST /api/v1/process        Launch tool pipeline in background → stream_url + result_url
GET  /api/v1/infer/{id}     Real-time SSE stream — tool-by-tool progress
GET  /api/v1/result/{id}    Fetch final validated JSON output
POST /api/v1/chat           Follow-up Q&A grounded on a session's result
GET  /api/v1/tools          List all registered tools + models + triggers
GET  /health                Service status + Ollama / model availability check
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
    "subtotal": "$8.50",
    "tax": "$0.77",
    "total": "$9.27",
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

## Free Local Model (No API Keys Required)

| Model | Runtime | Role |
|---|---|---|
| `qwen2.5vl:7b` (Qwen2.5-VL 7B Instruct) | Ollama, local | Classification, OCR, field extraction, reasoning, chat |

Everything runs on your machine: no API key, no usage limits, works offline, and images never leave the computer. A 7B model needs ~6 GB of disk and runs well on Apple Silicon with 16 GB RAM. Expect roughly 20–60 s per analysis.

Configure with environment variables (optional): `OLLAMA_URL` (default `http://localhost:11434`) and `OLLAMA_MODEL` (default `qwen2.5vl:7b`). Any Ollama vision model works, e.g. `llama3.2-vision`, `gemma3`.

---

## Setup

### 1. Local model

```bash
brew install ollama
ollama serve              # leave running
ollama pull qwen2.5vl:7b  # one-time ~6 GB download
```

### 2. Backend (Python 3.10+)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py
# API:  http://localhost:8000
# Docs: http://localhost:8000/docs
```

Redis is optional — without it, session state is kept in memory (sessions expire after 1 hour).

### 3. Frontend (Node 18+)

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
│   ├── llm.py              Ollama client: image prep, schema-constrained JSON calls, chat
│   ├── coordinator.py      Zero-shot classification + dynamic tool chain selection
│   ├── vision_agent.py     OCR transcription + structured field extraction + caption
│   ├── reasoning_agent.py  Normalisation, validation, enrichment, insights
│   └── report_agent.py     Schema v1.0 JSON assembly + type-specific structured_data
└── state/
    └── redis_manager.py    Redis session state (in-memory fallback included)

frontend/
└── src/
    └── App.jsx             Drag-drop upload · REST step breadcrumb · SSE pipeline display
                            LLM Insights tab · Structured Data tab · OCR tab · JSON tab
                            Chat panel (via /api/v1/chat) · session history
```

---

## Example Workflow

1. Upload image
2. System classifies image type
3. OCR extracts text
4. VQA extracts structured fields
5. LLM validates and enriches output
6. Final JSON returned

---

## Current Improvements In Progress

- Better retry and fallback mechanisms
- Queue-based scalable architecture
- Partial-result recovery on pipeline failure

---

## Future Scope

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