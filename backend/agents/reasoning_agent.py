"""
Reasoning Agent — LLM Interpretation, Validation & Insight Generation
======================================================================
This agent takes raw OCR + CV extraction and applies LLM reasoning to:

1. INTERPRET — make sense of ambiguous, inconsistent, or partial data
2. VALIDATE  — check mathematical consistency and format correctness
3. ENRICH    — infer missing fields from available context
4. SUMMARISE — generate a contextual natural-language insight for each document

Model: Mistral-7B-Instruct-v0.3 (free via HuggingFace Inference API)
Why Mistral-7B?
  - Outperforms GPT-3.5 on reasoning benchmarks (MMLU, HellaSwag)
  - 8K context window — handles full invoice text
  - Instruction-tuned — reliably follows structured output prompts
  - Completely free via HuggingFace
"""

import re
import json
import asyncio
import httpx
from datetime import datetime
from typing import Optional


class ReasoningAgent:

    MISTRAL_URL = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.3"

    async def validate_and_enrich(
        self,
        vision_output: dict,
        image_type: str,
        session_state: dict,
    ) -> dict:
        """
        Full LLM-augmented reasoning pipeline:
        1. Normalise raw extracted values (amounts, dates, text)
        2. Run deterministic validation rules (math checks, format checks)
        3. Call LLM for gap-filling, error correction, and insight generation
        4. Compute confidence score
        """
        entities  = vision_output.get("entities", {})
        caption   = vision_output.get("caption", "")
        ocr_text  = session_state.get("ocr_text", "")

        # Step 1: Normalise (deterministic — no API needed)
        normalised = self._normalise(entities, image_type)

        # Step 2: Validation rules
        validations = self._validate(normalised, image_type)

        # Step 3: LLM reasoning (interpretation, enrichment, insights)
        llm_result = await self._llm_reason(
            normalised, validations, caption, ocr_text, image_type
        )

        # Step 4: Confidence score
        confidence = self._score_confidence(normalised, validations)

        return {
            "normalised_entities":  normalised,
            "validations":          validations,
            "enrichments":          llm_result.get("enrichments", []),
            "llm_insights":         llm_result.get("insights", []),
            "contextual_summary":   llm_result.get("summary", ""),
            "confidence_score":     confidence,
            "llm_model":            "mistralai/Mistral-7B-Instruct-v0.3",
        }

    # ── Normalisation ─────────────────────────────────────────────────────────

    def _normalise(self, entities: dict, image_type: str) -> dict:
        """
        Convert all extracted values to canonical formats:
        - Monetary:  "$1,234.56" → 1234.56 (float)
        - Date:      "Jan 15 2024" → "2024-01-15" (ISO 8601)
        - Text:      strip, collapse whitespace
        """
        out = {}
        for key, raw in entities.items():
            if not raw or raw in ("not detected", "not found", ""):
                out[key] = None
                continue

            val = str(raw).strip()

            if any(t in key for t in ("amount", "total", "price", "tax", "subtotal")):
                out[key] = self._parse_currency(val)
            elif "date" in key:
                out[key] = self._parse_date(val)
            else:
                out[key] = val or None

        return out

    def _parse_currency(self, value: str) -> Optional[float]:
        """Strip currency symbols, handle thousands separators, European decimals."""
        cleaned = re.sub(r"[^\d.,]", "", value)
        # European: 1.234,56
        if re.match(r"^\d{1,3}(\.\d{3})+(,\d{2})?$", cleaned):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
        try:
            return float(cleaned)
        except (ValueError, TypeError):
            return None

    def _parse_date(self, value: str) -> Optional[str]:
        """Try common date formats, always return ISO 8601."""
        formats = [
            "%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d", "%Y/%m/%d",
            "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y",
            "%m-%d-%Y", "%d-%m-%Y",
        ]
        for fmt in formats:
            try:
                return datetime.strptime(value.strip(), fmt).strftime("%Y-%m-%d")
            except ValueError:
                pass
        return value  # Return as-is if no format matches

    # ── Validation ────────────────────────────────────────────────────────────

    def _validate(self, data: dict, image_type: str) -> list:
        """
        Run deterministic validation rules before calling the LLM.
        Rules are fast and free — save LLM calls for what rules can't handle.
        """
        results = []

        if image_type == "receipt":
            results += self._validate_receipt(data)
        elif image_type == "invoice":
            results += self._validate_invoice(data)
        elif image_type == "product":
            results += self._validate_product(data)

        return results

    def _validate_receipt(self, d: dict) -> list:
        out = []
        subtotal = d.get("subtotal")
        tax      = d.get("tax_amount")
        total    = d.get("total_amount")

        if all(v is not None for v in (subtotal, tax, total)):
            expected = round(subtotal + tax, 2)
            delta    = abs(expected - round(total, 2))
            out.append({
                "rule":    "total_consistency",
                "status":  "pass" if delta < 0.10 else "warning",
                "message": (
                    f"total ({total}) = subtotal ({subtotal}) + tax ({tax}) ✓"
                    if delta < 0.10
                    else f"total ({total}) ≠ subtotal ({subtotal}) + tax ({tax}) = {expected}"
                ),
            })

        if d.get("date"):
            iso = re.match(r"\d{4}-\d{2}-\d{2}", str(d["date"]))
            out.append({
                "rule":    "date_format",
                "status":  "pass" if iso else "warning",
                "message": "Date normalised to ISO 8601" if iso else f"Date could not be normalised: {d['date']}",
            })

        return out

    def _validate_invoice(self, d: dict) -> list:
        out = []
        inv = d.get("invoice_number")
        out.append({
            "rule":    "invoice_number_present",
            "status":  "pass" if inv else "warning",
            "message": f"Invoice number: {inv}" if inv else "Invoice number not detected",
        })
        due = d.get("due_date")
        out.append({
            "rule":    "due_date_present",
            "status":  "pass" if due else "warning",
            "message": f"Due date: {due}" if due else "Due date not detected",
        })
        return out

    def _validate_product(self, d: dict) -> list:
        out = []
        if d.get("brand") and d.get("product_name"):
            out.append({
                "rule": "product_identity", "status": "pass",
                "message": f"Product: {d['brand']} — {d['product_name']}",
            })
        if d.get("price") is not None:
            out.append({"rule": "price_present", "status": "pass", "message": f"Price: {d['price']}"})
        return out

    # ── LLM reasoning ─────────────────────────────────────────────────────────

    async def _llm_reason(
        self,
        normalised: dict,
        validations: list,
        caption: str,
        ocr_text: str,
        image_type: str,
    ) -> dict:
        """
        Send extracted data + validation results to Mistral-7B.

        The LLM is asked to:
        - Fill missing fields it can infer from context
        - Generate 2-3 contextual insights about this document
        - Write a one-sentence executive summary
        - Flag any values that look incorrect

        Uses chain-of-thought style prompt: the model reasons before it outputs.
        JSON-only output format is enforced to make parsing deterministic.
        """
        prompt = self._build_prompt(normalised, validations, caption, ocr_text, image_type)

        try:
            async with httpx.AsyncClient(timeout=90) as client:
                for attempt in range(2):
                    resp = await client.post(
                        self.MISTRAL_URL,
                        json={
                            "inputs": prompt,
                            "parameters": {
                                "max_new_tokens": 600,
                                "temperature": 0.1,     # Low temp → deterministic reasoning
                                "return_full_text": False,
                            },
                        },
                        headers={"Content-Type": "application/json"},
                    )

                    if resp.status_code == 200:
                        result = resp.json()
                        text = ""
                        if isinstance(result, list) and result:
                            text = result[0].get("generated_text", "")
                        elif isinstance(result, dict):
                            text = result.get("generated_text", "")
                        return self._parse_llm_output(text)

                    if resp.status_code == 503:
                        await asyncio.sleep(15)
                        continue

        except Exception as e:
            print(f"[ReasoningAgent] LLM call failed: {e}")

        # Fallback: rule-based enrichments + a generic summary
        return self._rule_based_fallback(normalised, image_type)

    def _build_prompt(
        self, normalised: dict, validations: list, caption: str, ocr_text: str, image_type: str
    ) -> str:
        """
        Chain-of-thought prompt for Mistral-7B.
        Instructs the model to reason first, then output structured JSON.
        """
        warnings = [v for v in validations if v.get("status") == "warning"]
        missing  = [k for k, v in normalised.items() if v is None]

        return f"""<s>[INST] You are an expert data analyst specialising in document intelligence.

Document type: {image_type}
Image caption: {caption}
OCR raw text (first 400 chars): {ocr_text[:400] if ocr_text else "N/A"}
Extracted fields: {json.dumps(normalised, indent=2)}
Validation warnings: {json.dumps(warnings, indent=2)}
Missing fields: {missing}

Your tasks:
1. For each missing field, infer a value if the context supports it
2. Correct any values that appear wrong (e.g., OCR misread '$0' as '$O')
3. Generate 2-3 business insights specific to this document
4. Write one concise executive summary sentence

Respond ONLY with valid JSON in this exact format (no other text):
{{
  "enrichments": [
    {{"type": "inferred",    "field": "field_name", "value": "value", "reasoning": "why"}},
    {{"type": "correction",  "field": "field_name", "original": "x", "corrected": "y", "reason": "why"}}
  ],
  "insights": [
    "Insight 1 about this document",
    "Insight 2",
    "Insight 3"
  ],
  "summary": "One sentence summary of this document."
}}
[/INST]"""

    def _parse_llm_output(self, text: str) -> dict:
        """Extract JSON from LLM response (model may add preamble text)."""
        try:
            # Try direct parse
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass

        # Find JSON object in response
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        return {"enrichments": [], "insights": [], "summary": ""}

    def _rule_based_fallback(self, normalised: dict, image_type: str) -> dict:
        """
        Deterministic fallback when LLM is unavailable.
        Handles the most common inference case: tax = total - subtotal.
        """
        enrichments = []
        insights    = []

        if image_type == "receipt":
            total    = normalised.get("total_amount")
            subtotal = normalised.get("subtotal")
            tax      = normalised.get("tax_amount")

            if total and subtotal and not tax:
                inferred = round(total - subtotal, 2)
                if inferred > 0:
                    enrichments.append({
                        "type": "inferred", "field": "tax_amount",
                        "value": inferred, "reasoning": "total − subtotal",
                    })

            if total:
                insights.append(f"Total purchase value: ${total:,.2f}")
            merchant = normalised.get("merchant_name")
            if merchant:
                insights.append(f"Transaction at: {merchant}")

        elif image_type == "invoice":
            total = normalised.get("total_amount")
            if total:
                insights.append(f"Outstanding amount due: ${total:,.2f}")

        summary_parts = [f"{image_type.title()} document"]
        if normalised.get("total_amount"):
            summary_parts.append(f"total ${normalised['total_amount']:,.2f}")
        if normalised.get("date"):
            summary_parts.append(f"dated {normalised['date']}")

        return {
            "enrichments": enrichments,
            "insights": insights,
            "summary": " — ".join(summary_parts) + ".",
        }

    # ── Confidence scoring ────────────────────────────────────────────────────

    def _score_confidence(self, normalised: dict, validations: list) -> str:
        """
        Three-tier confidence score used by downstream systems to decide
        whether to auto-process or route to human review.
        """
        completeness  = sum(1 for v in normalised.values() if v is not None) / max(len(normalised), 1)
        warning_count = sum(1 for v in validations if v.get("status") == "warning")

        if completeness >= 0.75 and warning_count == 0:
            return "high"
        elif completeness >= 0.50 and warning_count <= 1:
            return "medium"
        else:
            return "low"
