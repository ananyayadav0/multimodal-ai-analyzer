"""
Reasoning Agent — LLM Interpretation, Validation & Insight Generation
======================================================================
This agent takes raw OCR + CV extraction and applies LLM reasoning to:

1. INTERPRET — make sense of ambiguous, inconsistent, or partial data
2. VALIDATE  — check mathematical consistency and format correctness
3. ENRICH    — infer missing fields from available context
4. SUMMARISE — generate a contextual natural-language insight for each document

Deterministic rules run first (normalisation, validation, tax = total − subtotal);
the local LLM (see agents/llm.py) then fills gaps, corrects misreads and writes
insights. Enrichments are applied to the entities here, so downstream stages
receive the final values.
"""

import re
import json
from datetime import datetime
from typing import Optional

from agents.llm import json_call, model_name


MONEY_KEYS = ("amount", "total", "price", "tax", "subtotal")


class ReasoningAgent:

    LLM_SCHEMA = {
        "type": "object",
        "properties": {
            "enrichments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type":      {"type": "string", "enum": ["inferred", "correction"]},
                        "field":     {"type": "string"},
                        "value":     {"type": ["string", "null"]},
                        "reasoning": {"type": "string"},
                    },
                    "required": ["type", "field", "value", "reasoning"],
                    "additionalProperties": False,
                },
            },
            "insights": {"type": "array", "items": {"type": "string"}},
            "summary":  {"type": "string"},
        },
        "required": ["enrichments", "insights", "summary"],
        "additionalProperties": False,
    }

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
        ocr_text  = session_state.get("ocr_text") or ""

        # Step 1: Normalise (deterministic)
        normalised = self._normalise(entities, image_type)

        # Step 2: Validation rules
        validations = self._validate(normalised, image_type)

        # Step 3: LLM reasoning (interpretation, enrichment, insights)
        llm_result = await self._llm_reason(
            normalised, validations, caption, ocr_text, image_type
        )

        # Step 4: Apply LLM enrichments, then deterministic inference on the
        # corrected values, then re-validate the final values
        enriched = self._apply_enrichments(normalised, llm_result["enrichments"], image_type)
        rule_enrichments = self._rule_based_enrichments(enriched, image_type)
        enriched = self._apply_enrichments(enriched, rule_enrichments, image_type)
        enrichments = llm_result["enrichments"] + rule_enrichments
        final_validations = self._validate(enriched, image_type)

        # Step 5: Confidence score (on what was actually extracted, not inferred)
        confidence = self._score_confidence(normalised, final_validations)

        return {
            "normalised_entities":  normalised,
            "enriched_entities":    enriched,
            "validations":          final_validations,
            "enrichments":          enrichments,
            "llm_insights":         llm_result["insights"],
            "contextual_summary":   llm_result["summary"],
            "confidence_score":     confidence,
            "llm_model":            model_name(),
        }

    # ── Normalisation ─────────────────────────────────────────────────────────

    def _normalise(self, entities: dict, image_type: str) -> dict:
        """
        Convert all extracted values to canonical formats:
        - Monetary:  "$1,234.56" → 1234.56 (float)
        - Date:      "Jan 15 2024" → "2024-01-15" (ISO 8601)
        - Text:      strip, collapse whitespace
        """
        return {key: self._normalise_value(key, raw) for key, raw in entities.items()}

    def _normalise_value(self, key: str, raw) -> Optional[object]:
        if raw is None:
            return None
        if isinstance(raw, (int, float)):
            return float(raw) if any(t in key for t in MONEY_KEYS) else raw

        val = re.sub(r"\s+", " ", str(raw)).strip()
        if val.lower() in ("", "not detected", "not found", "none", "null", "n/a"):
            return None

        if any(t in key for t in MONEY_KEYS):
            return self._parse_currency(val)
        if "date" in key:
            return self._parse_date(val)
        return val

    def _parse_currency(self, value: str) -> Optional[float]:
        """
        Parse the first amount in a string. Handles currency symbols,
        thousands separators and European decimals:
        "$1,234.56" → 1234.56, "1.234,56 €" → 1234.56, "12,50" → 12.5
        """
        match = re.search(r"-?\d[\d.,]*", value)
        if not match:
            return None
        num = match.group().rstrip(".,")

        if "," in num and "." in num:
            # Whichever separator comes last is the decimal point
            if num.rfind(",") > num.rfind("."):
                num = num.replace(".", "").replace(",", ".")
            else:
                num = num.replace(",", "")
        elif "," in num:
            # "1,234" / "1,234,567" are thousands; "12,50" is a decimal comma
            num = num.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+", num) else num.replace(",", ".")
        elif num.count(".") > 1:
            num = num.replace(".", "")  # "1.234.567" thousands

        try:
            return float(num)
        except ValueError:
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
            ok       = delta < 0.005   # amounts must match to the cent
            out.append({
                "rule":    "total_consistency",
                "status":  "pass" if ok else "warning",
                "message": (
                    f"total ({total}) = subtotal ({subtotal}) + tax ({tax}) ✓"
                    if ok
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

    # ── Deterministic enrichment ──────────────────────────────────────────────

    def _rule_based_enrichments(self, normalised: dict, image_type: str) -> list:
        """Handles the most common inference case: tax = total − subtotal."""
        if image_type != "receipt":
            return []
        total    = normalised.get("total_amount")
        subtotal = normalised.get("subtotal")
        tax      = normalised.get("tax_amount")
        if total is not None and subtotal is not None and tax is None:
            inferred = round(total - subtotal, 2)
            if inferred >= 0:
                return [{
                    "type": "inferred", "field": "tax_amount",
                    "value": inferred, "reasoning": "total − subtotal",
                }]
        return []

    def _apply_enrichments(self, normalised: dict, enrichments: list, image_type: str) -> dict:
        """
        Merge enrichments into the entities. Inferences only fill empty fields;
        corrections replace the extracted value. Unknown field names are ignored.
        """
        out = dict(normalised)
        for e in enrichments:
            field = e.get("field")
            if field not in out:
                continue
            value = self._normalise_value(field, e.get("value"))
            if value is None:
                continue
            if e.get("type") == "correction" or out[field] is None:
                out[field] = value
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
        Send extracted data + validation results to the local LLM.

        The LLM is asked to:
        - Fill missing fields it can infer from context
        - Correct values that look misread
        - Generate 2-3 contextual insights about this document
        - Write a one-sentence executive summary

        Output is constrained to LLM_SCHEMA, so parsing is deterministic.
        Raises LLMError if the model call fails.
        """
        warnings = [v for v in validations if v.get("status") == "warning"]
        missing  = [k for k, v in normalised.items() if v is None]

        prompt = f"""You are an expert data analyst specialising in document intelligence.

Document type: {image_type}
Image caption: {caption or "N/A"}
OCR raw text: {ocr_text[:2000] if ocr_text else "N/A"}
Extracted fields: {json.dumps(normalised, indent=2)}
Validation warnings: {json.dumps(warnings, indent=2)}
Missing fields: {missing}

Your tasks:
1. For each missing field, infer a value ONLY if the OCR text or caption clearly supports it (type "inferred")
2. Correct extracted values that contradict the OCR text, e.g. misread digits (type "correction")
3. Generate 2-3 short business insights specific to this document
4. Write one concise executive summary sentence

Only use field names from "Extracted fields". Put the final value in "value".
If nothing needs inferring or correcting, return an empty enrichments list."""

        result = await json_call(prompt, self.LLM_SCHEMA, max_tokens=1024)

        enrichments = [
            e for e in result.get("enrichments", [])
            if isinstance(e, dict) and e.get("field") in normalised and e.get("value") not in (None, "")
        ]
        return {
            "enrichments": enrichments,
            "insights":    [i for i in result.get("insights", []) if isinstance(i, str) and i.strip()][:3],
            "summary":     (result.get("summary") or "").strip(),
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
