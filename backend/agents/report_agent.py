"""
Report Agent — Structured JSON Output for Downstream Consumption
================================================================
Final pipeline stage: merges all tool outputs into a single, validated
JSON document with a consistent schema across all image types.

The JSON structure is designed for direct integration with:
- ERP / accounting systems (structured_data, validations)
- Expense management tools (llm_insights, confidence_score)
- Databases / data warehouses (metadata, structured_data)
- Analytics pipelines (raw ocr_text + entities for reprocessing)
- Audit trails (provenance — which model produced which field)
"""

from datetime import datetime
from typing import Any, Optional


class ReportAgent:

    async def generate_structured_output(
        self,
        image_type: str,
        vision_output: dict,
        reasoning_output: dict,
        ocr_text: str,
        filename: str,
        session_id: str,
    ) -> dict:
        """
        Assemble the final structured JSON document.

        Top-level schema (consistent across all image types):
        {
          "schema_version": "1.0",
          "metadata":       { session info, model provenance, confidence },
          "structured_data":{ type-specific key-value extraction },
          "ocr_text":        raw text from TrOCR,
          "llm_insights":   { summary, insights list, enrichments },
          "validations":    [ data quality checks ],
          "raw_entities":   { unformatted values before normalisation }
        }
        """
        normalised    = reasoning_output.get("normalised_entities", {})
        enrichments   = reasoning_output.get("enrichments", [])
        validations   = reasoning_output.get("validations", [])
        insights      = reasoning_output.get("llm_insights", [])
        summary       = reasoning_output.get("contextual_summary", "")
        confidence    = reasoning_output.get("confidence_score", "unknown")
        caption       = vision_output.get("caption", "")
        raw_entities  = vision_output.get("entities", {})

        # Merge LLM-inferred fields into normalised for display
        merged = dict(normalised)
        for e in enrichments:
            if e.get("type") == "inferred" and e.get("field") not in merged:
                merged[e["field"]] = e["value"]

        structured_data = self._build_structured_data(image_type, merged)

        return {
            "schema_version": "1.0",
            "metadata": {
                "session_id":     session_id,
                "filename":       filename,
                "image_type":     image_type,
                "analyzed_at":    datetime.utcnow().isoformat() + "Z",
                "confidence":     confidence,
                "model_provenance": {
                    "image_classifier": "openai/clip-vit-base-patch32 (HuggingFace free)",
                    "ocr":              "microsoft/trocr-base-printed (HuggingFace free)",
                    "visual_qa":        "Salesforce/blip2-opt-2.7b (HuggingFace free)",
                    "captioner":        "Salesforce/blip-image-captioning-large (HuggingFace free)",
                    "llm_reasoning":    "mistralai/Mistral-7B-Instruct-v0.3 (HuggingFace free)",
                },
            },
            "structured_data": structured_data,
            "ocr_text": ocr_text,
            "llm_insights": {
                "summary":     summary or self._default_summary(image_type, structured_data),
                "insights":    insights,
                "enrichments": enrichments,
                "image_caption": caption,
            },
            "validations": validations,
            "raw_entities": raw_entities,   # Preserved for audit / reprocessing
        }

    # ── Type-specific structured data builders ────────────────────────────────
    # Each builder returns a flat dict with display-ready keys and formatted values.
    # Downstream systems can rely on consistent keys per image_type.

    def _build_structured_data(self, image_type: str, data: dict) -> dict:
        builders = {
            "receipt":  self._receipt,
            "invoice":  self._invoice,
            "product":  self._product,
            "document": self._document,
            "photo":    self._photo,
        }
        return builders.get(image_type, self._photo)(data)

    def _receipt(self, d: dict) -> dict:
        return {
            "merchant_name":   d.get("merchant_name")  or "Not detected",
            "transaction_date":d.get("date")            or "Not detected",
            "subtotal":        self._fmt_currency(d.get("subtotal")),
            "tax":             self._fmt_currency(d.get("tax_amount")),
            "total":           self._fmt_currency(d.get("total_amount")),
            "payment_method":  d.get("payment_method") or "Not specified",
            "items_count":     str(d.get("items_count")) if d.get("items_count") else "Not detected",
        }

    def _invoice(self, d: dict) -> dict:
        return {
            "vendor":          d.get("vendor_name")     or "Not detected",
            "billed_to":       d.get("client_name")     or "Not detected",
            "invoice_number":  d.get("invoice_number")  or "Not detected",
            "invoice_date":    d.get("invoice_date")    or "Not detected",
            "due_date":        d.get("due_date")        or "Not specified",
            "tax_vat":         self._fmt_currency(d.get("tax_amount")),
            "total_due":       self._fmt_currency(d.get("total_amount")),
        }

    def _product(self, d: dict) -> dict:
        return {
            "brand":           d.get("brand")           or "Unknown",
            "product_name":    d.get("product_name")    or "Unknown",
            "category":        d.get("category")        or "Not classified",
            "price":           self._fmt_currency(d.get("price")),
            "condition":       d.get("condition")       or "Not specified",
            "key_features":    d.get("key_features")    or "Not extracted",
        }

    def _document(self, d: dict) -> dict:
        return {
            "title":           d.get("title")                  or "Untitled",
            "document_type":   d.get("document_type")          or "Unknown",
            "issuing_org":     d.get("issuing_organization")   or "Unknown",
            "date":            d.get("date")                   or "Not detected",
            "purpose":         d.get("key_information")        or "Not extracted",
        }

    def _photo(self, d: dict) -> dict:
        return {
            "main_subject":    d.get("main_subject")           or "Not identified",
            "setting":         d.get("setting")                or "Unknown",
            "objects":         d.get("objects")                or "Various",
            "text_in_image":   d.get("text_visible")           or "None detected",
            "description":     d.get("overall_description")    or "",
        }

    # ── Formatting helpers ────────────────────────────────────────────────────

    def _fmt_currency(self, value: Any) -> str:
        """Format a numeric amount as currency string. None → 'Not detected'."""
        if value is None:
            return "Not detected"
        try:
            return f"${float(value):,.2f}"
        except (ValueError, TypeError):
            return str(value)

    def _default_summary(self, image_type: str, data: dict) -> str:
        """Fallback summary when LLM is unavailable."""
        parts = [f"{image_type.title()}"]
        if "total" in data and data["total"] != "Not detected":
            parts.append(f"total {data['total']}")
        if "transaction_date" in data and data["transaction_date"] != "Not detected":
            parts.append(f"dated {data['transaction_date']}")
        if "vendor" in data and data["vendor"] != "Not detected":
            parts.append(f"from {data['vendor']}")
        return " — ".join(parts) + "." if len(parts) > 1 else f"{image_type.title()} document processed."
