"""
Coordinator Agent — Tool Router
================================
Detects document type from the uploaded image and decides which tools
the pipeline should invoke and in what configuration.

This is the "tool-augmented workflow" layer:
- receipt/invoice/document → OCR-heavy path (text transcription dominant)
- product/photo            → CV-heavy path (visual description dominant)

All paths feed into LLM reasoning and JSON formatting.
"""

from agents.llm import json_call, model_name


class CoordinatorAgent:
    """
    Routing logic: image type → tool configuration.

    Uses the local vision-language model for zero-shot classification,
    combined with a filename hint as a secondary signal.
    """

    TYPES = {
        "receipt":  "a receipt from a store or restaurant",
        "invoice":  "an invoice or bill for services",
        "product":  "a product photo or advertisement",
        "document": "a business document, letter or form",
        "photo":    "any other photograph (people, places, scenes)",
    }

    SCHEMA = {
        "type": "object",
        "properties": {
            "type":       {"type": "string", "enum": list(TYPES)},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            "reason":     {"type": "string"},
        },
        "required": ["type", "confidence", "reason"],
        "additionalProperties": False,
    }

    async def classify_image(self, image_b64: str, filename: str) -> dict:
        """
        Classify the image type.

        Signals:
        1. Filename heuristic (instant, free)
        2. Vision-language model zero-shot classification (authoritative)
        Raises LLMError if the model call fails.
        """
        filename_type = None
        for token in ("receipt", "invoice", "product", "document"):
            if token in filename.lower():
                filename_type = token
                break

        categories = "\n".join(f"- {k}: {v}" for k, v in self.TYPES.items())
        result = await json_call(
            f"Classify this image into exactly one category:\n{categories}\n\n"
            "Respond with the category key, your confidence, and a one-sentence reason.",
            self.SCHEMA,
            image_b64=image_b64,
            max_tokens=256,
        )

        model_type = result.get("type") if result.get("type") in self.TYPES else (filename_type or "photo")
        confidence = result.get("confidence") if result.get("confidence") in ("high", "medium", "low") else "low"
        if filename_type and filename_type == model_type and confidence == "medium":
            confidence = "high"

        return {
            "type": model_type,
            "confidence": confidence,
            "reason": result.get("reason", ""),
            "model": model_name(),
            "signals": {"filename_hint": filename_type, "model_prediction": result.get("type")},
            "tool_chain": self._get_tool_chain(model_type),
        }

    def _get_tool_chain(self, image_type: str) -> list[str]:
        """
        Return the ordered tool sequence for this image type.
        This makes the routing decision explicit and inspectable.
        """
        # Pure photos rarely contain meaningful text, so OCR is skipped
        if image_type == "photo":
            return ["image_classifier", "visual_qa", "llm_reasoner", "json_formatter"]

        return ["image_classifier", "ocr_extractor", "visual_qa", "llm_reasoner", "json_formatter"]
