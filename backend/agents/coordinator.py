"""
Coordinator Agent — Tool Router
================================
Detects document type from the uploaded image and decides which tools
the pipeline should invoke and in what configuration.

This is the "tool-augmented workflow" layer:
- receipt/invoice/document → OCR-heavy path (TrOCR dominant, VQA for amounts)
- product/photo            → CV-heavy path (BLIP-2 captioning dominant)

All paths feed into LLM reasoning and JSON formatting.
"""

import asyncio
import base64


class CoordinatorAgent:
    """
    Routing logic: image type → tool configuration.

    Uses CLIP (free via HuggingFace) for zero-shot classification.
    Falls back to filename heuristics if the API is unavailable.
    """

    # Maps CLIP candidate labels → internal type tokens
    CLIP_LABELS = {
        "a receipt from a store or restaurant": "receipt",
        "an invoice or bill for services":      "invoice",
        "a product photo or advertisement":     "product",
        "a business document or form":          "document",
        "a photograph of a person or place":    "photo",
    }

    CLIP_URL = "https://api-inference.huggingface.co/models/openai/clip-vit-base-patch32"

    async def classify_image(self, image_bytes: bytes, filename: str) -> dict:
        """
        Classify the image type using CLIP zero-shot classification.

        Strategy:
        1. Filename heuristic (instant, free)
        2. CLIP API (accurate, free, may cold-start)
        Merge both signals for final decision.
        """
        # Fast filename hint
        filename_type = None
        for token in ("receipt", "invoice", "product", "document"):
            if token in filename.lower():
                filename_type = token
                break

        # CLIP classification
        try:
            model_type = await self._clip_classify(image_bytes)
        except Exception as e:
            print(f"[Coordinator] CLIP unavailable: {e}. Using filename hint.")
            model_type = filename_type or "photo"

        final_type = model_type or filename_type or "photo"
        confidence = "high" if filename_type == model_type else "medium" if model_type else "low"

        return {
            "type": final_type,
            "confidence": confidence,
            "signals": {"filename_hint": filename_type, "clip_prediction": model_type},
            "tool_chain": self._get_tool_chain(final_type),
        }

    async def _clip_classify(self, image_bytes: bytes) -> str:
        import httpx

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                self.CLIP_URL,
                content=image_bytes,
                headers={"Content-Type": "application/octet-stream"},
            )

            if resp.status_code == 503:
                # Model cold-starting — wait and retry once
                await asyncio.sleep(10)
                resp = await client.post(
                    self.CLIP_URL,
                    content=image_bytes,
                    headers={"Content-Type": "application/octet-stream"},
                )

            if resp.status_code == 200:
                results = resp.json()
                if isinstance(results, list) and results:
                    top_label = results[0].get("label", "")
                    return self.CLIP_LABELS.get(top_label, "photo")

        return "photo"

    def _get_tool_chain(self, image_type: str) -> list[str]:
        """
        Return the ordered tool sequence for this image type.
        This makes the routing decision explicit and inspectable.
        """
        base = ["image_classifier", "ocr_extractor", "visual_qa", "llm_reasoner", "json_formatter"]

        # For pure photos, OCR is low-value — mark as lower priority
        # (VisionAgent still runs it but weights results accordingly)
        if image_type == "photo":
            return ["image_classifier", "image_captioner", "visual_qa", "llm_reasoner", "json_formatter"]

        return base

    def get_extraction_config(self, image_type: str) -> dict:
        """
        Per-type configuration passed to VisionAgent and ReasoningAgent.
        Tells each tool what to focus on for this document type.
        """
        configs = {
            "receipt": {
                "priority_fields": ["merchant_name", "total_amount", "date", "tax_amount", "subtotal"],
                "validation_rules": ["total_consistency", "date_format"],
                "ocr_weight": 0.7,   # OCR is primary for receipts
                "vqa_weight": 0.3,
            },
            "invoice": {
                "priority_fields": ["vendor_name", "invoice_number", "total_amount", "due_date"],
                "validation_rules": ["invoice_number_present", "tax_calculation"],
                "ocr_weight": 0.6,
                "vqa_weight": 0.4,
            },
            "product": {
                "priority_fields": ["brand", "product_name", "price", "key_features"],
                "validation_rules": ["price_format"],
                "ocr_weight": 0.3,
                "vqa_weight": 0.7,   # VQA is primary for products
            },
            "document": {
                "priority_fields": ["title", "date", "issuing_organization", "document_type"],
                "validation_rules": ["date_format"],
                "ocr_weight": 0.6,
                "vqa_weight": 0.4,
            },
            "photo": {
                "priority_fields": ["main_subject", "setting", "objects"],
                "validation_rules": [],
                "ocr_weight": 0.1,
                "vqa_weight": 0.9,
            },
        }
        return configs.get(image_type, configs["photo"])
