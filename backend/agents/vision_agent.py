"""
Vision Agent — OCR & Computer Vision Extraction
================================================
Two distinct extraction techniques, per the system design:

1. OCR via TrOCR (microsoft/trocr-base-printed)
   - Transformer-based OCR, far more accurate than Tesseract on printed documents
   - Extracts raw text from the entire image
   - Best for: receipts, invoices, forms (dense text)

2. Computer Vision via BLIP-2 (Salesforce/blip2-opt-2.7b)
   - Visual Question Answering — asks targeted questions against the image
   - Image captioning — holistic natural-language description
   - Best for: structured field extraction, product images, photos

Both run concurrently (asyncio.gather) to minimise latency.
All models are free via HuggingFace Inference API.
"""

import asyncio
import base64
import httpx
from typing import Optional


class VisionAgent:

    # HuggingFace Inference API endpoints (all free, no key required)
    HF_BASE = "https://api-inference.huggingface.co/models"
    OCR_MODEL     = f"{HF_BASE}/microsoft/trocr-base-printed"
    VQA_MODEL     = f"{HF_BASE}/Salesforce/blip2-opt-2.7b"
    CAPTION_MODEL = f"{HF_BASE}/Salesforce/blip-image-captioning-large"

    # Per-type targeted questions for structured field extraction (VQA)
    FIELD_QUESTIONS: dict[str, list[tuple[str, str]]] = {
        "receipt": [
            ("merchant_name",   "What is the name of the store or restaurant on this receipt?"),
            ("date",            "What is the date printed on this receipt?"),
            ("total_amount",    "What is the total amount charged on this receipt?"),
            ("subtotal",        "What is the subtotal before tax on this receipt?"),
            ("tax_amount",      "What is the tax amount on this receipt?"),
            ("payment_method",  "What payment method was used? (cash, card, etc.)"),
            ("items_count",     "How many line items are listed on this receipt?"),
        ],
        "invoice": [
            ("vendor_name",     "What is the vendor or company name on this invoice?"),
            ("invoice_number",  "What is the invoice number?"),
            ("invoice_date",    "What is the invoice date?"),
            ("due_date",        "What is the payment due date on this invoice?"),
            ("total_amount",    "What is the total amount due on this invoice?"),
            ("client_name",     "Who is this invoice billed to?"),
            ("tax_amount",      "What is the tax or VAT amount on this invoice?"),
        ],
        "product": [
            ("brand",           "What is the brand or manufacturer of this product?"),
            ("product_name",    "What is the product name or model number?"),
            ("price",           "What is the price of this product?"),
            ("category",        "What category or type of product is this?"),
            ("key_features",    "What are the key features or specifications of this product?"),
            ("condition",       "Is this product new, used, or refurbished?"),
        ],
        "document": [
            ("title",               "What is the title or heading of this document?"),
            ("date",                "What is the date on this document?"),
            ("issuing_organization","Who issued or created this document?"),
            ("document_type",       "What type of document is this?"),
            ("key_information",     "What is the main purpose of this document?"),
        ],
        "photo": [
            ("main_subject",        "What is the main subject of this photo?"),
            ("setting",             "Where was this photo taken?"),
            ("objects",             "What are the main objects visible in this photo?"),
            ("text_visible",        "Is there any visible text in this photo?"),
            ("overall_description", "Describe this photo in one concise sentence."),
        ],
    }

    def get_questions(self, image_type: str) -> list[tuple[str, str]]:
        """Return the VQA question set for this document type."""
        return self.FIELD_QUESTIONS.get(image_type, self.FIELD_QUESTIONS["photo"])

    # ── Public API ────────────────────────────────────────────────────────────

    async def run_ocr(self, image_bytes: bytes) -> str:
        """
        OCR extraction using TrOCR.

        TrOCR (Transformer-based OCR) is trained on document images and
        significantly outperforms classical OCR (Tesseract) on printed receipts,
        invoices, and forms with mixed layouts.

        Returns raw extracted text string.
        """
        try:
            async with httpx.AsyncClient(timeout=40) as client:
                resp = await client.post(
                    self.OCR_MODEL,
                    content=image_bytes,
                    headers={"Content-Type": "application/octet-stream"},
                )

                if resp.status_code == 503:
                    # Model cold-start — wait for it to load
                    wait = resp.json().get("estimated_time", 15)
                    await asyncio.sleep(min(wait, 20))
                    resp = await client.post(
                        self.OCR_MODEL,
                        content=image_bytes,
                        headers={"Content-Type": "application/octet-stream"},
                    )

                if resp.status_code == 200:
                    result = resp.json()
                    if isinstance(result, list) and result:
                        return result[0].get("generated_text", "")
                    if isinstance(result, dict):
                        return result.get("generated_text", "")

        except Exception as e:
            print(f"[VisionAgent] OCR failed: {e}")

        return ""

    async def extract_fields(self, image_bytes: bytes, image_type: str) -> dict:
        """
        Computer vision structured field extraction using BLIP-2.

        Runs two CV operations concurrently:
        1. Image captioning — holistic description for LLM context
        2. VQA — targeted question answering for each structured field

        All questions run in parallel via asyncio.gather to minimise wall-clock time.
        Example: 7 questions × ~4s each = 4s total (not 28s sequential).
        """
        questions = self.get_questions(image_type)

        # Captioning and VQA run concurrently
        caption_task = asyncio.create_task(self._caption(image_bytes))
        vqa_tasks = [
            asyncio.create_task(self._vqa(image_bytes, field, question))
            for field, question in questions
        ]

        caption = await caption_task
        vqa_results = await asyncio.gather(*vqa_tasks, return_exceptions=True)

        entities: dict[str, Optional[str]] = {}
        for (field, _), result in zip(questions, vqa_results):
            if isinstance(result, Exception):
                entities[field] = None
            else:
                entities[field] = result

        return {
            "caption": caption,
            "entities": entities,
            "image_type": image_type,
            "extraction_tools": {
                "captioner": "Salesforce/blip-image-captioning-large",
                "vqa": "Salesforce/blip2-opt-2.7b",
            },
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    async def _caption(self, image_bytes: bytes) -> str:
        """Generate a natural-language image description via BLIP captioning."""
        try:
            async with httpx.AsyncClient(timeout=35) as client:
                resp = await client.post(
                    self.CAPTION_MODEL,
                    content=image_bytes,
                    headers={"Content-Type": "application/octet-stream"},
                )
                if resp.status_code == 200:
                    result = resp.json()
                    if isinstance(result, list) and result:
                        return result[0].get("generated_text", "")
        except Exception as e:
            print(f"[VisionAgent] Caption failed: {e}")
        return ""

    async def _vqa(self, image_bytes: bytes, field: str, question: str) -> str:
        """
        Ask one targeted VQA question against the image using BLIP-2.

        VQA is preferable to open-ended captioning for structured extraction:
        - "What is the total on this receipt?" → "47.83"
        - Captioning would give: "A paper receipt with various items listed"
        """
        try:
            for _ in range(2):  # One retry for model cold-start
                async with httpx.AsyncClient(timeout=50) as client:
                    resp = await client.post(
                        self.VQA_MODEL,
                        json={
                            "inputs": {
                                "image": base64.b64encode(image_bytes).decode(),
                                "question": question,
                            }
                        },
                        headers={"Content-Type": "application/json"},
                    )

                    if resp.status_code == 200:
                        result = resp.json()
                        if isinstance(result, list) and result:
                            return result[0].get("answer", "not detected")
                        if isinstance(result, dict):
                            return result.get("generated_text", "not detected")

                    if resp.status_code == 503:
                        wait = resp.json().get("estimated_time", 10)
                        await asyncio.sleep(min(wait, 15))
                        continue

                    break

        except Exception as e:
            print(f"[VisionAgent] VQA failed for '{field}': {e}")

        return "not detected"
