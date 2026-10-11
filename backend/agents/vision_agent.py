"""
Vision Agent — OCR & Computer Vision Extraction
================================================
Two distinct extraction techniques, both run on the local vision-language
model (Qwen2.5-VL via Ollama — see agents/llm.py):

1. OCR — full transcription of every piece of visible text
   - Reads the whole document, preserving line order
   - Best for: receipts, invoices, forms (dense text)

2. Visual field extraction — targeted questions answered against the image
   - All per-type questions are answered in one structured (JSON-schema) call
   - Also produces a one-sentence caption for holistic context
   - Best for: structured fields, product images, photos
"""

from typing import Optional

from agents.llm import json_call


class VisionAgent:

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
        """Return the question set for this document type."""
        return self.FIELD_QUESTIONS.get(image_type, self.FIELD_QUESTIONS["photo"])

    # ── Public API ────────────────────────────────────────────────────────────

    OCR_SCHEMA = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    }

    async def run_ocr(self, image_b64: str) -> str:
        """
        Transcribe all visible text in the image, top to bottom.
        Returns the raw text (empty string if the image has no text).
        Raises LLMError if the model call fails.
        """
        result = await json_call(
            "Transcribe ALL text visible in this image exactly as printed, top to bottom, "
            "one printed line per output line. Keep numbers, prices and dates exactly as shown. "
            "Do not summarise, translate or add anything. If there is no text, return an empty string.",
            self.OCR_SCHEMA,
            image_b64=image_b64,
            max_tokens=2048,
        )
        return (result.get("text") or "").strip()

    async def extract_fields(self, image_b64: str, image_type: str, ocr_text: str = "") -> dict:
        """
        Structured field extraction: answers every question for this document
        type in a single schema-constrained call, plus a short caption.
        Unknown fields come back as null rather than guessed values.
        """
        questions = self.get_questions(image_type)

        schema = {
            "type": "object",
            "properties": {
                "caption": {"type": "string"},
                "fields": {
                    "type": "object",
                    "properties": {field: {"type": ["string", "null"]} for field, _ in questions},
                    "required": [field for field, _ in questions],
                    "additionalProperties": False,
                },
            },
            "required": ["caption", "fields"],
            "additionalProperties": False,
        }

        question_list = "\n".join(f"- {field}: {question}" for field, question in questions)
        ocr_context = f"\n\nText transcribed from the image (may contain OCR errors):\n{ocr_text[:3000]}" if ocr_text else ""

        result = await json_call(
            f"This image is a {image_type}. Answer each question by looking at the image.\n"
            f"{question_list}\n\n"
            "Rules: answer with the value only, copied as printed (e.g. '$47.83', '2024-01-15'). "
            "Use null when the information is not visible — never guess.\n"
            f"Also write a one-sentence caption describing the image.{ocr_context}",
            schema,
            image_b64=image_b64,
            max_tokens=1024,
        )

        raw_fields = result.get("fields") or {}
        entities: dict[str, Optional[str]] = {}
        for field, _ in questions:
            value = raw_fields.get(field)
            entities[field] = str(value).strip() if value not in (None, "") else None

        return {
            "caption": (result.get("caption") or "").strip(),
            "entities": entities,
            "image_type": image_type,
        }
