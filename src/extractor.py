import os

from google import genai
from google.genai import types

from src.schemas import ExtractedInvoice

DEFAULT_MODEL = "gemini-3.5-flash-lite"


def get_client() -> genai.Client:
    """Create a GenAI client using GEMINI_API_KEY from the environment."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Run: set GEMINI_API_KEY=your_key_here"
        )
    return genai.Client(api_key=api_key)


def extract_invoice_from_text(ocr_text: str, model: str = DEFAULT_MODEL) -> ExtractedInvoice:
    """Send raw OCR text to Gemini and parse it into an ExtractedInvoice."""
    if not ocr_text.strip():
        raise ValueError("OCR text is empty; nothing to extract.")

    client = get_client()

    prompt = (
        "Extract invoice or receipt details from the OCR text below.\n"
        "Rules:\n"
        "- Use null for any field not clearly present in the text.\n"
        "- Use YYYY-MM-DD for invoice_date when a date is present.\n"
        "- Do not invent line items or totals that are not supported by the text.\n\n"
        f"OCR TEXT:\n{ocr_text}"
    )

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=ExtractedInvoice,
        ),
    )

    if not response.text:
        raise RuntimeError("Model returned an empty response.")

    return ExtractedInvoice.model_validate_json(response.text)