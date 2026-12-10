from dataclasses import dataclass
from pathlib import Path

import cv2
import os
import numpy as np
import pypdfium2 as pdfium
import pytesseract

TESSERACT_EXE = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if os.name == "nt" and TESSERACT_EXE.exists():
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_EXE)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}


@dataclass
class PageText:
    page_num: int
    text: str


def preprocess_array(image_bgr: np.ndarray) -> np.ndarray:
    """Clean an OpenCV image array so Tesseract reads characters better."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape
    if max(height, width) < 1500:
        gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)

    denoised = cv2.medianBlur(gray, 3)

    cleaned = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    return cleaned


def extract_pages(file_path: Path, psm: int = 6, pdf_scale: float = 3.0) -> list[PageText]:
    """Extract text page-by-page from an image or PDF file."""
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = file_path.suffix.lower()
    config = f"--psm {psm}"
    pages_out: list[PageText] = []

    if suffix in IMAGE_EXTENSIONS:
        image = cv2.imread(str(file_path))
        if image is None:
            raise ValueError(f"Could not read image: {file_path}")
        cleaned = preprocess_array(image)
        text = pytesseract.image_to_string(cleaned, config=config).strip()
        pages_out.append(PageText(page_num=1, text=text))
        return pages_out

    if suffix == ".pdf":
        pdf = pdfium.PdfDocument(str(file_path))
        try:
            for idx in range(len(pdf)):
                page = pdf[idx]
                pil_image = page.render(scale=pdf_scale).to_pil()
                rgb = np.array(pil_image)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                cleaned = preprocess_array(bgr)
                text = pytesseract.image_to_string(cleaned, config=config).strip()
                pages_out.append(PageText(page_num=idx + 1, text=text))
        finally:
            pdf.close()
        return pages_out

    raise ValueError(f"Unsupported file type for OCR: {suffix}")