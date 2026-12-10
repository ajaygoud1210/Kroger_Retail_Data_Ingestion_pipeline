import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.extractor import DEFAULT_MODEL, extract_invoice_from_text
from src.ocr import extract_pages

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}


def compute_doc_id(file_path: Path) -> str:
    """Return the first 16 hex characters of the file's SHA-256 hash."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]


def discover_files(raw_dir: Path) -> list[Path]:
    """Find supported files inside raw_dir."""
    if not raw_dir.exists():
        return []
    return sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def process_single_file(
    file_path: Path,
    processed_dir: Path,
    quarantine_dir: Path,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run OCR -> LLM extraction -> Pydantic validation and route output."""
    doc_id = compute_doc_id(file_path)
    processed_out = processed_dir / f"{doc_id}.json"
    quarantine_out = quarantine_dir / f"{doc_id}.json"

    if processed_out.exists():
        return {"doc_id": doc_id, "file": file_path.name, "status": "skipped_processed"}
    if quarantine_out.exists():
        return {"doc_id": doc_id, "file": file_path.name, "status": "skipped_quarantine"}

    try:
        pages = extract_pages(file_path)
        combined_text = "\n\n--- PAGE BREAK ---\n\n".join(
            p.text for p in pages if getattr(p, "text", "").strip()
        ).strip()

        if not combined_text:
            raise ValueError("OCR produced empty text across all pages.")

        invoice = extract_invoice_from_text(combined_text, model=model)
        payload = {
            "doc_id": doc_id,
            "source_file": str(file_path),
            "status": "processed",
            "data": invoice.model_dump(mode="json"),
        }
        processed_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {"doc_id": doc_id, "file": file_path.name, "status": "processed"}

    except (ValidationError, ValueError, RuntimeError, OSError) as exc:
        error_payload = {
            "doc_id": doc_id,
            "source_file": str(file_path),
            "status": "quarantined",
            "error_type": type(exc).__name__,
            "reason": str(exc),
        }
        quarantine_out.write_text(json.dumps(error_payload, indent=2), encoding="utf-8")
        return {
            "doc_id": doc_id,
            "file": file_path.name,
            "status": "quarantined",
            "reason": str(exc),
        }


def run_pipeline(
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path = Path("data/processed"),
    quarantine_dir: Path = Path("data/quarantine"),
    model: str = DEFAULT_MODEL,
) -> list[dict[str, Any]]:
    """Process all supported documents in raw_dir."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    files = discover_files(raw_dir)
    results: list[dict[str, Any]] = []
    for file_path in files:
        res = process_single_file(file_path, processed_dir, quarantine_dir, model=model)
        results.append(res)
        print(f"[{res['status'].upper()}] {res['file']} (doc_id={res['doc_id']})")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run document extraction pipeline.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--quarantine-dir", type=Path, default=Path("data/quarantine"))
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    args = parser.parse_args()
    run_pipeline(args.raw_dir, args.processed_dir, args.quarantine_dir, args.model)
