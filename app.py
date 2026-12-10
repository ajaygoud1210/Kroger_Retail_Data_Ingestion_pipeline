import csv
import hashlib
import json
import os
import re
import tempfile
import time
from datetime import date
from pathlib import Path

import openpyxl
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from src.extractor import DEFAULT_MODEL, extract_invoice_from_text
from src.ocr import extract_pages
from src.schemas import ExtractedInvoice, LineItem

st.set_page_config(page_title="Document Extraction Pipeline", layout="wide")
st.title("Document Extraction Pipeline")
st.caption(
    "Upload a single file OR click 'Run Pipeline' to batch-process all supported files "
    "from a source folder into structured destination files and per-document extracted text Parquet files."
)

SOURCE_DIR_DEFAULT = Path("data/raw")
EXTRACTED_TEXT_DIR = Path("data/extracted_text")
PROCESSED_DIR = Path("data/processed")
QUARANTINE_DIR = Path("data/quarantine")

SOURCE_DIR_DEFAULT.mkdir(parents=True, exist_ok=True)
EXTRACTED_TEXT_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_AND_PDF_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
TABULAR_EXTENSIONS = {".csv", ".xlsx"}
ALL_SUPPORTED = IMAGE_AND_PDF_EXTENSIONS | TABULAR_EXTENSIONS
ALL_ALLOWED_EXTENSIONS = sorted(ALL_SUPPORTED)

INVOICE_KEYWORDS_PATTERN = re.compile(
    r"\b(invoice|inv\s*#?|receipt|bill\s+to|sold\s+to|subtotal|sub-total|"
    r"sales\s+tax|tax|tx|vat|gst|hst|total\s+due|amount\s+due|balance\s+due|"
    r"unit\s+price|line\s+total|qty|quantity|po\s*#?|purchase\s+order)\b",
    re.I,
)

RESUME_SIGNALS_PATTERN = re.compile(
    r"\b(curriculum\s+vitae|resume|work\s+experience|employment\s+history|"
    r"education|b\.?tech|m\.?s\.?|bachelor\s+of|master\s+of|technical\s+skills|"
    r"certifications|linkedin\.com|references)\b",
    re.I,
)

MONEY_AMOUNT_PATTERN = re.compile(r"[$€£₹]?\s*\d+(?:,\d{3})*\.\d{2}")

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def compute_doc_id(file_path: Path) -> str:
    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
    return digest[:16]


def extract_tabular_text(file_path: Path, max_rows: int = 200) -> str:
    """Convert CSV or Excel rows into readable pipe-delimited text."""
    ext = file_path.suffix.lower()
    lines: list[str] = []

    if ext == ".csv":
        with file_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.reader(f)
            for idx, row in enumerate(reader):
                if idx >= max_rows:
                    lines.append(f"... ({max_rows} row preview limit reached)")
                    break
                if any(cell.strip() for cell in row):
                    lines.append(" | ".join(cell.strip() for cell in row))
        return "\n".join(lines).strip()

    if ext == ".xlsx":
        wb = openpyxl.load_workbook(file_path, data_only=True)
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            lines.append(f"=== Sheet: {sheet_name} ===")
            row_count = 0
            for row in ws.iter_rows(values_only=True):
                if row_count >= max_rows:
                    lines.append(f"... ({max_rows} row preview limit reached)")
                    break
                if any(cell is not None and str(cell).strip() != "" for cell in row):
                    lines.append(
                        " | ".join("" if cell is None else str(cell).strip() for cell in row)
                    )
                    row_count += 1
        wb.close()
        return "\n".join(lines).strip()

    raise ValueError(f"Unsupported tabular format: {ext}")


def save_extracted_text_parquet(
    doc_id: str,
    source_name: str,
    extracted_text: str,
) -> Path:
    """Save extracted text for a single document as a Parquet file with doc_id."""
    text_parquet_path = EXTRACTED_TEXT_DIR / f"{doc_id}.parquet"
    df_text = pd.DataFrame(
        [
            {
                "doc_id": doc_id,
                "source_file": source_name,
                "file_extension": Path(source_name).suffix.lower(),
                "extracted_text": extracted_text,
                "char_count": len(extracted_text),
            }
        ]
    )
    df_text.to_parquet(text_parquet_path, engine="pyarrow", index=False)
    return text_parquet_path


def validate_invoice_document(raw_text: str) -> None:
    """Reject non-invoice documents (such as resumes) before extraction and Parquet export."""
    invoice_hits = len(INVOICE_KEYWORDS_PATTERN.findall(raw_text))
    resume_hits = len(RESUME_SIGNALS_PATTERN.findall(raw_text))
    money_hits = len(MONEY_AMOUNT_PATTERN.findall(raw_text))

    if resume_hits >= 2 and invoice_hits < 2:
        raise ValueError(
            "Rejected non-invoice document: text matches resume/CV sections rather than an invoice or receipt."
        )

    if invoice_hits == 0 and money_hits < 2:
        raise ValueError(
            "Rejected non-invoice document: no invoice/receipt keywords or monetary totals detected."
        )


def _normalize_date_ocr(text: str) -> str:
    """Fix common OCR digit/letter confusions inside date tokens."""
    return text.translate(str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1"}))


def _parse_date_str(raw_text: str) -> date | None:
    cleaned = _normalize_date_ocr(raw_text)

    m_iso = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", cleaned)
    if m_iso:
        try:
            return date.fromisoformat(m_iso.group(1))
        except ValueError:
            pass

    m_slash = re.search(
        r"(?<!\d)(\d{1,2})\s*[/-]\s*(\d{1,2})\s*[/-]\s*(20\d{2}|\d{2})(?=\D|$)",
        cleaned,
    )
    if m_slash:
        a, b, y_raw = int(m_slash.group(1)), int(m_slash.group(2)), m_slash.group(3)
        year = int(y_raw) if len(y_raw) == 4 else 2000 + int(y_raw)
        month, day = (a, b) if a <= 12 else (b, a)
        try:
            return date(year, month, day)
        except ValueError:
            return None

    m_named = re.search(
        r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d{2}|\d{2})\b",
        raw_text,
    )
    if m_named:
        month = MONTH_MAP.get(m_named.group(1).lower())
        day = int(m_named.group(2))
        y_raw = m_named.group(3)
        year = int(y_raw) if len(y_raw) == 4 else 2000 + int(y_raw)
        if month:
            try:
                return date(year, month, day)
            except ValueError:
                return None

    return None


def _detect_currency(raw_text: str) -> str:
    """Detect currency reliably without letting noisy receipt OCR falsely pick GBP."""
    if re.search(r"\bEUR\b", raw_text) or "€" in raw_text:
        return "EUR"
    if re.search(r"\bINR\b", raw_text) or "₹" in raw_text:
        return "INR"
    if re.search(r"\bGBP\b", raw_text) and "$" not in raw_text:
        return "GBP"
    if "£" in raw_text and "$" not in raw_text and not re.search(r"\bUSD\b", raw_text, re.I):
        return "GBP"
    return "USD"


def fallback_rule_extract(raw_text: str) -> ExtractedInvoice:
    """Zero-API-key parser for vendor, date, invoice #, line items, tax, and totals."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    vendor = lines[0][:80] if lines else "Unknown Vendor"
    for ln in lines[:4]:
        if not re.search(r"invoice|receipt|date|subtotal|tax|total", ln, re.I) and len(ln) >= 3:
            vendor = ln[:80]
            break

    inv_match = re.search(
        r"(?:invoice|receipt|inv|order)\s*(?:#|no\.?|number|id)?\s*[:#-]?\s*([A-Za-z0-9-]{2,25})",
        raw_text,
        re.I,
    )
    invoice_number = inv_match.group(1) if inv_match else None
    invoice_date = _parse_date_str(raw_text)
    currency = _detect_currency(raw_text)

    money_matches = re.findall(r"[$€£₹]?\s*(\d+(?:,\d{3})*\.\d{2})", raw_text)
    amounts = [float(m.replace(",", "")) for m in money_matches]

    subtotal_match = re.search(
        r"sub\s*-?total\b[^\d\n$€£₹]*[$€£₹]?\s*(\d+(?:,\d{3})*\.\d{2})",
        raw_text,
        re.I,
    )
    tax_match = re.search(
        r"\b(?:sales\s+|est\.?\s+|state\s+|local\s+)?(?:tax|tx|vat|gst|hst)\b[^\d\n$€£₹]*[$€£₹]?\s*(\d+(?:,\d{3})*\.\d{2})",
        raw_text,
        re.I,
    )
    total_match = re.search(
        r"(?<!sub)(?<!sub-)\btotal\b[^\d\n$€£₹]*[$€£₹]?\s*(\d+(?:,\d{3})*\.\d{2})",
        raw_text,
        re.I,
    )

    subtotal = float(subtotal_match.group(1).replace(",", "")) if subtotal_match else None
    total = (
        float(total_match.group(1).replace(",", ""))
        if total_match
        else (amounts[-1] if amounts else 0.0)
    )

    if tax_match:
        tax = float(tax_match.group(1).replace(",", ""))
    elif subtotal is not None and total >= subtotal:
        tax = round(total - subtotal, 2)
    else:
        tax = 0.0

    items: list[LineItem] = []
    for ln in lines:
        if re.search(
            r"\b(subtotal|sub-total|tax|tx|vat|gst|hst|total|balance|change|visa|mastercard|cash|card)\b",
            ln,
            re.I,
        ):
            continue

        m_qty = re.search(
            r"^(.+?)\s+(\d+(?:\.\d+)?)\s*(?:x|\*|@|\|)?\s*[$€£₹]?\s*(\d+(?:,\d{3})*\.\d{2})(?:\s*(?:=|\|)?\s*[$€£₹]?\s*(\d+(?:,\d{3})*\.\d{2}))?$",
            ln,
        )
        if m_qty:
            desc = m_qty.group(1).strip(" :-|")
            qty = float(m_qty.group(2))
            price_a = float(m_qty.group(3).replace(",", ""))
            price_b = float(m_qty.group(4).replace(",", "")) if m_qty.group(4) else None
            if desc and qty > 0:
                if price_b is not None:
                    unit_p, line_t = price_a, price_b
                else:
                    unit_p = round(price_a / qty, 2)
                    line_t = price_a
                items.append(
                    LineItem(description=desc, quantity=qty, unit_price=unit_p, line_total=line_t)
                )
                continue

        m_single = re.search(r"^(.+?)\s+[$€£₹]?\s*(\d+(?:,\d{3})*\.\d{2})$", ln)
        if m_single:
            desc = m_single.group(1).strip(" :-|")
            price = float(m_single.group(2).replace(",", ""))
            if desc and len(desc) >= 2:
                items.append(
                    LineItem(description=desc, quantity=1.0, unit_price=price, line_total=price)
                )

    if subtotal is not None and abs(round(subtotal + tax, 2) - total) > 0.02:
        subtotal = None

    return ExtractedInvoice(
        vendor_name=vendor,
        invoice_number=invoice_number,
        invoice_date=invoice_date,
        currency=currency,
        line_items=items[:25],
        subtotal=subtotal,
        tax_amount=tax,
        total_amount=total,
    )


def run_extraction_on_text(
    extracted_text: str,
    use_gemini: bool,
    api_key: str,
    model_name: str,
) -> ExtractedInvoice:
    if not extracted_text:
        raise ValueError("No readable text or rows found in the file.")

    if use_gemini:
        clean_key = api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()
        if not clean_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Enter a key in the sidebar or use No-Key Mode."
            )
        os.environ["GEMINI_API_KEY"] = clean_key
        try:
            last_err = None
            for attempt in range(3):
                try:
                    return extract_invoice_from_text(
                        extracted_text, model=model_name.strip() or DEFAULT_MODEL
                    )
                except Exception as api_exc:
                    last_err = api_exc
                    if "503" in str(api_exc) and attempt < 2:
                        time.sleep(2 * (attempt + 1))
                        continue
                    raise
            raise last_err  # type: ignore[misc]
        finally:
            os.environ.pop("GEMINI_API_KEY", None)

    return fallback_rule_extract(extracted_text)


def process_single_file(
    file_path: Path,
    source_name: str,
    use_gemini: bool,
    api_key: str,
    model_name: str,
    skip_existing: bool = True,
) -> tuple[str, dict, str]:
    """Process one file, save extracted text Parquet with doc_id, and route to processed/quarantine."""
    doc_id = compute_doc_id(file_path)
    out_path = PROCESSED_DIR / f"{doc_id}.json"
    text_parquet_path = EXTRACTED_TEXT_DIR / f"{doc_id}.parquet"

    if skip_existing and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        existing_text = existing.get("extracted_text", "")
        if existing_text and not text_parquet_path.exists():
            save_extracted_text_parquet(doc_id, source_name, existing_text)
        return "skipped", existing, existing_text

    suffix = file_path.suffix.lower()
    try:
        if suffix in TABULAR_EXTENSIONS:
            extracted_text = extract_tabular_text(file_path)
        elif suffix in IMAGE_AND_PDF_EXTENSIONS:
            pages = extract_pages(file_path)
            extracted_text = "\n\n--- PAGE BREAK ---\n\n".join(
                p.text for p in pages if p.text.strip()
            ).strip()
        else:
            raise ValueError(f"Unsupported file extension: {suffix}")

        if not extracted_text:
            raise ValueError("No readable text or rows found in the file.")

        save_extracted_text_parquet(doc_id, source_name, extracted_text)
        validate_invoice_document(extracted_text)

        invoice = run_extraction_on_text(
            extracted_text=extracted_text,
            use_gemini=use_gemini,
            api_key=api_key,
            model_name=model_name,
        )
        data = invoice.model_dump(mode="json")
        record = {
            "doc_id": doc_id,
            "source_file": source_name,
            "extracted_text_parquet": str(text_parquet_path),
            "status": "processed",
            "extracted_text": extracted_text,
            "data": data,
        }
        out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return "processed", record, extracted_text

    except (ValidationError, ValueError, RuntimeError, OSError) as exc:
        err_path = QUARANTINE_DIR / f"{doc_id}.json"
        err_record = {
            "doc_id": doc_id,
            "source_file": source_name,
            "status": "quarantined",
            "error_type": type(exc).__name__,
            "reason": str(exc),
        }
        err_path.write_text(json.dumps(err_record, indent=2), encoding="utf-8")
        return "quarantined", err_record, ""


def export_destination_tables() -> dict[str, Path]:
    """Consolidate all processed JSON records into Parquet, CSV, and Excel destination files."""
    header_rows: list[dict] = []
    line_rows: list[dict] = []

    for json_file in sorted(PROCESSED_DIR.glob("*.json")):
        payload = json.loads(json_file.read_text(encoding="utf-8"))
        if payload.get("status") != "processed":
            continue
        data = payload.get("data", {})
        items = data.get("line_items") or []
        doc_id = payload.get("doc_id")

        header_rows.append(
            {
                "doc_id": doc_id,
                "source_file": payload.get("source_file"),
                "vendor_name": data.get("vendor_name"),
                "invoice_number": data.get("invoice_number"),
                "invoice_date": str(data["invoice_date"]) if data.get("invoice_date") else None,
                "currency": data.get("currency"),
                "subtotal": data.get("subtotal"),
                "tax_amount": data.get("tax_amount"),
                "total_amount": data.get("total_amount"),
                "line_item_count": len(items),
                "status": "processed",
            }
        )

        for idx, item in enumerate(items, start=1):
            line_rows.append(
                {
                    "doc_id": doc_id,
                    "source_file": payload.get("source_file"),
                    "vendor_name": data.get("vendor_name"),
                    "invoice_date": str(data["invoice_date"]) if data.get("invoice_date") else None,
                    "line_number": idx,
                    "description": item.get("description"),
                    "quantity": item.get("quantity"),
                    "unit_price": item.get("unit_price"),
                    "line_total": item.get("line_total"),
                }
            )

    invoice_cols = [
        "doc_id",
        "source_file",
        "vendor_name",
        "invoice_number",
        "invoice_date",
        "currency",
        "subtotal",
        "tax_amount",
        "total_amount",
        "line_item_count",
        "status",
    ]
    line_cols = [
        "doc_id",
        "source_file",
        "vendor_name",
        "invoice_date",
        "line_number",
        "description",
        "quantity",
        "unit_price",
        "line_total",
    ]

    df_invoices = pd.DataFrame(header_rows, columns=invoice_cols)
    df_lines = pd.DataFrame(line_rows, columns=line_cols)

    dest_invoices_parquet = PROCESSED_DIR / "extracted_invoices.parquet"
    dest_lines_parquet = PROCESSED_DIR / "extracted_line_items.parquet"
    dest_csv = PROCESSED_DIR / "extracted_invoices.csv"
    dest_lines_csv = PROCESSED_DIR / "extracted_line_items.csv"
    dest_xlsx = PROCESSED_DIR / "extracted_invoices.xlsx"

    df_invoices.to_parquet(dest_invoices_parquet, engine="pyarrow", index=False)
    df_lines.to_parquet(dest_lines_parquet, engine="pyarrow", index=False)
    df_invoices.to_csv(dest_csv, index=False)
    df_lines.to_csv(dest_lines_csv, index=False)

    with pd.ExcelWriter(dest_xlsx, engine="openpyxl") as writer:
        df_invoices.to_excel(writer, sheet_name="invoices", index=False)
        df_lines.to_excel(writer, sheet_name="line_items", index=False)

    return {
        "invoices_parquet": dest_invoices_parquet,
        "line_items_parquet": dest_lines_parquet,
        "invoices_csv": dest_csv,
        "line_items_csv": dest_lines_csv,
        "invoices_xlsx": dest_xlsx,
    }


with st.sidebar:
    st.header("API Key & Mode")
    mode = st.radio(
        "Extraction Mode",
        options=[
            "Live Gemini AI (Enter Your Key)",
            "No-Key Mode (Rule Parser)",
        ],
        index=0,
    )
    user_api_key = ""
    model_choice = DEFAULT_MODEL
    if mode.startswith("Live Gemini AI"):
        user_api_key = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="Paste your Gemini API key here",
            help="Used only in memory for this browser session. Never saved to disk or GitHub.",
        )
        model_choice = st.text_input(
            "Gemini Model",
            value=DEFAULT_MODEL,
        )

use_gemini = mode.startswith("Live Gemini AI")

# --- Section 1: Batch Source Folder Runner ---
st.subheader("1. Batch Source Folder Runner")
col_src, col_opt = st.columns([3, 1])
with col_src:
    source_folder_input = st.text_input(
        "Source Folder Path (scans all PDFs, JPEGs, PNGs, CSVs, and Excel files)",
        value=str(SOURCE_DIR_DEFAULT),
    )
with col_opt:
    skip_existing = st.checkbox("Skip already processed", value=True)

source_path = Path(source_folder_input)
matched_files = (
    [
        p
        for p in sorted(source_path.rglob("*"))
        if p.is_file() and p.suffix.lower() in ALL_SUPPORTED
    ]
    if source_path.exists() and source_path.is_dir()
    else []
)

pdf_count = sum(1 for p in matched_files if p.suffix.lower() == ".pdf")
img_count = sum(
    1 for p in matched_files if p.suffix.lower() in (IMAGE_AND_PDF_EXTENSIONS - {".pdf"})
)
tab_count = sum(1 for p in matched_files if p.suffix.lower() in TABULAR_EXTENSIONS)

st.caption(
    f"Found **{len(matched_files)}** supported files in `{source_path}` "
    f"({pdf_count} PDF, {img_count} image/JPEG, {tab_count} CSV/Excel)."
)

if st.button("Run Pipeline", type="primary", disabled=len(matched_files) == 0):
    if use_gemini and not (user_api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()):
        st.warning("Enter a Gemini API key in the left sidebar or switch to No-Key Mode.")
    else:
        progress = st.progress(0, text="Starting pipeline...")
        counts = {"processed": 0, "skipped": 0, "quarantined": 0}
        run_rows: list[dict] = []

        for idx, file_item in enumerate(matched_files, start=1):
            progress.progress(
                idx / len(matched_files),
                text=f"Processing ({idx}/{len(matched_files)}): {file_item.name}",
            )
            status, payload, _ = process_single_file(
                file_path=file_item,
                source_name=file_item.name,
                use_gemini=use_gemini,
                api_key=user_api_key,
                model_name=model_choice,
                skip_existing=skip_existing,
            )
            counts[status] = counts.get(status, 0) + 1
            d = payload.get("data", {})
            run_rows.append(
                {
                    "file": file_item.name,
                    "doc_id": payload.get("doc_id"),
                    "status": status,
                    "vendor": d.get("vendor_name"),
                    "date": d.get("invoice_date"),
                    "total": d.get("total_amount"),
                    "text_parquet": str(EXTRACTED_TEXT_DIR / f"{payload.get('doc_id')}.parquet"),
                    "reason": payload.get("reason", ""),
                }
            )

        dest_paths = export_destination_tables()
        progress.progress(1.0, text="Pipeline run complete.")
        st.success(
            f"Done! Processed: **{counts['processed']}** | "
            f"Skipped (duplicates): **{counts['skipped']}** | "
            f"Quarantined: **{counts['quarantined']}**"
        )
        st.caption(
            f"Extracted text Parquet files in `{EXTRACTED_TEXT_DIR}` | "
            f"Destination Parquet files: `{dest_paths['invoices_parquet']}` and `{dest_paths['line_items_parquet']}`"
        )
        st.dataframe(run_rows, use_container_width=True)

# --- Destination Output Preview & Downloads ---
dest_csv_path = PROCESSED_DIR / "extracted_invoices.csv"
dest_xlsx_path = PROCESSED_DIR / "extracted_invoices.xlsx"
dest_inv_parquet = PROCESSED_DIR / "extracted_invoices.parquet"
if dest_csv_path.exists():
    with st.expander("Destination Output Table (extracted_invoices.csv)", expanded=True):
        dest_df = pd.read_csv(dest_csv_path)
        st.dataframe(dest_df, use_container_width=True)
        dcol1, dcol2, dcol3 = st.columns(3)
        with dcol1:
            st.download_button(
                "Download Invoices CSV",
                data=dest_csv_path.read_bytes(),
                file_name="extracted_invoices.csv",
                mime="text/csv",
            )
        with dcol2:
            if dest_xlsx_path.exists():
                st.download_button(
                    "Download Invoices + Line Items Excel (.xlsx)",
                    data=dest_xlsx_path.read_bytes(),
                    file_name="extracted_invoices.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
        with dcol3:
            if dest_inv_parquet.exists():
                st.download_button(
                    "Download Invoices Parquet (.parquet)",
                    data=dest_inv_parquet.read_bytes(),
                    file_name="extracted_invoices.parquet",
                    mime="application/octet-stream",
                )

st.divider()

# --- Section 2: Single-File Upload ---
st.subheader("2. Single-File Upload")
allowed_types = [ext.lstrip(".") for ext in ALL_ALLOWED_EXTENSIONS]
uploaded_file = st.file_uploader(
    f"Upload a single file ({', '.join(ALL_ALLOWED_EXTENSIONS)})",
    type=allowed_types,
)

if uploaded_file is not None:
    suffix = Path(uploaded_file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        temp_path = Path(tmp.name)

    try:
        doc_id = compute_doc_id(temp_path)
        st.info(f"File: **{uploaded_file.name}** | Doc ID: `{doc_id}`")

        with st.spinner("Extracting text and validating against Pydantic schema..."):
            status, payload, extracted_text = process_single_file(
                file_path=temp_path,
                source_name=uploaded_file.name,
                use_gemini=use_gemini,
                api_key=user_api_key,
                model_name=model_choice,
                skip_existing=False,
            )

        if extracted_text:
            st.caption(
                f"Extracted text saved to `{EXTRACTED_TEXT_DIR / f'{doc_id}.parquet'}` with `doc_id={doc_id}`"
            )
            st.subheader("Extracted Text (OCR / Tabular)")
            st.text_area(
                "Raw extracted text",
                value=extracted_text,
                height=180,
                disabled=True,
                label_visibility="collapsed",
            )

        if status == "processed":
            dest_paths = export_destination_tables()
            data = payload["data"]
            st.success(
                f"Saved JSON + Parquet (`{dest_paths['invoices_parquet']}`, `{dest_paths['line_items_parquet']}`) + CSV/Excel"
            )

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Vendor", data.get("vendor_name") or "—")
            col2.metric("Date", str(data.get("invoice_date") or "—"))
            col3.metric("Tax", f"{data.get('tax_amount', 0.0):.2f}")
            col4.metric("Total", f"{data.get('total_amount', 0.0):.2f}")

            if data.get("line_items"):
                st.subheader("Line Items")
                st.dataframe(data["line_items"], use_container_width=True)

            st.subheader("Validated JSON Output")
            st.json(data)
        else:
            st.error(f"Quarantined ({payload.get('error_type')})")
            st.code(payload.get("reason", ""))
    finally:
        temp_path.unlink(missing_ok=True)