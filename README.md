\# Retail Invoice \& Document Ingestion Pipeline



An end-to-end, idempotent document ingestion and data-quality pipeline built with \*\*Python\*\*, \*\*Streamlit\*\*, \*\*Tesseract OCR\*\*, \*\*Pydantic\*\*, and \*\*Apache Parquet\*\* (`pandas` / `pyarrow`). Designed to ingest multi-format retail invoices, store receipts, and supplier spreadsheets into typed, relational Parquet tables ready for downstream \*\*PySpark\*\* analytics.



\---



\## Business Problem \& Engineering Solution



In retail operations, vendor invoices, store receipts, and supplier feeds arrive in inconsistent formats—scanned PDFs, mobile receipt photos, CSVs, and Excel workbooks. Ingesting them directly into analytical tables risks duplicate spend records, OCR/LLM extraction errors, and silent arithmetic discrepancies from unmodeled fees or surcharges.



This pipeline solves those problems with five production-grade data engineering guardrails:



1\. \*\*Idempotent SHA-256 Deduplication (`doc\_id`):\*\* Computes a 16-character SHA-256 content hash per file so re-runs or duplicate files uploaded under different names are detected and skipped immediately.

2\. \*\*Multi-Format Ingestion \& Raw Text Parquet Persistence:\*\* Extracts text from PDFs, images (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.webp`), `.csv`, and `.xlsx` files, persisting raw extracted text per document in `data/extracted\_text/<doc\_id>.parquet` with `doc\_id` for auditability and reprocessing.

3\. \*\*Domain Gating \& Dual Extraction Modes:\*\* Filters out non-invoice documents (such as resumes/CVs) prior to extraction, and supports both \*\*Live Gemini AI\*\* (session-only Bring-Your-Own-Key with `503` retry backoff) and \*\*No-Key Mode\*\* (zero-cost deterministic rule parser).

4\. \*\*Schema \& Arithmetic Contracts (`Pydantic`):\*\* Validates `ExtractedInvoice` and `LineItem` schemas and math consistency (`subtotal + tax` vs. `total\_amount`). Valid records land in `data/processed/`; failed or anomalous records route to `data/quarantine/<doc\_id>.json` with full error lineage.

5\. \*\*PySpark-Ready Columnar Handoff:\*\* Outputs normalized header (`extracted\_invoices.parquet`) and detail (`extracted\_line\_items.parquet`) tables joined via `doc\_id`, alongside CSV and multi-sheet Excel exports.



\---



\## Architecture Flow



```text

Source Files (PDF, PNG/JPG, CSV, XLSX)

&#x20;       │

&#x20;       ▼

\[1. SHA-256 Content Hash -> doc\_id] ──(Duplicate?)──► Skip \& Log

&#x20;       │

&#x20;       ▼

\[2. OCR / Tabular Text Extraction] ──► data/extracted\_text/<doc\_id>.parquet

&#x20;       │

&#x20;       ▼

\[3. Invoice Document Gate + Dual Extractor (Gemini AI / Rule Parser)]

&#x20;       │

&#x20;       ▼

\[4. Pydantic Schema \& Arithmetic Contract]

&#x20;       ├── PASS ──► data/processed/ (<doc\_id>.json, .parquet, .csv, .xlsx)

&#x20;       │                   │

&#x20;       │                   ▼

&#x20;       │            Downstream PySpark Analytics (Tax, Spend \& SKU Rollups)

&#x20;       │

&#x20;       └── FAIL ──► data/quarantine/<doc\_id>.json (Dead-Letter Audit Log)
## Project Structure



```text

doc-extraction-pipeline/

├── app.py                  # Streamlit UI, batch runner, deduplication, validation \& Parquet export

├── src/

│   ├── \_\_init\_\_.py

│   ├── extractor.py        # Gemini structured extraction client

│   ├── ocr.py              # PDF \& image OCR extraction pipeline

│   ├── runner.py           # CLI/batch execution utilities

│   └── schemas.py          # Pydantic ExtractedInvoice \& LineItem data contracts

├── docs/

│   └── screenshots/        # Architecture diagram and pipeline run screenshots

├── data/

│   ├── raw/                # Input documents (git-ignored)

│   ├── extracted\_text/     # Per-document extracted text Parquet files (git-ignored)

│   ├── processed/          # Validated JSON, Parquet, CSV \& Excel outputs (git-ignored)

│   └── quarantine/         # Quarantined failure records (git-ignored)

├── requirements.txt        # Python dependencies

├── packages.txt            # System dependencies (tesseract-ocr) for Linux/Streamlit Cloud

└── README.md

```

