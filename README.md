# Document Intelligence (IDP)

Upload any document, extract metadata, and trace every value back to its place on the page.
Left: the document with highlighted values. Right: extracted fields. Hover either side and a connector line links them.

## Run

This project runs directly on the host. Install and start PostgreSQL separately, then configure
`DATABASE_URL` in the project-root `.env` to a database reachable from this computer. Tesseract OCR
is also needed for scanned documents and images. The backend checks `PATH` and the standard Windows
installation folder; set `TESSERACT_CMD` in `.env` if it is installed elsewhere.
Office-to-PDF conversion uses LibreOffice when installed. Add its `program`
directory to `PATH` or set `SOFFICE_CMD` in `.env` to the full path of
`soffice.exe` (for example, `C:\Program Files\LibreOffice\program\soffice.exe`).
LibreOffice is a system application, not a Python package. Without it, DOCX,
PPTX, and RTF use limited text-focused fallbacks; DOC and ODT conversion
requires LibreOffice.

Copy `.env.example` to `.env`, then configure the database and Google sign-in settings. Start the
backend in one PowerShell terminal:
```powershell
Set-Location backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8001
```

Start the frontend in a second terminal:
```powershell
Set-Location frontend
npm install
npm run dev
```
Open http://localhost:5173. The Vite dev server proxies API and file requests to the backend.

## Google sign-in

The app requires Google OpenID Connect sign-in before documents can be uploaded or viewed.
To configure it:

1. In Google Cloud Console, create an OAuth client ID for a **Web application** and configure its consent screen.
2. Add the exact redirect URI `http://localhost:5173/api/auth/callback`.
3. Copy `.env.example` to `.env`, then set `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, the matching `GOOGLE_REDIRECT_URI`, and a random `SESSION_SECRET` of at least 32 characters.
4. Restart the backend and sign in with a Google account whose email is verified.

Generate a session secret with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
The session is a signed (not encrypted), HTTP-only, SameSite=Lax cookie containing only the Google
subject ID and email; it expires after eight hours. Set `SESSION_HTTPS_ONLY=true`
in HTTPS deployments, and set `FRONTEND_ORIGINS` to the exact comma-separated frontend origins.
Never commit `.env` or expose `GOOGLE_CLIENT_SECRET` to the frontend.

Each document is assigned to the Google subject ID that uploaded it. API reads, edits, extraction,
and page images are owner-checked; the page endpoint does not expose original uploads or internal
JSON/OCR files. Existing documents created before sign-in have no owner and are deliberately
inaccessible until their `.owner` file is assigned to the intended Google subject ID.

## Document deletion and retention

Documents do not expire automatically. Delete a document from browser history or its review
workspace, or call `DELETE /api/documents/{id}`. Deletion removes the result, extracted items,
terminal job records, local document directory, and matching S3 objects when S3 is enabled. A
document with queued or active processing cannot be deleted until that job finishes.

## PostgreSQL persistence

When `DATABASE_URL` is set, the backend stores Google users, document results, extracted items,
and document ownership in PostgreSQL. It creates the required tables additively when the repository
first connects. Without `DATABASE_URL`, local development continues to use `data/<id>/result.json`
and the `.owner` marker.
The signed-in user's recent document history is loaded from this owner-scoped storage on login, so it
is available across browser sessions; the UI shows the 50 most recently updated documents.

Configure `DATABASE_URL` with a PostgreSQL connection URL reachable from the host process. URL-encode
special characters in the password. Existing local documents with matching `.owner` markers are
imported into PostgreSQL when their owner first accesses them; unowned documents remain inaccessible.

## Background processing

Document uploads and re-extraction create durable jobs in PostgreSQL and return a job ID instead
of holding the API request open. Before queuing a browser upload, the frontend inspects the file's
page count and offers optional page selection for multipage documents; leaving the selection blank
processes every page. The frontend polls `GET /api/jobs/{job_id}` and loads the document after its
job completes. Jobs are owner-scoped; failures are reported in job status.

A separate worker must be running to process queued jobs. Leave the backend running and start a
second PowerShell terminal:

```powershell
cd D:\downloads\idp-platform\idp-platform\backend
.\.venv\Scripts\python.exe -m app.worker
```

The worker uses the same `.env`, PostgreSQL connection, and local `data` directory as the backend.
Without a worker, jobs remain queued; PostgreSQL is required for this durable queue.

Uploads and rendering have configurable resource limits. Defaults are 100 MiB per uploaded file,
100 pages per document, 25 frames per multi-frame image, 40 million pixels per rendered page, and 250 million
rendered pixels per document. Configure `MAX_UPLOAD_BYTES`, `MAX_DOCUMENT_PAGES`, `MAX_IMAGE_PIXELS`, and
`MAX_DOCUMENT_PIXELS` in `.env`.

## S3-compatible document storage

Set `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_ACCESS_KEY`, and `S3_SECRET_KEY` to enable private
S3-compatible storage (for example, MinIO). Uploads store source files and processing assets in the
bucket. With PostgreSQL enabled, extraction results and ownership records remain in PostgreSQL;
otherwise, the existing local `result.json` and `.owner` files remain authoritative. Re-extraction
restores missing local assets from the bucket, and authenticated page-image requests read from the
bucket. When S3 is not configured, the existing local-disk asset behavior remains active.

Use a private bucket: the application never exposes bucket URLs publicly. Set `S3_ENDPOINT_URL` to
an endpoint reachable from the backend process. For a durable multi-instance deployment, configure
PostgreSQL as well so document ownership and extraction results are available across instances.
Legacy local assets are copied to S3 when a requested page image is missing there or during
re-extraction.
When deleting from a versioned bucket, the application removes object versions and delete markers;
the S3 credentials therefore need permission to list object versions and delete versions.

## How it works
1. The browser uses `POST /api/documents/inspect` to stage the source and count its pages without OCR/rendering. For multipage documents, the user may enter page numbers/ranges (for example `1-3, 5`); leaving the field blank processes all pages. `POST /api/documents/inspect/{inspection_id}/process` then queues the durable job. Only selected pages are rendered/OCRed/extracted, while original page numbers and total document page count are preserved. The direct `POST /api/documents` endpoint remains available for full-document API uploads. The worker records source metadata (size, MIME type, SHA-256, upload time, page count, PDF properties, and image dimensions/format), normalizes pages (PDF native text, OCR for scans/images, LibreOffice for DOCX/PPTX if installed), and caches word boxes in `words.json`. Small images with few recognized words receive enlarged, overlapping-crop OCR; dimension callouts are preserved in original-page coordinates, used to supplement partial model results, and marked for review.
2. Words are stored in `words.json` with bounding boxes normalized to 0..1, so boxes survive zoom and resize. Small images with few *legible* OCR tokens get enlarged, overlapping-crop OCR even when Tesseract returns many noisy tokens.
3. Auto classification first uses OCR text to identify known built-in profiles. If that is inconclusive and an LLM is configured, Universal Auto asks it to classify from the available page images/text using an open-ended category label, rather than a closed list. Recognized labels route to the built-in invoice, resume, legal, engineering, mechanical, or P&ID profiles. An unfamiliar category is retained as the detected document type and receives general Universal Auto extraction with category-specific field names; it is not silently mapped to a specialist profile. Without an LLM, local rules can identify only their built-in categories and otherwise use general heuristic extraction. Classification selects extraction guidance and schema; it does not change saved OCR words. A P&ID-specific YOLO detector runs only after the selected profile is P&ID.
4. Extraction: Auto selects Gemini first when configured. If Gemini fails, OpenRouter is attempted. With the default `openrouter/free` route (or an explicitly selected `:free` model), a failed API/response attempt or a response with no extractable fields/components is followed by up to two additional currently listed, free models compatible with the document modality, for a maximum of three model attempts per batch. Other valid but low-quality responses are not automatically retried; uncertain fields are marked for review. If all attempts fail or OpenRouter is unavailable, OCR-grounded rules extract labeled values and common typed values (dates, amounts, contact details), marking less-certain matches for review; engineering, mechanical, and P&ID callouts also receive page-grounded OCR fallback fields, which supplement partial model results. Provider failures are recorded, including for explicitly selected providers. Rules are best-effort and cannot guarantee every unlabeled field or complex table in arbitrary documents. The only supported LLM providers are Gemini and OpenRouter. Successful multimodal Vision + Text extraction processes pages in batches, merges duplicate fields/symbols, and records original page numbers. Non-diagram profiles use batches of up to eight pages.

   Users can select **Fast** (default) or **Deep** extraction. Fast uses one model route per batch, a 45-second maximum LLM request timeout, no transient request retries, no optional diagram detail montage or focused specialist pass, and skips Universal Auto's second profile-specific LLM call. Deep retains configured retries and free-model fallbacks, adds adaptive overlapping detail tiles for large diagrams, runs focused drawing/P&ID inventory passes, and retries low-quality OCR on large pages using contrast-enhanced detail crops. These controls reduce avoidable work but cannot guarantee a fixed runtime because provider latency and quotas are external. Deep mode may make more calls and take longer.

   Deep diagram mode attaches a full-page image plus overlapping detail tiles per page (2x2 for ordinary pages; 2x3, 3x2, or 3x3 for large pages, depending on aspect ratio), with up to four pages per request. P&ID extraction runs a focused symbol/tag pass over overlapping crops. Mechanical and general engineering drawing extraction run a focused crop pass when the full-page pass misses a component or feature inventory. For P&IDs, OCR tag candidates are associated with nearby symbols only when the one-to-one spatial match is unambiguous; the OCR tag's page and bbox are retained separately so the association can be reviewed. These extra views improve visibility but add provider latency and cannot guarantee every component or callout. Each value is grounded to OCR words or Vision bounding boxes. Model confidence and OCR-match confidence are kept separately; uncertain fields need review. OCR-unavailable, OCR-failed, and no-readable-text conditions are surfaced as warnings.
   For an assembly, mechanical profiles list distinct named parts as components. A single-piece part drawing instead gets a `Feature Symbol Inventory` (for example holes, slots, bosses, and profiles); those geometric features are not falsely presented as separate components.
   Provider POST requests retry HTTP 429/503 responses and transient transport errors up to `LLM_MAX_RETRIES` times (default: two retries). A connection reset can occur after a provider accepted a request, so a retry may repeat provider work.
   Every result selecting the P&ID profile uses both the LLM and an optional local YOLO detector: the LLM extracts fields and visible tag text, while YOLO adds symbol classes and original-page bounding boxes. Their symbol results are merged; YOLO-only detections remain untagged and marked for review. Configure `PID_MODEL_CHECKPOINT`, `PID_PYTHON`, and optionally `PID_MODEL_CONFIDENCE` in the backend environment. `PID_PYTHON` should point to an isolated environment with Ultralytics installed; the main backend environment does not need that dependency. The detector is not run for general engineering or mechanical drawings. This checkpoint has 32 trained classes (mostly valve types plus selected instruments); it does not cover every possible P&ID equipment class. The detector is research-only; the current checkpoint was trained on the Digitize-PID research dataset, whose license is not established for commercial or production use.
5. Each field includes `{id, key, value, confidence, status, grounding, source: {page, bbox}}`; LLM-produced fields additionally include `model_confidence` and `grounding_confidence`. The UI draws the connector from that bbox to the row ([App.jsx](frontend/src/App.jsx)) and supports re-extraction via `POST /api/documents/{id}/extract`.
6. Edits are saved with `PUT /api/documents/{id}/fields/{fieldId}`.

Image uploads are content-detected with Pillow rather than restricted to a browser extension list. Any image format supported by the installed Pillow build is accepted; HEIC/HEIF additionally requires `pillow-heif`.

The versioned extraction profiles cover invoices, resumes/CVs, legal contracts, engineering drawings, mechanical drawings, and P&ID/engineering diagrams. Auto uses OCR classification when confident and falls back to multimodal visual classification when OCR text is too sparse or noisy. In Deep mode, a supported visual classification can trigger a profile-specific extraction pass; Fast mode skips that second LLM call to reduce latency. P&ID additionally uses its optional P&ID-trained YOLO model, while other drawing types do not use that detector. If no provider is available or the type is unsupported, the result stays in Universal Auto with OCR-grounded fallback fields. Results record the detected type, selected profile and version, classification method, confidence when available, evidence, and whether Universal Auto was used as a fallback. Users can review and correct extracted fields in the UI.

## Not built yet
A user-managed schema registry and a spatial index for thousands of rendered boxes. Adaptive detail tiles
are used for LLM analysis, not a viewport-based tiled renderer. The optional P&ID YOLO detector identifies
symbol classes only; it is not a production-validated model and must not be used for safety-critical decisions.


cd D:\downloads\idp-platform\idp-platform\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8001

 Set-Location D:\downloads\idp-platform\idp-platform\backend
.\.venv\Scripts\python.exe -m app.worker

cd D:\downloads\idp-platform\idp-platform\frontend                                               npm.cmd run dev


Start-Service -Name postgresql-x64-17
Get-Service -Name postgresql-x64-17
Test-NetConnection 127.0.0.1 -Port 5432

Set-Location D:\downloads\idp-platform\idp-platform\backend
.\.venv\Scripts\python.exe -c "from app.main import repository; repository.initialize(); print('PostgreSQL connection OK')"