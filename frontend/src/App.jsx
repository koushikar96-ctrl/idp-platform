import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

const pct = (c) => Math.round(c * 100) + "%";
const fileSize = (bytes) => {
  if (!Number.isFinite(bytes)) return "";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(Math.floor(Math.log(Math.max(bytes, 1)) / Math.log(1024)), units.length - 1);
  return `${(bytes / (1024 ** index)).toFixed(index ? 1 : 0)} ${units[index]}`;
};
const csvCell = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
const parsePageSelection = (input, pageCount) => {
  const value = input.trim();
  if (!value) return null;
  const pages = new Set();
  for (const part of value.split(",")) {
    const match = part.trim().match(/^(\d+)(?:\s*-\s*(\d+))?$/);
    if (!match) throw new Error("Enter pages as numbers or ranges, for example 1-3, 5.");
    const first = Number(match[1]);
    const last = Number(match[2] || match[1]);
    if (first < 1 || last < first || last > pageCount) {
      throw new Error(`Page selections must be between 1 and ${pageCount}.`);
    }
    for (let page = first; page <= last; page += 1) pages.add(page);
  }
  return [...pages].sort((a, b) => a - b);
};
const HISTORY_LIMIT = 50;
const isHistoryRecord = (record) => record && typeof record.id === "string" &&
  /^[a-f0-9]{12}$/.test(record.id) && typeof record.filename === "string";
const formatHistoryDate = (value) => {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Date unavailable" : date.toLocaleString();
};
const download = (name, mimeType, contents) => {
  const url = URL.createObjectURL(new Blob([contents], { type: mimeType }));
  const anchor = document.createElement("a");
  anchor.href = url; anchor.download = name; anchor.click();
  URL.revokeObjectURL(url);
};

export default function App() {
  const [doc, setDoc] = useState(null);
  const [pendingUpload, setPendingUpload] = useState("");
  const [pageInspection, setPageInspection] = useState(null);
  const [pageSelection, setPageSelection] = useState("");
  const [fields, setFields] = useState([]);
  const [symbols, setSymbols] = useState([]);
  const [hover, setHover] = useState(null);
  const [zoom, setZoom] = useState(1);
  const [busy, setBusy] = useState(false);
  const [processingStatus, setProcessingStatus] = useState("");
  const [err, setErr] = useState("");
  const [tick, setTick] = useState(0);
  const [line, setLine] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [history, setHistory] = useState([]);
  const [historyError, setHistoryError] = useState("");
  const [historyLoading, setHistoryLoading] = useState(false);
  const [showFullHistory, setShowFullHistory] = useState(false);
  const [authLoading, setAuthLoading] = useState(true);
  const [authConfigured, setAuthConfigured] = useState(false);
  const [authUser, setAuthUser] = useState(null);
  const [authError, setAuthError] = useState("");
  const [processingLimits, setProcessingLimits] = useState(null);
  const [fieldSaveStatus, setFieldSaveStatus] = useState({});
  const [editingFieldId, setEditingFieldId] = useState(null);
  const [fieldEditValue, setFieldEditValue] = useState("");

  // Extraction configuration state
  const [providers, setProviders] = useState([]);
  const [documentProfiles, setDocumentProfiles] = useState([]);
  const [provider, setProvider] = useState("auto");
  const [documentProfile, setDocumentProfile] = useState("auto");
  const [extractionMode, setExtractionMode] = useState("fast");
  const [model, setModel] = useState("");
  const [schemaFields, setSchemaFields] = useState("");
  const [instructions, setInstructions] = useState("");
  const [vision, setVision] = useState(true);
  const [showConfig, setShowConfig] = useState(false);

  const boxes = useRef({}), rows = useRef({}), leftRef = useRef(), rightRef = useRef();
  const fileInput = useRef(null);

  const bump = useCallback(() => requestAnimationFrame(() => setTick((t) => t + 1)), []);
  useEffect(() => {
    window.addEventListener("resize", bump);
    return () => window.removeEventListener("resize", bump);
  }, [bump]);

  useEffect(() => {
    fetch("/api/auth/me")
      .then(async (response) => {
        if (!response.ok) throw new Error("Could not check the sign-in status.");
        return response.json();
      })
      .then((data) => {
        setAuthConfigured(Boolean(data.configured));
        setAuthUser(data.user || null);
      })
      .catch((error) => setAuthError(error.message))
      .finally(() => setAuthLoading(false));
  }, []);

  useEffect(() => {
    fetch("/api/providers")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!data?.providers) throw new Error("The backend is unavailable. Start the API server to load extraction providers.");
        setProviders(data.providers);
        if (data?.document_profiles) setDocumentProfiles(data.document_profiles);
        setProcessingLimits(data?.limits || null);
      })
      .catch((error) => setErr(error.message));
  }, []);

  useEffect(() => {
    setHistory([]);
    setHistoryError("");
    if (!authUser?.sub) {
      setHistoryLoading(false);
      return;
    }

    const controller = new AbortController();
    setHistoryLoading(true);
    fetch("/api/documents", { signal: controller.signal })
      .then(async (response) => {
        const records = await response.json().catch(() => null);
        if (!response.ok) throw new Error(records?.detail || "Could not load your account history.");
        if (!Array.isArray(records)) throw new Error("The server returned invalid account history.");
        return records;
      })
      .then((records) => {
        if (!controller.signal.aborted) {
          setHistory(records.filter(isHistoryRecord).slice(0, HISTORY_LIMIT));
        }
      })
      .catch((error) => {
        if (!controller.signal.aborted) setHistoryError(error.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setHistoryLoading(false);
      });

    return () => controller.abort();
  }, [authUser?.sub]);

  const selectedMeta = providers.find((p) => p.id === provider);
  const modelPlaceholder = selectedMeta?.default_model || "Default model";

  function chooseFile() {
    if (!busy && !hasPendingFieldSave) fileInput.current?.click();
  }

  async function waitForJob(jobId) {
    while (true) {
      await new Promise((resolve) => window.setTimeout(resolve, 1000));
      const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      const job = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(job.detail || "Could not check processing status.");
      }
      if (job.status === "failed") {
        throw new Error(job.error || "Document processing failed.");
      }
      if (job.status === "completed") {
        setProcessingStatus("Loading results…");
        const documentResponse = await fetch(`/api/documents/${job.document_id}`);
        const document = await documentResponse.json().catch(() => ({}));
        if (!documentResponse.ok) {
          throw new Error(document.detail || "Processing finished, but the document could not be loaded.");
        }
        return document;
      }
      if (job.status === "queued") {
        setProcessingStatus("Waiting in the processing queue…");
      } else if (job.status === "processing") {
        setProcessingStatus("Extracting your document…");
      } else {
        throw new Error("The server returned an unknown processing status.");
      }
    }
  }

  function showHistory() {
    setDoc(null);
    setHover(null);
    setErr("");
    setFieldSaveStatus({});
    setEditingFieldId(null);
    setFieldEditValue("");
  }

  function rememberDocument(document) {
    const record = {
      id: document.id,
      filename: document.filename,
      document_type: document.document_type || "",
      page_count: document.metadata?.page_count
        ?? (Array.isArray(document.pages) ? document.pages.length : 0),
      processed_at: new Date().toISOString(),
    };
    const next = [record, ...history.filter((item) => item.id !== record.id)].slice(0, HISTORY_LIMIT);
    setHistory(next);
    setHistoryError("");
  }

  async function upload(file) {
    if (!file) return;
    if (processingLimits && file.size > processingLimits.max_upload_bytes) {
      setErr(`This file exceeds the ${fileSize(processingLimits.max_upload_bytes)} upload limit.`);
      return;
    }
    setPendingUpload(file.name);
    setPageInspection(null);
    setPageSelection("");
    setBusy(true); setErr(""); setProcessingStatus("Uploading document for page inspection…");
    try {
      const body = new FormData();
      body.append("file", file);
      const response = await fetch("/api/documents/inspect", { method: "POST", body });
      const inspection = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(inspection.detail || "Could not inspect the document.");
      if (!inspection.inspection_id || !Number.isInteger(inspection.page_count)) {
        throw new Error("The server did not return document page information.");
      }
      setPageInspection(inspection);
      if (inspection.page_count > 1) {
        setBusy(false);
        setProcessingStatus("");
        return;
      }
      await processInspectedUpload(inspection, null);
    } catch (error) {
      setPageInspection(null);
      setPendingUpload("");
      setErr(error.message);
      setBusy(false);
      setProcessingStatus("");
    }
  }

  async function processInspectedUpload(inspection, selectedPages) {
    if (selectedPages === undefined) {
      try {
        selectedPages = parsePageSelection(pageSelection, pageInspection.page_count);
      } catch (error) {
        setErr(error.message);
        return;
      }
    }
    setBusy(true); setErr(""); setProcessingStatus("Queuing document processing…");
    try {
      const response = await fetch(
        `/api/documents/inspect/${encodeURIComponent(inspection.inspection_id)}/process`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            provider,
            model: model.trim() || null,
            schema_fields: schemaFields.trim() || null,
            instructions: instructions.trim() || null,
            vision,
            document_profile: documentProfile,
            extraction_mode: extractionMode,
            selected_pages: selectedPages,
          }),
        },
      );
      const job = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(job.detail || "Could not queue document processing.");
      if (!job.job_id) throw new Error("The server did not return a processing job.");
      const d = await waitForJob(job.job_id);
      rememberDocument(d);
      setDoc(d); setFields(d.fields); setSymbols(d.symbols || []); setHover(null);
      setFieldSaveStatus({});
      setEditingFieldId(null); setFieldEditValue("");
      setPageInspection(null);
      setPageSelection("");
      setPendingUpload("");
    } catch (error) {
      setErr(error.message);
    } finally {
      setBusy(false);
      setProcessingStatus("");
    }
  }

  async function cancelPageInspection() {
    if (!pageInspection) return;
    setBusy(true); setErr("");
    try {
      const response = await fetch(
        `/api/documents/inspect/${encodeURIComponent(pageInspection.inspection_id)}`,
        { method: "DELETE" },
      );
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(result.detail || "Could not discard the staged upload.");
      setPageInspection(null);
      setPageSelection("");
      setPendingUpload("");
    } catch (error) {
      setErr(error.message);
    } finally {
      setBusy(false);
    }
  }

  async function reopenDocument(documentId) {
    setBusy(true); setErr("");
    try {
      const res = await fetch(`/api/documents/${documentId}`);
      if (!res.ok) throw new Error((await res.json()).detail || "Could not reopen this document.");
      const d = await res.json();
      setDoc(d); setFields(d.fields || []); setSymbols(d.symbols || []);
      setHover(null); setZoom(1); setFieldSaveStatus({});
      setEditingFieldId(null); setFieldEditValue("");
    } catch (e) { setErr(e.message); }
    setBusy(false);
  }

  async function reextract() {
    if (!doc) return;
    setBusy(true); setErr(""); setProcessingStatus("Queuing re-extraction…");
    try {
      const res = await fetch(`/api/documents/${doc.id}/extract`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider,
          document_profile: documentProfile,
          model: model.trim() || null,
          schema_fields: schemaFields.trim() || null,
          instructions: instructions.trim() || null,
          vision,
          extraction_mode: extractionMode,
        }),
      });
      const job = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(job.detail || "Re-extraction failed");
      if (!job.job_id) throw new Error("The server did not return a processing job.");
      const d = await waitForJob(job.job_id);
      rememberDocument(d);
      setDoc(d); setFields(d.fields); setSymbols(d.symbols || []); setHover(null);
      setFieldSaveStatus({});
      setEditingFieldId(null); setFieldEditValue("");
    } catch (e) { setErr(e.message); }
    finally { setBusy(false); setProcessingStatus(""); }
  }

  async function save(f, value) {
    if (fieldSaveStatus[f.id] === "saving") return;
    setFieldSaveStatus((all) => ({ ...all, [f.id]: "saving" }));
    try {
      const response = await fetch(`/api/documents/${doc.id}/fields/${f.id}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ value }),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(result.detail || "Could not save this edit.");
      const savedField = result;
      setFields((all) => all.map((item) => item.id === f.id ? savedField : item));
      setDoc((current) => current && current.id === doc.id
        ? { ...current, fields: current.fields.map((item) => item.id === f.id ? savedField : item) }
        : current);
      setFieldSaveStatus((all) => ({ ...all, [f.id]: "saved" }));
      setEditingFieldId(null);
      setFieldEditValue("");
    } catch (error) {
      setFieldSaveStatus((all) => ({ ...all, [f.id]: error.message || "Could not save this edit." }));
    }
  }

  function beginFieldEdit(field) {
    setEditingFieldId(field.id);
    setFieldEditValue(String(field.value ?? ""));
    setFieldSaveStatus((all) => {
      const next = { ...all };
      delete next[field.id];
      return next;
    });
  }

  function cancelFieldEdit(fieldId) {
    setEditingFieldId(null);
    setFieldEditValue("");
    setFieldSaveStatus((all) => {
      const next = { ...all };
      delete next[fieldId];
      return next;
    });
  }

  async function deleteDocument(documentId) {
    if (hasPendingFieldSave) {
      setErr("Wait for the field edit to finish saving before deleting this document.");
      return;
    }
    const record = history.find((item) => item.id === documentId);
    const filename = record?.filename || (doc?.id === documentId ? doc.filename : "this document");
    if (!window.confirm(`Permanently delete "${filename}" and its stored extraction data?`)) return;
    setBusy(true);
    setErr("");
    try {
      const response = await fetch(`/api/documents/${documentId}`, { method: "DELETE" });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(result.detail || "Could not delete this document.");
      const nextHistory = history.filter((item) => item.id !== documentId);
      setHistory(nextHistory);
      setHistoryError("");
      if (doc?.id === documentId) {
        setDoc(null);
        setFields([]);
        setSymbols([]);
        setHover(null);
        setFieldSaveStatus({});
        setEditingFieldId(null);
        setFieldEditValue("");
      }
    } catch (error) {
      setErr(error.message);
    } finally {
      setBusy(false);
    }
  }

  async function signOut() {
    setBusy(true);
    setErr("");
    try {
      const response = await fetch("/api/auth/logout", { method: "POST" });
      if (!response.ok) throw new Error("Could not sign out. Please try again.");
      setAuthUser(null);
      setDoc(null);
      setFields([]);
      setSymbols([]);
      setEditingFieldId(null);
      setFieldEditValue("");
    } catch (error) {
      setErr(error.message);
    } finally {
      setBusy(false);
    }
  }

  function downloadJson() {
    if (!doc) return;
    download(`${doc.filename || "extraction"}.extracted.json`, "application/json", JSON.stringify(doc, null, 2));
  }

  function downloadCsv() {
    if (!doc) return;
    const rows = [
      ["record_type", "name", "value_or_tag", "page", "confidence", "status", "grounding"],
      ...fields.map((field) => ["field", field.key, field.value, field.source?.page, field.confidence, field.status, field.grounding]),
      ...symbols.map((symbol) => ["component", symbol.component_name || symbol.symbol_type, symbol.tag_number,
        symbol.source?.page, symbol.confidence, symbol.status, symbol.grounding]),
    ];
    download(`${doc.filename || "extraction"}.extracted.csv`, "text/csv;charset=utf-8", rows.map((row) => row.map(csvCell).join(",")).join("\n"));
  }

  function hoverDocumentItem(id) {
    setHover(id);
    rows.current[id]?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  // Connector line: box on the document -> row in the data panel. Recomputed on scroll/zoom/resize.
  useLayoutEffect(() => {
    const b = boxes.current[hover], r = rows.current[hover];
    if (!hover || !b || !r) return setLine(null);
    const lp = leftRef.current.getBoundingClientRect(), rp = rightRef.current.getBoundingClientRect();
    const br = b.getBoundingClientRect(), rr = r.getBoundingClientRect();
    const clamp = (y, p) => Math.min(Math.max(y, p.top + 6), p.bottom - 6);
    const ya = br.top + br.height / 2, yb = rr.top + rr.height / 2;
    setLine({
      x1: Math.min(br.right, lp.right), y1: clamp(ya, lp), x2: rr.left, y2: clamp(yb, rp),
      off: ya < lp.top || ya > lp.bottom || yb < rp.top || yb > rp.bottom,
    });
  }, [hover, tick, zoom, fields]);

  const mx = line ? (line.x1 + line.x2) / 2 : 0;
  const reviewItems = [...fields, ...symbols];
  const hasPendingFieldSave = Object.values(fieldSaveStatus).includes("saving");
  const providerWasRateLimited = /\b429\b|rate.?limit/i.test(doc?.llm_error || "");
  const pidProfileUnverified = doc?.document_profile === "pid"
    && !/p&id/i.test(doc?.classification?.detected_document_type || "");
  const mechanicalFeatureInventory = doc?.document_profile === "mechanical_drawing"
    && symbols.length === 0
    && fields.some((field) => field.key?.toLowerCase() === "feature symbol inventory");
  const usedUpscaledOcr = doc?.ocr_warnings?.some((warning) =>
    /enlarged low-resolution image pass/i.test(warning));
  const foundNoReadableOcr = doc?.ocr_warnings?.some((warning) =>
    /found no readable text/i.test(warning));

  const configPanel = (
    <section className="config-bar" aria-label="Extraction settings">
      <div className="config-field">
        <label htmlFor="provider-select">Provider</label>
        <select id="provider-select" value={provider} onChange={(e) => setProvider(e.target.value)} disabled={busy}>
          <option value="auto">Auto (LLM first; heuristic last resort)</option>
          {providers.map((p) => (
            <option key={p.id} value={p.id}>
              {p.label} {p.configured ? "✓" : "(not configured)"}
            </option>
          ))}
        </select>
      </div>
      <div className="config-field">
        <label htmlFor="extraction-mode-select">Extraction depth</label>
        <select id="extraction-mode-select" value={extractionMode}
          onChange={(e) => setExtractionMode(e.target.value)} disabled={busy}>
          <option value="fast">Fast · fewer model calls</option>
          <option value="deep">Deep · more diagram/OCR passes</option>
        </select>
      </div>
      <div className="config-field">
        <label htmlFor="document-profile-select">Document profile</label>
        <select id="document-profile-select" value={documentProfile}
          onChange={(e) => setDocumentProfile(e.target.value)} disabled={busy}>
          {documentProfiles.length === 0 && <option value="auto">Universal Auto</option>}
          {documentProfiles.map((profile) => (
            <option key={profile.id} value={profile.id} title={profile.description}>
              {profile.label}{profile.version ? ` · v${profile.version}` : ""}
            </option>
          ))}
        </select>
      </div>
      <div className="config-field">
        <label htmlFor="model-input">Model</label>
        <input id="model-input" type="text" value={model} onChange={(e) => setModel(e.target.value)}
          placeholder={modelPlaceholder} disabled={busy || provider === "heuristic"} />
      </div>
      <div className="config-field config-wide">
        <label htmlFor="schema-input">Schema fields (optional)</label>
        <input id="schema-input" type="text" value={schemaFields} onChange={(e) => setSchemaFields(e.target.value)}
          placeholder="e.g. Invoice Number, Date, Vendor, Total (blank = auto-detect)"
          disabled={busy || provider === "heuristic"} />
      </div>
      <div className="config-field config-wide">
        <label htmlFor="instructions-input">Instructions (optional)</label>
        <input id="instructions-input" type="text" value={instructions} onChange={(e) => setInstructions(e.target.value)}
          placeholder="e.g. Normalize dates or extract table totals"
          disabled={busy || provider === "heuristic"} />
      </div>
      <label className="config-check">
        <input type="checkbox" checked={vision} onChange={(e) => setVision(e.target.checked)}
          disabled={busy || provider === "heuristic"} />
        <span>Vision (page images)</span>
      </label>
      {doc && (
        <button type="button" className="reextract-btn" onClick={reextract}
          disabled={busy || hasPendingFieldSave}>
          {busy ? "Processing…" : "Re-extract"}
        </button>
      )}
    </section>
  );

  if (authLoading) {
    return <main className="auth-gate" aria-live="polite">Checking sign-in status…</main>;
  }

  if (!authUser) {
    return (
      <div className="app landing-app">
        <header className="site-header">
          <div className="brand">
            <span className="brand-mark" aria-hidden="true">ID</span>
            <div>
              <h1>Document Intelligence</h1>
              <p>Sign in to access your documents</p>
            </div>
          </div>
        </header>
        <main className="auth-gate">
          <section className="auth-card">
            <p className="site-kicker">DOCUMENT WORKSPACE</p>
            <h2>Sign in to continue</h2>
            <p>Use your Google account to securely access your documents.</p>
            {authError && <p className="error" role="alert">{authError}</p>}
            {!authConfigured && (
              <p className="auth-setup" role="status">
                Google sign-in is not configured. Set GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET,
                GOOGLE_REDIRECT_URI, and a 32-character SESSION_SECRET in the backend environment.
              </p>
            )}
            <button type="button" className="site-cta auth-login" disabled={!authConfigured}
              onClick={() => window.location.assign("/api/auth/login")}>
              Continue with Google <span aria-hidden="true">→</span>
            </button>
          </section>
        </main>
      </div>
    );
  }

  return (
    <div className={doc || pendingUpload ? "app has-document" : "app landing-app"}>
      <input ref={fileInput} className="site-file-input" type="file" aria-label="Choose a document"
        disabled={busy || hasPendingFieldSave} onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) upload(file);
          e.target.value = "";
        }} />
      <header className={doc || pendingUpload ? "workspace-header" : "site-header"}>
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">ID</span>
          <div>
            <h1>Document Intelligence</h1>
            <p>{doc || pendingUpload ? "Document review workspace" : "Structured document processing"}</p>
          </div>
        </div>
        {pendingUpload ? (
          <div className="tools">
            <span className="meta">{pendingUpload}</span>
            <span className="auth-user">{authUser.email}</span>
          </div>
        ) : doc ? (
          <div className="tools">
              <span className="meta">{doc.filename} · {fields.length} fields</span>
              <button onClick={() => setZoom((z) => Math.max(0.5, z - 0.25))} aria-label="Zoom out">−</button>
              <span>{pct(zoom)}</span>
              <button onClick={() => setZoom((z) => Math.min(4, z + 0.25))} aria-label="Zoom in">+</button>
              <button type="button" onClick={showHistory} disabled={busy || hasPendingFieldSave}>History</button>
              <button type="button" onClick={() => setShowConfig((s) => !s)} aria-expanded={showConfig}>
                {showConfig ? "Hide LLM" : "LLM Settings"}
              </button>
              <button type="button" onClick={reextract} disabled={busy || hasPendingFieldSave}>
                {busy ? "Processing…" : "Re-extract"}
              </button>
              <button type="button" onClick={downloadCsv} disabled={busy}>Download CSV</button>
              <button type="button" onClick={downloadJson} disabled={busy}>Download JSON</button>
              <button type="button" className="primary" onClick={chooseFile} disabled={busy}>
                {busy ? "Processing…" : "Upload document"}
              </button>
              <span className="auth-user">{authUser.email}</span>
              <button type="button" onClick={signOut} disabled={busy || hasPendingFieldSave}>Sign out</button>
          </div>
        ) : (
          <nav className="site-nav" aria-label="Main navigation">
            <a href="#product">Platform</a>
            <a href="#process">How it works</a>
            <a href="#history">History</a>
            <span className="auth-user">{authUser.email}</span>
            <button type="button" onClick={signOut} disabled={busy || hasPendingFieldSave}>Sign out</button>
            <button type="button" className="site-nav-cta" onClick={chooseFile} disabled={busy}>Upload a document</button>
          </nav>
        )}
      </header>
      {err && <div className="error" role="alert">{err}</div>}
      {doc?.llm_error && (
        <div className="warning" role="status">
          {providerWasRateLimited
            ? "The selected free-model route was rate-limited or returned no usable extraction. Try Auto or Gemini, or retry later."
            : "Automatic extraction was limited. Please review the results for completeness."}
        </div>
      )}
      {doc?.llm_warning && (
        <div className="warning" role="status">
          Image interpretation was limited. Please review the extracted fields and components.
        </div>
      )}
      {mechanicalFeatureInventory && (
        <div className="warning" role="status">
          This drawing has geometric features rather than separately named assembly parts. Review Feature Symbol
          Inventory for holes, slots, and profiles; only distinct assembly parts appear under Detected components.
        </div>
      )}
      {doc?.symbol_detection && (
        doc.symbol_detection.status !== "completed" ? (
          <div className="warning" role="status">
            The local P&amp;ID symbol detector {doc.symbol_detection.status === "unavailable"
              ? "is not configured or available"
              : "did not complete on every page"}.
            Review the symbol inventory; YOLO-only detections are always marked for review.
          </div>
        ) : doc.symbol_detection.detections?.length === 0 ? (
          <div className="warning" role="status">
            The local P&amp;ID symbol detector completed but found no symbols. Review the drawing and extracted inventory.
          </div>
        ) : null
      )}
      {pidProfileUnverified && (
        <div className="warning" role="status">
          OCR could not confirm that this is a P&amp;ID. The YOLO model recognizes P&amp;ID symbols only;
          for a dimensioned part drawing, select Mechanical Drawing before re-extracting.
        </div>
      )}
      {doc?.ocr_warnings?.length > 0 && (
        <div className="warning" role="status">
          {usedUpscaledOcr
            ? "OCR enlarged this low-resolution drawing to recover text; verify all dimension callouts."
            : foundNoReadableOcr
              ? "OCR found no readable text. Upload a higher-resolution original for reliable dimension extraction."
              : "Some document text could not be read automatically. Please review the results."}
        </div>
      )}

      {pendingUpload ? (
        pageInspection && !busy ? (
          <main className="workspace">
            <div className="workspace-intro">
              <div>
                <span className="eyebrow">DOCUMENT WORKSPACE</span>
                <h2>{pendingUpload}</h2>
                <p>{pageInspection.page_count} pages found. Choose a subset or leave the field blank to process all pages.</p>
              </div>
              <span className="review-status"><span aria-hidden="true" />Choose pages</span>
            </div>
            <section className="panel page-selection-panel">
              <div className="panel-heading">
                <div>
                  <h2>Optional page selection</h2>
                  <p>Only selected pages will be rendered, OCRed, and sent for extraction.</p>
                </div>
              </div>
              <div className="page-selection-body">
                <div className="config-field config-wide">
                  <label htmlFor="page-selection-input">Pages to process</label>
                  <input id="page-selection-input" type="text" value={pageSelection}
                    onChange={(event) => setPageSelection(event.target.value)}
                    placeholder={`All pages (default) or e.g. 1, ${Math.min(2, pageInspection.page_count)}`}
                    aria-describedby="page-selection-help" />
                  <span id="page-selection-help" className="page-selection-help">
                    Enter page numbers and ranges separated by commas. Leave blank to process all {pageInspection.page_count} pages.
                  </span>
                </div>
                <div className="page-selection-actions">
                  <button type="button" onClick={cancelPageInspection} disabled={busy}>Cancel</button>
                  <button type="button" className="primary"
                    onClick={() => processInspectedUpload(pageInspection)}
                    disabled={busy}>
                    {pageSelection.trim() ? "Process selected pages" : "Process all pages"}
                  </button>
                </div>
              </div>
            </section>
          </main>
        ) : (
        <main className="workspace">
          <div className="workspace-intro">
            <div>
              <span className="eyebrow">DOCUMENT WORKSPACE</span>
              <h2>{pendingUpload}</h2>
              <p>{processingStatus || "Preparing your document…"}</p>
            </div>
            <span className="review-status"><span aria-hidden="true" />Processing</span>
          </div>
          <section className="panel" aria-live="polite">
            <div className="panel-heading">
              <div>
                <h2>Processing your document</h2>
                <p>{processingStatus || "Uploading document…"}</p>
              </div>
            </div>
            <p className="hint pad">
              This workspace will show the extracted fields and source document when processing is complete.
            </p>
          </section>
        </main>
        )
      ) : !doc ? (
        <main className="site-main">
          <section className="site-hero" id="product" aria-labelledby="site-title">
            <div className="site-hero-copy">
              <p className="site-kicker"><span aria-hidden="true" /> DOCUMENT INTELLIGENCE FOR YOUR WORKFLOW</p>
              <h2 id="site-title">Make every document <span>usable data.</span></h2>
              <p className="site-lead">
                Extract structured information from PDFs, scans, images, and Office files.
                Review results against their source before exporting.
              </p>
              <div className="site-hero-actions">
                <button type="button" className="site-cta" onClick={chooseFile} disabled={busy}>
                  Start an extraction <span aria-hidden="true">→</span>
                </button>
                <a href="#process">See how it works <span aria-hidden="true">↓</span></a>
              </div>
              <div className="site-hero-notes">
                <span>Source-linked review</span>
                <span>Editable extracted fields</span>
                <span>CSV and JSON export</span>
              </div>
            </div>
            <div className="site-hero-visual" role="img" aria-label="Illustration showing a document field connected to reviewed structured data">
              <div className="visual-label">FROM SOURCE DOCUMENT TO VERIFIED FIELDS</div>
              <div className="visual-canvas">
                <div className="source-sheet">
                  <div className="sheet-heading"><span>DOCUMENT</span><span>PAGE 01</span></div>
                  <div className="sheet-title" />
                  <div className="sheet-line long" />
                  <div className="sheet-line medium" />
                  <div className="sheet-row">
                    <span>Invoice number</span>
                    <strong>INV-2048</strong>
                  </div>
                  <div className="sheet-line long" />
                  <div className="sheet-line short" />
                  <div className="sheet-foot">ILLUSTRATIVE EXAMPLE</div>
                </div>
                <div className="source-connector" aria-hidden="true"><span /></div>
                <div className="result-sheet">
                  <div className="result-heading"><span>EXTRACTED FIELD</span><b>REVIEW</b></div>
                  <div className="result-key">Invoice number</div>
                  <div className="result-value">INV-2048</div>
                  <div className="result-source"><span aria-hidden="true">↗</span> Located on page 1</div>
                </div>
              </div>
              <p className="visual-caption">Source context stays connected to extracted data.</p>
            </div>
          </section>

          <section className="site-format-strip" aria-label="Supported document types and workflow features">
            <div><span className="strip-label">WORKS WITH</span><strong>PDFs &amp; scans</strong></div>
            <div><strong>Images &amp; Office files</strong></div>
            <div><strong>Configurable extraction</strong></div>
            <div><strong>Review before export</strong></div>
          </section>

          <section className="site-process" id="process" aria-labelledby="process-title">
            <div className="site-section-heading">
              <p className="site-kicker">HOW IT WORKS</p>
              <h2 id="process-title">A practical path from file to structured results.</h2>
              <p>Keep source material and extracted information together throughout the review.</p>
            </div>
            <div className="process-grid">
              <article className="process-step">
                <span className="step-number">01</span>
                <div><h3>Upload a document</h3><p>Choose a PDF, scan, image, or supported Office file to begin.</p></div>
              </article>
              <article className="process-step">
                <span className="step-number">02</span>
                <div><h3>Review the extraction</h3><p>Inspect and edit fields, with source locations available for verification.</p></div>
              </article>
              <article className="process-step">
                <span className="step-number">03</span>
                <div><h3>Export your data</h3><p>Download reviewed field and component data as CSV or JSON.</p></div>
              </article>
            </div>
          </section>

          <section className="site-history" id="history" aria-labelledby="history-title">
            <div className="history-heading">
              <div>
                <p className="site-kicker">ACCOUNT HISTORY</p>
                <h2 id="history-title">Recently processed documents</h2>
                <p>Your recent documents are saved to your account and remain available after you sign in again.</p>
              </div>
              {history.length > 6 && (
                <button type="button" className="history-toggle" onClick={() => setShowFullHistory((shown) => !shown)}>
                  {showFullHistory ? "Show recent" : `View all ${history.length}`}
                </button>
              )}
            </div>
            {historyError && <p className="history-error" role="status">{historyError}</p>}
            {historyLoading ? (
              <p className="history-loading" role="status">Loading your account history…</p>
            ) : history.length ? (
              <div className="history-list">
                {(showFullHistory ? history : history.slice(0, 6)).map((record) => (
                  <article className="history-entry" key={record.id}>
                    <span className="history-file-mark" aria-hidden="true">DOC</span>
                    <div className="history-file-info">
                      <h3>{record.filename}</h3>
                      <p>
                        {record.document_type ? `${record.document_type} · ` : ""}
                        {record.page_count || 0} {(record.page_count || 0) === 1 ? "page" : "pages"}
                        {" · "}{formatHistoryDate(record.processed_at)}
                      </p>
                    </div>
                    <div className="history-actions">
                      <button type="button" className="history-open" onClick={() => reopenDocument(record.id)}
                        disabled={busy || hasPendingFieldSave}>
                        {busy ? "Loading…" : "Open document"} <span aria-hidden="true">→</span>
                      </button>
                      <button type="button" className="history-delete" onClick={() => deleteDocument(record.id)}
                        disabled={busy || hasPendingFieldSave} aria-label={`Delete ${record.filename}`}>
                        Delete
                      </button>
                    </div>
                  </article>
                ))}
              </div>
            ) : (
              <div className="history-empty">
                <strong>No documents yet</strong>
                <p>Documents processed while signed into this account will appear here.</p>
              </div>
            )}
          </section>

          <section className="site-start" id="start" aria-labelledby="start-title">
            <div className="site-start-heading">
              <div>
                <p className="site-kicker">GET STARTED</p>
                <h2 id="start-title">Bring a document into the workspace.</h2>
              </div>
              <span className="start-index">DOCUMENT EXTRACTION <b>01 / 01</b></span>
            </div>
            <div className={`site-dropzone${dragging ? " is-dragging" : ""}${busy ? " is-busy" : ""}`}
              role="button" tabIndex={0} aria-label="Choose a document or drop one here" aria-disabled={busy}
              onClick={chooseFile}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") { e.preventDefault(); chooseFile(); }
              }}
              onDragEnter={(e) => { e.preventDefault(); setDragging(true); }}
              onDragOver={(e) => e.preventDefault()}
              onDragLeave={(e) => {
                if (!e.currentTarget.contains(e.relatedTarget)) setDragging(false);
              }}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                if (!busy && !hasPendingFieldSave) upload(e.dataTransfer.files[0]);
              }}>
              <span className="drop-icon" aria-hidden="true">
                <svg viewBox="0 0 32 32" fill="none">
                  <path d="M16 21V7m0 0L10.5 12.5M16 7l5.5 5.5M7 20v5h18v-5" />
                </svg>
              </span>
              <span className="drop-copy">
                <strong aria-live="polite">{busy ? processingStatus || "Processing…" : "Drop a document here"}</strong>
                <span>
                  or <b>browse files</b> · PDF, scans, images, and Office files
                  {processingLimits && ` · ${fileSize(processingLimits.max_upload_bytes)} max · ${processingLimits.max_document_pages} pages · ${processingLimits.max_image_frames} image frames · ${Math.round(processingLimits.max_image_pixels / 1_000_000)} MP/page · ${Math.round(processingLimits.max_document_pixels / 1_000_000)} MP total`}
                </span>
              </span>
              <span className="drop-action">Choose file <span aria-hidden="true">→</span></span>
            </div>
            <details className="site-settings">
              <summary>Customize extraction <span>Optional settings</span></summary>
              {configPanel}
            </details>
          </section>

          <footer className="site-footer">
            <span className="footer-brand">Document Intelligence</span>
            <nav aria-label="Footer navigation">
              <a href="#product">Platform</a>
              <a href="#process">How it works</a>
              <a href="#history">History</a>
            </nav>
            <span>Extract · review · export</span>
          </footer>
        </main>
      ) : (
        <main className="workspace">
          {showConfig && configPanel}
          <div className="workspace-intro">
            <div>
              <span className="eyebrow">DOCUMENT WORKSPACE</span>
              <h2>{doc.filename}</h2>
              <p>
                {doc.pages.length === (doc.metadata?.page_count ?? doc.pages.length)
                  ? `${doc.pages.length} ${doc.pages.length === 1 ? "page" : "pages"}`
                  : `${doc.pages.length} selected of ${doc.metadata.page_count} pages`}
                {doc.document_type ? ` · ${doc.document_type}` : ""}
              </p>
              {doc.metadata && (
                <div className="document-properties" aria-label="File properties">
                  {doc.document_profile && (
                    <span>
                      Profile: {documentProfiles.find((profile) => profile.id === doc.document_profile)?.label
                        || doc.document_profile.replaceAll("_", " ")}
                      {doc.classification?.profile_version
                        ? ` · v${doc.classification.profile_version}`
                        : ""}
                    </span>
                  )}
                  {doc.classification && (
                    <span>
                      {doc.classification.method === "user_selected_profile"
                        ? "Auto-classification bypassed · profile selected manually"
                        : `Detected: ${doc.classification.detected_document_type}${
                          Number.isFinite(doc.classification.confidence)
                            ? ` · ${Math.round(doc.classification.confidence * 100)}% confidence`
                            : " · visual classification"
                        }${doc.classification.auto_fallback_used ? " · Universal Auto fallback" : ""}`}
                    </span>
                  )}
                </div>
              )}
            </div>
            <span className="review-status"><span aria-hidden="true" />Ready for review</span>
          </div>

          <div className="workspace-grid">
            <section className="panel preview-panel">
              <div className="panel-heading">
                <div>
                  <h2>Source document</h2>
                  <p>Hover a highlight to find its matching value in the side panel</p>
                </div>
                <span className="panel-count">{doc.pages.length} {doc.pages.length === 1 ? "page" : "pages"}</span>
              </div>
              <div className="doc" ref={leftRef} onScroll={bump}>
                {doc.pages.map((p) => (
                  <div className="page" key={p.page} style={{ width: `${zoom * 100}%` }}>
                    <img src={p.url} alt={`Page ${p.page}`} draggable={false} />
                    <svg viewBox="0 0 1 1" preserveAspectRatio="none">
                      {reviewItems.flatMap((f) => [
                        f.source?.page === p.page
                          ? { id: f.id, bbox: f.source.bbox, tag: false }
                          : null,
                        f.tag_source?.page === p.page
                          ? { id: `${f.id}-tag`, bbox: f.tag_source.bbox, tag: true, parentId: f.id }
                          : null,
                      ].filter(Boolean).map((location) => {
                        const [x0, y0, x1, y1] = location.bbox;
                        const itemId = location.parentId || location.id;
                        return (
                          <rect key={location.id}
                            ref={(el) => {
                              if (!location.tag) boxes.current[itemId] = el;
                            }}
                            x={x0} y={y0} width={x1 - x0} height={y1 - y0}
                            className={`${hover === itemId ? "active" : ""} ${location.tag ? "tag-source" : ""}`}
                            onMouseEnter={() => hoverDocumentItem(itemId)}
                            onMouseLeave={() => setHover(null)} />
                        );
                      }))}
                    </svg>
                  </div>
                ))}
              </div>
            </section>

            <section className="panel fields-panel" ref={rightRef} onScroll={bump}>
              <div className="panel-heading">
                <div>
                  <h2>Extracted fields</h2>
                  <p>Hover a located field or component to trace it on the document</p>
                </div>
                <span className="panel-count">{fields.length}</span>
              </div>
              {(doc.engine || doc.provider || doc.model || doc.requested_model) && (
                <details className="workspace-details extraction-details" open>
                  <summary>Extraction details</summary>
                  <dl>
                    {doc.engine && <div><dt>Extraction engine</dt><dd>{doc.engine}</dd></div>}
                    {doc.extraction_mode && <div><dt>Extraction depth</dt><dd>{doc.extraction_mode}</dd></div>}
                    {doc.provider && <div><dt>LLM provider</dt><dd>{doc.provider}</dd></div>}
                    {doc.model && <div><dt>Model used</dt><dd>{doc.model}</dd></div>}
                    {doc.requested_model && doc.requested_model !== doc.model && (
                      <div><dt>Requested model</dt><dd>{doc.requested_model}</dd></div>
                    )}
                  </dl>
                </details>
              )}
              {doc.metadata && (
                <details className="workspace-details file-metadata" open>
                  <summary>File metadata</summary>
                  <dl>
                    <div><dt>File name</dt><dd>{doc.metadata.filename || doc.filename}</dd></div>
                    <div><dt>File format</dt><dd>{doc.metadata.file_format || "Not recorded"}</dd></div>
                    <div><dt>File size</dt><dd>{fileSize(doc.metadata.size_bytes) || "Not recorded"}</dd></div>
                    <div><dt>Dimensions</dt><dd>{doc.metadata.image_properties
                      ? `${doc.metadata.image_properties.width} x ${doc.metadata.image_properties.height} px`
                      : "Not recorded"}</dd></div>
                    <div><dt>Color mode</dt><dd>{doc.metadata.image_properties?.mode || "Not recorded"}</dd></div>
                    <div><dt>DPI</dt><dd>{doc.metadata.image_properties?.dpi
                      ? `${doc.metadata.image_properties.dpi.join(" x ")}`
                      : "Not recorded"}</dd></div>
                    <div><dt>Pages</dt><dd>{doc.metadata.page_count ?? doc.pages.length}</dd></div>
                    <div><dt>Orientation</dt><dd>{doc.metadata.orientation || "Not recorded"}</dd></div>
                    <div><dt>Creation timestamp</dt><dd>{doc.metadata.creation_timestamp || "Not embedded"}</dd></div>
                    <div><dt>GPS coordinates</dt><dd>{doc.metadata.gps_coordinates || "Not embedded"}</dd></div>
                    {doc.metadata.sha256 && <div><dt>SHA-256</dt><dd className="hash" title={doc.metadata.sha256}>{doc.metadata.sha256}</dd></div>}
                  </dl>
                </details>
              )}
              {!!symbols.length && (
                <section className="symbols-section" aria-label="Detected diagram components">
                  <div className="symbols-heading">
                    <h3>Detected components</h3>
                    <span>{symbols.length}</span>
                  </div>
                  <div className="symbols-table" role="table" aria-label="Detected component names and tag numbers">
                    <div className="symbols-row symbols-columns" role="row">
                      <span role="columnheader">Component name</span><span role="columnheader">Item / tag</span><span role="columnheader">Confidence</span>
                    </div>
                    {symbols.map((symbol) => (
                      <button key={symbol.id} type="button" className={`symbols-row ${hover === symbol.id ? "active" : ""}`}
                        ref={(el) => (rows.current[symbol.id] = el)}
                        onMouseEnter={() => setHover(symbol.id)} onMouseLeave={() => setHover(null)}
                        onClick={() => boxes.current[symbol.id]?.scrollIntoView({ block: "center", behavior: "smooth" })}>
                        <span>{symbol.component_name || symbol.symbol_type}</span>
                        <span title={symbol.tag_grounding === "ocr"
                          ? `OCR tag · page ${symbol.tag_source?.page ?? "unknown"}`
                          : undefined}>
                          {symbol.tag_number || "Not labelled"}
                          {symbol.tag_grounding === "ocr" ? " · OCR" : ""}
                        </span>
                        <span className={symbol.status === "needs_review" ? "symbol-review" : ""}>
                          {symbol.source ? pct(symbol.confidence) : "Review"}
                        </span>
                      </button>
                    ))}
                  </div>
                </section>
              )}
              <div className="data">
                {fields.map((f) => (
                  <div key={f.id} ref={(el) => (rows.current[f.id] = el)}
                    className={`row ${hover === f.id ? "active" : ""} ${f.status}`}
                    onMouseEnter={() => setHover(f.id)} onMouseLeave={() => setHover(null)}
                    onClick={() => boxes.current[f.id]?.scrollIntoView({ block: "center", behavior: "smooth" })}>
                    <label>{f.key}</label>
                    {editingFieldId === f.id
                      ? <input className="field-editor" value={fieldEditValue}
                          aria-label={`Edit ${f.key}`}
                          disabled={fieldSaveStatus[f.id] === "saving"}
                          onClick={(event) => event.stopPropagation()}
                          onChange={(event) => {
                            setFieldEditValue(event.target.value);
                            setFieldSaveStatus((all) => {
                              const next = { ...all };
                              delete next[f.id];
                              return next;
                            });
                          }} />
                      : <span className="field-value">{f.value}</span>}
                    <span className="badge" title={[
                      f.grounding ? `Grounding: ${f.grounding}` : null,
                      f.model_confidence != null ? `Model confidence: ${pct(f.model_confidence)}` : null,
                      f.grounding_confidence != null ? `OCR match: ${pct(f.grounding_confidence)}` : null,
                    ].filter(Boolean).join(" · ") || undefined}>
                      {f.status === "corrected"
                        ? "edited"
                        : f.source
                        ? `${pct(f.confidence)}${f.grounding === "vision" ? " · vis" : ""}`
                        : "not located"}
                    </span>
                    {editingFieldId === f.id
                      ? <div className="field-actions">
                          <button type="button" className="field-action-button save"
                            disabled={fieldSaveStatus[f.id] === "saving" || fieldEditValue === String(f.value ?? "")}
                            onClick={(event) => {
                              event.stopPropagation();
                              save(f, fieldEditValue);
                            }}>
                            Save
                          </button>
                          <button type="button" className="field-action-button"
                            disabled={fieldSaveStatus[f.id] === "saving"}
                            onClick={(event) => {
                              event.stopPropagation();
                              cancelFieldEdit(f.id);
                            }}>
                            Cancel
                          </button>
                        </div>
                      : <button type="button" className="field-action-button"
                          disabled={busy || hasPendingFieldSave || editingFieldId !== null}
                          onClick={(event) => {
                            event.stopPropagation();
                            beginFieldEdit(f);
                          }}>
                          Edit
                        </button>}
                    {fieldSaveStatus[f.id] === "saving" && (
                      <span className="field-save-status" role="status">Saving…</span>
                    )}
                    {fieldSaveStatus[f.id] === "saved" && (
                      <span className="field-save-status" role="status">Saved</span>
                    )}
                    {fieldSaveStatus[f.id] && fieldSaveStatus[f.id] !== "saving" &&
                      fieldSaveStatus[f.id] !== "saved" && (
                        <span className="field-save-error" role="alert">
                          {fieldSaveStatus[f.id]} Your edit is still available; please try again.
                        </span>
                      )}
                  </div>
                ))}
                {!fields.length && (
                  <p className="hint pad">
                    {providerWasRateLimited
                      ? "No fields were extracted because the selected free-model route was rate-limited or returned no usable data. Try Auto or Gemini, select the correct drawing profile, and re-extract."
                      : doc?.provider
                      ? `${doc.provider} extraction completed but returned no fields. Try Re-extract with a different model or more specific instructions.`
                      : doc?.llm_error
                      ? "No fields were extracted. Review the extraction settings and try Re-extract."
                      : <>No fields were extracted. If you want AI extraction, check that the selected provider is configured, then click Re-extract.</>}
                  </p>
                )}
              </div>
            </section>
          </div>
        </main>
      )}

      {line && (
        <svg className="overlay" aria-hidden="true">
          <path d={`M${line.x1},${line.y1} C${mx},${line.y1} ${mx},${line.y2} ${line.x2},${line.y2}`}
            strokeDasharray={line.off ? "5 4" : "0"} />
          <circle cx={line.x1} cy={line.y1} r="4" /><circle cx={line.x2} cy={line.y2} r="4" />
        </svg>
      )}
    </div>
  );
}
