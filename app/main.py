from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from starlette.datastructures import UploadFile

from app import __version__
from app.analyzer import MeetingReport, analyze_segments
from app.exporters import export_report
from app.storage import MeetingStorage
from app.transcriber import AUDIO_EXTENSIONS, TEXT_EXTENSIONS, select_backend

ALLOWED_EXTENSIONS = AUDIO_EXTENSIONS | TEXT_EXTENSIONS
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _default_title(filename: str | None) -> str:
    if not filename:
        return "Meeting Transcript"
    stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    return stem.title() if stem else "Meeting Transcript"


_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MeetingPulse - AI Meeting & Voice-Note Analyzer</title>
  <style>
    :root {
      --bg: #0f1419;
      --panel: #161d26;
      --panel-alt: #1d2633;
      --border: #283445;
      --text: #e6edf3;
      --muted: #8b9bb4;
      --accent: #38bdf8;
      --accent-strong: #0284c7;
      --ok: #34d399;
      --warn: #fbbf24;
      --danger: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      border-bottom: 1px solid var(--border);
      padding: 14px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: var(--panel);
    }
    header h1 { margin: 0; font-size: 18px; letter-spacing: 0.2px; }
    header span { color: var(--muted); font-size: 13px; }
    .layout {
      display: grid;
      grid-template-columns: 360px 1fr;
      gap: 20px;
      max-width: 1360px;
      margin: 0 auto;
      padding: 20px 24px 40px;
    }
    @media (max-width: 960px) {
      .layout { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 16px;
    }
    .card h2 {
      margin: 0 0 12px;
      font-size: 14px;
      text-transform: uppercase;
      letter-spacing: 0.6px;
      color: var(--muted);
    }
    label { display: block; font-size: 13px; color: var(--muted); margin: 10px 0 4px; }
    input[type="text"], textarea, input[type="file"] {
      width: 100%;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      color: var(--text);
      padding: 8px 10px;
      font-size: 13px;
      font-family: inherit;
    }
    textarea { min-height: 180px; resize: vertical; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
    .btn-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
    button {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px 12px;
      font-size: 13px;
      cursor: pointer;
    }
    button:hover { border-color: var(--accent); }
    button.primary {
      background: var(--accent-strong);
      border-color: var(--accent-strong);
      color: #fff;
      font-weight: 600;
    }
    button.primary:hover { background: var(--accent); color: #081018; }
    .sample-chip { font-size: 12px; padding: 6px 10px; }
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-bottom: 16px;
    }
    @media (max-width: 640px) {
      .metrics { grid-template-columns: repeat(2, 1fr); }
    }
    .metric {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .metric .val { font-size: 20px; font-weight: 700; color: var(--accent); }
    .metric .lbl { font-size: 12px; color: var(--muted); }
    .bar-row { margin-bottom: 10px; }
    .bar-head { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; }
    .bar-track { height: 8px; background: var(--panel-alt); border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; background: var(--accent); border-radius: 999px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { color: var(--muted); font-weight: 600; }
    .badge {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
    }
    .prio-high { background: rgba(248, 113, 113, 0.18); color: var(--danger); }
    .prio-medium { background: rgba(251, 191, 36, 0.18); color: var(--warn); }
    .prio-low { background: rgba(52, 211, 153, 0.18); color: var(--ok); }
    ul.clean { margin: 0; padding-left: 18px; font-size: 14px; }
    ul.clean li { margin-bottom: 6px; }
    pre.export-box {
      background: #0b1015;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 12px;
      font-size: 12px;
      overflow-x: auto;
      white-space: pre-wrap;
      max-height: 280px;
    }
    .history-item {
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      margin-bottom: 8px;
      cursor: pointer;
      background: var(--panel-alt);
    }
    .history-item:hover { border-color: var(--accent); }
    .history-title { font-size: 13px; font-weight: 600; }
    .history-meta { font-size: 11px; color: var(--muted); }
    .muted { color: var(--muted); font-size: 13px; }
    .status-msg { font-size: 12px; color: var(--ok); margin-left: 8px; }
    .error-msg { font-size: 12px; color: var(--danger); margin-top: 8px; }
    .hidden { display: none; }
  </style>
</head>
<body>
  <header>
    <h1>MeetingPulse</h1>
    <span>Transcript &amp; Voice-Note Intelligence</span>
  </header>

  <main class="layout">
    <section>
      <div class="card">
        <h2>Input</h2>
        <div class="muted">Load sample meeting:</div>
        <div id="samples" class="btn-row"></div>

        <label for="fileInput">Upload file (.txt, .srt, .vtt, .wav, .mp3)</label>
        <input id="fileInput" type="file" accept=".txt,.srt,.vtt,.wav,.mp3,.m4a,.ogg,.flac" />

        <label for="titleInput">Meeting title</label>
        <input id="titleInput" type="text" placeholder="Sprint Sync / Client Call" />

        <label for="textInput">Or paste transcript</label>
        <textarea id="textInput" placeholder="[00:00] Alex: Let's review our Q1 blockers..."></textarea>

        <div class="btn-row">
          <button id="analyzeBtn" class="primary">Analyze Meeting</button>
          <button id="clearBtn" type="button">Clear</button>
        </div>
        <div id="errorBox" class="error-msg"></div>
      </div>

      <div class="card">
        <h2>Saved Meetings</h2>
        <div id="historyList" class="muted">No meetings analyzed yet.</div>
      </div>
    </section>

    <section>
      <div id="emptyState" class="card">
        <h2>Report</h2>
        <p class="muted">Select a sample transcript on the left, upload a file, or paste notes to extract decisions, action items, risks, and speaker stats.</p>
      </div>

      <div id="reportView" class="hidden">
        <div class="card">
          <h2 id="reportTitle">Meeting Report</h2>
          <p id="reportSummary"></p>
          <div class="metrics">
            <div class="metric"><div class="val" id="mDuration">00:00</div><div class="lbl">Duration</div></div>
            <div class="metric"><div class="val" id="mDecisions">0</div><div class="lbl">Decisions</div></div>
            <div class="metric"><div class="val" id="mTasks">0</div><div class="lbl">Action Items</div></div>
            <div class="metric"><div class="val" id="mRisks">0</div><div class="lbl">Risks</div></div>
          </div>
        </div>

        <div class="card">
          <h2>Speaker Share</h2>
          <div id="speakerBars"></div>
        </div>

        <div class="card">
          <h2>Decisions</h2>
          <ul id="decisionsList" class="clean"></ul>
        </div>

        <div class="card">
          <h2>Action Items</h2>
          <table>
            <thead>
              <tr>
                <th>Owner</th>
                <th>Task</th>
                <th>Deadline</th>
                <th>Priority</th>
                <th>Time</th>
              </tr>
            </thead>
            <tbody id="tasksBody"></tbody>
          </table>
        </div>

        <div class="card">
          <h2>Risks &amp; Open Questions</h2>
          <div class="muted" style="margin-bottom:6px;">Risks</div>
          <ul id="risksList" class="clean"></ul>
          <div class="muted" style="margin:12px 0 6px;">Open Questions</div>
          <ul id="questionsList" class="clean"></ul>
        </div>

        <div class="card">
          <h2>Export</h2>
          <div class="btn-row" style="margin-top:0; margin-bottom:10px;">
            <button type="button" onclick="loadExport('md')">Markdown</button>
            <button type="button" onclick="loadExport('telegram')">Telegram</button>
            <button type="button" onclick="loadExport('json')">JSON</button>
            <button type="button" onclick="copyExport()">Copy</button>
            <span id="copyStatus" class="status-msg"></span>
          </div>
          <pre id="exportBox" class="export-box"></pre>
        </div>
      </div>
    </section>
  </main>

  <script>
    let currentMeetingId = null;
    let selectedSampleName = null;

    function fmtDuration(sec) {
      const total = Math.max(0, Math.round(sec || 0));
      const h = Math.floor(total / 3600);
      const m = Math.floor((total % 3600) / 60);
      const s = total % 60;
      const pad = (n) => String(n).padStart(2, "0");
      return h > 0 ? `${pad(h)}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
    }

    function escapeHtml(str) {
      return String(str ?? "").replace(/[&<>"']/g, (ch) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[ch]));
    }

    async function fetchSamples() {
      const res = await fetch("/api/samples");
      const data = await res.json();
      const box = document.getElementById("samples");
      box.innerHTML = "";
      (data.samples || []).forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-chip";
        btn.textContent = `${s.name}`;
        btn.onclick = async () => {
          const resp = await fetch(`/api/samples/${encodeURIComponent(s.name)}`);
          const payload = await resp.json();
          selectedSampleName = payload.name;
          document.getElementById("fileInput").value = "";
          document.getElementById("titleInput").value = payload.title;
          document.getElementById("textInput").value = payload.content;
        };
        box.appendChild(btn);
      });
    }

    async function fetchHistory() {
      const res = await fetch("/api/meetings");
      const data = await res.json();
      const box = document.getElementById("historyList");
      const items = data.meetings || [];
      if (!items.length) {
        box.textContent = "No meetings analyzed yet.";
        return;
      }
      box.innerHTML = items.map((m) => `
        <div class="history-item" onclick="loadMeeting(${m.id})">
          <div class="history-title">${escapeHtml(m.title)}</div>
          <div class="history-meta">${fmtDuration(m.duration_s)} | tasks: ${m.task_count} | risks: ${m.risk_count}</div>
        </div>
      `).join("");
    }

    async function loadMeeting(id) {
      const res = await fetch(`/api/meetings/${id}`);
      if (!res.ok) return;
      const data = await res.json();
      renderMeeting(data);
    }

    function renderMeeting(record) {
      currentMeetingId = record.id;
      const r = record.report;
      document.getElementById("emptyState").classList.add("hidden");
      document.getElementById("reportView").classList.remove("hidden");

      document.getElementById("reportTitle").textContent = `${r.title} (${r.analyzer_mode})`;
      document.getElementById("reportSummary").textContent = r.summary;
      document.getElementById("mDuration").textContent = fmtDuration(r.duration_s);
      document.getElementById("mDecisions").textContent = r.decisions.length;
      document.getElementById("mTasks").textContent = r.action_items.length;
      document.getElementById("mRisks").textContent = r.risks.length;

      document.getElementById("speakerBars").innerHTML = (r.speaker_stats || []).map((s) => `
        <div class="bar-row">
          <div class="bar-head">
            <span>${escapeHtml(s.speaker)}</span>
            <span class="muted">${s.share_pct.toFixed(1)}% (${fmtDuration(s.talk_time_s)}, ${s.turns} turns)</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, s.share_pct)}%"></div></div>
        </div>
      `).join("");

      const fillList = (elId, items, emptyText) => {
        const el = document.getElementById(elId);
        if (!items || !items.length) {
          el.innerHTML = `<li class="muted">${emptyText}</li>`;
        } else {
          el.innerHTML = items.map((x) => `<li>${escapeHtml(x)}</li>`).join("");
        }
      };

      fillList("decisionsList", r.decisions, "No explicit decisions found.");
      fillList("risksList", r.risks, "No risks detected.");
      fillList("questionsList", r.open_questions, "No open questions detected.");

      const tbody = document.getElementById("tasksBody");
      if (!r.action_items.length) {
        tbody.innerHTML = `<tr><td colspan="5" class="muted">No action items detected.</td></tr>`;
      } else {
        tbody.innerHTML = r.action_items.map((a) => `
          <tr>
            <td><strong>${escapeHtml(a.owner)}</strong></td>
            <td>${escapeHtml(a.task)}</td>
            <td>${escapeHtml(a.deadline || "-")}</td>
            <td><span class="badge prio-${a.priority}">${escapeHtml(a.priority)}</span></td>
            <td>${escapeHtml(a.timestamp)}</td>
          </tr>
        `).join("");
      }

      loadExport("md");
    }

    async function loadExport(fmt) {
      if (!currentMeetingId) return;
      const res = await fetch(`/api/meetings/${currentMeetingId}/export?format=${encodeURIComponent(fmt)}`);
      const text = await res.text();
      document.getElementById("exportBox").textContent = text;
      document.getElementById("copyStatus").textContent = "";
    }

    async function copyExport() {
      const content = document.getElementById("exportBox").textContent;
      if (!content) return;
      await navigator.clipboard.writeText(content);
      document.getElementById("copyStatus").textContent = "Copied";
    }

    document.getElementById("analyzeBtn").onclick = async () => {
      const errorBox = document.getElementById("errorBox");
      errorBox.textContent = "";
      const fileInput = document.getElementById("fileInput");
      const title = document.getElementById("titleInput").value.trim();
      const text = document.getElementById("textInput").value.trim();

      let res;
      if (fileInput.files && fileInput.files.length > 0) {
        const fd = new FormData();
        fd.append("file", fileInput.files[0]);
        if (title) fd.append("title", title);
        res = await fetch("/api/meetings/analyze", { method: "POST", body: fd });
      } else if (text) {
        res = await fetch("/api/meetings/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text,
            title: title || undefined,
            filename: selectedSampleName || "transcript.txt"
          })
        });
      } else {
        errorBox.textContent = "Upload a file or paste a transcript first.";
        return;
      }

      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Analysis failed" }));
        errorBox.textContent = err.detail || "Analysis failed";
        return;
      }

      const data = await res.json();
      renderMeeting(data);
      fetchHistory();
    };

    document.getElementById("clearBtn").onclick = () => {
      selectedSampleName = null;
      document.getElementById("fileInput").value = "";
      document.getElementById("titleInput").value = "";
      document.getElementById("textInput").value = "";
      document.getElementById("errorBox").textContent = "";
    };

    fetchSamples();
    fetchHistory();
  </script>
</body>
</html>
"""


def create_app(
    db_path: str | Path | None = None,
    samples_dir: str | Path | None = None,
) -> FastAPI:
    resolved_db = Path(db_path) if db_path is not None else Path(
        os.getenv("MEETINGPULSE_DB_PATH", "meetingpulse.db")
    )
    resolved_samples = Path(samples_dir) if samples_dir is not None else PROJECT_ROOT / "data" / "samples"
    storage = MeetingStorage(resolved_db)

    app = FastAPI(
        title="MeetingPulse",
        version=__version__,
        description="AI meeting and voice-note analyzer",
    )
    app.state.storage = storage
    app.state.samples_dir = resolved_samples

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(_INDEX_HTML)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "meetingpulse", "version": __version__}

    @app.get("/api/samples")
    def list_samples() -> dict[str, list[dict[str, Any]]]:
        samples: list[dict[str, Any]] = []
        if resolved_samples.exists():
            for path in sorted(resolved_samples.iterdir()):
                if not path.is_file() or path.suffix.lower() not in ALLOWED_EXTENSIONS:
                    continue
                preview = ""
                if path.suffix.lower() in TEXT_EXTENSIONS:
                    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                    preview = "\n".join(lines[:3])
                samples.append(
                    {
                        "name": path.name,
                        "title": _default_title(path.name),
                        "format": path.suffix.lstrip(".").lower(),
                        "size_bytes": path.stat().st_size,
                        "preview": preview,
                    }
                )
        return {"samples": samples}

    @app.get("/api/samples/{sample_name}")
    def get_sample(sample_name: str) -> dict[str, Any]:
        safe_name = Path(sample_name).name
        if safe_name != sample_name:
            raise HTTPException(status_code=400, detail="Invalid sample name")
        target = resolved_samples / safe_name
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Sample not found")
        content = target.read_text(encoding="utf-8", errors="replace")
        return {
            "name": target.name,
            "title": _default_title(target.name),
            "format": target.suffix.lstrip(".").lower(),
            "content": content,
        }

    @app.post("/api/meetings/analyze")
    async def analyze_meeting(request: Request) -> dict[str, Any]:
        content_type = request.headers.get("content-type", "").lower()
        title: str | None = None
        filename = "transcript.txt"
        use_llm = False
        backend_name = "auto"
        source: bytes | str

        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            title_val = form.get("title")
            if isinstance(title_val, str) and title_val.strip():
                title = title_val.strip()
            use_llm = _parse_bool(form.get("use_llm"))
            backend_val = form.get("backend")
            if isinstance(backend_val, str) and backend_val.strip():
                backend_name = backend_val.strip()

            if isinstance(upload, UploadFile):
                filename = upload.filename or "upload.txt"
                ext = Path(filename).suffix.lower()
                if ext and ext not in ALLOWED_EXTENSIONS:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported file extension: {ext}",
                    )
                payload = await upload.read()
                if not payload:
                    raise HTTPException(status_code=400, detail="Uploaded file is empty")
                source = payload
            else:
                text_val = form.get("text")
                if not isinstance(text_val, str) or not text_val.strip():
                    raise HTTPException(status_code=400, detail="Provide either 'file' or 'text'")
                source = text_val
        else:
            try:
                body = await request.json()
            except Exception as exc:
                raise HTTPException(status_code=400, detail="Expected JSON body or multipart form-data") from exc

            if not isinstance(body, dict):
                raise HTTPException(status_code=400, detail="JSON body must be an object")

            text_val = body.get("text")
            if not isinstance(text_val, str) or not text_val.strip():
                raise HTTPException(status_code=400, detail="Field 'text' is required and must be non-empty")

            source = text_val
            if isinstance(body.get("filename"), str) and body["filename"].strip():
                filename = body["filename"].strip()
            if isinstance(body.get("title"), str) and body["title"].strip():
                title = body["title"].strip()
            use_llm = _parse_bool(body.get("use_llm"))
            if isinstance(body.get("backend"), str) and body["backend"].strip():
                backend_name = body["backend"].strip()

        backend = select_backend(filename=filename, backend_name=backend_name)
        try:
            segments = backend.transcribe(source, filename=filename)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse input: {exc}") from exc

        if not segments:
            raise HTTPException(status_code=400, detail="No transcript segments could be extracted")

        resolved_title = title or _default_title(filename)
        report = analyze_segments(segments, title=resolved_title, use_llm=use_llm)
        return storage.save_meeting(report, source_name=filename)

    @app.get("/api/meetings")
    def list_meetings(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, list[dict[str, Any]]]:
        return {"meetings": storage.list_meetings(limit=limit)}

    @app.get("/api/meetings/{meeting_id}")
    def get_meeting(meeting_id: int) -> dict[str, Any]:
        record = storage.get_meeting(meeting_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        return record

    @app.get("/api/meetings/{meeting_id}/export")
    def export_meeting(
        meeting_id: int,
        fmt: str = Query(default="md", alias="format"),
    ) -> Response:
        record = storage.get_meeting(meeting_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Meeting not found")

        report = MeetingReport.model_validate(record["report"])
        try:
            rendered = export_report(report, fmt)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        normalized = fmt.strip().lower()
        if normalized == "json":
            return Response(content=rendered, media_type="application/json; charset=utf-8")
        if normalized in {"md", "markdown"}:
            return PlainTextResponse(content=rendered, media_type="text/markdown; charset=utf-8")
        return PlainTextResponse(content=rendered, media_type="text/plain; charset=utf-8")

    return app


app = create_app()
