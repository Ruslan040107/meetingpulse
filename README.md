# MeetingPulse

AI meeting and voice-note analyzer (FastAPI + CLI). Parses transcripts (`.txt`, `.srt`, `.vtt`) or transcribes audio (`.wav`, `.mp3`), extracts decisions, action items (`owner`, `task`, `deadline`, `priority`, `timestamp`), risks, open questions, and speaker share stats, and exports Markdown, JSON, or Telegram digests.

## Features

- **Pluggable transcription (`app/transcriber.py`)**:
  - `TranscriptParserBackend`: offline parser for `[MM:SS] Speaker: text`, `.srt`, `.vtt`, plus stdlib `wave` metadata fallback for `.wav`.
  - `FasterWhisperBackend`: lazy-loaded local `faster-whisper` with VAD timestamps (optional extra).
  - `OpenAIWhisperBackend`: OpenAI-compatible `/audio/transcriptions` via `httpx`.
- **Hybrid analyzer (`app/analyzer.py`)**:
  - Deterministic offline RU + EN extraction for decisions, action items (owner, deadline, priority, timestamp), risks, open questions, and speaker talk-time share.
  - Optional OpenAI-compatible LLM enhancement with strict Pydantic JSON validation and automatic fallback to local extraction.
- **Exporters (`app/exporters.py`)**:
  - Notion/Obsidian-ready Markdown with `- [ ]` checklists and speaker share table.
  - Structured JSON.
  - Compact Telegram digest.
- **SQLite storage + FastAPI + Web UI (`app/storage.py`, `app/main.py`)**:
  - Persists analyzed meetings and tasks in SQLite.
  - Built-in single-page UI at `/` with sample loader, file upload / text paste, speaker share bars, task table, and one-click export.

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

Run the API and web UI:

```bash
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` in your browser.

## CLI Usage

```bash
python -m app.cli analyze data/samples/sprint_ru.txt --format md
python -m app.cli analyze data/samples/marketplace_client_ru.srt --format telegram
python -m app.cli analyze data/samples/sprint_ru.txt --format json --out report.json
```

Options:
- `--format md|markdown|json|telegram`
- `--out <path>` - write output to file instead of stdout
- `--title <title>` - override meeting title
- `--backend auto|parser|whisper|openai`
- `--llm` - enable OpenAI-compatible LLM extraction (falls back to local analyzer if unavailable)

## API Endpoints

- `GET /` - web UI
- `GET /health` - service health check
- `GET /api/samples` - list sample transcripts
- `GET /api/samples/{name}` - fetch sample content
- `POST /api/meetings/analyze` - analyze multipart upload (`.txt`, `.srt`, `.vtt`, `.wav`, `.mp3`) or JSON `{"text": "...", "title": "..."}`
- `GET /api/meetings` - list saved meetings
- `GET /api/meetings/{meeting_id}` - get meeting report and tasks
- `GET /api/meetings/{meeting_id}/export?format=md|json|telegram` - export report

## Optional Whisper & LLM Configuration

Copy `.env.example` to `.env` and set variables as needed:
- For local speech-to-text (recommended on Python 3.12 or inside Docker): `pip install ".[whisper]"`
- For remote Whisper / LLM enhancement: set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_WHISPER_MODEL`).

## Docker

```bash
docker build -t meetingpulse .
docker run --rm -p 8000:8000 meetingpulse
```

To include `faster-whisper` in the image:

```bash
docker build --build-arg INSTALL_WHISPER=true -t meetingpulse:whisper .
```

## Tests

```bash
pytest -v
```
