from __future__ import annotations

import io
import json
import subprocess
import sys
import types
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.analyzer import HybridMeetingAnalyzer, LocalMeetingAnalyzer, analyze_segments
from app.exporters import export_json, export_markdown, export_report, export_telegram
from app.main import create_app
from app.storage import MeetingStorage
from app.transcriber import (
    FasterWhisperBackend,
    OpenAIWhisperBackend,
    Segment,
    TranscriptParserBackend,
    TranscriptionBackend,
)

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "data" / "samples"


def _make_wav_bytes(duration_s: float = 2.0, rate: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    nframes = int(duration_s * rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * nframes * channels)
    return buf.getvalue()


def test_parse_txt_sample() -> None:
    parser = TranscriptParserBackend()
    assert isinstance(parser, TranscriptionBackend)
    segments = parser.transcribe(SAMPLES_DIR / "sprint_ru.txt")

    assert len(segments) >= 15
    assert segments[0].speaker == "Алексей"
    assert segments[0].start_s == 0.0
    assert segments[0].end_s == 14.0
    speakers = {s.speaker for s in segments}
    assert {"Алексей", "Мария", "Дмитрий", "Ольга"}.issubset(speakers)


def test_parse_srt_sample() -> None:
    parser = TranscriptParserBackend()
    segments = parser.transcribe(SAMPLES_DIR / "marketplace_client_ru.srt")

    assert len(segments) == 10
    assert segments[0].speaker == "Менеджер"
    assert segments[0].start_s == 0.0
    assert segments[0].end_s == 18.0
    assert segments[-1].speaker == "Аналитик"
    assert segments[-1].end_s == 285.0


def test_parse_vtt_with_voice_tags() -> None:
    vtt = (
        "WEBVTT\n\n"
        "NOTE internal meeting recording\n\n"
        "00:00.000 --> 00:12.500\n"
        "<v Alice>We agreed to migrate the checkout service next week.\n\n"
        "00:12.500 --> 00:26.000\n"
        "<v Bob>I'll prepare the rollout checklist by Friday. There is a blocker with webhook retries.\n"
    )
    parser = TranscriptParserBackend()
    segments = parser.transcribe(vtt.encode("utf-8"), filename="sync.vtt")

    assert len(segments) == 2
    assert segments[0].speaker == "Alice"
    assert segments[0].end_s == 12.5
    assert segments[1].speaker == "Bob"
    assert segments[1].start_s == 12.5


def test_parse_wav_offline_inspection(tmp_path: Path) -> None:
    wav_bytes = _make_wav_bytes(duration_s=3.5, rate=16000, channels=1)
    wav_path = tmp_path / "voice_note.wav"
    wav_path.write_bytes(wav_bytes)

    parser = TranscriptParserBackend()
    from_file = parser.transcribe(wav_path)
    from_bytes = parser.transcribe(wav_bytes, filename="voice_note.wav")

    for segments in (from_file, from_bytes):
        assert len(segments) == 1
        assert segments[0].speaker == "Audio"
        assert segments[0].end_s == pytest.approx(3.5, abs=0.05)
        assert "16000Hz" in segments[0].text
        assert "1ch" in segments[0].text


def test_faster_whisper_lazy_import_and_mocked_transcription(tmp_path: Path) -> None:
    backend = FasterWhisperBackend(model_size="tiny", device="cpu")
    wav_path = tmp_path / "note.wav"
    wav_path.write_bytes(_make_wav_bytes(1.0))

    with patch.dict(sys.modules, {"faster_whisper": None}):
        with pytest.raises(RuntimeError, match="faster-whisper"):
            backend.transcribe(wav_path)

    fake_seg = types.SimpleNamespace(start=0.0, end=4.2, text=" Agreed to ship v1 by Friday. ")
    fake_model = MagicMock()
    fake_model.transcribe.return_value = ([fake_seg], types.SimpleNamespace(language="en"))
    fake_module = types.SimpleNamespace(WhisperModel=MagicMock(return_value=fake_model))

    with patch.dict(sys.modules, {"faster_whisper": fake_module}):
        backend_ok = FasterWhisperBackend(model_size="tiny", device="cpu")
        segments = backend_ok.transcribe(wav_path)

    assert len(segments) == 1
    assert segments[0].start_s == 0.0
    assert segments[0].end_s == 4.2
    assert segments[0].text == "Agreed to ship v1 by Friday."


def test_openai_whisper_backend_mocked() -> None:
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "segments": [
            {"start": 0.0, "end": 5.5, "text": " We decided to cut scope for beta."},
            {"start": 5.5, "end": 11.0, "text": " I will send the deck by tomorrow."},
        ]
    }
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.post.return_value = mock_response

    backend = OpenAIWhisperBackend(api_key="test-key", base_url="https://api.example.com/v1")
    with patch("app.transcriber.httpx.Client", return_value=mock_client):
        segments = backend.transcribe(_make_wav_bytes(1.0), filename="call.wav")

    assert len(segments) == 2
    assert segments[0].text == "We decided to cut scope for beta."
    assert segments[1].end_s == 11.0


def test_local_analyzer_ru_sprint() -> None:
    segments = TranscriptParserBackend().transcribe(SAMPLES_DIR / "sprint_ru.txt")
    report = LocalMeetingAnalyzer().analyze(segments, title="Синк биллинг 2.4")

    assert report.analyzer_mode == "local"
    assert len(report.decisions) >= 2
    assert any("перенести релиз" in d.lower() for d in report.decisions)
    assert any("pdf" in d.lower() for d in report.decisions)

    assert len(report.action_items) >= 5
    owners = {item.owner for item in report.action_items}
    assert {"Дмитрий", "Ольга", "Мария", "Алексей"}.issubset(owners)

    deadlines = [item.deadline for item in report.action_items if item.deadline]
    assert any("конца дня" in d.lower() for d in deadlines)
    assert any("пятницы" in d.lower() for d in deadlines)
    assert any("15 января" in d.lower() for d in deadlines)
    assert any(item.priority == "high" for item in report.action_items)

    assert len(report.risks) >= 2
    assert any("риск" in r.lower() or "проблем" in r.lower() for r in report.risks)

    assert len(report.open_questions) >= 2
    assert not any("слышно меня" in q.lower() for q in report.open_questions)

    total_share = sum(s.share_pct for s in report.speaker_stats)
    assert total_share == pytest.approx(100.0, abs=0.5)
    assert len(report.speaker_stats) == 4


def test_local_analyzer_ru_marketplace_srt() -> None:
    segments = TranscriptParserBackend().transcribe(SAMPLES_DIR / "marketplace_client_ru.srt")
    report = analyze_segments(segments, title="Разбор WB/Ozon")

    assert len(report.decisions) >= 2
    assert len(report.action_items) >= 4
    assert len(report.risks) >= 2
    assert any("штраф" in r.lower() or "обнулен" in r.lower() for r in report.risks)
    assert any(a.deadline and "15 января" in a.deadline.lower() for a in report.action_items)


def test_local_analyzer_english_cues() -> None:
    segments = [
        Segment(start_s=0.0, end_s=15.0, speaker="Alice", text="We agreed to launch the API gateway on Monday."),
        Segment(start_s=15.0, end_s=35.0, speaker="Bob", text="I'll prepare load test scripts by Friday. Urgent blocker: Redis failover is untested."),
        Segment(start_s=35.0, end_s=50.0, speaker="Alice", text="Bob, please send the security checklist by EOD."),
        Segment(start_s=50.0, end_s=62.0, speaker="Carol", text="Should we throttle external webhooks during migration?"),
    ]
    report = LocalMeetingAnalyzer().analyze(segments, title="Gateway Launch")

    assert any("agreed" in d.lower() for d in report.decisions)
    assert any("blocker" in r.lower() for r in report.risks)
    assert len(report.open_questions) == 1
    assert any(a.owner == "Bob" and a.deadline and "friday" in a.deadline.lower() for a in report.action_items)
    assert any(a.owner == "Bob" and a.priority == "high" for a in report.action_items)
    assert sum(s.share_pct for s in report.speaker_stats) == pytest.approx(100.0, abs=0.5)


def test_hybrid_analyzer_llm_and_fallback() -> None:
    segments = [
        Segment(start_s=0.0, end_s=10.0, speaker="Alex", text="We decided to ship v2. I'll update docs by Friday."),
    ]
    analyzer = HybridMeetingAnalyzer(api_key="test-key", base_url="https://api.example.com/v1")

    valid_llm_body = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "summary": "Short LLM summary.",
                            "decisions": ["Ship v2"],
                            "action_items": [
                                {
                                    "owner": "Alex",
                                    "task": "Update docs",
                                    "deadline": "by Friday",
                                    "priority": "medium",
                                    "timestamp": "00:00",
                                }
                            ],
                            "risks": [],
                            "open_questions": [],
                        }
                    )
                }
            }
        ]
    }
    mock_ok_resp = MagicMock()
    mock_ok_resp.raise_for_status.return_value = None
    mock_ok_resp.json.return_value = valid_llm_body
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.post.return_value = mock_ok_resp

    with patch("app.analyzer.httpx.Client", return_value=mock_client):
        report_llm = analyzer.analyze(segments, title="Sync", use_llm=True)

    assert report_llm.analyzer_mode == "llm"
    assert report_llm.summary == "Short LLM summary."
    assert report_llm.action_items[0].owner == "Alex"

    # Fallback when API raises HTTP error
    mock_client.post.side_effect = httpx.ConnectError("offline")
    with patch("app.analyzer.httpx.Client", return_value=mock_client):
        report_fallback = analyzer.analyze(segments, title="Sync", use_llm=True)

    assert report_fallback.analyzer_mode == "local"
    assert len(report_fallback.decisions) >= 1


def test_exporters_markdown_json_telegram() -> None:
    segments = TranscriptParserBackend().transcribe(SAMPLES_DIR / "sprint_ru.txt")
    report = analyze_segments(segments, title="Sprint Sync")

    md = export_markdown(report)
    assert "# Sprint Sync" in md
    assert "- [ ] **" in md
    assert "## Speaker Share" in md
    assert "| Speaker | Share |" in md

    raw_json = export_json(report)
    parsed = json.loads(raw_json)
    assert parsed["title"] == "Sprint Sync"
    assert len(parsed["action_items"]) == len(report.action_items)

    tg = export_telegram(report)
    assert "*Sprint Sync*" in tg
    assert "*Action Items:*" in tg
    assert "Speakers:" in tg

    with pytest.raises(ValueError):
        export_report(report, "docx")


def test_sqlite_storage(tmp_path: Path) -> None:
    storage = MeetingStorage(tmp_path / "test.db")
    segments = TranscriptParserBackend().transcribe(SAMPLES_DIR / "sprint_ru.txt")
    report = analyze_segments(segments, title="Sprint Sync")

    saved = storage.save_meeting(report, source_name="sprint_ru.txt")
    assert saved["id"] == 1
    assert len(saved["tasks"]) == len(report.action_items)

    listed = storage.list_meetings()
    assert len(listed) == 1
    assert listed[0]["task_count"] == len(report.action_items)

    fetched = storage.get_meeting(1)
    assert fetched is not None
    assert fetched["title"] == "Sprint Sync"
    assert len(storage.list_tasks(1)) == len(report.action_items)


def test_cli_smoke(tmp_path: Path) -> None:
    out_md = tmp_path / "report.md"
    proc_md = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.cli",
            "analyze",
            str(SAMPLES_DIR / "sprint_ru.txt"),
            "--format",
            "md",
            "--out",
            str(out_md),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_md.returncode == 0, proc_md.stderr
    written = out_md.read_text(encoding="utf-8")
    assert "- [ ] **" in written
    assert "## Decisions" in written

    proc_json = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.cli",
            "analyze",
            str(SAMPLES_DIR / "marketplace_client_ru.srt"),
            "--format",
            "json",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_json.returncode == 0, proc_json.stderr
    payload = json.loads(proc_json.stdout)
    assert len(payload["action_items"]) >= 4

    proc_tg = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.cli",
            "analyze",
            str(SAMPLES_DIR / "sprint_ru.txt"),
            "--format",
            "telegram",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_tg.returncode == 0, proc_tg.stderr
    assert "*Action Items:*" in proc_tg.stdout


def test_fastapi_endpoints(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api.db", samples_dir=SAMPLES_DIR)
    client = TestClient(app)

    # Health & UI
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "MeetingPulse" in r_ui.text

    # Samples
    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    sample_names = {s["name"] for s in r_samples.json()["samples"]}
    assert {"sprint_ru.txt", "marketplace_client_ru.srt"}.issubset(sample_names)

    r_sample_get = client.get("/api/samples/sprint_ru.txt")
    assert r_sample_get.status_code == 200
    assert "биллинга" in r_sample_get.json()["content"]

    # Analyze JSON payload
    r_json = client.post(
        "/api/meetings/analyze",
        json={
            "title": "API Sprint Call",
            "text": (SAMPLES_DIR / "sprint_ru.txt").read_text(encoding="utf-8"),
        },
    )
    assert r_json.status_code == 200
    created_id = r_json.json()["id"]
    assert r_json.json()["title"] == "API Sprint Call"
    assert len(r_json.json()["report"]["action_items"]) >= 5

    # Analyze multipart SRT upload
    with (SAMPLES_DIR / "marketplace_client_ru.srt").open("rb") as f:
        r_srt = client.post(
            "/api/meetings/analyze",
            files={"file": ("marketplace_client_ru.srt", f, "text/plain")},
            data={"title": "WB Client Sync"},
        )
    assert r_srt.status_code == 200
    assert r_srt.json()["source_name"] == "marketplace_client_ru.srt"

    # Analyze multipart WAV upload (offline fallback)
    r_wav = client.post(
        "/api/meetings/analyze",
        files={"file": ("memo.wav", _make_wav_bytes(1.5), "audio/wav")},
    )
    assert r_wav.status_code == 200
    assert r_wav.json()["report"]["duration_s"] == pytest.approx(1.5, abs=0.1)

    # List & Get meetings
    r_list = client.get("/api/meetings")
    assert r_list.status_code == 200
    assert len(r_list.json()["meetings"]) == 3

    r_one = client.get(f"/api/meetings/{created_id}")
    assert r_one.status_code == 200
    assert r_one.json()["id"] == created_id

    # Export endpoints
    r_exp_md = client.get(f"/api/meetings/{created_id}/export?format=md")
    assert r_exp_md.status_code == 200
    assert "- [ ] **" in r_exp_md.text

    r_exp_json = client.get(f"/api/meetings/{created_id}/export?format=json")
    assert r_exp_json.status_code == 200
    assert r_exp_json.json()["title"] == "API Sprint Call"

    r_exp_tg = client.get(f"/api/meetings/{created_id}/export?format=telegram")
    assert r_exp_tg.status_code == 200
    assert "*API Sprint Call*" in r_exp_tg.text

    # Error handling
    assert client.get("/api/meetings/9999").status_code == 404
    assert client.get(f"/api/meetings/{created_id}/export?format=xml").status_code == 400
    assert client.post("/api/meetings/analyze", json={"text": "   "}).status_code == 400
