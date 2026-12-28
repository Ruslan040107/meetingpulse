from __future__ import annotations

import io
import os
import re
import tempfile
import wave
from pathlib import Path
from typing import Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, Field

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
TEXT_EXTENSIONS = {".txt", ".srt", ".vtt"}


class Segment(BaseModel):
    start_s: float = Field(ge=0.0)
    end_s: float = Field(ge=0.0)
    speaker: str = "Speaker"
    text: str

    @property
    def timestamp(self) -> str:
        return format_timestamp(self.start_s)


def format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_timestamp(raw: str) -> float:
    cleaned = raw.strip().replace(",", ".")
    parts = cleaned.split(":")
    if len(parts) == 2:
        minutes, secs = parts
        return int(minutes) * 60 + float(secs)
    if len(parts) == 3:
        hours, minutes, secs = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(secs)
    raise ValueError(f"Unsupported timestamp format: {raw!r}")


@runtime_checkable
class TranscriptionBackend(Protocol):
    def transcribe(
        self,
        source: str | Path | bytes,
        filename: str | None = None,
    ) -> list[Segment]: ...


_TXT_LINE_PATTERNS = [
    re.compile(
        r"^\[(?P<ts>\d{1,2}:\d{2}(?::\d{2})?)\]\s*(?P<speaker>[^:\[\]]{1,40}):\s*(?P<text>.+)$"
    ),
    re.compile(
        r"^(?P<ts>\d{1,2}:\d{2}(?::\d{2})?)\s+(?P<speaker>[^:\[\]]{1,40}):\s*(?P<text>.+)$"
    ),
    re.compile(r"^\[(?P<ts>\d{1,2}:\d{2}(?::\d{2})?)\]\s*(?P<text>.+)$"),
    re.compile(r"^(?P<speaker>[A-Za-zА-Яа-яЁё0-9 _.-]{1,35}):\s+(?P<text>.+)$"),
]

_SRT_TIME_RE = re.compile(
    r"(?P<start>\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(?P<end>\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})"
)

_VTT_TIME_RE = re.compile(
    r"(?P<start>(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{1,3})\s*-->\s*(?P<end>(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{1,3})"
)

_VTT_VOICE_RE = re.compile(r"^<v\s+([^>]+)>(.+)$", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?[^>]+>")
_INLINE_SPEAKER_RE = re.compile(r"^([A-Za-zА-Яа-яЁё0-9 _.-]{1,35}):\s+(.+)$")


def _estimate_duration_s(text: str) -> float:
    words = len(text.split())
    return round(max(3.0, words / 2.4), 1)


def _split_speaker(text: str) -> tuple[str, str]:
    voice_match = _VTT_VOICE_RE.match(text.strip())
    if voice_match:
        speaker = voice_match.group(1).strip()
        body = _HTML_TAG_RE.sub("", voice_match.group(2)).strip()
        return speaker or "Speaker", body

    cleaned = _HTML_TAG_RE.sub("", text).strip()
    speaker_match = _INLINE_SPEAKER_RE.match(cleaned)
    if speaker_match:
        candidate = speaker_match.group(1).strip()
        if not any(ch in candidate for ch in ".?!"):
            return candidate, speaker_match.group(2).strip()
    return "Speaker", cleaned


class TranscriptParserBackend:
    """Offline parser for TXT, SRT, VTT transcripts and WAV header inspection."""

    def transcribe(
        self,
        source: str | Path | bytes,
        filename: str | None = None,
    ) -> list[Segment]:
        ext, raw_bytes, text_data = self._load_source(source, filename)

        if ext == ".srt":
            return self.parse_srt(text_data)
        if ext == ".vtt":
            return self.parse_vtt(text_data)
        if ext == ".wav":
            return self.inspect_wav(raw_bytes)
        if ext in AUDIO_EXTENSIONS:
            return self.inspect_generic_audio(raw_bytes, ext)
        return self.parse_txt(text_data)

    def _load_source(
        self,
        source: str | Path | bytes,
        filename: str | None,
    ) -> tuple[str, bytes, str]:
        if isinstance(source, bytes):
            ext = Path(filename or "transcript.txt").suffix.lower() or ".txt"
            text_data = "" if ext in AUDIO_EXTENSIONS else source.decode("utf-8", errors="replace")
            return ext, source, text_data

        if isinstance(source, Path) or (
            isinstance(source, str) and "\n" not in source and Path(source).exists()
        ):
            path = Path(source)
            ext = (Path(filename).suffix if filename else path.suffix).lower() or ".txt"
            raw_bytes = path.read_bytes()
            text_data = "" if ext in AUDIO_EXTENSIONS else raw_bytes.decode("utf-8", errors="replace")
            return ext, raw_bytes, text_data

        ext = Path(filename or "transcript.txt").suffix.lower() or ".txt"
        text_data = str(source)
        return ext, text_data.encode("utf-8"), text_data

    def parse_txt(self, content: str) -> list[Segment]:
        raw_items: list[tuple[float | None, str, str]] = []
        for raw_line in content.splitlines():
            line = raw_line.strip().lstrip("\ufeff")
            if not line:
                continue

            matched = False
            for pattern in _TXT_LINE_PATTERNS:
                m = pattern.match(line)
                if m:
                    groups = m.groupdict()
                    ts = parse_timestamp(groups["ts"]) if groups.get("ts") else None
                    speaker = (groups.get("speaker") or "Speaker").strip()
                    text = groups["text"].strip()
                    if text:
                        raw_items.append((ts, speaker, text))
                    matched = True
                    break

            if not matched:
                if raw_items and raw_items[-1][0] is not None:
                    prev_ts, prev_speaker, prev_text = raw_items[-1]
                    raw_items[-1] = (prev_ts, prev_speaker, f"{prev_text} {line}")
                else:
                    raw_items.append((None, "Speaker", line))

        segments: list[Segment] = []
        cursor = 0.0
        for idx, (ts, speaker, text) in enumerate(raw_items):
            start_s = ts if ts is not None else cursor
            est_dur = _estimate_duration_s(text)

            next_ts = None
            if idx + 1 < len(raw_items):
                next_ts = raw_items[idx + 1][0]

            if next_ts is not None and next_ts > start_s:
                end_s = round(next_ts, 2)
            else:
                end_s = round(start_s + est_dur, 2)

            segments.append(
                Segment(
                    start_s=round(start_s, 2),
                    end_s=max(round(start_s + 0.5, 2), end_s),
                    speaker=speaker,
                    text=text,
                )
            )
            cursor = end_s

        return segments

    def parse_srt(self, content: str) -> list[Segment]:
        normalized = content.replace("\r\n", "\n").lstrip("\ufeff")
        blocks = re.split(r"\n\s*\n", normalized.strip())
        segments: list[Segment] = []

        for block in blocks:
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if not lines:
                continue

            time_idx = -1
            time_match = None
            for idx, ln in enumerate(lines):
                m = _SRT_TIME_RE.search(ln)
                if m:
                    time_idx = idx
                    time_match = m
                    break

            if time_match is None or time_idx + 1 >= len(lines):
                continue

            start_s = round(parse_timestamp(time_match.group("start")), 2)
            end_s = round(parse_timestamp(time_match.group("end")), 2)
            body = " ".join(lines[time_idx + 1 :])
            speaker, text = _split_speaker(body)
            if not text:
                continue
            segments.append(
                Segment(
                    start_s=start_s,
                    end_s=max(start_s, end_s),
                    speaker=speaker,
                    text=text,
                )
            )

        return segments

    def parse_vtt(self, content: str) -> list[Segment]:
        normalized = content.replace("\r\n", "\n").lstrip("\ufeff")
        blocks = re.split(r"\n\s*\n", normalized.strip())
        segments: list[Segment] = []

        for block in blocks:
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if not lines:
                continue
            first_upper = lines[0].upper()
            if first_upper.startswith("WEBVTT") or first_upper.startswith("NOTE") or first_upper.startswith("STYLE"):
                continue

            time_idx = -1
            time_match = None
            for idx, ln in enumerate(lines):
                m = _VTT_TIME_RE.search(ln)
                if m:
                    time_idx = idx
                    time_match = m
                    break

            if time_match is None or time_idx + 1 >= len(lines):
                continue

            start_s = round(parse_timestamp(time_match.group("start")), 2)
            end_s = round(parse_timestamp(time_match.group("end")), 2)
            body = " ".join(lines[time_idx + 1 :])
            speaker, text = _split_speaker(body)
            if not text:
                continue
            segments.append(
                Segment(
                    start_s=start_s,
                    end_s=max(start_s, end_s),
                    speaker=speaker,
                    text=text,
                )
            )

        return segments

    def inspect_wav(self, raw_bytes: bytes) -> list[Segment]:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()

        duration_s = round(nframes / framerate, 2) if framerate > 0 else 0.0
        summary = (
            f"[WAV audio: {duration_s:.1f}s, {framerate}Hz, {channels}ch, "
            f"{sampwidth * 8}-bit - install faster-whisper or set OPENAI_API_KEY for speech-to-text]"
        )
        return [
            Segment(
                start_s=0.0,
                end_s=max(duration_s, 0.5),
                speaker="Audio",
                text=summary,
            )
        ]

    def inspect_generic_audio(self, raw_bytes: bytes, ext: str) -> list[Segment]:
        size_kb = max(0.1, len(raw_bytes) / 1024.0)
        label = ext.lstrip(".").upper() or "AUDIO"
        summary = (
            f"[{label} audio: {size_kb:.1f} KB - "
            "install faster-whisper or set OPENAI_API_KEY for speech-to-text]"
        )
        return [Segment(start_s=0.0, end_s=1.0, speaker="Audio", text=summary)]


class FasterWhisperBackend:
    """Local speech-to-text backend using optional faster-whisper with VAD."""

    def __init__(
        self,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
    ) -> None:
        self.model_size = model_size or os.getenv("WHISPER_MODEL_SIZE", "small")
        self.device = device or os.getenv("WHISPER_DEVICE", "cpu")
        self.compute_type = compute_type or os.getenv("WHISPER_COMPUTE_TYPE", "int8")
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Install optional extra with: pip install '.[whisper]'"
            ) from exc

        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )
        return self._model

    def transcribe(
        self,
        source: str | Path | bytes,
        filename: str | None = None,
    ) -> list[Segment]:
        model = self._load_model()
        temp_path: Path | None = None
        try:
            if isinstance(source, bytes):
                suffix = Path(filename or "audio.wav").suffix or ".wav"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(source)
                    temp_path = Path(tmp.name)
                audio_path = str(temp_path)
            else:
                audio_path = str(source)

            raw_segments, _info = model.transcribe(
                audio_path,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
            )
            results: list[Segment] = []
            for seg in raw_segments:
                text = (seg.text or "").strip()
                if not text:
                    continue
                start_s = round(float(seg.start), 2)
                end_s = round(float(seg.end), 2)
                results.append(
                    Segment(
                        start_s=start_s,
                        end_s=max(start_s, end_s),
                        speaker="Speaker",
                        text=text,
                    )
                )
            return results
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)


class OpenAIWhisperBackend:
    """OpenAI-compatible /audio/transcriptions backend via httpx."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("OPENAI_WHISPER_MODEL", "whisper-1")
        self.timeout_s = timeout_s

    def transcribe(
        self,
        source: str | Path | bytes,
        filename: str | None = None,
    ) -> list[Segment]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAIWhisperBackend")

        if isinstance(source, bytes):
            payload = source
            upload_name = filename or "audio.wav"
        else:
            path = Path(source)
            payload = path.read_bytes()
            upload_name = filename or path.name

        url = f"{self.base_url}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        files = {"file": (upload_name, payload, "application/octet-stream")}
        data = {"model": self.model, "response_format": "verbose_json"}

        with httpx.Client(timeout=self.timeout_s) as client:
            response = client.post(url, headers=headers, files=files, data=data)
            response.raise_for_status()
            body = response.json()

        raw_segments = body.get("segments")
        if isinstance(raw_segments, list) and raw_segments:
            segments: list[Segment] = []
            for item in raw_segments:
                text = str(item.get("text", "")).strip()
                if not text:
                    continue
                start_s = round(float(item.get("start", 0.0)), 2)
                end_s = round(float(item.get("end", start_s + _estimate_duration_s(text))), 2)
                segments.append(
                    Segment(
                        start_s=start_s,
                        end_s=max(start_s, end_s),
                        speaker="Speaker",
                        text=text,
                    )
                )
            if segments:
                return segments

        full_text = str(body.get("text", "")).strip()
        if not full_text:
            return []
        return [
            Segment(
                start_s=0.0,
                end_s=_estimate_duration_s(full_text),
                speaker="Speaker",
                text=full_text,
            )
        ]


def select_backend(
    filename: str | None = None,
    backend_name: str | None = None,
) -> TranscriptionBackend:
    ext = Path(filename or "transcript.txt").suffix.lower()
    requested = (backend_name or os.getenv("MEETINGPULSE_TRANSCRIBER", "auto")).lower()

    if ext in TEXT_EXTENSIONS or requested == "parser":
        return TranscriptParserBackend()

    if requested == "whisper":
        return FasterWhisperBackend()
    if requested == "openai":
        return OpenAIWhisperBackend()

    if ext in AUDIO_EXTENSIONS:
        if os.getenv("OPENAI_API_KEY"):
            return OpenAIWhisperBackend()
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return TranscriptParserBackend()
        return FasterWhisperBackend()

    return TranscriptParserBackend()
