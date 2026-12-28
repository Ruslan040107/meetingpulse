from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.transcriber import Segment, format_timestamp


class ActionItem(BaseModel):
    owner: str
    task: str
    deadline: str | None = None
    priority: Literal["high", "medium", "low"] = "medium"
    timestamp: str = "00:00"


class SpeakerStat(BaseModel):
    speaker: str
    talk_time_s: float
    share_pct: float
    turns: int
    words: int


class MeetingReport(BaseModel):
    title: str
    duration_s: float
    summary: str
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    speaker_stats: list[SpeakerStat] = Field(default_factory=list)
    segments: list[Segment] = Field(default_factory=list)
    analyzer_mode: Literal["local", "llm"] = "local"


class _LLMActionItem(BaseModel):
    owner: str = "Unassigned"
    task: str
    deadline: str | None = None
    priority: Literal["high", "medium", "low"] = "medium"
    timestamp: str = "00:00"


class _LLMExtractionPayload(BaseModel):
    summary: str
    decisions: list[str] = Field(default_factory=list)
    action_items: list[_LLMActionItem] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[!?])\s+|(?<!\d)\.(?!\d)\s+")

_DECISION_PATTERNS = [
    re.compile(
        r"\b(решили|договорились|утвердили|фиксируем|зафиксируем|согласовали|"
        r"выбрали|останавливаемся на|берем в работу|берём в работу|приняли решение|"
        r"итоговое решение|итого|подтвердили|утверждаем)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(decided|agreed|decision|approved|confirmed|we will go with|"
        r"we'll go with|let's go with|settled on|aligned on|finalized)\b",
        re.IGNORECASE,
    ),
]

_SELF_ACTION_RE = re.compile(
    r"\b(беру на себя|возьму на себя|я\s+беру|я\s+сделаю|я\s+подготовлю|я\s+проверю|"
    r"я\s+настрою|я\s+пришлю|я\s+обновлю|я\s+выкачу|я\s+исправлю|я\s+отправлю|"
    r"сделаю|подготовлю|настрою|проверю|пришлю|скину|выкачу|исправлю|обновлю|"
    r"согласую|запущу|соберу|добавлю|перепишу|отправлю|проведу|оформлю|пересчитаю|"
    r"i will|i'll|i can take|i'll handle|i'll prepare|i'll send|i'll fix|i'll update)\b",
    re.IGNORECASE,
)

_DELEGATED_ACTION_RE = re.compile(
    r"\b(нужно|надо|необходимо|поручим|задача|возьми|сделай|подготовь|проверь|"
    r"пришли|настрой|обнови|отправь|согласуй|разберись|перепроверь|заведи|создай|"
    r"action item|todo|to-do|assigned to|can you|could you|please\s+\w+|"
    r"need to|needs to|follow up|take care of|make sure to)\b",
    re.IGNORECASE,
)

_RISK_PATTERNS = [
    re.compile(
        r"\b(риск\w*|блокер\w*|проблем\w*|опаса\w*|не успе\w*|упадет|упадёт|"
        r"узкое место|штраф\w*|блокировк\w*|задержк\w*|угроз\w*|слома\w*|"
        r"сорвем|сорвём|дефицит\w*|обнулени\w*|просадк\w*|рискуем)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(risk\w*|blocker\w*|bottleneck|concern\w*|might slip|delay\w*|"
        r"critical issue|warning|outage|penalty|stockout|dependency|at risk)\b",
        re.IGNORECASE,
    ),
]

_DEADLINE_PATTERNS = [
    re.compile(r"\b(?:завтра\s+до\s+обеда|сегодня\s+до\s+\d{1,2}:\d{2}|сегодня\s+вечером|завтра\s+утром)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:до|к)\s+\d{1,2}\s+(?:января|февраля|марта|апреля|мая|июня|"
        r"июля|августа|сентября|октября|ноября|декабря)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:до|к)\s+\d{1,2}\.\d{1,2}(?:\.\d{2,4})?\b", re.IGNORECASE),
    re.compile(r"\b(?:до|к)\s+\d{1,2}:\d{2}\b", re.IGNORECASE),
    re.compile(
        r"\b(?:до|к)\s+(?:понедельника|вторника|среды|четверга|пятницы|субботы|"
        r"воскресенья|завтрашнего\s+(?:утра|вечера|дня)|завтра|вечера|"
        r"конца\s+(?:дня|недели|месяца|спринта)|обеда)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:by|before)\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
        r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
        r"dec(?:ember)?)\s+\d{1,2}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:by|before)\s+\d{4}-\d{2}-\d{2}\b", re.IGNORECASE),
    re.compile(
        r"\b(?:by|before)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|"
        r"sunday|tomorrow|eod|eow|end of (?:day|week|sprint|month)|noon|tonight)\b",
        re.IGNORECASE,
    ),
]

_HIGH_PRIORITY_RE = re.compile(
    r"\b(срочно|критич\w*|блокер\w*|горит|сегодня|до конца дня|до вечера|штраф\w*|"
    r"блокировк\w*|urgent|asap|critical|blocker|by eod|tonight|p0|high priority)\b",
    re.IGNORECASE,
)

_LOW_PRIORITY_RE = re.compile(
    r"\b(не срочно|позже|в бэклог|потом|по возможности|если успеем|"
    r"nice to have|low priority|backlog|when possible|later)\b",
    re.IGNORECASE,
)

_TRIVIAL_QUESTION_RE = re.compile(
    r"\b(слышно|видно экран|как дела|все подключились|начинаем|начнем|начнём|"
    r"can you hear|see my screen|ready to start|how are you)\b",
    re.IGNORECASE,
)


def _split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text.strip()) if p.strip()]
    return parts if parts else ([text.strip()] if text.strip() else [])


def _extract_deadline(text: str) -> str | None:
    for pattern in _DEADLINE_PATTERNS:
        m = pattern.search(text)
        if m:
            return m.group(0).strip()
    return None


def _detect_priority(text: str, deadline: str | None) -> Literal["high", "medium", "low"]:
    combined = f"{text} {deadline or ''}"
    if _HIGH_PRIORITY_RE.search(combined):
        return "high"
    if _LOW_PRIORITY_RE.search(combined):
        return "low"
    return "medium"


def _detect_owner(sentence: str, current_speaker: str, known_speakers: list[str]) -> str:
    if _SELF_ACTION_RE.search(sentence) and not re.match(r"^[A-ZА-ЯЁ][a-zа-яё]+,", sentence):
        return current_speaker

    lowered = sentence.lower()
    for candidate in known_speakers:
        if candidate == current_speaker or candidate in {"Speaker", "Audio"}:
            continue
        first_token = candidate.split()[0].lower()
        stem = first_token[:-1] if len(first_token) >= 5 else first_token
        if len(stem) < 3:
            continue
        if re.search(rf"(?:^|[\s,@]){re.escape(stem)}[а-яёa-z]{{0,3}}(?:[,\s]|$)", lowered):
            return candidate

    return current_speaker


def _clean_task_text(sentence: str) -> str:
    cleaned = sentence.strip()
    cleaned = re.sub(r"^(?:давай(?:те)?|ок|окей|хорошо|тогда|итак),?\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.rstrip(" .;")
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = item.lower().strip()
        if key and key not in seen:
            seen.add(key)
            result.append(item)
    return result


def compute_speaker_stats(segments: list[Segment]) -> tuple[list[SpeakerStat], float]:
    if not segments:
        return [], 0.0

    durations: dict[str, float] = defaultdict(float)
    turns: dict[str, int] = defaultdict(int)
    words: dict[str, int] = defaultdict(int)

    for seg in segments:
        talk = max(seg.end_s - seg.start_s, 1.0)
        durations[seg.speaker] += talk
        turns[seg.speaker] += 1
        words[seg.speaker] += len(seg.text.split())

    total_talk = sum(durations.values())
    max_end = max(seg.end_s for seg in segments)
    duration_s = round(max(max_end, total_talk if max_end == 0 else max_end), 2)

    stats: list[SpeakerStat] = []
    for speaker, talk in sorted(durations.items(), key=lambda kv: kv[1], reverse=True):
        share = round((talk / total_talk) * 100.0, 1) if total_talk > 0 else 0.0
        stats.append(
            SpeakerStat(
                speaker=speaker,
                talk_time_s=round(talk, 1),
                share_pct=share,
                turns=turns[speaker],
                words=words[speaker],
            )
        )

    if stats:
        diff = round(100.0 - sum(s.share_pct for s in stats), 1)
        if abs(diff) <= 0.5:
            stats[0].share_pct = round(stats[0].share_pct + diff, 1)

    return stats, duration_s


def _build_local_summary(
    title: str,
    duration_s: float,
    speaker_stats: list[SpeakerStat],
    decisions: list[str],
    action_items: list[ActionItem],
    risks: list[str],
) -> str:
    dur_label = format_timestamp(duration_s)
    speakers = [s.speaker for s in speaker_stats if s.speaker != "Audio"]
    speaker_count = len(speakers)

    is_ru = any(
        re.search(r"[а-яё]", text, re.IGNORECASE)
        for text in [*decisions, *(a.task for a in action_items), *risks, title]
    )

    if is_ru:
        parts = [
            f"Встреча «{title}» ({dur_label}, участников: {speaker_count or len(speaker_stats)}): "
            f"зафиксировано решений - {len(decisions)}, задач - {len(action_items)}, рисков - {len(risks)}."
        ]
        if decisions:
            parts.append(f"Ключевое решение: {decisions[0]}.")
        if risks:
            parts.append(f"Основной риск: {risks[0]}.")
        return " ".join(parts)

    parts = [
        f"Meeting '{title}' ({dur_label}, participants: {speaker_count or len(speaker_stats)}): "
        f"{len(decisions)} decisions, {len(action_items)} action items, {len(risks)} risks."
    ]
    if decisions:
        parts.append(f"Key decision: {decisions[0]}.")
    if risks:
        parts.append(f"Top risk: {risks[0]}.")
    return " ".join(parts)


class LocalMeetingAnalyzer:
    """Deterministic RU + EN offline meeting analyzer."""

    def analyze(self, segments: list[Segment], title: str = "Untitled Meeting") -> MeetingReport:
        speaker_stats, duration_s = compute_speaker_stats(segments)
        known_speakers = [s.speaker for s in speaker_stats]

        decisions: list[str] = []
        action_items: list[ActionItem] = []
        risks: list[str] = []
        open_questions: list[str] = []
        seen_tasks: set[str] = set()

        for seg in segments:
            ts = format_timestamp(seg.start_s)
            for sentence in _split_sentences(seg.text):
                if len(sentence) < 4:
                    continue

                if sentence.endswith("?") and len(sentence) >= 15 and not _TRIVIAL_QUESTION_RE.search(sentence):
                    open_questions.append(f"{seg.speaker}: {sentence}")

                if any(p.search(sentence) for p in _DECISION_PATTERNS):
                    decisions.append(_clean_task_text(sentence))

                if any(p.search(sentence) for p in _RISK_PATTERNS):
                    is_short_ack = len(sentence.split()) <= 5 and bool(
                        re.match(r"^(?:это|понял|поняла|согласен|согласна)\b", sentence, re.IGNORECASE)
                    )
                    is_action_mitigation = bool(_SELF_ACTION_RE.search(sentence)) and not bool(
                        re.search(r"\b(риск\w*|блокер\w*|проблем\w*|risk\w*|blocker\w*)\b", sentence, re.IGNORECASE)
                    )
                    if not is_short_ack and not is_action_mitigation:
                        risks.append(_clean_task_text(sentence))

                deadline = _extract_deadline(sentence)
                is_action = bool(
                    _SELF_ACTION_RE.search(sentence)
                    or _DELEGATED_ACTION_RE.search(sentence)
                    or (deadline is not None and not sentence.endswith("?"))
                )
                if is_action and not sentence.endswith("?"):
                    task_text = _clean_task_text(sentence)
                    task_key = task_text.lower()
                    if task_key not in seen_tasks:
                        seen_tasks.add(task_key)
                        owner = _detect_owner(sentence, seg.speaker, known_speakers)
                        priority = _detect_priority(sentence, deadline)
                        action_items.append(
                            ActionItem(
                                owner=owner,
                                task=task_text,
                                deadline=deadline,
                                priority=priority,
                                timestamp=ts,
                            )
                        )

        decisions = _dedupe_preserve_order(decisions)
        risks = _dedupe_preserve_order(risks)
        open_questions = _dedupe_preserve_order(open_questions)

        summary = _build_local_summary(
            title=title,
            duration_s=duration_s,
            speaker_stats=speaker_stats,
            decisions=decisions,
            action_items=action_items,
            risks=risks,
        )

        return MeetingReport(
            title=title,
            duration_s=duration_s,
            summary=summary,
            decisions=decisions,
            action_items=action_items,
            risks=risks,
            open_questions=open_questions,
            speaker_stats=speaker_stats,
            segments=segments,
            analyzer_mode="local",
        )


class HybridMeetingAnalyzer:
    """Offline-first analyzer with optional OpenAI-compatible JSON LLM enhancement."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.timeout_s = timeout_s
        self._local = LocalMeetingAnalyzer()

    def analyze(
        self,
        segments: list[Segment],
        title: str = "Untitled Meeting",
        use_llm: bool = False,
    ) -> MeetingReport:
        local_report = self._local.analyze(segments, title=title)
        if not use_llm or not self.api_key or not segments:
            return local_report

        try:
            payload = self._call_llm(segments, title)
        except (httpx.HTTPError, ValueError, ValidationError, KeyError, json.JSONDecodeError):
            return local_report

        return MeetingReport(
            title=title,
            duration_s=local_report.duration_s,
            summary=payload.summary.strip() or local_report.summary,
            decisions=_dedupe_preserve_order(payload.decisions),
            action_items=[
                ActionItem(
                    owner=item.owner.strip() or "Unassigned",
                    task=item.task.strip(),
                    deadline=item.deadline,
                    priority=item.priority,
                    timestamp=item.timestamp,
                )
                for item in payload.action_items
                if item.task.strip()
            ],
            risks=_dedupe_preserve_order(payload.risks),
            open_questions=_dedupe_preserve_order(payload.open_questions),
            speaker_stats=local_report.speaker_stats,
            segments=segments,
            analyzer_mode="llm",
        )

    def _call_llm(self, segments: list[Segment], title: str) -> _LLMExtractionPayload:
        transcript_lines = [
            f"[{format_timestamp(seg.start_s)}] {seg.speaker}: {seg.text}"
            for seg in segments
        ]
        prompt = (
            "Extract structured meeting intelligence as strict JSON with keys: "
            "summary (string), decisions (list of strings), "
            "action_items (list of {owner, task, deadline, priority: high|medium|low, timestamp}), "
            "risks (list of strings), open_questions (list of strings). "
            "Use the same language as the transcript.\n\n"
            f"Meeting title: {title}\n"
            "Transcript:\n" + "\n".join(transcript_lines)
        )

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You return only valid JSON matching the requested schema."},
                {"role": "user", "content": prompt},
            ],
        }

        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return _LLMExtractionPayload.model_validate(parsed)


def analyze_segments(
    segments: list[Segment],
    title: str = "Untitled Meeting",
    use_llm: bool = False,
) -> MeetingReport:
    return HybridMeetingAnalyzer().analyze(segments, title=title, use_llm=use_llm)
