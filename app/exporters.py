from __future__ import annotations

import json

from app.analyzer import MeetingReport
from app.transcriber import format_timestamp


def export_markdown(report: MeetingReport) -> str:
    lines: list[str] = [
        f"# {report.title}",
        "",
        f"- **Duration:** {format_timestamp(report.duration_s)}",
        f"- **Participants:** {len(report.speaker_stats)}",
        f"- **Analyzer:** {report.analyzer_mode}",
        "",
        "## Summary",
        "",
        report.summary,
        "",
        "## Decisions",
        "",
    ]

    if report.decisions:
        for decision in report.decisions:
            lines.append(f"- {decision}")
    else:
        lines.append("- None recorded")

    lines.extend(["", "## Action Items", ""])
    if report.action_items:
        for item in report.action_items:
            meta_parts: list[str] = []
            if item.deadline:
                meta_parts.append(f"deadline: {item.deadline}")
            meta_parts.append(f"priority: {item.priority}")
            meta_parts.append(f"[{item.timestamp}]")
            meta = ", ".join(meta_parts)
            lines.append(f"- [ ] **{item.owner}** - {item.task} ({meta})")
    else:
        lines.append("- [ ] No action items detected")

    lines.extend(["", "## Risks", ""])
    if report.risks:
        for risk in report.risks:
            lines.append(f"- {risk}")
    else:
        lines.append("- None identified")

    if report.open_questions:
        lines.extend(["", "## Open Questions", ""])
        for question in report.open_questions:
            lines.append(f"- {question}")

    lines.extend(["", "## Speaker Share", ""])
    if report.speaker_stats:
        lines.extend([
            "| Speaker | Share | Talk Time | Turns | Words |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for stat in report.speaker_stats:
            lines.append(
                f"| {stat.speaker} | {stat.share_pct:.1f}% | "
                f"{format_timestamp(stat.talk_time_s)} | {stat.turns} | {stat.words} |"
            )
    else:
        lines.append("_No speaker statistics available._")

    return "\n".join(lines) + "\n"


def export_json(report: MeetingReport) -> str:
    return json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"


def export_telegram(report: MeetingReport) -> str:
    lines: list[str] = [
        f"*{report.title}* ({format_timestamp(report.duration_s)})",
        "",
        report.summary,
    ]

    if report.decisions:
        lines.extend(["", "*Decisions:*"])
        for idx, decision in enumerate(report.decisions[:6], start=1):
            lines.append(f"{idx}. {decision}")

    if report.action_items:
        lines.extend(["", "*Action Items:*"])
        for item in report.action_items[:8]:
            deadline_str = f" | {item.deadline}" if item.deadline else ""
            prio = f"[{item.priority.upper()}] " if item.priority == "high" else ""
            lines.append(f"- {prio}{item.owner}: {item.task}{deadline_str} ({item.timestamp})")

    if report.risks:
        lines.extend(["", "*Risks:*"])
        for risk in report.risks[:5]:
            lines.append(f"! {risk}")

    if report.speaker_stats:
        shares = ", ".join(f"{s.speaker} {s.share_pct:.0f}%" for s in report.speaker_stats[:5])
        lines.extend(["", f"Speakers: {shares}"])

    return "\n".join(lines) + "\n"


def export_report(report: MeetingReport, fmt: str) -> str:
    normalized = fmt.strip().lower()
    if normalized in {"md", "markdown"}:
        return export_markdown(report)
    if normalized == "json":
        return export_json(report)
    if normalized in {"telegram", "tg"}:
        return export_telegram(report)
    raise ValueError(f"Unsupported export format: {fmt!r}. Use md, json, or telegram.")
