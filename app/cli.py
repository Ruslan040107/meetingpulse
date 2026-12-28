from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.analyzer import analyze_segments
from app.exporters import export_report
from app.transcriber import select_backend


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meetingpulse",
        description="Analyze meeting transcripts or audio and export structured summaries.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_cmd = subparsers.add_parser(
        "analyze",
        help="Transcribe/parse a meeting file and export structured report.",
    )
    analyze_cmd.add_argument("path", type=Path, help="Path to .txt, .srt, .vtt, .wav, or .mp3 file")
    analyze_cmd.add_argument(
        "--format",
        dest="fmt",
        default="md",
        choices=["md", "markdown", "json", "telegram"],
        help="Output format (default: md)",
    )
    analyze_cmd.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output file path (writes to stdout if omitted)",
    )
    analyze_cmd.add_argument(
        "--title",
        type=str,
        default=None,
        help="Optional meeting title (defaults to input filename stem)",
    )
    analyze_cmd.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "parser", "whisper", "openai"],
        help="Transcription backend (default: auto)",
    )
    analyze_cmd.add_argument(
        "--llm",
        action="store_true",
        help="Enable optional OpenAI-compatible LLM enhancement (falls back to local analyzer)",
    )
    return parser


def run_analyze(args: argparse.Namespace) -> int:
    source_path: Path = args.path
    if not source_path.exists() or not source_path.is_file():
        print(f"Error: file not found: {source_path}", file=sys.stderr)
        return 1

    backend = select_backend(filename=source_path.name, backend_name=args.backend)
    segments = backend.transcribe(source_path, filename=source_path.name)
    title = args.title or source_path.stem.replace("_", " ").strip().title()
    report = analyze_segments(segments, title=title, use_llm=args.llm)
    rendered = export_report(report, args.fmt)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)

    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "analyze":
        return run_analyze(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
