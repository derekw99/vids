#!/usr/bin/env python3
"""Batch-transcribe the production lecture videos in a Dropbox lecture tree.

Layout expected under the root (default below):

    <root>/YYYY-MM-DD <descriptive name>/YYYY-MM-DD <descriptive name>.mp4

Only that exact "{folder name}.mp4" is the production video. Other mp4s in the
folder (videoNNNN.mp4, *-4x.mp4, *Shorts*, "... orig.mp4", "Chinese Painting
Class ...", shorter alternate titles) are ignored. Folders that do not start
with a date (e.g. _Calligraphy) are skipped, and nothing below a lesson folder
is visited.

For each production video, in folder-name (date) order:
  * 0-byte / Dropbox online-only / unreadable  -> skipped and reported
  * {stem}_trans.txt already exists              -> skipped (unless --force)
  * {stem}.md missing                            -> created (never overwritten)
  * then: python3 transcript.py <video> --md <stem>.md [pass-through flags]

Transcription only: translation (trans-to-eng.py) and English subtitles
(gen-sub.py) need manual checking and belong to a separate wrapper.

Examples:
    python3 lecture-transcribe.py --dry-run --limit 2
    python3 lecture-transcribe.py --md-only --limit 2
    python3 lecture-transcribe.py --limit 2 --asr whisper
"""

from __future__ import annotations

import argparse
import os
import re
import stat
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

DEFAULT_ROOT = Path.home() / "DropBox/VideoProj/ChinesePaintingLectures-Video"
SCRIPT_DIR = Path(__file__).resolve().parent
TRANSCRIPT_PY = SCRIPT_DIR / "transcript.py"

# "2024-06-09 鸢尾鸭子" -> date "2024-06-09", rest "鸢尾鸭子"
LESSON_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})[ _-]+(.+)$")
CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")

# Same header as ~/Documents/vids/2026-03-29 山水-王翚风格.md
MD_TEMPLATE = (
    "Language: Simplified Chinese\n"
    "Topic: Chinese Painting 中国画\n"
    "common words: 笔，墨，书法，字，山水，花鸟，笔墨，用笔\n"
    "Keywords: {keywords}\n"
)
# Used when the lecture root has common-terms.md: common terms live there.
MD_TEMPLATE_SHARED = (
    "Language: Simplified Chinese\n"
    "Topic: Chinese Painting 中国画\n"
    "Keywords: {keywords}\n"
)

SF_DATALESS = getattr(stat, "SF_DATALESS", 0x40000000)  # macOS online-only file

# Status labels used in the log and summary.
TRANSCRIBED = "transcribed"
WOULD_TRANSCRIBE = "would transcribe"
MD_ONLY = "md only"
SKIP_EXISTING = "skipped existing _trans.txt"
SKIP_EMPTY = "skipped 0-byte/online-only"
SKIP_UNREADABLE = "skipped unreadable"
NO_PROD = "no production mp4"
ERROR = "error"


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def parse_lesson_name(name: str) -> tuple[str, str] | None:
    """'2024-06-09 鸢尾鸭子' -> ('2024-06-09', '鸢尾鸭子'); None if not a lesson."""
    m = LESSON_RE.match(nfc(name).strip())
    if not m:
        return None
    rest = m.group(2).strip()
    return (m.group(1), rest) if rest else None


def keyword_from_name(name: str) -> str:
    """Descriptive part of a lesson/video name after the date prefix.

    Strips a trailing .mp4. If the remainder has no CJK it is still used as-is.
    """
    stem = nfc(name)
    if stem.lower().endswith(".mp4"):
        stem = stem[:-4]
    parsed = parse_lesson_name(stem)
    return parsed[1] if parsed else stem.strip()


def is_production_video(folder_name: str, file_name: str) -> bool:
    """True only for exactly '{folder_name}.mp4' where folder is a dated lesson."""
    if parse_lesson_name(folder_name) is None:
        return False
    return nfc(file_name) == nfc(folder_name) + ".mp4"


def find_production_video(folder: Path) -> Path | None:
    for entry in folder.iterdir():
        if entry.is_file() and is_production_video(folder.name, entry.name):
            return entry
    return None


def availability(path: Path) -> str | None:
    """None if the file looks locally present and readable, else a skip status."""
    try:
        st = path.stat()
    except OSError:
        return SKIP_UNREADABLE
    if st.st_size == 0 or (getattr(st, "st_flags", 0) & SF_DATALESS):
        return SKIP_EMPTY
    if not os.access(path, os.R_OK):
        return SKIP_UNREADABLE
    return None


def lesson_folders(root: Path) -> list[Path]:
    folders = [
        p for p in root.iterdir()
        if p.is_dir() and not p.name.startswith((".", "_")) and parse_lesson_name(p.name)
    ]
    return sorted(folders, key=lambda p: nfc(p.name))


def md_text_for(video: Path) -> str:
    shared = video.parent.parent / "common-terms.md"
    template = MD_TEMPLATE_SHARED if shared.is_file() else MD_TEMPLATE
    return template.format(keywords=keyword_from_name(video.stem))


def transcript_cmd(video: Path, md: Path, args: argparse.Namespace) -> list[str]:
    cmd = [sys.executable, str(TRANSCRIPT_PY), str(video), "--md", str(md)]
    if args.asr:
        cmd += ["--asr", args.asr]
    if args.model:
        cmd += ["--model", args.model]
    if args.ai:
        cmd.append("--ai")
    if args.force_asr:
        cmd.append("--force-asr")
    if args.chunk_seconds is not None:
        cmd += ["--chunk-seconds", str(args.chunk_seconds)]
    return cmd


def log(msg: str) -> None:
    print(msg, flush=True)


def process_folder(folder: Path, args: argparse.Namespace) -> str:
    video = find_production_video(folder)
    if video is None:
        log(f"[{NO_PROD}] {folder.name}")
        return NO_PROD
    rel = f"{folder.name}/{video.name}"

    skip = availability(video)
    if skip:
        log(f"[{skip}] {rel}")
        return skip

    trans = video.with_name(f"{video.stem}_trans.txt")
    md = video.with_suffix(".md")
    md_exists = md.exists()

    if args.md_only:
        if md_exists:
            log(f"[{MD_ONLY}] {rel}: .md exists, left unchanged")
        elif args.dry_run:
            log(f"[{MD_ONLY}] {rel}: would create {md.name}:\n{md_text_for(video)}")
        else:
            md.write_text(md_text_for(video), encoding="utf-8")
            log(f"[{MD_ONLY}] {rel}: created {md.name}")
        return MD_ONLY

    if trans.exists() and not args.force:
        log(f"[{SKIP_EXISTING}] {rel}")
        return SKIP_EXISTING

    cmd = transcript_cmd(video, md, args)
    if args.dry_run:
        md_note = ".md exists" if md_exists else f"would create {md.name}"
        log(f"[{WOULD_TRANSCRIBE}] {rel} ({md_note})")
        if not md_exists:
            for line in md_text_for(video).splitlines():
                log(f"    | {line}")
        log("    $ " + " ".join(_q(c) for c in cmd))
        return WOULD_TRANSCRIBE

    if not md_exists:
        md.write_text(md_text_for(video), encoding="utf-8")
        log(f"  created {md.name}")
    log(f"[transcribing] {rel}")
    log("    $ " + " ".join(_q(c) for c in cmd))
    t0 = time.time()
    try:
        result = subprocess.run(cmd)
    except Exception as exc:  # noqa: BLE001
        log(f"[{ERROR}] {rel}: {exc}")
        return ERROR
    dt = time.time() - t0
    if result.returncode != 0:
        log(f"[{ERROR}] {rel}: transcript.py exit {result.returncode} after {dt:.0f}s")
        return ERROR
    if not trans.exists():
        log(f"[{ERROR}] {rel}: transcript.py finished but {trans.name} is missing")
        return ERROR
    log(f"[{TRANSCRIBED}] {rel} in {dt:.0f}s -> {trans.name}")
    return TRANSCRIBED


def _q(s: str) -> str:
    return f'"{s}"' if any(c in s for c in " ()《》，,'") else s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Transcribe production lecture videos ({folder}/{folder}.mp4) one by one."
    )
    ap.add_argument("--dir", type=Path, default=DEFAULT_ROOT, help=f"Lecture root (default: {DEFAULT_ROOT})")
    ap.add_argument("--limit", type=int, default=None,
                    help="Stop after N production videos are processed (default: all). Test with --limit 2.")
    ap.add_argument("--dry-run", action="store_true", help="Show what would happen; create nothing, run no ASR.")
    ap.add_argument("--force", action="store_true", help="Re-transcribe even if {stem}_trans.txt exists.")
    ap.add_argument("--md-only", action="store_true", help="Only create missing .md sidecars; no ASR.")
    ap.add_argument("--asr", choices=["auto", "grok", "whisper", "paraformer", "sensevoice"], default=None,
                    help="Passed to transcript.py (default: transcript.py's own default, auto).")
    ap.add_argument("--model", default=None, help="Whisper model, passed to transcript.py (its default: base).")
    ap.add_argument("--ai", action="store_true", help="Pass --ai to transcript.py (Grok post-correction).")
    ap.add_argument("--force-asr", action="store_true", help="Pass --force-asr to transcript.py.")
    ap.add_argument("--chunk-seconds", type=int, default=None, help="Passed to transcript.py.")
    args = ap.parse_args(argv)

    root = args.dir.expanduser()
    if not root.is_dir():
        log(f"error: not a directory: {root}")
        return 2
    if not TRANSCRIPT_PY.exists() and not (args.dry_run or args.md_only):
        log(f"error: {TRANSCRIPT_PY} not found")
        return 2

    folders = lesson_folders(root)
    mode = "dry run" if args.dry_run else ("md only" if args.md_only else "transcribe")
    log(f"Root: {root}  ({len(folders)} lesson folders, mode: {mode}, limit: {args.limit or 'all'})")

    counts: Counter[str] = Counter()
    worked = 0
    # Statuses that count toward --limit: a production video we actually acted on.
    acted = {TRANSCRIBED, WOULD_TRANSCRIBE, MD_ONLY, ERROR}
    for folder in folders:
        if args.limit is not None and worked >= args.limit:
            log(f"Reached --limit {args.limit}; stopping.")
            break
        try:
            status = process_folder(folder, args)
        except Exception as exc:  # noqa: BLE001
            log(f"[{ERROR}] {folder.name}: {exc}")
            status = ERROR
        counts[status] += 1
        if status in acted:
            worked += 1

    log("\nSummary:")
    for status, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        log(f"  {status}: {n}")
    return 1 if counts[ERROR] else 0


if __name__ == "__main__":
    sys.exit(main())
